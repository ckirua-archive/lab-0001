#include <hip3/hl_sign.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <utility>

#include <openssl/bn.h>
#include <openssl/ec.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/obj_mac.h>

namespace hip3 {
namespace {

// --- Keccak-256 (Ethereum; not SHA3-256) ------------------------------------

constexpr std::uint64_t kKeccakRc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808AULL, 0x8000000080008000ULL,
    0x000000000000808BULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008AULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000AULL,
    0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800AULL, 0x800000008000000AULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

constexpr int kKeccakRot[5][5] = {
    {0, 1, 62, 28, 27}, {36, 44, 6, 55, 20}, {3, 10, 43, 25, 39},
    {41, 45, 15, 21, 8}, {18, 2, 61, 56, 14},
};

[[nodiscard]] constexpr std::uint64_t rol64(std::uint64_t v, int n) noexcept {
  return (v << n) | (v >> (64 - n));
}

void keccak_f(std::uint64_t st[5][5]) noexcept {
  std::uint64_t c[5];
  std::uint64_t d[5];
  std::uint64_t b[5][5];
  for (int round = 0; round < 24; ++round) {
    for (int x = 0; x < 5; ++x) {
      c[x] = st[x][0] ^ st[x][1] ^ st[x][2] ^ st[x][3] ^ st[x][4];
    }
    for (int x = 0; x < 5; ++x) {
      d[x] = rol64(c[(x + 1) % 5], 1) ^ c[(x + 4) % 5];
    }
    for (int x = 0; x < 5; ++x) {
      for (int y = 0; y < 5; ++y) {
        st[x][y] ^= d[x];
      }
    }
    for (int x = 0; x < 5; ++x) {
      for (int y = 0; y < 5; ++y) {
        b[y][(2 * x + 3 * y) % 5] = rol64(st[x][y], kKeccakRot[y][x]);
      }
    }
    for (int x = 0; x < 5; ++x) {
      for (int y = 0; y < 5; ++y) {
        st[x][y] = b[x][y] ^ ((~b[(x + 1) % 5][y]) & b[(x + 2) % 5][y]);
      }
    }
    st[0][0] ^= kKeccakRc[round];
  }
}

[[nodiscard]] std::array<std::uint8_t, 32> keccak256(std::span<const std::uint8_t> data) {
  std::uint64_t st[5][5]{};
  constexpr int kRate = 136;
  std::size_t offset = 0;
  while (offset + kRate <= data.size()) {
    for (int i = 0; i < kRate / 8; ++i) {
      std::uint64_t lane = 0;
      for (int b = 0; b < 8; ++b) {
        lane |= static_cast<std::uint64_t>(data[offset + static_cast<std::size_t>(i * 8 + b)])
                << (8 * b);
      }
      st[i % 5][i / 5] ^= lane;
    }
    keccak_f(st);
    offset += kRate;
  }

  std::uint8_t block[kRate]{};
  const std::size_t rem = data.size() - offset;
  if (rem > 0) {
    std::memcpy(block, data.data() + offset, rem);
  }
  block[rem] = 0x01;  // Keccak pad (not SHA3 0x06)
  block[kRate - 1] |= 0x80;
  for (int i = 0; i < kRate / 8; ++i) {
    std::uint64_t lane = 0;
    for (int b = 0; b < 8; ++b) {
      lane |= static_cast<std::uint64_t>(block[i * 8 + b]) << (8 * b);
    }
    st[i % 5][i / 5] ^= lane;
  }
  keccak_f(st);

  std::array<std::uint8_t, 32> out{};
  for (int i = 0; i < 4; ++i) {
    const std::uint64_t lane = st[i % 5][i / 5];
    for (int b = 0; b < 8; ++b) {
      out[static_cast<std::size_t>(i * 8 + b)] =
          static_cast<std::uint8_t>((lane >> (8 * b)) & 0xff);
    }
  }
  return out;
}

[[nodiscard]] std::array<std::uint8_t, 32> keccak256(std::string_view s) {
  return keccak256(std::span(reinterpret_cast<const std::uint8_t*>(s.data()), s.size()));
}

// --- hex / JSON helpers ---------------------------------------------------------

[[nodiscard]] int hex_nibble(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  throw std::invalid_argument("invalid hex digit");
}

[[nodiscard]] std::string to_hex0x(std::span<const std::uint8_t> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  out.reserve(2 + bytes.size() * 2);
  out += "0x";
  for (std::uint8_t b : bytes) {
    out.push_back(kDigits[(b >> 4) & 0xf]);
    out.push_back(kDigits[b & 0xf]);
  }
  return out;
}

void append_escaped(std::string& out, std::string_view s) {
  out.push_back('"');
  for (char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out.push_back(c);
        break;
    }
  }
  out.push_back('"');
}

[[nodiscard]] std::array<std::uint8_t, 20> parse_address20(std::string_view address) {
  if (address.starts_with("0x") || address.starts_with("0X")) {
    address.remove_prefix(2);
  }
  if (address.size() != 40) {
    throw std::invalid_argument("address must be 20 bytes (40 hex chars)");
  }
  std::array<std::uint8_t, 20> out{};
  for (std::size_t i = 0; i < 20; ++i) {
    out[i] = static_cast<std::uint8_t>((hex_nibble(address[i * 2]) << 4) |
                                       hex_nibble(address[i * 2 + 1]));
  }
  return out;
}

[[nodiscard]] std::string eip55_checksum(std::span<const std::uint8_t, 20> addr) {
  const std::string lower = to_hex0x(addr).substr(2);
  const auto hash = keccak256(lower);
  std::string out = "0x";
  out.reserve(42);
  for (std::size_t i = 0; i < 40; ++i) {
    const char c = lower[i];
    const int nibble = (hash[i / 2] >> (i % 2 == 0 ? 4 : 0)) & 0xf;
    if (c >= 'a' && c <= 'f' && nibble >= 8) {
      out.push_back(static_cast<char>(c - 'a' + 'A'));
    } else {
      out.push_back(c);
    }
  }
  return out;
}

// --- msgpack (minimal, for Hyperliquid L1 action shapes) ---------------------

void mp_put_u8(std::vector<std::uint8_t>& out, std::uint8_t v) { out.push_back(v); }

void mp_put_str(std::vector<std::uint8_t>& out, std::string_view s) {
  const auto n = s.size();
  if (n < 32) {
    mp_put_u8(out, static_cast<std::uint8_t>(0xa0 | n));
  } else if (n < 256) {
    mp_put_u8(out, 0xd9);
    mp_put_u8(out, static_cast<std::uint8_t>(n));
  } else if (n < 65536) {
    mp_put_u8(out, 0xda);
    mp_put_u8(out, static_cast<std::uint8_t>((n >> 8) & 0xff));
    mp_put_u8(out, static_cast<std::uint8_t>(n & 0xff));
  } else {
    throw std::invalid_argument("msgpack string too long");
  }
  out.insert(out.end(), s.begin(), s.end());
}

void mp_put_bool(std::vector<std::uint8_t>& out, bool v) { mp_put_u8(out, v ? 0xc3 : 0xc2); }

void mp_put_uint(std::vector<std::uint8_t>& out, std::uint64_t v) {
  if (v <= 0x7f) {
    mp_put_u8(out, static_cast<std::uint8_t>(v));
  } else if (v <= 0xff) {
    mp_put_u8(out, 0xcc);
    mp_put_u8(out, static_cast<std::uint8_t>(v));
  } else if (v <= 0xffff) {
    mp_put_u8(out, 0xcd);
    mp_put_u8(out, static_cast<std::uint8_t>((v >> 8) & 0xff));
    mp_put_u8(out, static_cast<std::uint8_t>(v & 0xff));
  } else if (v <= 0xffffffffULL) {
    mp_put_u8(out, 0xce);
    for (int i = 3; i >= 0; --i) {
      mp_put_u8(out, static_cast<std::uint8_t>((v >> (8 * i)) & 0xff));
    }
  } else {
    mp_put_u8(out, 0xcf);
    for (int i = 7; i >= 0; --i) {
      mp_put_u8(out, static_cast<std::uint8_t>((v >> (8 * i)) & 0xff));
    }
  }
}

void mp_put_map_hdr(std::vector<std::uint8_t>& out, std::size_t n) {
  if (n < 16) {
    mp_put_u8(out, static_cast<std::uint8_t>(0x80 | n));
  } else if (n < 65536) {
    mp_put_u8(out, 0xde);
    mp_put_u8(out, static_cast<std::uint8_t>((n >> 8) & 0xff));
    mp_put_u8(out, static_cast<std::uint8_t>(n & 0xff));
  } else {
    throw std::invalid_argument("msgpack map too large");
  }
}

void mp_put_array_hdr(std::vector<std::uint8_t>& out, std::size_t n) {
  if (n < 16) {
    mp_put_u8(out, static_cast<std::uint8_t>(0x90 | n));
  } else if (n < 65536) {
    mp_put_u8(out, 0xdc);
    mp_put_u8(out, static_cast<std::uint8_t>((n >> 8) & 0xff));
    mp_put_u8(out, static_cast<std::uint8_t>(n & 0xff));
  } else {
    throw std::invalid_argument("msgpack array too large");
  }
}

void mp_put_order_wire(std::vector<std::uint8_t>& out, int asset, bool is_buy,
                       std::string_view px, std::string_view sz, bool reduce_only,
                       std::string_view tif) {
  // Key order: a, b, p, s, r, t  (matches Python / HL SDK)
  mp_put_map_hdr(out, 6);
  mp_put_str(out, "a");
  mp_put_uint(out, static_cast<std::uint64_t>(asset));
  mp_put_str(out, "b");
  mp_put_bool(out, is_buy);
  mp_put_str(out, "p");
  mp_put_str(out, px);
  mp_put_str(out, "s");
  mp_put_str(out, sz);
  mp_put_str(out, "r");
  mp_put_bool(out, reduce_only);
  mp_put_str(out, "t");
  mp_put_map_hdr(out, 1);
  mp_put_str(out, "limit");
  mp_put_map_hdr(out, 1);
  mp_put_str(out, "tif");
  mp_put_str(out, tif);
}

[[nodiscard]] std::string order_wire_json(int asset, bool is_buy, std::string_view px,
                                          std::string_view sz, bool reduce_only,
                                          std::string_view tif) {
  std::string out = R"({"a":)";
  out += std::to_string(asset);
  out += R"(,"b":)";
  out += is_buy ? "true" : "false";
  out += R"(,"p":)";
  append_escaped(out, px);
  out += R"(,"s":)";
  append_escaped(out, sz);
  out += R"(,"r":)";
  out += reduce_only ? "true" : "false";
  out += R"(,"t":{"limit":{"tif":)";
  append_escaped(out, tif);
  out += "}}}";
  return out;
}

// --- EIP-712 L1 Agent --------------------------------------------------------

[[nodiscard]] std::array<std::uint8_t, 32> eip712_l1_digest(
    std::string_view source, std::span<const std::uint8_t, 32> connection_id) {
  const auto domain_typehash =
      keccak256("EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)");
  const auto name_hash = keccak256("Exchange");
  const auto version_hash = keccak256("1");
  std::array<std::uint8_t, 32> chain_id{};
  chain_id[30] = 0x05;  // 1337 = 0x0539
  chain_id[31] = 0x39;
  std::array<std::uint8_t, 32> verifying{};  // zero address

  std::array<std::uint8_t, 160> domain_enc{};
  std::memcpy(domain_enc.data(), domain_typehash.data(), 32);
  std::memcpy(domain_enc.data() + 32, name_hash.data(), 32);
  std::memcpy(domain_enc.data() + 64, version_hash.data(), 32);
  std::memcpy(domain_enc.data() + 96, chain_id.data(), 32);
  std::memcpy(domain_enc.data() + 128, verifying.data(), 32);
  const auto domain_sep = keccak256(domain_enc);

  const auto agent_typehash = keccak256("Agent(string source,bytes32 connectionId)");
  const auto source_hash = keccak256(source);
  std::array<std::uint8_t, 96> agent_enc{};
  std::memcpy(agent_enc.data(), agent_typehash.data(), 32);
  std::memcpy(agent_enc.data() + 32, source_hash.data(), 32);
  std::memcpy(agent_enc.data() + 64, connection_id.data(), 32);
  const auto struct_hash = keccak256(agent_enc);

  std::array<std::uint8_t, 66> full{};
  full[0] = 0x19;
  full[1] = 0x01;
  std::memcpy(full.data() + 2, domain_sep.data(), 32);
  std::memcpy(full.data() + 34, struct_hash.data(), 32);
  return keccak256(full);
}

// --- secp256k1 ECDSA (recoverable, Ethereum v = 27/28) -----------------------

struct BnCtx {
  BN_CTX* ctx = BN_CTX_new();
  ~BnCtx() { BN_CTX_free(ctx); }
};

[[nodiscard]] EC_KEY* make_key(std::span<const std::uint8_t, 32> privkey) {
  EC_KEY* key = EC_KEY_new_by_curve_name(NID_secp256k1);
  if (!key) {
    throw std::runtime_error("EC_KEY_new_by_curve_name failed");
  }
  BIGNUM* bn = BN_bin2bn(privkey.data(), 32, nullptr);
  if (!bn || EC_KEY_set_private_key(key, bn) != 1) {
    BN_free(bn);
    EC_KEY_free(key);
    throw std::runtime_error("EC_KEY_set_private_key failed");
  }
  const EC_GROUP* group = EC_KEY_get0_group(key);
  EC_POINT* pub = EC_POINT_new(group);
  BnCtx bctx;
  if (!pub || EC_POINT_mul(group, pub, bn, nullptr, nullptr, bctx.ctx) != 1 ||
      EC_KEY_set_public_key(key, pub) != 1) {
    EC_POINT_free(pub);
    BN_free(bn);
    EC_KEY_free(key);
    throw std::runtime_error("derive public key failed");
  }
  EC_POINT_free(pub);
  BN_free(bn);
  return key;
}

[[nodiscard]] bool pubkey_matches(const EC_KEY* key, const EC_POINT* recovered) {
  const EC_GROUP* group = EC_KEY_get0_group(key);
  const EC_POINT* expected = EC_KEY_get0_public_key(key);
  BnCtx bctx;
  return EC_POINT_cmp(group, expected, recovered, bctx.ctx) == 0;
}

[[nodiscard]] EC_POINT* recover_pubkey(const EC_GROUP* group, std::span<const std::uint8_t, 32> hash,
                                       const BIGNUM* r, const BIGNUM* s, int recid, BN_CTX* ctx) {
  BIGNUM* order = BN_new();
  BIGNUM* x = BN_dup(r);
  if (!order || !x || EC_GROUP_get_order(group, order, ctx) != 1) {
    BN_free(order);
    BN_free(x);
    return nullptr;
  }
  if (recid >= 2) {
    if (BN_add(x, x, order) != 1) {
      BN_free(order);
      BN_free(x);
      return nullptr;
    }
  }

  EC_POINT* R = EC_POINT_new(group);
  if (!R || EC_POINT_set_compressed_coordinates_GFp(group, R, x, recid & 1, ctx) != 1) {
    EC_POINT_free(R);
    BN_free(order);
    BN_free(x);
    return nullptr;
  }

  BIGNUM* e = BN_bin2bn(hash.data(), 32, nullptr);
  BIGNUM* rinv = BN_mod_inverse(nullptr, r, order, ctx);
  EC_POINT* sR = EC_POINT_new(group);
  EC_POINT* eG = EC_POINT_new(group);
  EC_POINT* Q = EC_POINT_new(group);
  const bool ok = e && rinv && sR && eG && Q &&
                  EC_POINT_mul(group, sR, nullptr, R, s, ctx) == 1 &&
                  EC_POINT_mul(group, eG, e, nullptr, nullptr, ctx) == 1 &&
                  EC_POINT_invert(group, eG, ctx) == 1 &&
                  EC_POINT_add(group, Q, sR, eG, ctx) == 1 &&
                  EC_POINT_mul(group, Q, nullptr, Q, rinv, ctx) == 1;

  EC_POINT_free(R);
  EC_POINT_free(sR);
  EC_POINT_free(eG);
  BN_free(x);
  BN_free(order);
  BN_free(e);
  BN_free(rinv);
  if (!ok) {
    EC_POINT_free(Q);
    return nullptr;
  }
  return Q;
}

void hmac_sha256(std::span<const std::uint8_t> key, std::span<const std::uint8_t> data,
                 std::uint8_t out[32]) {
  unsigned int len = 32;
  if (HMAC(EVP_sha256(), key.data(), static_cast<int>(key.size()), data.data(), data.size(), out,
           &len) == nullptr ||
      len != 32) {
    throw std::runtime_error("HMAC-SHA256 failed");
  }
}

/// RFC 6979 deterministic nonce for secp256k1 + SHA-256 (matches eth_account).
[[nodiscard]] BIGNUM* rfc6979_nonce(std::span<const std::uint8_t, 32> privkey,
                                    std::span<const std::uint8_t, 32> digest, const BIGNUM* order,
                                    BN_CTX* /*ctx*/) {
  std::uint8_t V[32];
  std::uint8_t K[32];
  std::memset(V, 0x01, 32);
  std::memset(K, 0x00, 32);

  std::array<std::uint8_t, 97> buf{};
  auto fill = [&](std::uint8_t tag) {
    std::memcpy(buf.data(), V, 32);
    buf[32] = tag;
    std::memcpy(buf.data() + 33, privkey.data(), 32);
    std::memcpy(buf.data() + 65, digest.data(), 32);
  };

  fill(0x00);
  hmac_sha256(K, buf, K);
  hmac_sha256(K, V, V);
  fill(0x01);
  hmac_sha256(K, buf, K);
  hmac_sha256(K, V, V);

  while (true) {
    hmac_sha256(K, V, V);
    BIGNUM* k = BN_bin2bn(V, 32, nullptr);
    if (k && BN_cmp(k, BN_value_one()) >= 0 && BN_cmp(k, order) < 0) {
      return k;
    }
    BN_free(k);
    std::array<std::uint8_t, 33> t{};
    std::memcpy(t.data(), V, 32);
    t[32] = 0x00;
    hmac_sha256(K, t, K);
    hmac_sha256(K, V, V);
  }
}

[[nodiscard]] Signature sign_digest(std::span<const std::uint8_t, 32> privkey,
                                    std::span<const std::uint8_t, 32> digest) {
  EC_KEY* key = make_key(privkey);
  const EC_GROUP* group = EC_KEY_get0_group(key);
  BnCtx bctx;
  BIGNUM* order = BN_new();
  EC_GROUP_get_order(group, order, bctx.ctx);

  BIGNUM* k = rfc6979_nonce(privkey, digest, order, bctx.ctx);
  BIGNUM* d = BN_bin2bn(privkey.data(), 32, nullptr);
  BIGNUM* z = BN_bin2bn(digest.data(), 32, nullptr);
  BIGNUM* r = BN_new();
  BIGNUM* s = BN_new();
  BIGNUM* half = BN_new();
  EC_POINT* R = EC_POINT_new(group);

  bool ok = d && z && r && s && half && R &&
            EC_POINT_mul(group, R, k, nullptr, nullptr, bctx.ctx) == 1 &&
            EC_POINT_get_affine_coordinates(group, R, r, nullptr, bctx.ctx) == 1;
  if (ok) {
    BN_nnmod(r, r, order, bctx.ctx);
    BIGNUM* rd = BN_new();
    BIGNUM* kinv = BN_mod_inverse(nullptr, k, order, bctx.ctx);
    ok = rd && kinv && BN_mod_mul(rd, r, d, order, bctx.ctx) == 1 &&
         BN_mod_add(s, z, rd, order, bctx.ctx) == 1 &&
         BN_mod_mul(s, s, kinv, order, bctx.ctx) == 1;
    BN_free(rd);
    BN_free(kinv);
  }

  if (!ok || BN_is_zero(r) || BN_is_zero(s)) {
    BN_free(k);
    BN_free(d);
    BN_free(z);
    BN_free(r);
    BN_free(s);
    BN_free(half);
    BN_free(order);
    EC_POINT_free(R);
    EC_KEY_free(key);
    throw std::runtime_error("deterministic ECDSA failed");
  }

  BN_rshift1(half, order);
  if (BN_cmp(s, half) > 0) {
    BN_sub(s, order, s);
  }

  std::array<std::uint8_t, 32> r_bytes{};
  std::array<std::uint8_t, 32> s_bytes{};
  BN_bn2binpad(r, r_bytes.data(), 32);
  BN_bn2binpad(s, s_bytes.data(), 32);

  int found_v = -1;
  for (int recid = 0; recid < 4; ++recid) {
    EC_POINT* recovered = recover_pubkey(group, digest, r, s, recid, bctx.ctx);
    if (recovered && pubkey_matches(key, recovered)) {
      found_v = 27 + recid;
      EC_POINT_free(recovered);
      break;
    }
    EC_POINT_free(recovered);
  }

  BN_free(k);
  BN_free(d);
  BN_free(z);
  BN_free(r);
  BN_free(s);
  BN_free(half);
  BN_free(order);
  EC_POINT_free(R);
  EC_KEY_free(key);

  if (found_v < 0) {
    throw std::runtime_error("failed to recover ECDSA public key");
  }

  Signature out;
  out.r = to_hex0x(r_bytes);
  out.s = to_hex0x(s_bytes);
  out.v = found_v;
  return out;
}

}  // namespace

std::string float_to_wire(double x) {
  if (!std::isfinite(x)) {
    throw std::invalid_argument("float_to_wire: non-finite");
  }
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf), "%.8f", x);
  if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(buf)) {
    throw std::invalid_argument("float_to_wire: format failed");
  }
  std::string rounded(buf);
  const double back = std::strtod(rounded.c_str(), nullptr);
  if (std::fabs(back - x) >= 1e-12) {
    throw std::invalid_argument("float_to_wire causes rounding");
  }
  if (rounded == "-0.00000000" || rounded == "-0") {
    rounded = "0.00000000";
  }
  if (auto dot = rounded.find('.'); dot != std::string::npos) {
    while (!rounded.empty() && rounded.back() == '0') {
      rounded.pop_back();
    }
    if (!rounded.empty() && rounded.back() == '.') {
      rounded.pop_back();
    }
  }
  if (rounded == "-0") {
    rounded = "0";
  }
  return rounded;
}

std::uint64_t timestamp_ms() {
  using namespace std::chrono;
  return static_cast<std::uint64_t>(
      duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

ActionWire build_noop_action() {
  ActionWire a;
  a.json = R"({"type":"noop"})";
  mp_put_map_hdr(a.msgpack, 1);
  mp_put_str(a.msgpack, "type");
  mp_put_str(a.msgpack, "noop");
  return a;
}

ActionWire build_cancel_action(int asset_index, std::int64_t order_id) {
  ActionWire a;
  a.json = std::format(R"({{"type":"cancel","cancels":[{{"a":{},"o":{}}}]}})", asset_index,
                       order_id);
  mp_put_map_hdr(a.msgpack, 2);
  mp_put_str(a.msgpack, "type");
  mp_put_str(a.msgpack, "cancel");
  mp_put_str(a.msgpack, "cancels");
  mp_put_array_hdr(a.msgpack, 1);
  mp_put_map_hdr(a.msgpack, 2);
  mp_put_str(a.msgpack, "a");
  mp_put_uint(a.msgpack, static_cast<std::uint64_t>(asset_index));
  mp_put_str(a.msgpack, "o");
  mp_put_uint(a.msgpack, static_cast<std::uint64_t>(order_id));
  return a;
}

ActionWire build_order_action(int asset, bool is_buy, double limit_px, double sz, bool reduce_only,
                              std::string_view tif) {
  const std::string px = float_to_wire(limit_px);
  const std::string sz_s = float_to_wire(sz);
  ActionWire a;
  a.json = R"({"type":"order","orders":[)";
  a.json += order_wire_json(asset, is_buy, px, sz_s, reduce_only, tif);
  a.json += R"(],"grouping":"na"})";
  mp_put_map_hdr(a.msgpack, 3);
  mp_put_str(a.msgpack, "type");
  mp_put_str(a.msgpack, "order");
  mp_put_str(a.msgpack, "orders");
  mp_put_array_hdr(a.msgpack, 1);
  mp_put_order_wire(a.msgpack, asset, is_buy, px, sz_s, reduce_only, tif);
  mp_put_str(a.msgpack, "grouping");
  mp_put_str(a.msgpack, "na");
  return a;
}

ActionWire build_modify_action(int asset_index, std::int64_t order_id, bool is_buy, double limit_px,
                               double sz, bool reduce_only, std::string_view tif) {
  const std::string px = float_to_wire(limit_px);
  const std::string sz_s = float_to_wire(sz);
  ActionWire a;
  a.json = std::format(R"({{"type":"modify","oid":{},"order":)", order_id);
  a.json += order_wire_json(asset_index, is_buy, px, sz_s, reduce_only, tif);
  a.json.push_back('}');
  mp_put_map_hdr(a.msgpack, 3);
  mp_put_str(a.msgpack, "type");
  mp_put_str(a.msgpack, "modify");
  mp_put_str(a.msgpack, "oid");
  mp_put_uint(a.msgpack, static_cast<std::uint64_t>(order_id));
  mp_put_str(a.msgpack, "order");
  mp_put_order_wire(a.msgpack, asset_index, is_buy, px, sz_s, reduce_only, tif);
  return a;
}

std::array<std::uint8_t, 32> action_hash(std::span<const std::uint8_t> action_msgpack,
                                         std::uint64_t nonce,
                                         std::optional<std::string_view> vault_address,
                                         std::optional<std::uint64_t> expires_after) {
  std::vector<std::uint8_t> data(action_msgpack.begin(), action_msgpack.end());
  for (int i = 7; i >= 0; --i) {
    data.push_back(static_cast<std::uint8_t>((nonce >> (8 * i)) & 0xff));
  }
  if (!vault_address) {
    data.push_back(0x00);
  } else {
    data.push_back(0x01);
    const auto addr = parse_address20(*vault_address);
    data.insert(data.end(), addr.begin(), addr.end());
  }
  if (expires_after) {
    data.push_back(0x00);
    for (int i = 7; i >= 0; --i) {
      data.push_back(static_cast<std::uint8_t>((*expires_after >> (8 * i)) & 0xff));
    }
  }
  return keccak256(data);
}

Signature sign_l1_action(std::span<const std::uint8_t, 32> privkey,
                         std::span<const std::uint8_t> action_msgpack, std::uint64_t nonce,
                         std::optional<std::string_view> vault_address,
                         std::optional<std::uint64_t> expires_after, bool is_mainnet) {
  const auto conn = action_hash(action_msgpack, nonce, vault_address, expires_after);
  const auto digest = eip712_l1_digest(is_mainnet ? "a" : "b", conn);
  return sign_digest(privkey, digest);
}

std::string build_exchange_body(std::string_view action_json, std::uint64_t nonce,
                                const Signature& signature,
                                std::optional<std::string_view> vault_address,
                                std::optional<std::uint64_t> expires_after) {
  std::string out = R"({"action":)";
  out.append(action_json);
  out += R"(,"nonce":)";
  out += std::to_string(nonce);
  out += R"(,"signature":{"r":)";
  append_escaped(out, signature.r);
  out += R"(,"s":)";
  append_escaped(out, signature.s);
  out += R"(,"v":)";
  out += std::to_string(signature.v);
  out.push_back('}');
  if (vault_address) {
    std::string lower;
    lower.reserve(vault_address->size());
    for (unsigned char c : *vault_address) {
      lower.push_back(
          static_cast<char>(c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c));
    }
    out += R"(,"vaultAddress":)";
    append_escaped(out, lower);
  }
  if (expires_after) {
    out += R"(,"expiresAfter":)";
    out += std::to_string(*expires_after);
  }
  out.push_back('}');
  return out;
}

std::string privkey_to_address(std::span<const std::uint8_t, 32> privkey) {
  EC_KEY* key = make_key(privkey);
  const EC_GROUP* group = EC_KEY_get0_group(key);
  const EC_POINT* pub = EC_KEY_get0_public_key(key);
  std::array<std::uint8_t, 65> uncompressed{};
  BnCtx bctx;
  const std::size_t n =
      EC_POINT_point2oct(group, pub, POINT_CONVERSION_UNCOMPRESSED, uncompressed.data(),
                         uncompressed.size(), bctx.ctx);
  EC_KEY_free(key);
  if (n != 65 || uncompressed[0] != 0x04) {
    throw std::runtime_error("unexpected public key encoding");
  }
  const auto hash =
      keccak256(std::span<const std::uint8_t>(uncompressed.data() + 1, 64));
  std::array<std::uint8_t, 20> addr{};
  std::memcpy(addr.data(), hash.data() + 12, 20);
  return eip55_checksum(addr);
}

std::array<std::uint8_t, 32> parse_private_key(std::string_view hex) {
  if (hex.starts_with("0x") || hex.starts_with("0X")) {
    hex.remove_prefix(2);
  }
  if (hex.size() != 64) {
    throw std::invalid_argument("private key must be 32 bytes (64 hex chars)");
  }
  std::array<std::uint8_t, 32> out{};
  for (std::size_t i = 0; i < 32; ++i) {
    out[i] = static_cast<std::uint8_t>((hex_nibble(hex[i * 2]) << 4) | hex_nibble(hex[i * 2 + 1]));
  }
  return out;
}

std::optional<std::array<std::uint8_t, 32>> load_agent_key_from_env() {
  const char* raw = std::getenv("HL_AGENT_KEY");
  if (raw == nullptr || raw[0] == '\0') {
    return std::nullopt;
  }
  return parse_private_key(raw);
}

HlSigner::HlSigner(std::string_view private_key_hex)
    : privkey_(parse_private_key(private_key_hex)), address_(privkey_to_address(privkey_)) {}

HlSigner::HlSigner(std::array<std::uint8_t, 32> privkey)
    : privkey_(privkey), address_(privkey_to_address(privkey_)) {}

HlSigner HlSigner::from_env() {
  auto key = load_agent_key_from_env();
  if (!key) {
    throw std::runtime_error("HL_AGENT_KEY is unset or empty");
  }
  return HlSigner(*key);
}

Signature HlSigner::sign_l1_action(std::span<const std::uint8_t> action_msgpack,
                                   std::optional<std::string_view> vault_address,
                                   std::optional<std::uint64_t> nonce,
                                   std::optional<std::uint64_t> expires_after,
                                   bool is_mainnet) const {
  const std::uint64_t n = nonce.value_or(timestamp_ms());
  return hip3::sign_l1_action(privkey_, action_msgpack, n, vault_address, expires_after,
                               is_mainnet);
}

std::string HlSigner::build_exchange_request(const ActionWire& action,
                                            std::optional<std::string_view> vault_address,
                                            std::optional<std::uint64_t> nonce,
                                            std::optional<std::uint64_t> expires_after,
                                            bool is_mainnet) const {
  const std::uint64_t n = nonce.value_or(timestamp_ms());
  const Signature sig =
      hip3::sign_l1_action(privkey_, action.msgpack, n, vault_address, expires_after, is_mainnet);
  return build_exchange_body(action.json, n, sig, vault_address, expires_after);
}

}  // namespace hip3
