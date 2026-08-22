#include "ull/ws_frame.hpp"

#include "ull/config.hpp"

#include <openssl/evp.h>
#include <openssl/rand.h>
#include <openssl/sha.h>

#include <cstring>
#include <sstream>
#include <stdexcept>

namespace ull {
namespace {

std::string b64_encode(const std::uint8_t* data, std::size_t len) {
  const std::size_t out_len = 4 * ((len + 2) / 3);
  std::string out(out_len, '\0');
  const int n = EVP_EncodeBlock(reinterpret_cast<unsigned char*>(&out[0]), data,
                                static_cast<int>(len));
  if (n > 0) {
    out.resize(static_cast<std::size_t>(n));
  }
  return out;
}

std::string sha1_b64(const std::string& input) {
  unsigned char dig[SHA_DIGEST_LENGTH];
  SHA1(reinterpret_cast<const unsigned char*>(input.data()), input.size(), dig);
  return b64_encode(dig, SHA_DIGEST_LENGTH);
}

}  // namespace

std::vector<std::uint8_t> ws_build_frame(WsOpcode opcode, const std::uint8_t* data,
                                         std::size_t len, bool fin) {
  std::vector<std::uint8_t> out;
  out.push_back(static_cast<std::uint8_t>((fin ? 0x80 : 0x00) | (static_cast<std::uint8_t>(opcode) & 0x0F)));
  // client frames must be masked
  if (len < 126) {
    out.push_back(static_cast<std::uint8_t>(0x80 | len));
  } else if (len <= 0xFFFF) {
    out.push_back(0x80 | 126);
    out.push_back(static_cast<std::uint8_t>((len >> 8) & 0xFF));
    out.push_back(static_cast<std::uint8_t>(len & 0xFF));
  } else {
    out.push_back(0x80 | 127);
    for (int i = 7; i >= 0; --i) {
      out.push_back(static_cast<std::uint8_t>((len >> (8 * i)) & 0xFF));
    }
  }
  std::uint8_t mask[4];
  RAND_bytes(mask, 4);
  out.insert(out.end(), mask, mask + 4);
  for (std::size_t i = 0; i < len; ++i) {
    out.push_back(static_cast<std::uint8_t>(data[i] ^ mask[i % 4]));
  }
  return out;
}

std::size_t ws_parse_frames(const std::uint8_t* data, std::size_t len, std::vector<WsFrame>& out,
                            std::string& error) {
  std::size_t off = 0;
  while (off + 2 <= len) {
    const std::uint8_t b0 = data[off];
    const std::uint8_t b1 = data[off + 1];
    const bool fin = (b0 & 0x80) != 0;
    const auto opcode = static_cast<WsOpcode>(b0 & 0x0F);
    const bool masked = (b1 & 0x80) != 0;
    std::uint64_t plen = b1 & 0x7F;
    std::size_t hdr = 2;
    if (plen == 126) {
      if (off + 4 > len) {
        return off;
      }
      plen = (static_cast<std::uint64_t>(data[off + 2]) << 8) | data[off + 3];
      hdr = 4;
    } else if (plen == 127) {
      if (off + 10 > len) {
        return off;
      }
      plen = 0;
      for (int i = 0; i < 8; ++i) {
        plen = (plen << 8) | data[off + 2 + i];
      }
      hdr = 10;
    }
    const std::size_t mask_len = masked ? 4 : 0;
    if (off + hdr + mask_len + plen > len) {
      return off;
    }
    if (plen > 16 * 1024 * 1024) {
      error = "ws frame too large";
      return 0;
    }
    WsFrame frame;
    frame.opcode = opcode;
    frame.fin = fin;
    frame.payload.resize(static_cast<std::size_t>(plen));
    const std::uint8_t* payload = data + off + hdr + mask_len;
    if (masked) {
      const std::uint8_t* mask = data + off + hdr;
      for (std::uint64_t i = 0; i < plen; ++i) {
        frame.payload[static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>(payload[i] ^ mask[i % 4]);
      }
    } else {
      std::memcpy(frame.payload.data(), payload, static_cast<std::size_t>(plen));
    }
    out.push_back(std::move(frame));
    off += hdr + mask_len + static_cast<std::size_t>(plen);
  }
  return off;
}

std::pair<std::string, std::string> ws_client_handshake(const std::string& host,
                                                        const std::string& path) {
  std::uint8_t key_raw[16];
  RAND_bytes(key_raw, sizeof(key_raw));
  std::string key = b64_encode(key_raw, sizeof(key_raw));
  std::ostringstream req;
  req << "GET " << path << " HTTP/1.1\r\n"
      << "Host: " << host << "\r\n"
      << "Upgrade: websocket\r\n"
      << "Connection: Upgrade\r\n"
      << "Sec-WebSocket-Key: " << key << "\r\n"
      << "Sec-WebSocket-Version: 13\r\n"
      << "User-Agent: " << core_config().user_agent << "\r\n"
      << "\r\n";
  return {req.str(), key};
}

void ws_validate_handshake_response(const std::string& response, const std::string& expected_key) {
  if (response.find("101") == std::string::npos) {
    throw std::runtime_error("websocket handshake failed: " + response.substr(0, 120));
  }
  const std::string accept_prefix = "Sec-WebSocket-Accept:";
  auto pos = response.find(accept_prefix);
  if (pos == std::string::npos) {
    // case-insensitive search
    std::string lower = response;
    for (auto& c : lower) {
      if (c >= 'A' && c <= 'Z') {
        c = static_cast<char>(c - 'A' + 'a');
      }
    }
    pos = lower.find("sec-websocket-accept:");
    if (pos == std::string::npos) {
      throw std::runtime_error("websocket handshake missing accept");
    }
  }
  auto line_end = response.find("\r\n", pos);
  std::string accept = response.substr(pos, line_end - pos);
  auto colon = accept.find(':');
  accept = accept.substr(colon + 1);
  while (!accept.empty() && (accept.front() == ' ' || accept.front() == '\t')) {
    accept.erase(accept.begin());
  }
  const std::string expected = sha1_b64(expected_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
  if (accept != expected) {
    throw std::runtime_error("websocket accept mismatch");
  }
}

}  // namespace ull
