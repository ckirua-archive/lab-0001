#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hip3 {

/// ECDSA secp256k1 signature over an L1 EIP-712 digest (`r`/`s` as `0x`-hex, `v` 27/28).
struct Signature {
  std::string r;
  std::string s;
  int v = 0;
};

/// Action payload in both JSON (HTTP `/exchange` body) and msgpack (signing hash) forms.
struct ActionWire {
  std::string json;
  std::vector<std::uint8_t> msgpack;
};

/// Hyperliquid wire float formatting (parity with mercat / Python `_float_to_wire`).
[[nodiscard]] std::string float_to_wire(double x);

[[nodiscard]] std::uint64_t timestamp_ms();

[[nodiscard]] ActionWire build_noop_action();
[[nodiscard]] ActionWire build_cancel_action(int asset_index, std::int64_t order_id);
[[nodiscard]] ActionWire build_order_action(int asset, bool is_buy, double limit_px, double sz,
                                            bool reduce_only = false,
                                            std::string_view tif = "Gtc");
[[nodiscard]] ActionWire build_modify_action(int asset_index, std::int64_t order_id, bool is_buy,
                                             double limit_px, double sz, bool reduce_only = false,
                                             std::string_view tif = "Gtc");

/// Keccak-256 of msgpack(action) || nonce_be64 || vault_marker [|| expires].
[[nodiscard]] std::array<std::uint8_t, 32> action_hash(
    std::span<const std::uint8_t> action_msgpack, std::uint64_t nonce,
    std::optional<std::string_view> vault_address = std::nullopt,
    std::optional<std::uint64_t> expires_after = std::nullopt);

/// Sign an L1 exchange action (parity with mercat `sign_l1_action`).
[[nodiscard]] Signature sign_l1_action(std::span<const std::uint8_t, 32> privkey,
                                       std::span<const std::uint8_t> action_msgpack,
                                       std::uint64_t nonce,
                                       std::optional<std::string_view> vault_address = std::nullopt,
                                       std::optional<std::uint64_t> expires_after = std::nullopt,
                                       bool is_mainnet = true);

/// JSON body for POST `/exchange`: `{action, nonce, signature, ...}`.
[[nodiscard]] std::string build_exchange_body(
    std::string_view action_json, std::uint64_t nonce, const Signature& signature,
    std::optional<std::string_view> vault_address = std::nullopt,
    std::optional<std::uint64_t> expires_after = std::nullopt);

/// Derive EIP-55 checksum address from a 32-byte secp256k1 private key (`0x` + 40 hex).
[[nodiscard]] std::string privkey_to_address(std::span<const std::uint8_t, 32> privkey);

/// Parse a hex private key (`0x` optional) into 32 bytes. Throws `std::invalid_argument` on error.
[[nodiscard]] std::array<std::uint8_t, 32> parse_private_key(std::string_view hex);

/// Load agent key from `HL_AGENT_KEY` (hex, `0x` optional). Empty if unset.
/// Never logs the key value.
[[nodiscard]] std::optional<std::array<std::uint8_t, 32>> load_agent_key_from_env();

/// Wallet signer for L1 `/exchange` actions. Key material is never logged.
class HlSigner {
 public:
  explicit HlSigner(std::string_view private_key_hex);
  explicit HlSigner(std::array<std::uint8_t, 32> privkey);

  /// Construct from `HL_AGENT_KEY`. Throws if missing/invalid.
  [[nodiscard]] static HlSigner from_env();

  [[nodiscard]] const std::string& wallet_address() const noexcept { return address_; }

  [[nodiscard]] Signature sign_l1_action(
      std::span<const std::uint8_t> action_msgpack,
      std::optional<std::string_view> vault_address = std::nullopt,
      std::optional<std::uint64_t> nonce = std::nullopt,
      std::optional<std::uint64_t> expires_after = std::nullopt, bool is_mainnet = true) const;

  [[nodiscard]] std::string build_exchange_request(
      const ActionWire& action, std::optional<std::string_view> vault_address = std::nullopt,
      std::optional<std::uint64_t> nonce = std::nullopt,
      std::optional<std::uint64_t> expires_after = std::nullopt, bool is_mainnet = true) const;

 private:
  std::array<std::uint8_t, 32> privkey_{};
  std::string address_;
};

}  // namespace hip3
