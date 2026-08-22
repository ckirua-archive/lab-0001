#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <hip3/hl_sign.hpp>

namespace {

int failures = 0;

void check(bool ok, std::string_view name) {
  if (!ok) {
    std::cerr << "FAIL " << name << '\n';
    ++failures;
  }
}

void expect_eq(std::string_view name, std::string_view got, std::string_view want) {
  if (got != want) {
    std::cerr << "FAIL " << name << "\n  got:  " << got << "\n  want: " << want << '\n';
    ++failures;
  }
}

std::string to_hex(std::span<const std::uint8_t> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (std::uint8_t b : bytes) {
    out.push_back(kDigits[(b >> 4) & 0xf]);
    out.push_back(kDigits[b & 0xf]);
  }
  return out;
}

}  // namespace

int main() {
  using namespace hip3;

  // Well-known Anvil/Hardhat account #0 (public test vector — not a secret).
  constexpr std::string_view kPkHex =
      "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80";
  constexpr std::string_view kAddress = "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266";
  constexpr std::uint64_t kNonce = 1700000000000ULL;

  HlSigner auth(kPkHex);
  expect_eq("address", auth.wallet_address(), kAddress);

  expect_eq("float_to_wire.30000.5", float_to_wire(30000.5), "30000.5");
  expect_eq("float_to_wire.0.01", float_to_wire(0.01), "0.01");
  expect_eq("float_to_wire.1", float_to_wire(1.0), "1");

  const auto pk = parse_private_key(kPkHex);

  {
    const auto cancel = build_cancel_action(0, 12345);
    expect_eq("cancel.msgpack", to_hex(cancel.msgpack),
              "82a474797065a663616e63656ca763616e63656c739182a16100a16fcd3039");
    const auto h = action_hash(cancel.msgpack, kNonce);
    expect_eq("cancel.action_hash", to_hex(h),
              "a1cb188de2cd5e1f2684211f96d83f1b05541001e55eb2e98192f4d87623d36b");
    const Signature sig =
        sign_l1_action(pk, cancel.msgpack, kNonce, std::nullopt, std::nullopt, true);
    expect_eq("cancel.r", sig.r,
              "0xe2f79568312bac82face2bd1bfe133899caa1e9e5efe81ea3c7d118350229fa9");
    expect_eq("cancel.s", sig.s,
              "0x5314a177219fc1d07a541345a3abc5482b6498a01d5b714065000bfd49faa5cb");
    check(sig.v == 27, "cancel.v");
  }

  {
    const auto noop = build_noop_action();
    expect_eq("noop.msgpack", to_hex(noop.msgpack), "81a474797065a46e6f6f70");
    const auto h = action_hash(noop.msgpack, kNonce);
    expect_eq("noop.action_hash", to_hex(h),
              "ef5dcef9775ebb2c5a6553314e66a6a57bd7e9b2319a869a8b17f08fa48bdcaf");
    const Signature sig =
        sign_l1_action(pk, noop.msgpack, kNonce, std::nullopt, std::nullopt, true);
    expect_eq("noop.r", sig.r,
              "0xb46c3a8c45ee9820a7c9ebd3fdfc446dce46cf779df68e9f63c76c95699de9c2");
    expect_eq("noop.s", sig.s,
              "0x07bfe2bb996872eb5ecb22d5cc0dbe7a76dae3722f3dd12309d0eeeaa66f3887");
    check(sig.v == 28, "noop.v");
    check(sig.r.size() == 66 && sig.s.size() == 66, "sig.hex_len");

    const std::string body = build_exchange_body(noop.json, kNonce, sig);
    check(body.find(R"("type":"noop")") != std::string::npos, "body.action");
    check(body.find(R"("v":28)") != std::string::npos, "body.v");
  }

  {
    const auto noop = build_noop_action();
    const auto h = action_hash(noop.msgpack, kNonce, std::nullopt, 1700000005000ULL);
    expect_eq("noop_exp.action_hash", to_hex(h),
              "70b49c485b979a06790bc2e75526cc6ffc35cd6a9860d6ed6c42286a632dcc69");
    const Signature sig =
        sign_l1_action(pk, noop.msgpack, kNonce, std::nullopt, 1700000005000ULL, false);
    expect_eq("noop_exp.r", sig.r,
              "0xc62b0d90b5cc29586d60277f71f67e6feb36e76793607bf747860a579b92db4e");
    expect_eq("noop_exp.s", sig.s,
              "0x2e352a9ddafa870536353ba5f44108285d3204ad3eba59cc99d307069d95bad9");
    check(sig.v == 27, "noop_exp.v");
  }

  {
    const auto order = build_order_action(1, true, 30000.5, 0.01);
    expect_eq(
        "order.msgpack", to_hex(order.msgpack),
        "83a474797065a56f72646572a66f72646572739186a16101a162c3a170a733303030302e35a173a4302e3031"
        "a172c2a17481a56c696d697481a3746966a3477463a867726f7570696e67a26e61");
    const Signature sig =
        sign_l1_action(pk, order.msgpack, kNonce, std::nullopt, std::nullopt, true);
    expect_eq("order.r", sig.r,
              "0x649b4a39018752a688264abe5c43539518d61111beb01d625bb83caae23ea2c1");
    expect_eq("order.s", sig.s,
              "0x28ea83f287168a184fe663ad0ba83cd85461045752469a837ab78a2455cedc9a");
    check(sig.v == 28, "order.v");
  }

  {
    // Env loader: set public test vector; must not print key material.
    ::setenv("HL_AGENT_KEY",
             "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80", 1);
    const auto from_env = HlSigner::from_env();
    expect_eq("from_env.address", from_env.wallet_address(), kAddress);
    const auto loaded = load_agent_key_from_env();
    check(loaded.has_value(), "load_agent_key_from_env");
    ::unsetenv("HL_AGENT_KEY");
    check(!load_agent_key_from_env().has_value(), "load_agent_key_unset");
  }

  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "ok\n";
  return EXIT_SUCCESS;
}
