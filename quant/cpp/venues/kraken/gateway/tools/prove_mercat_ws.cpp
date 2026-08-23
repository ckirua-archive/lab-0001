// Sidecar prove: ull::MercatWsSession against Kraken futures private WS.
// No SHM, no unix socket, no cancel_all — safe next to the live gateway.
//
//   set -a; source ~/.env; set +a
//   ./build/prove_mercat_ws

#include "stink_gateway/env.hpp"
#include "stink_gateway/futures_private_ws.hpp"
#include "stink_gateway/futures_rest.hpp"
#include "ull/mercat_ws.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>

int main() {
    using clock = std::chrono::steady_clock;
    stink::gateway::load_dotenv();

    std::string key;
    std::string secret;
    try {
        auto creds = stink::gateway::load_futures_credentials();
        key = creds.first;
        secret = creds.second;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "prove_mercat_ws skip: %s\n", e.what());
        return 2;
    }

    bool got_challenge = false;
    bool got_sub = false;
    std::string last_err;
    int frames = 0;

    ull::MercatWsSession sess;
    sess.set_on_text([&](std::string_view text) {
        ++frames;
        nlohmann::json msg;
        try {
            msg = nlohmann::json::parse(text);
        } catch (...) {
            last_err = "bad json";
            return;
        }
        const std::string event = msg.value("event", "");
        if (event == "challenge") {
            const std::string ch = msg.value("message", msg.value("challenge", ""));
            if (ch.empty()) {
                last_err = "empty challenge";
                return;
            }
            const std::string signed_c =
                stink::gateway::sign_futures_ws_challenge(secret, ch);
            nlohmann::json sub = {{"event", "subscribe"},
                                  {"feed", "fills"},
                                  {"api_key", key},
                                  {"original_challenge", ch},
                                  {"signed_challenge", signed_c}};
            sess.send_text(sub.dump());
            got_challenge = true;
            std::puts("prove_mercat_ws: challenge ok, subscribe fills sent");
            return;
        }
        if (event == "subscribed") {
            got_sub = true;
            std::printf("prove_mercat_ws: subscribed feed=%s\n",
                        msg.value("feed", "").c_str());
            return;
        }
        if (event == "error" || event == "subscribed_failed" || event == "alert") {
            last_err = msg.dump();
        }
    });

    std::printf("prove_mercat_ws: backend=%s connecting futures private WS\n",
                ull::mercat_ws_backend_name());
    sess.connect("wss://futures.kraken.com/ws/v1");
    if (!sess.is_connected()) {
        std::fputs("prove_mercat_ws: connect returned but not connected\n", stderr);
        return 1;
    }
    // Auth AFTER open (same order as WsSessionLoop).
    nlohmann::json challenge_msg{{"event", "challenge"}, {"api_key", key}};
    sess.send_text(challenge_msg.dump());

    const auto deadline = clock::now() + std::chrono::seconds(15);
    while (clock::now() < deadline && !got_sub && last_err.empty()) {
        sess.pump(std::chrono::milliseconds(50));
        if (!sess.is_connected()) {
            last_err = "disconnected";
            break;
        }
    }
    sess.disconnect();

    if (!last_err.empty()) {
        std::fprintf(stderr, "prove_mercat_ws: FAIL err=%s frames=%d challenge=%d sub=%d\n",
                     last_err.c_str(), frames, got_challenge, got_sub);
        return 1;
    }
    if (!got_challenge || !got_sub) {
        std::fprintf(stderr,
                     "prove_mercat_ws: FAIL challenge=%d sub=%d frames=%d\n",
                     got_challenge, got_sub, frames);
        return 1;
    }
    std::printf("prove_mercat_ws: OK backend=%s authenticated=True frames=%d\n",
                ull::mercat_ws_backend_name(), frames);
    return 0;
}
