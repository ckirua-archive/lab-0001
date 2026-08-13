#include "stink_gateway/sbe_ping.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>

int main() {
    std::array<std::byte, stink::gateway::sbe::kPingReqSize> req_buf{};
    std::array<std::byte, stink::gateway::sbe::kPingRespSize> resp_buf{};

    const stink::gateway::sbe::PingReq in_req{0xDEADBEEFCAFEBABEULL};
    stink::gateway::sbe::encode_ping_req(req_buf, in_req);
    const stink::gateway::sbe::PingReq out_req =
        stink::gateway::sbe::decode_ping_req(req_buf);
    assert(out_req.timestamp_ns == in_req.timestamp_ns);

    const stink::gateway::sbe::PingResp in_resp{1, 0x0123456789ABCDEFULL};
    stink::gateway::sbe::encode_ping_resp(resp_buf, in_resp);
    const stink::gateway::sbe::PingResp out_resp =
        stink::gateway::sbe::decode_ping_resp(resp_buf);
    assert(out_resp.ok == in_resp.ok);
    assert(out_resp.timestamp_ns == in_resp.timestamp_ns);

    std::cout << "test_sbe_ping ok\n";
    return 0;
}
