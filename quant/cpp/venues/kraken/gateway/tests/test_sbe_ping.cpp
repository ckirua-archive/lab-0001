#include "stink_gateway/sbe_ping.hpp"

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool c, const char* m) {
    if (!c) throw std::runtime_error(m);
}
}  // namespace

int main() {
    std::array<std::byte, stink::gateway::sbe::kPingReqSize> req_buf{};
    std::array<std::byte, stink::gateway::sbe::kPingRespSize> resp_buf{};

    const stink::gateway::sbe::PingReq in_req{7, 0xDEADBEEFCAFEBABEULL};
    stink::gateway::sbe::encode_ping_req(req_buf, in_req);
    const stink::gateway::sbe::PingReq out_req =
        stink::gateway::sbe::decode_ping_req(req_buf);
    require(out_req.corr_id == in_req.corr_id, "corr");
    require(out_req.timestamp_ns == in_req.timestamp_ns, "ts");

    const stink::gateway::sbe::PingResp in_resp{7, 1, 0x0123456789ABCDEFULL};
    stink::gateway::sbe::encode_ping_resp(resp_buf, in_resp);
    const stink::gateway::sbe::PingResp out_resp =
        stink::gateway::sbe::decode_ping_resp(resp_buf);
    require(out_resp.corr_id == in_resp.corr_id, "resp corr");
    require(out_resp.ok == in_resp.ok, "resp ok");
    require(out_resp.timestamp_ns == in_resp.timestamp_ns, "resp ts");

    std::cout << "test_sbe_ping ok\n";
    return 0;
}
