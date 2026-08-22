#include "stink_gateway/sbe_messages.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool c, const char* m) {
    if (!c) throw std::runtime_error(m);
}
}  // namespace

int main() {
    using namespace stink::gateway::sbe;

    // Ping with corrId
    {
        std::array<std::byte, kPingReqSize> req_buf{};
        std::array<std::byte, kPingRespSize> resp_buf{};
        encode_ping_req(req_buf, PingReq{42, 0xDEADBEEFCAFEBABEULL});
        auto out_req = decode_ping_req(req_buf);
        require(out_req.corr_id == 42, "ping corr");
        require(out_req.timestamp_ns == 0xDEADBEEFCAFEBABEULL, "ping ts");

        encode_ping_resp(resp_buf, PingResp{42, 1, 99});
        auto out_resp = decode_ping_resp(resp_buf);
        require(out_resp.corr_id == 42, "ping resp corr");
        require(out_resp.ok == 1, "ping resp ok");
        require(out_resp.timestamp_ns == 99, "ping resp ts");
    }

    // Futures / spot open orders shaped
    {
        FuturesOpenOrdersResp in;
        in.corr_id = 7;
        in.orders.push_back(OrderRow{"oid-1", "PF_XBTUSD", "buy", 1.5, 100.25, "cli-1"});
        in.orders.push_back(OrderRow{"oid-2", "PF_ETHUSD", "sell", 2.0, 200.0, "cli-2"});
        std::vector<std::byte> buf(open_orders_resp_size(in.orders.size()));
        const auto n = encode_futures_open_orders_resp(buf, in);
        require(n == buf.size(), "oo size");
        auto out = decode_futures_open_orders_resp(buf);
        require(out.corr_id == 7, "oo corr");
        require(out.orders.size() == 2, "oo count");
        require(out.orders[0].order_id == "oid-1", "oo id");
        require(out.orders[0].symbol == "PF_XBTUSD", "oo sym");
        require(out.orders[0].qty == 1.5, "oo qty");
        require(out.orders[1].cli_ord_id == "cli-2", "oo cli");
    }

    // Spot balance shaped
    {
        SpotBalanceResp in;
        in.corr_id = 9;
        in.balances.push_back(BalanceRow{"XXBT", 0.5});
        in.balances.push_back(BalanceRow{"ZUSD", 1000.0});
        std::vector<std::byte> buf(spot_balance_resp_size(in.balances.size()));
        encode_spot_balance_resp(buf, in);
        auto out = decode_spot_balance_resp(buf);
        require(out.balances.size() == 2, "bal count");
        require(out.balances[0].asset == "XXBT", "bal asset");
        require(out.balances[1].amount == 1000.0, "bal amt");
    }

    // Fills since + send_order stubs
    {
        FuturesFillsSinceReq freq{11, 3};
        std::array<std::byte, kFillsSinceReqSize> fbuf{};
        encode_futures_fills_since_req(fbuf, freq);
        auto fout = decode_futures_fills_since_req(fbuf);
        require(fout.cursor == 3, "fill cursor");

        FillsSinceResp fres;
        fres.corr_id = 11;
        fres.cursor = 5;
        fres.fills.push_back(FillRow{4, "f1", "PF_XBTUSD", "buy", 0.1, 50.0});
        std::vector<std::byte> rbuf(fills_since_resp_size(1));
        encode_futures_fills_since_resp(rbuf, fres);
        auto decoded = decode_futures_fills_since_resp(rbuf);
        require(decoded.cursor == 5, "fill resp cursor");
        require(decoded.fills[0].fill_id == "f1", "fill id");

        FuturesSendOrderReq sreq{12, "PF_XBTUSD", "buy", "lmt", 1.0, 99.0, "c1"};
        std::array<std::byte, kFuturesSendOrderReqSize> sbuf{};
        encode_futures_send_order_req(sbuf, sreq);
        auto sdec = decode_futures_send_order_req(sbuf);
        require(sdec.symbol == "PF_XBTUSD", "send sym");
        require(sdec.order_type == "lmt", "send type");

        FuturesSendOrderResp sresp{12, kStatusOk, "ord-9", "c1"};
        std::array<std::byte, kFuturesSendOrderRespSize> srbuf{};
        encode_futures_send_order_resp(srbuf, sresp);
        auto srdec = decode_futures_send_order_resp(srbuf);
        require(srdec.order_id == "ord-9", "send resp id");
    }

    std::cout << "test_sbe_hot ok\n";
    return 0;
}
