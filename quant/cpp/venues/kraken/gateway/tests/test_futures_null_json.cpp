#include "stink_gateway/futures_private_ws.hpp"
#include "stink_gateway/futures_rest.hpp"

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace stink::gateway;

static void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        throw std::runtime_error(msg);
    }
}

/** Document nlohmann .value<string> throwing on JSON null (the live 302). */
static void test_nlohmann_value_throws_on_null() {
    nlohmann::json row = {{"cliOrdId", nullptr}, {"order_id", "oid-1"}};
    bool threw = false;
    try {
        (void)row.value("cliOrdId", std::string{});
    } catch (const nlohmann::json::type_error& e) {
        threw = true;
        const std::string what = e.what();
        require(what.find("302") != std::string::npos || what.find("null") != std::string::npos,
                "type_error mentions 302/null");
    }
    require(threw, "nlohmann value<string> must throw on null");
}

static void test_json_string_helpers() {
    require(json_string_or_empty(nlohmann::json(nullptr)).empty(), "null → empty");
    require(json_string_or_empty(nlohmann::json("abc")) == "abc", "string passthrough");
    require(json_string_or_empty(nlohmann::json(12)) == "12", "int coerce");

    nlohmann::json row = {{"cliOrdId", nullptr},
                          {"cli_ord_id", nullptr},
                          {"order_id", "a288281c-1111"},
                          {"symbol", "PF_HYPEUSD"}};
    require(json_field_string(row, "cliOrdId").empty(), "null field → empty");
    require(json_field_string(row, "missing").empty(), "missing → empty");
    require(json_first_string(row, {"cliOrdId", "cli_ord_id", "order_id"}) == "a288281c-1111",
            "skip nulls then take string");

    // Python FuturesClient always includes optional keys as JSON null.
    nlohmann::json cancel = {{"order_id", "a288281c-…"}, {"cli_ord_id", nullptr}};
    require(json_field_string(cancel, "order_id") == "a288281c-…", "cancel oid");
    require(json_field_string(cancel, "cli_ord_id").empty(), "cancel cli null");
    nlohmann::json cancel_all = {{"symbol", nullptr}};
    require(json_field_string(cancel_all, "symbol").empty(), "cancel_all symbol null");
    nlohmann::json fills = {{"last_fill_time", nullptr}};
    require(json_field_string(fills, "last_fill_time").empty(), "fills last_fill_time null");
}

/** Kraken cancel/fills rows often have cliOrdId/fillTime null. */
static void test_normalize_order_null_cli() {
    nlohmann::json row = {{"order_id", "a288281c-dead-beef"},
                          {"symbol", "PF_HYPEUSD"},
                          {"side", "buy"},
                          {"size", 0.6},
                          {"limitPrice", 58.544},
                          {"cliOrdId", nullptr},
                          {"cli_ord_id", nullptr},
                          {"reduceOnly", nullptr},
                          {"type", nullptr}};
    auto norm = normalize_futures_order(row);
    require(!norm.is_null(), "order with null cli still normalizes");
    require(norm["order_id"] == "a288281c-dead-beef", "order_id");
    require(norm["cliOrdId"].get<std::string>().empty(), "null cliOrdId → empty");
    require(norm["symbol"] == "PF_HYPEUSD", "symbol");
    require(norm["size"].get<double>() == 0.6, "size");
}

static void test_normalize_fill_null_strings() {
    nlohmann::json row = {{"fill_id", nullptr},
                          {"fillId", nullptr},
                          {"order_id", "ord-fill-1"},
                          {"cliOrdId", nullptr},
                          {"symbol", "PF_HYPEUSD"},
                          {"side", "buy"},
                          {"size", 0.6},
                          {"price", 58.5},
                          {"fillType", nullptr},
                          {"feeCurrency", nullptr},
                          {"fillTime", nullptr}};
    auto norm = normalize_futures_fill(row, 7);
    require(!norm.is_null(), "fill with null strings still normalizes");
    require(norm["order_id"] == "ord-fill-1", "fill order_id");
    require(norm["cliOrdId"].get<std::string>().empty(), "null cli");
    require(norm["fill_id"] == "seq-7", "synthetic fill_id");
    require(norm["fill_type"].get<std::string>().empty(), "null fillType");
    require(norm["fillTime"].get<std::string>().empty(), "null fillTime");
}

static void test_rest_fill_to_ws_row_nulls() {
    nlohmann::json row = {{"fillId", "fid-9"},
                          {"orderId", "oid-9"},
                          {"symbol", "PF_XBTUSD"},
                          {"side", "sell"},
                          {"size", 0.01},
                          {"cliOrdId", nullptr},
                          {"fillType", nullptr}};
    auto out = rest_fill_to_ws_row(row);
    require(out["fill_id"] == "fid-9", "fillId alias");
    require(out["order_id"] == "oid-9", "orderId alias");
    require(out["cliOrdId"].get<std::string>().empty(), "null cliOrdId coerced");
    auto ingested = normalize_futures_fill(out, 1);
    require(!ingested.is_null(), "rest→ws fill ingestable");
}

static void test_build_edit_order_params() {
    nlohmann::json p = {{"order_id", "oid-edit-1"},
                        {"cli_ord_id", "km-xbt-b-aaaaaa"},
                        {"size", 0.0001},
                        {"limitPrice", 95000.0},
                        {"postOnly", "true"}};
    auto body = build_edit_order_params(p);
    require(body["orderId"] == "oid-edit-1", "order_id → orderId");
    require(body["cliOrdId"] == "km-xbt-b-aaaaaa", "cli_ord_id → cliOrdId");
    require(body["size"].get<double>() == 0.0001, "size");
    require(body["limitPrice"].get<double>() == 95000.0, "limitPrice");
    require(body["qtyMode"] == "RELATIVE", "default qtyMode RELATIVE");
    require(!body.contains("postOnly"), "edit must not forward postOnly");

    nlohmann::json cli_only = {{"cliOrdId", "keep-me"}, {"limit_price", 1.5}, {"qtyMode", "relative"}};
    auto body2 = build_edit_order_params(cli_only);
    require(!body2.contains("orderId"), "cli-only has no orderId");
    require(body2["cliOrdId"] == "keep-me", "cliOrdId kept");
    require(body2["limitPrice"].get<double>() == 1.5, "limit_price alias");
    require(body2["qtyMode"] == "RELATIVE", "qtyMode uppercased");

    nlohmann::json absq = {{"orderId", "oid-2"}, {"qty_mode", "ABSOLUTE"}, {"size", 2}};
    auto body3 = build_edit_order_params(absq);
    require(body3["qtyMode"] == "ABSOLUTE", "explicit ABSOLUTE kept");

    bool threw = false;
    try {
        (void)build_edit_order_params({{"size", 1}});
    } catch (const std::invalid_argument& e) {
        threw = std::string(e.what()).find("orderId") != std::string::npos;
    }
    require(threw, "missing identity throws");

    nlohmann::json null_ids = {{"orderId", nullptr}, {"cliOrdId", nullptr}, {"size", 1}};
    threw = false;
    try {
        (void)build_edit_order_params(null_ids);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "null identity throws");
}

int main() {
    test_nlohmann_value_throws_on_null();
    test_json_string_helpers();
    test_normalize_order_null_cli();
    test_normalize_fill_null_strings();
    test_rest_fill_to_ws_row_nulls();
    test_build_edit_order_params();
    std::cout << "test_futures_null_json ok\n";
    return 0;
}
