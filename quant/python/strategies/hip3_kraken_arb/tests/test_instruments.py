from hip3_kraken_arb.strategy.instruments import (
    hip3_symbol,
    kraken_symbol,
    pair_from_underlying,
    parse_hip3_underlying,
    parse_kraken_underlying,
)


def test_equity_and_fx_symbols():
    assert kraken_symbol("AAPL") == "PF_AAPLXUSD"
    assert hip3_symbol("AAPL") == "xyz:AAPL"
    assert kraken_symbol("EUR") == "PF_EURUSD"
    assert parse_kraken_underlying("PF_AAPLXUSD") == "AAPL"
    assert parse_kraken_underlying("PF_EURUSD") == "EUR"
    assert parse_kraken_underlying("PF_XBTUSD") is None
    assert parse_hip3_underlying("xyz:NVDA") == "NVDA"


def test_pair_roundtrip():
    p = pair_from_underlying("TSLA")
    assert p.kraken_symbol == "PF_TSLAXUSD"
    assert p.hip3_symbol == "xyz:TSLA"
    assert p.is_fx is False
    assert pair_from_underlying("EUR").is_fx is True
