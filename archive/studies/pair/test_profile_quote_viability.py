from profile_quote_viability import band, grouped_hit_rate


def test_band_assigns_each_boundary_once():
    assert band(0.49, (0.5, 1.0, 2.0)) == "<0.5"
    assert band(0.5, (0.5, 1.0, 2.0)) == "<1"
    assert band(2.0, (0.5, 1.0, 2.0)) == ">=2"


def test_grouped_hit_rate_uses_observed_quote_outcomes():
    rows = [
        {"distance_band": "<1", "hit": True},
        {"distance_band": "<1", "hit": False},
        {"distance_band": ">=2", "hit": True},
    ]
    grouped = grouped_hit_rate(rows, "distance_band")
    assert grouped["<1"] == {"quotes": 2, "hits": 1, "hit_rate": 0.5}
    assert grouped[">=2"] == {"quotes": 1, "hits": 1, "hit_rate": 1.0}
