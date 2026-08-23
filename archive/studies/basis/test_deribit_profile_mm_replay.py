from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

SPEC = importlib.util.spec_from_file_location("profile_mm", Path(__file__).with_name("deribit_profile_mm_replay.py"))
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def tape(prices: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"ts_ms": list(range(1_000, 1_000 + len(prices) * 10, 10)), "price": prices,
                         "size": [1.0] * len(prices), "side": ["buy"] * len(prices)})


def test_profile_is_not_available_until_strictly_after_completion() -> None:
    prints = tape([100.0] * 300)
    assert study.active_profile_state(prints, 3_990, prints_per_profile=300)["naked_pocs"] == ()
    assert study.active_profile_state(prints, 4_000, prints_per_profile=300)["naked_pocs"] == (100.0,)


def test_naked_poc_retires_on_later_print_at_same_tick() -> None:
    prints = tape([100.0] * 300 + [101.0, 100.0])
    state = study.active_profile_state(prints, 4_020, prints_per_profile=300)
    assert state["naked_pocs"] == ()


def test_profile_marks_interior_lvn_and_untraded_gap() -> None:
    prices = [99.0] * 100 + [100.0] * 5 + [101.0] * 100 + [103.0] * 95
    profile = study.completed_profiles(tape(prices), prints_per_profile=300)[0]
    assert 100.0 in profile.lvn_prices
    assert profile.gaps == ((101.5, 102.5),)


def test_quote_selection_is_one_sided_toward_naked_poc_and_avoids_gap() -> None:
    up_state = {"naked_pocs": (101.0,), "lvn_prices": (), "gaps": ()}
    assert study.quote_sides({"bid": 100.0, "ask": 100.1}, up_state) == ("bid",)
    gap_state = {"naked_pocs": (101.0,), "lvn_prices": (), "gaps": ((99.5, 100.5),)}
    assert study.quote_sides({"bid": 100.0, "ask": 100.1}, gap_state) == ()
    down_state = {"naked_pocs": (99.0,), "lvn_prices": (), "gaps": ()}
    assert study.quote_sides({"bid": 100.0, "ask": 100.1}, down_state) == ("ask",)
