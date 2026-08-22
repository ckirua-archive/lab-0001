"""Contract tests for the Track F arm roster and the pinned sim engine.

`tests/test_signal_consumers.py` covers the consumer maths. This file covers the
two things that silently invalidated earlier waves:

1. The arm roster. Every `sig_*` arm must differ from the `fair_tox` reference in
   nothing but the signal channel, and must **not** push the fair mid -- the whole
   premise is that a fair-mid offset is mute under `join_as` BBO joining.
2. The strategy code the sim imports. The working tree is shared with LIVE work,
   and an uncommitted engine edit already collapsed the reference arm from ~6.2k
   fills to 49 mid-wave. Runs are pinned to a snapshot instead.
"""

from __future__ import annotations

import dataclasses as dc
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RESEARCH = REPO / "research"
for _p in (str(RESEARCH), "/home/dev/dev/lab/quant/python/strategies"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import signal_consumers as SC  # noqa: E402

run_sim = pytest.importorskip("run_carry_target_mm_sim")

ARMS = {a.name: a for a in run_sim.SIGNAL_CONSUMER_ARMS}
SIG_ARMS = {n: a for n, a in ARMS.items() if n.startswith("sig_")}

# Channels this wave is scoped to. `qstar` (inventory-target skew) and layer
# depth are deliberately excluded; an arm sneaking them in would make the
# reported channel attribution wrong.
IN_SCOPE_CHANNELS = {"size", "gate", "pad"}


def test_reference_and_context_arms_are_present() -> None:
    assert "fair_tox" in ARMS
    assert "mid_raw" in ARMS


def test_roster_covers_both_channels_and_the_composition() -> None:
    assert set(ARMS["sig_size"].consumer.channels) == {"size"}
    assert set(ARMS["sig_gate"].consumer.channels) == {"gate"}
    assert set(ARMS["sig_pad"].consumer.channels) == {"pad"}
    assert set(ARMS["sig_size_gate"].consumer.channels) == {"size", "gate"}


def test_no_arm_uses_an_out_of_scope_channel() -> None:
    for name, arm in SIG_ARMS.items():
        used = set(arm.consumer.channels)
        assert used, f"{name} has no enabled channel"
        assert used <= IN_SCOPE_CHANNELS, f"{name} uses out-of-scope {used}"
        assert not arm.consumer.qstar, f"{name} enables inventory-target skew"


def test_no_consumer_arm_overrides_the_fair_mid() -> None:
    """The failure mode being avoided: a fair-mid offset is mute under join_as."""
    for name, arm in SIG_ARMS.items():
        assert arm.ridge_signal is True, f"{name} must evaluate the frozen signal"
        assert arm.ridge_fair is False, f"{name} must not push fair mid"
        assert arm.ridge_cap_bps is None, f"{name} must not re-cap the frozen model"
        assert arm.quote_model == "join_as", f"{name} must keep BBO joining"


def test_sig_arms_differ_from_reference_only_in_the_signal_channel() -> None:
    """Otherwise a PnL delta is not attributable to the channel under test."""
    ref = dc.asdict(ARMS["fair_tox"])
    allowed = {"name", "notes", "consumer", "ridge_signal", "ridge_model_key"}
    for name, arm in SIG_ARMS.items():
        cand = dc.asdict(arm)
        differing = {k for k in ref if ref[k] != cand[k]}
        assert differing <= allowed, f"{name} also changes {differing - allowed}"


def test_kill_controls_invert_their_signed_twin() -> None:
    for signed, inverted in (
        ("sig_size", "sig_size_inverted"),
        ("sig_gate", "sig_gate_inverted"),
    ):
        s, i = ARMS[signed].consumer, ARMS[inverted].consumer
        assert s.sign == 1.0
        assert i.sign == -1.0
        assert s.channels == i.channels, "control must test the same channel"
        assert dc.replace(i, sign=1.0) == s, "control must differ only in sign"


def test_every_arm_shares_one_pre_registered_threshold_set() -> None:
    """A per-arm threshold would be an undeclared sweep."""
    scales = {a.consumer.scale_bps for a in SIG_ARMS.values()}
    gates = {a.consumer.gate_bps for a in SIG_ARMS.values()}
    assert scales == {run_sim.SIGNAL_CONSUMER_SCALE_BPS}
    assert gates == {run_sim.SIGNAL_CONSUMER_GATE_BPS}


def test_reduce_only_is_protected_on_every_arm() -> None:
    """Starving the inventory-closing side is how the risk half of the bar fails."""
    for name, arm in SIG_ARMS.items():
        assert arm.consumer.protect_reduce_only, f"{name} may starve reduce-only"


def test_consumer_contract_step_matches_the_sim_contract_size() -> None:
    for name, arm in SIG_ARMS.items():
        assert arm.consumer.contract_step == run_sim.CONTRACT_SIZE, name


def test_reference_arm_has_no_consumer_so_it_cannot_be_perturbed() -> None:
    assert ARMS["fair_tox"].consumer is None
    assert ARMS["mid_raw"].consumer is None


class TestEnginePin:
    def test_snapshot_restores_pinned_files_to_head(self, tmp_path: Path) -> None:
        import subprocess

        import sim_engine_snapshot as SES

        root = SES.build_snapshot(tmp_path / "strategies", pin=True)
        pkg = root / "deribit_mm"
        assert (pkg / "__init__.py").exists(), "package must be importable"
        for rel in SES.PINNED_AT_HEAD:
            head = subprocess.run(
                ["git", "show", f"HEAD:{SES.REPO_PREFIX}/{rel}"],
                cwd=str(SES.LAB),
                check=True,
                capture_output=True,
            ).stdout
            assert (pkg / rel).read_bytes() == head, f"{rel} not pinned to HEAD"

    def test_snapshot_without_pin_matches_working_tree(self, tmp_path: Path) -> None:
        import sim_engine_snapshot as SES

        root = SES.build_snapshot(tmp_path / "wt", pin=False)
        live = SES.SRC_PKG / "strategy" / "engine.py"
        assert (root / "deribit_mm" / "strategy" / "engine.py").read_bytes() == (
            live.read_bytes()
        )

    def test_harness_ran_against_a_pinned_engine(self) -> None:
        """Guard the actual failure: a wave silently importing the live tree."""
        import deribit_mm.strategy.engine as eng

        pinned = run_sim._ENGINE_ROOT
        if not pinned:
            pytest.skip("DERIBIT_MM_SIM_ENGINE_ROOT not set for this test run")
        assert str(eng.__file__).startswith(str(pinned))


def test_size_channel_leans_the_predicted_direction_end_to_end() -> None:
    """Roster config + consumer maths together, not just the maths."""
    cfg = ARMS["sig_size"].consumer
    bids = [(0, 100.0, 100.0, False)]
    asks = [(0, 101.0, 100.0, False)]
    up_b, up_a = SC.apply_join_consumer(
        bids, asks, prediction_bps=10.0, cfg=cfg, tick=0.5
    )
    assert up_b[0][2] > up_a[0][2], "up-drift must favour the bid"
    assert up_b[0][1] == 100.0 and up_a[0][1] == 101.0, "prices must not move"

    dn_b, dn_a = SC.apply_join_consumer(
        bids, asks, prediction_bps=-10.0, cfg=cfg, tick=0.5
    )
    assert dn_a[0][2] > dn_b[0][2], "down-drift must favour the ask"


def test_gate_channel_drops_only_the_adverse_side_end_to_end() -> None:
    cfg = ARMS["sig_gate"].consumer
    bids = [(0, 100.0, 100.0, False)]
    asks = [(0, 101.0, 100.0, False)]
    b, a = SC.apply_join_consumer(
        bids, asks, prediction_bps=10.0, cfg=cfg, tick=0.5
    )
    assert b and not a, "up-drift must suppress the ask (the run-over side)"
    b, a = SC.apply_join_consumer(
        bids, asks, prediction_bps=-10.0, cfg=cfg, tick=0.5
    )
    assert a and not b, "down-drift must suppress the bid"
