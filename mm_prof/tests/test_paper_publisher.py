"""Paper publisher survivor parsing."""

from pathlib import Path

from mm_prof.integration.paper import parse_results_survivors


def test_parse_survivors_from_results_md() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "RESULTS.md"
    if not path.exists():
        return
    ids = parse_results_survivors(path)
    text = path.read_text()
    if "**Shortlist nonempty (survive)?** **yes**" in text:
        assert len(ids) >= 1
        assert all("`" not in x for x in ids)
        # RESULTS v2 shortlist
        if "Results version:** `v2`" in text or "**Results version:** `v2`" in text:
            assert set(ids) == {"H1B.1", "H11"}
    elif "**Shortlist nonempty (survive)?** **no**" in text:
        assert ids == []
