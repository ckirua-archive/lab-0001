"""SHM consumer re-attach after gateway ring recreate."""

from __future__ import annotations

from kraken_mm import shm_binder


def test_shm_map_deleted_detects_unlinked_segment(monkeypatch):
    maps = (
        "76091b018000-76091b039000 rw-s 00000000 00:1d 1334 "
        "/dev/shm/kraken_gateway_md (deleted)\n"
        "76091b039000-76091b05a000 rw-s 00000000 00:1d 1337 "
        "/dev/shm/kraken_gateway_notify\n"
    )

    class FakeMaps:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            yield from maps.splitlines(True)

    monkeypatch.setattr("builtins.open", lambda *_a, **_k: FakeMaps())
    assert shm_binder._shm_map_deleted("kraken_gateway_md") is True
    assert shm_binder._shm_map_deleted("kraken_gateway_notify") is False


def test_ensure_md_client_reopens_after_deleted_mmap(monkeypatch):
    monkeypatch.setenv("KRAKEN_MD_VIA_GATEWAY", "1")
    monkeypatch.setenv("KRAKEN_GATEWAY_SHM", "1")
    calls: list[str] = []

    monkeypatch.setattr(shm_binder, "_md_open", True)
    monkeypatch.setattr(shm_binder, "_shm_map_deleted", lambda _name: True)

    def _close() -> None:
        calls.append("close")
        monkeypatch.setattr(shm_binder, "_md_open", False)

    monkeypatch.setattr(shm_binder, "close_md_client", _close)
    monkeypatch.setattr(
        shm_binder,
        "open_md_client",
        lambda name=None: calls.append("open") or True,
    )
    monkeypatch.setattr(shm_binder, "md_attach_allowed", lambda: True)

    class FakeLib:
        @staticmethod
        def kraken_shm_md_attached():
            return 1

    monkeypatch.setattr(shm_binder, "_lib", FakeLib())
    assert shm_binder.ensure_md_client() is True
    assert calls == ["close", "open"]
