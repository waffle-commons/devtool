"""Tests for devtool.utils.machine — what is known about this computer."""

import os

import pytest

from devtool.utils.machine import total_memory


def test_the_memory_is_counted_in_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 1000}
    monkeypatch.setattr(os, "sysconf", values.__getitem__, raising=False)
    assert total_memory() == 4_096_000


@pytest.mark.parametrize("error", [ValueError, OSError])
def test_a_system_may_not_tell(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    def _refuse(name: str) -> int:
        raise error

    monkeypatch.setattr(os, "sysconf", _refuse, raising=False)
    assert total_memory() == 0


def test_a_system_may_have_no_way_to_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(os, "sysconf", raising=False)
    assert total_memory() == 0
