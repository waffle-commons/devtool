"""Tests for devtool.utils.egress_log — the list of what left this machine."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from devtool.errors import DevtoolError
from devtool.utils import egress_log
from devtool.utils.egress_log import add_entry, log_path
from devtool.utils.http_transport import EgressRecord

RECORD = EgressRecord("api.shop.example", 1234, "ab" * 32)
ABOUT = {"purpose": "review", "provider": "shop", "model": "é/x", "host": "h"}


def test_an_entry_says_when_where_to_and_how_much() -> None:
    add_entry(RECORD, ABOUT)
    add_entry(RECORD, {"purpose": "fast"})
    first, second = map(json.loads, log_path().read_text().splitlines())
    sent = datetime.fromisoformat(first.pop("time"))
    assert timedelta(0) <= datetime.now(timezone.utc) - sent < timedelta(minutes=1)
    assert first == {**ABOUT, "bytes": 1234, "sha256": "ab" * 32}
    assert second["purpose"] == "fast"


def test_only_the_user_can_read_it() -> None:
    add_entry(RECORD, ABOUT)
    assert log_path() == Path.home() / ".devtool" / "egress.log"
    assert log_path().stat().st_mode & 0o777 == 0o600
    assert log_path().parent.stat().st_mode & 0o777 == 0o700


def test_it_does_not_grow_forever(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(egress_log, "MAX_SIZE", 1000)
    for number in range(40):
        add_entry(RECORD, {"number": str(number)})
    before = log_path().with_name("egress.log.1")
    assert sorted(log_path().parent.iterdir()) == [log_path(), before]
    for path in (log_path(), before):
        assert 0 < path.stat().st_size <= 1000
        assert path.stat().st_mode & 0o777 == 0o600
    lines = (before.read_text() + log_path().read_text()).splitlines()
    numbers = [int(json.loads(line)["number"]) for line in lines]
    assert numbers == [*range(40 - len(numbers), 40)]


def test_what_cannot_be_written_down_is_not_sent() -> None:
    log_path().mkdir(parents=True)  # in the way of the file
    with pytest.raises(DevtoolError, match="Nothing was sent") as caught:
        add_entry(RECORD, ABOUT)
    assert "~/.devtool/egress.log" in caught.value.message
    assert "audit_log = false" in caught.value.hint
