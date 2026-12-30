"""The list of what left this machine: when, where to and how much, never what.

Each request to another machine adds one line of JSON to ``~/.devtool/egress.log``
(RFC 028 §7).
"""

import json
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from ..errors import DevtoolError
from .http_transport import EgressRecord
from .path_utils import short_path
from .private_files import state_dir

MAX_SIZE = 1_000_000  # bytes. The file before this one is kept too, so twice as much.


def log_path() -> Path:
    """Return the path of the current file."""
    return state_dir() / "egress.log"


def add_entry(record: EgressRecord, about: Mapping[str, str]) -> None:
    """Write down one request, just before it is sent.

    Args:
        record: The size of the request and its digest.
        about: Who asks whom, such as the purpose and the model.

    Raises:
        DevtoolError: If it cannot be written. Then the request must not be sent.
    """
    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **about,
        "bytes": record.payload_bytes,
        "sha256": record.payload_sha256,
    }
    line = (json.dumps(entry, ensure_ascii=False) + "\n").encode()
    path = log_path()
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size + len(line) > MAX_SIZE:
            path.replace(path.with_name(f"{path.name}.1"))
        # One write to the end of the file: several commands can run at the same time.
        log = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(log, line)
        finally:
            os.close(log)
    except OSError as error:
        raise DevtoolError(
            f"Nothing was sent, because {short_path(path)} cannot be written: "
            f"{error.strerror}.",
            hint="Correct that, or set audit_log = false under [privacy] in your own "
            "config.",
        ) from error
