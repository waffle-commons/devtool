"""The variables that a program started by devtool gets to see (RFC 028 §4.4)."""

import os
from pathlib import Path

# Enough to find its own files, to write text, and to reach the network from a company.
# All others stay here: keys and tokens above all, which would change who pays, but also
# those that make a program behave in another way.
_PASSED_ON = frozenset(
    {
        # The account of Claude Code that the user has chosen for this shell. Without it,
        # the code would go through another one.
        "CLAUDE_CONFIG_DIR",
        "HOME",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LC_MESSAGES",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "NODE_EXTRA_CA_CERTS",
    }
)


def program_environment() -> dict[str, str]:
    """Return the variables for a program that devtool starts.

    The ``PATH`` is without relative folders: in a repository, ``.`` could lead to a
    program that came with it.
    """
    passed_on = {
        name: value for name, value in os.environ.items() if name.upper() in _PASSED_ON
    }
    folders = os.environ.get("PATH", os.defpath).split(os.pathsep)
    path = os.pathsep.join(f for f in folders if Path(f).is_absolute())
    return {**passed_on, "PATH": path, "NO_COLOR": "1", "TERM": "dumb"}
