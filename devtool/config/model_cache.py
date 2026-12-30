"""Where the models are that devtool runs itself (RFC 028 §6.6)."""

import os
from pathlib import Path


def find_model_cache() -> Path:
    """Return the folder where Hugging Face keeps the models of this user.

    Other programs share it. The variables are those of the library ``huggingface_hub``.
    """
    folder = os.environ.get("HF_HUB_CACHE")
    if folder:
        return Path(folder).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home).expanduser() / "hub"
    caches = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(caches).expanduser() / "huggingface" / "hub"
