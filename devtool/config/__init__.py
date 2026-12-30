"""The configuration of devtool (RFC 028 §5).

``load_config`` reads the files and checks them; ``Config`` is what they say.
"""

from .loader import load_config
from .model import GENERATION_PURPOSES, PURPOSES, Config, Selection
from .providers import ProviderConfig

__all__ = [
    "GENERATION_PURPOSES",
    "PURPOSES",
    "Config",
    "ProviderConfig",
    "Selection",
    "load_config",
]
