"""What devtool knows about the machine that it runs on."""

import os


def total_memory() -> int:
    """Return the size of the memory in bytes, or 0 if the system does not tell."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):  # Windows has no sysconf
        return 0
