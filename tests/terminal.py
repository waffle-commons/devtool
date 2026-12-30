"""What a command printed, for tests that look for a sentence in it."""

_FRAME = str.maketrans("│─╭╮╰╯", " " * 6)


def flat(printed: str) -> str:
    """Return *printed* as one line, without the frames around messages.

    A sentence can break anywhere: that depends on what comes before it, such as the path
    of a temporary folder, which is different on every machine.
    """
    return " ".join(printed.translate(_FRAME).split())
