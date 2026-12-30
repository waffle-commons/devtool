"""What a command printed, for tests that look for a sentence in it."""

_FRAME = str.maketrans("│─╭╮╰╯", " " * 6)


def flat(printed: str) -> str:
    """Return *printed* as one line, without the frames around messages.

    A sentence can break anywhere: that depends on what comes before it, such as the path
    of a temporary folder, which is different on every machine.
    """
    return " ".join(printed.translate(_FRAME).split())


def has_path(printed: str, sentence: str) -> bool:
    """Return whether *sentence*, which contains a path, was printed.

    A path that is longer than a line is cut anywhere, also inside of a name.
    """
    return "".join(sentence.split()) in "".join(flat(printed).split())
