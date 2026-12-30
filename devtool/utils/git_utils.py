import os
import subprocess
from pathlib import Path
from typing import Optional

from ..errors import DevtoolError
from .text_files import decode, unify_lines

# Whatever the settings of the user are, a diff and the list of its files say the same:
# with paths from the root of the repository, and without the content of submodules. Its
# lines are those of the repository: tools for encrypted files let git show the secrets.
_DIFF = (
    *("git", "-c", "diff.relative=false", "-c", "diff.submodule=short", "diff"),
    *("--no-textconv", "--no-ext-diff", "--no-color"),
)


def has_staged_changes() -> bool:
    """Check if there are any staged files."""
    try:
        result = subprocess.run(
            ["git", "diff", "--cached", "--quiet", "--"],
            capture_output=True,
            text=True,
        )
        return result.returncode == 1
    except subprocess.SubprocessError:
        return False


def get_staged_diff() -> Optional[str]:
    """Retrieve the staged diff."""
    try:
        return _read_diff("--staged")
    except subprocess.SubprocessError:
        return None


def _read_diff(scope: str) -> str:
    """Return what ``git diff`` shows. Each file in it can have an encoding of its own."""
    raw = subprocess.run([*_DIFF, scope, "--"], capture_output=True, check=True).stdout
    return unify_lines("\n".join(map(decode, raw.split(b"\n")))).strip()


def get_staged_files() -> list[Path]:
    """Return the files in the staged diff. Those that it deletes do not exist anymore."""
    return _list_files("--staged")


def get_branch_files(target_branch: str) -> list[Path]:
    """Return the files in the diff that :func:`get_branch_diff` made with this branch."""
    is_head = target_branch == "HEAD"
    return _list_files("HEAD" if is_head else f"{target_branch}...HEAD")


def _list_files(scope: str) -> list[Path]:
    """Return the files that ``git diff`` compares, both names for one that has moved.

    Raises:
        DevtoolError: If git fails. Without them, nobody knows which privacy rules apply.
    """
    try:
        top, names = (
            subprocess.run(command, capture_output=True, check=True).stdout
            for command in (
                ["git", "rev-parse", "--show-toplevel"],
                [*_DIFF, "--name-only", "--no-renames", "-z", scope, "--"],
            )
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise DevtoolError("git cannot list the files of this diff.") from error
    root = Path(os.fsdecode(top.rstrip(b"\r\n")))
    return [root / os.fsdecode(name) for name in names.split(b"\0") if name]


def read_old_files(name: str, base: str) -> list[tuple[Path, str, bytes]]:
    """Return the files called *name* that a diff can be about, but that are not here.

    A diff also has what was deleted, and what a sparse checkout leaves out.

    Args:
        name: The name, without a folder.
        base: What the diff compares with: a branch, or ``HEAD`` for the last commit.

    Returns:
        The path of each one, the commit that has it, and what it contains there.

    Raises:
        DevtoolError: If git fails.
    """
    found: list[tuple[Path, str, bytes]] = []
    try:
        root = Path(
            os.fsdecode(_read_git("rev-parse", "--show-toplevel").rstrip(b"\r\n"))
        )
        commits = ["HEAD"]
        if base != "HEAD":
            commits.insert(0, _read_git("merge-base", base, "HEAD").decode().strip())
        elif not branch_exists("HEAD"):  # nothing was committed yet
            return []
        for commit in commits:
            listed = _read_git(
                "ls-tree", "-r", "-z", "--name-only", "--full-tree", commit
            )
            for path in map(os.fsdecode, listed.split(b"\0")):
                if Path(path).name == name and not os.path.lexists(root / path):
                    content = _read_git("show", f"{commit}:{path}")
                    found.append((root / path, commit, content))
    except (OSError, subprocess.SubprocessError) as error:
        raise DevtoolError(f"git cannot find the old {name} files.") from error
    return found


def _read_git(*arguments: str) -> bytes:
    command = ["git", *arguments]
    return subprocess.run(command, capture_output=True, check=True).stdout


def stage_all() -> bool:
    """Run ``git add .`` to stage all changes."""
    try:
        subprocess.run(["git", "add", "."], check=True)
        return True
    except subprocess.SubprocessError:
        return False


def apply_commit(message: str) -> bool:
    """Execute git commit with the given message."""
    try:
        subprocess.run(["git", "commit", "-m", message], check=True)
        return True
    except subprocess.SubprocessError:
        return False


def get_current_branch() -> Optional[str]:
    """Get the current checked out branch name."""
    try:
        res = subprocess.run(
            ["git", "branch", "--show-current"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except subprocess.SubprocessError:
        return None


def branch_exists(branch: str) -> bool:
    """Check if a local branch exists."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--verify", branch], capture_output=True
        )
        return res.returncode == 0
    except subprocess.SubprocessError:
        return False


def get_branch_diff(
    target_branch: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Retrieve the diff between the current branch and a target branch.
    If target_branch is None, intelligently infer the base branch.
    Returns (diff_output, resolved_target_branch)."""
    if not target_branch:
        current = get_current_branch()
        if current in ("main", "master"):
            target_branch = "HEAD"
        else:
            if branch_exists("main"):
                target_branch = "main"
            elif branch_exists("master"):
                target_branch = "master"
            else:
                return None, None

    try:
        if target_branch == "HEAD":
            return _read_diff("HEAD"), "HEAD"

        rev_check = subprocess.run(
            ["git", "rev-parse", "--verify", target_branch], capture_output=True
        )
        if rev_check.returncode != 0:
            return None, target_branch

        return _read_diff(f"{target_branch}...HEAD"), target_branch
    except subprocess.SubprocessError:
        return None, target_branch


def get_modified_files() -> list[str]:
    """Retrieve a list of uniquely modified and staged files."""
    try:
        diff_res = subprocess.run(
            ["git", "diff", "--name-only", "HEAD", "--"],
            capture_output=True,
            text=True,
            check=True,
        )
        files = diff_res.stdout.strip().splitlines()
        return list(set([f for f in files if f]))
    except subprocess.SubprocessError:
        return []
