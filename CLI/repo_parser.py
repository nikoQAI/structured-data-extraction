"""Scan a cloned repository and build unified XML codebase context."""

from __future__ import annotations

from pathlib import Path

from config import BINARY_EXTENSIONS, IGNORED_DIRS, MAX_FILE_SIZE_BYTES


class RepoParseError(Exception):
    """Raised when the repository cannot be parsed into context."""


def _is_binary_extension(path: Path) -> bool:
    return path.suffix.lower() in BINARY_EXTENSIONS


def _is_text_file(path: Path) -> bool:
    """Heuristic check: read a small chunk and look for null bytes."""
    try:
        with path.open("rb") as handle:
            chunk = handle.read(8192)
        if b"\x00" in chunk:
            return False
        return True
    except OSError:
        return False


def _read_file_contents(path: Path) -> str | None:
    """Read file as UTF-8 text, falling back to latin-1. Returns None on failure."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding="latin-1")
        except (UnicodeDecodeError, OSError):
            return None
    except OSError:
        return None


def _should_include_file(path: Path, repo_root: Path) -> bool:
    """Determine whether a file should be included in the codebase context."""
    if not path.is_file():
        return False

    if _is_binary_extension(path):
        return False

    try:
        size = path.stat().st_size
    except OSError:
        return False

    if size > MAX_FILE_SIZE_BYTES:
        return False

    if size == 0:
        return True

    return _is_text_file(path)


def collect_code_files(repo_root: Path) -> list[tuple[str, str]]:
    """
    Walk *repo_root* and collect (relative_path, contents) pairs.

    Skips ignored directories, binary files, and files exceeding the size limit.
    """
    repo_root = repo_root.resolve()
    collected: list[tuple[str, str]] = []

    for path in sorted(repo_root.rglob("*")):
        relative = path.relative_to(repo_root)
        if any(part in IGNORED_DIRS for part in relative.parts):
            continue

        if not _should_include_file(path, repo_root):
            continue

        contents = _read_file_contents(path)
        if contents is None:
            continue

        collected.append((relative.as_posix(), contents))

    return collected


def build_codebase_context(repo_root: Path) -> str:
    """
    Build a single XML-formatted string representing the entire codebase.

    Raises:
        RepoParseError: If no readable files are found.
    """
    files = collect_code_files(repo_root)

    if not files:
        raise RepoParseError(
            f"No readable code files found in {repo_root}. "
            "The repository may be empty or contain only binary/large files."
        )

    parts: list[str] = []
    for relative_path, contents in files:
        parts.append(
            f'<file path="{relative_path}">\n{contents}\n</file>'
        )

    return "\n\n".join(parts)


def get_context_stats(repo_root: Path) -> dict[str, int]:
    """Return summary statistics about the parsed codebase."""
    files = collect_code_files(repo_root)
    total_chars = sum(len(content) for _, content in files)
    return {
        "file_count": len(files),
        "total_chars": total_chars,
    }
