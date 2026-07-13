"""GitHub repository validation, cloning, and temporary directory management."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from config import GITHUB_REPO_URL_PATTERN, INVALID_REPO_LINK_MESSAGE


class RepoDownloadError(Exception):
    """Raised when repository validation or cloning fails."""


class InvalidRepoLinkError(RepoDownloadError):
    """Raised when the URL is not a cloneable GitHub owner/repo link."""


def is_valid_repo_url(url: str) -> bool:
    """Return True if *url* points to a GitHub owner/repo (not an org listing page)."""
    return extract_repo_url(url) is not None


def extract_repo_url(url: str) -> str | None:
    """
    Extract a canonical clone URL (https://github.com/owner/repo) from *url*.

    Returns None for org pages, bare github.com, or other non-repo links.
    """
    url = url.strip().rstrip("/")
    if not re.match(GITHUB_REPO_URL_PATTERN, url, re.IGNORECASE):
        return None

    match = re.match(
        r"^https?://(?:www\.)?github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?(?:/|$)",
        url,
        re.IGNORECASE,
    )
    if not match:
        return None

    owner, repo = match.group(1), match.group(2)
    # Reject reserved GitHub path segments that are not repositories
    if owner.lower() in {"orgs", "organizations", "settings", "marketplace", "explore"}:
        return None
    if repo.lower() in {"repositories", "projects", "packages", "people", "teams"}:
        return None

    return f"https://github.com/{owner}/{repo}"


def clone_repository(url: str) -> tuple[tempfile.TemporaryDirectory[str], Path]:
    """
    Clone *url* into a temporary directory using a shallow clone.

    Returns:
        A tuple of (TemporaryDirectory handle, path to cloned repo root).

    Raises:
        InvalidRepoLinkError: When the URL is not a cloneable repo link.
        RepoDownloadError: On missing git or clone failure.
    """
    canonical_url = extract_repo_url(url)
    if canonical_url is None:
        raise InvalidRepoLinkError(INVALID_REPO_LINK_MESSAGE)

    if shutil.which("git") is None:
        raise RepoDownloadError(
            "Git is not installed or not available on PATH. "
            "Please install Git and try again."
        )

    temp_dir = tempfile.TemporaryDirectory(prefix="codebase_qa_")
    clone_path = Path(temp_dir.name) / "repo"

    try:
        result = subprocess.run(
            ["git", "clone", "--depth", "1", canonical_url, str(clone_path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        temp_dir.cleanup()
        raise RepoDownloadError(
            f"Git clone timed out after 120 seconds for: {canonical_url}"
        ) from exc
    except OSError as exc:
        temp_dir.cleanup()
        raise RepoDownloadError(
            f"Failed to run git clone: {exc}"
        ) from exc

    if result.returncode != 0:
        temp_dir.cleanup()
        stderr = (result.stderr or result.stdout or "").strip()
        raise RepoDownloadError(
            f"Git clone failed for {canonical_url}.\n"
            f"Details: {stderr or 'Unknown error'}\n"
            "The repository may be private, non-existent, or the URL may be incorrect."
        )

    return temp_dir, clone_path


def normalize_repo_url(raw_url: Optional[str]) -> str:
    """Strip whitespace and trailing slashes from a repository URL."""
    if not raw_url:
        return ""
    return raw_url.strip().rstrip("/")
