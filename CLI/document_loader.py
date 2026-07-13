"""Load document content from PDF, web URLs, and local text/HTML files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from config import HTTP_TIMEOUT_SECONDS, HTTP_USER_AGENT, MAX_DOCUMENT_CHARS


class DocumentLoadError(Exception):
    """Raised when a document cannot be loaded."""


@dataclass
class LoadedDocument:
    """Normalized document content ready for extraction."""

    source: str
    source_type: str
    title: str | None
    text: str
    warnings: list[str] = field(default_factory=list)


def _truncate_text(text: str) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if len(text) <= MAX_DOCUMENT_CHARS:
        return text, warnings

    warnings.append(
        f"Document truncated from {len(text):,} to {MAX_DOCUMENT_CHARS:,} characters"
    )
    truncated = text[:MAX_DOCUMENT_CHARS] + "\n\n[TRUNCATED]"
    return truncated, warnings


def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _html_to_text(html: str) -> tuple[str, str | None]:
    soup = BeautifulSoup(html, "html.parser")
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else None

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, title


def load_pdf(path: Path) -> LoadedDocument:
    """Extract text from a PDF file."""
    if not path.exists():
        raise DocumentLoadError(f"PDF not found: {path}")

    warnings: list[str] = []
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentLoadError(f"Failed to read PDF: {exc}") from exc

    pages: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text.strip())

    text = "\n\n".join(part for part in pages if part)
    if not text.strip():
        warnings.append("No extractable text found in PDF (possibly scanned/image-only)")

    text, truncate_warnings = _truncate_text(text)
    warnings.extend(truncate_warnings)

    return LoadedDocument(
        source=str(path),
        source_type="pdf",
        title=path.stem,
        text=text,
        warnings=warnings,
    )


def load_local_html(path: Path) -> LoadedDocument:
    """Load and parse a local HTML file."""
    if not path.exists():
        raise DocumentLoadError(f"HTML file not found: {path}")

    html = _read_text_file(path)
    text, title = _html_to_text(html)
    text, warnings = _truncate_text(text)

    return LoadedDocument(
        source=str(path),
        source_type="html",
        title=title or path.stem,
        text=text,
        warnings=warnings,
    )


def load_text(path: Path) -> LoadedDocument:
    """Load a plain text file."""
    if not path.exists():
        raise DocumentLoadError(f"Text file not found: {path}")

    text = _read_text_file(path)
    text, warnings = _truncate_text(text)

    return LoadedDocument(
        source=str(path),
        source_type="text",
        title=path.stem,
        text=text,
        warnings=warnings,
    )


def load_web(url: str) -> LoadedDocument:
    """Fetch and parse a web page."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise DocumentLoadError(f"Unsupported URL scheme: {parsed.scheme or '(none)'}")

    try:
        with httpx.Client(
            timeout=HTTP_TIMEOUT_SECONDS,
            headers={"User-Agent": HTTP_USER_AGENT},
            follow_redirects=True,
        ) as client:
            response = client.get(url)
            response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise DocumentLoadError(f"Request timed out after {HTTP_TIMEOUT_SECONDS}s") from exc
    except httpx.HTTPStatusError as exc:
        raise DocumentLoadError(
            f"HTTP {exc.response.status_code} for URL: {url}"
        ) from exc
    except httpx.RequestError as exc:
        raise DocumentLoadError(f"Failed to fetch URL: {exc}") from exc

    content_type = response.headers.get("content-type", "")
    html = response.text
    text, title = _html_to_text(html)

    if "text/plain" in content_type and not title:
        text = response.text
        title = parsed.netloc

    text, warnings = _truncate_text(text)

    return LoadedDocument(
        source=url,
        source_type="web",
        title=title or parsed.netloc,
        text=text,
        warnings=warnings,
    )


def _is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def load_document(source: str) -> LoadedDocument:
    """Load a document from a file path or URL."""
    source = source.strip()
    if not source:
        raise DocumentLoadError("Source path or URL is required")

    if _is_url(source):
        return load_web(source)

    path = Path(source).expanduser().resolve()
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".html", ".htm"}:
        return load_local_html(path)
    if suffix == ".txt":
        return load_text(path)

    if path.exists() and path.is_file():
        return load_text(path)

    raise DocumentLoadError(
        f"Unsupported or missing source: {source}. "
        "Supported: .pdf, .html, .htm, .txt, or http(s) URLs."
    )


def format_document_for_prompt(doc: LoadedDocument) -> str:
    """Format loaded document for the extraction prompt."""
    lines = [
        f"Source: {doc.source}",
        f"Source type: {doc.source_type}",
    ]
    if doc.title:
        lines.append(f"Title: {doc.title}")
    if doc.warnings:
        lines.append("Loader warnings: " + "; ".join(doc.warnings))
    lines.append("")
    lines.append("--- DOCUMENT CONTENT ---")
    lines.append(doc.text or "(empty document)")
    return "\n".join(lines)
