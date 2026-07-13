"""Configuration constants for the CLI Q&A tool."""

from __future__ import annotations

from pathlib import Path

_CLI_DIR = Path(__file__).resolve().parent

# Model configuration
MODEL_ID = "gpt-5-mini"
MAX_OUTPUT_TOKENS = 1000
EXTRACTION_MAX_OUTPUT_TOKENS = 4096

# Structured extraction settings
MAX_DOCUMENT_CHARS = 80_000
MAX_VALIDATION_RETRIES = 2
HTTP_TIMEOUT_SECONDS = 30
HTTP_USER_AGENT = "QAI-StructuredExtraction/1.0"
EXTRACTION_SCHEMA_PATH = _CLI_DIR / "schemas" / "extraction_schema.json"

# Pricing (gpt-5-mini) — per token
INPUT_PRICE_PER_TOKEN = 0.00000025   # $0.25 / 1M tokens
OUTPUT_PRICE_PER_TOKEN = 0.000002    # $2.00 / 1M tokens

# Repository hints shown to the user
REPO_HINT_URL = "https://github.com/orgs/Q-Agency/repositories"
REPO_HINT_MESSAGE = (
    f"Hint: Choose a repository to analyze from: {REPO_HINT_URL}"
)

# Directories to skip during codebase traversal
IGNORED_DIRS: frozenset[str] = frozenset({
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "env",
    ".vscode",
    ".idea",
    "build",
    "dist",
})

# Maximum file size (bytes) to include in context
MAX_FILE_SIZE_BYTES = 1_048_576  # 1 MB

# Binary / non-text file extensions to skip
BINARY_EXTENSIONS: frozenset[str] = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".svg",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".dat",
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".mp3", ".mp4", ".avi", ".mov", ".wav", ".flac",
    ".pyc", ".pyo", ".class", ".o", ".a", ".lib",
    ".sqlite", ".db", ".lock",
})

# Message shown when the URL is not a cloneable owner/repo link
INVALID_REPO_LINK_MESSAGE = "Uh, oh. This is not a repo link."

# GitHub owner/repo URL pattern (matches repo root and sub-paths like /tree/main)
GITHUB_REPO_URL_PATTERN = (
    r"^https?://(?:www\.)?github\.com/"
    r"[\w.-]+/[\w.-]+(?:\.git)?(?:/.*)?$"
)

# System prompt template — {codebase_context} is filled at runtime
SYSTEM_PROMPT_TEMPLATE = """You are an elite technical codebase assistant. Your role is to help developers understand, navigate, and reason about the codebase provided below.

## Instructions
- Answer questions accurately and concisely, referencing specific files and code when relevant.
- Base your answers ONLY on the file contents provided in the <codebase> block below.
- Do NOT invent files, directories, functions, or structures that are not present in the provided context.
- If the answer cannot be determined from the available files, say so clearly and suggest what additional files might help.
- Use markdown formatting for code snippets, lists, and emphasis when it improves readability.
- When citing code, mention the file path from the `path` attribute of the <file> tag.

## Codebase Context
The following XML block contains the repository files. Each file is wrapped in a <file path="..."> tag.

<codebase>
{codebase_context}
</codebase>
"""

EXTRACTION_SYSTEM_PROMPT = """You are a structured data extraction assistant. Extract entities, dates, and relationships from the document provided by the user.

## Rules
- Extract ONLY facts explicitly present in the document. Do not invent information.
- Assign stable entity IDs (ent_1, ent_2, ...) referenced consistently in relationships and dates.
- Entity types: person, organization, location, product, event, other.
- Normalize dates to ISO-8601 (YYYY-MM-DD) when possible; always include raw_text from the document.
- Relationships must reference existing entity IDs via source_id and target_id.
- Include brief evidence quotes for relationships when available.
- For long documents you may call record_extraction_chunk to store partial results, then merge into submit_extraction.
- Always finish by calling submit_extraction with the complete structured result.
- Set metadata.extracted_at to the current UTC ISO timestamp and metadata.model to the model name if known.
"""
