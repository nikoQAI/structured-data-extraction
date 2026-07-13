"""Validate LLM extraction output against JSON Schema and Pydantic models."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema
from jsonschema import Draft7Validator
from pydantic import ValidationError

from config import EXTRACTION_SCHEMA_PATH
from schemas import ExtractionResult


@dataclass
class ValidationOutcome:
    """Result of validating an extraction payload."""

    valid: bool
    data: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)


_SCHEMA_CACHE: dict[str, Any] | None = None


def load_json_schema(schema_path: Path | None = None) -> dict[str, Any]:
    """Load and cache the extraction JSON schema."""
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is not None:
        return _SCHEMA_CACHE

    path = schema_path or EXTRACTION_SCHEMA_PATH
    with path.open(encoding="utf-8") as handle:
        _SCHEMA_CACHE = json.load(handle)
    return _SCHEMA_CACHE


def parse_tool_input(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Safely parse tool input from dict or JSON string."""
    if isinstance(raw, dict):
        return raw, None

    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None, "Tool input was empty"

        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON: {exc.msg}"

        if not isinstance(parsed, dict):
            return None, "Tool input JSON must be an object"
        return parsed, None

    return None, f"Unsupported tool input type: {type(raw).__name__}"


def extract_json_from_text(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Attempt to extract a JSON object from plain text or markdown fences."""
    stripped = text.strip()
    if not stripped:
        return None, "Response text was empty"

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence_match:
        return parse_tool_input(fence_match.group(1))

    if stripped.startswith("{"):
        return parse_tool_input(stripped)

    brace_match = re.search(r"(\{.*\})", stripped, re.DOTALL)
    if brace_match:
        return parse_tool_input(brace_match.group(1))

    return None, "No JSON object found in response text"


def format_validation_errors(errors: list[str]) -> str:
    """Format validation errors for LLM retry feedback."""
    if not errors:
        return "Unknown validation error"
    return "\n".join(f"- {err}" for err in errors)


def _jsonschema_errors(data: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    validator = Draft7Validator(schema)
    messages: list[str] = []
    for error in sorted(validator.iter_errors(data), key=lambda e: list(e.path)):
        path = ".".join(str(part) for part in error.path) or "(root)"
        messages.append(f"{path}: {error.message}")
    return messages


def validate_extraction(
    data: dict[str, Any],
    schema_path: Path | None = None,
) -> ValidationOutcome:
    """Validate extraction data against JSON Schema and Pydantic models."""
    schema = load_json_schema(schema_path)
    errors = _jsonschema_errors(data, schema)
    if errors:
        return ValidationOutcome(valid=False, errors=errors)

    try:
        result = ExtractionResult.model_validate(data)
    except ValidationError as exc:
        pydantic_errors = [
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        ]
        return ValidationOutcome(valid=False, errors=pydantic_errors)
    except ValueError as exc:
        return ValidationOutcome(valid=False, errors=[str(exc)])

    return ValidationOutcome(valid=True, data=result.to_dict())
