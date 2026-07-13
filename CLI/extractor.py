"""Orchestrate LLM tool-calling extraction with validation and retries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic
from anthropic import Anthropic

from config import (
    EXTRACTION_MAX_OUTPUT_TOKENS,
    EXTRACTION_SYSTEM_PROMPT,
    MAX_VALIDATION_RETRIES,
    MODEL_ID,
)
from document_loader import LoadedDocument, format_document_for_prompt
from extraction_tools import get_extraction_tools
from schema_validator import (
    ValidationOutcome,
    extract_json_from_text,
    format_validation_errors,
    parse_tool_input,
    validate_extraction,
)


class ExtractionError(Exception):
    """Raised when extraction cannot complete."""


@dataclass
class ExtractionResponse:
    """Final extraction response including validation status."""

    data: dict[str, Any]
    valid: bool
    input_tokens: int
    output_tokens: int
    warnings: list[str]


class ChunkAccumulator:
    """Accumulates partial extraction chunks from record_extraction_chunk calls."""

    def __init__(self) -> None:
        self.entities: list[dict[str, Any]] = []
        self.dates: list[dict[str, Any]] = []
        self.relationships: list[dict[str, Any]] = []
        self.notes: list[str] = []

    def record(self, payload: dict[str, Any]) -> str:
        self.entities.extend(payload.get("entities") or [])
        self.dates.extend(payload.get("dates") or [])
        self.relationships.extend(payload.get("relationships") or [])
        if payload.get("notes"):
            self.notes.append(str(payload["notes"]))
        return (
            f"Recorded chunk: {len(payload.get('entities') or [])} entities, "
            f"{len(payload.get('dates') or [])} dates, "
            f"{len(payload.get('relationships') or [])} relationships."
        )

    def summary(self) -> str:
        if not (self.entities or self.dates or self.relationships):
            return "No partial chunks recorded yet."
        return (
            f"Accumulated so far: {len(self.entities)} entities, "
            f"{len(self.dates)} dates, {len(self.relationships)} relationships."
        )


def _merge_warnings(data: dict[str, Any], extra: list[str]) -> None:
    metadata = data.setdefault("metadata", {})
    warnings = list(metadata.get("warnings") or [])
    warnings.extend(extra)
    metadata["warnings"] = warnings


def _ensure_document_fields(data: dict[str, Any], doc: LoadedDocument) -> None:
    document = data.setdefault("document", {})
    document.setdefault("source", doc.source)
    document.setdefault("source_type", doc.source_type)
    if doc.title and not document.get("title"):
        document["title"] = doc.title


def _build_failure_result(
    doc: LoadedDocument,
    warnings: list[str],
    partial: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    base = partial or {
        "document": {
            "source": doc.source,
            "source_type": doc.source_type,
            "title": doc.title,
        },
        "entities": [],
        "dates": [],
        "relationships": [],
    }
    base["metadata"] = {
        "extracted_at": now,
        "model": MODEL_ID,
        "warnings": warnings,
        "validation_status": "failed",
    }
    return base


def _serialize_content_block(block: Any) -> dict[str, Any]:
    if hasattr(block, "model_dump"):
        return block.model_dump()
    if isinstance(block, dict):
        return block
    return {"type": getattr(block, "type", "unknown"), "text": str(block)}


def _extract_text_from_response(content: list[Any]) -> str:
    parts: list[str] = []
    for block in content:
        if getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", ""))
    return "\n".join(parts).strip()


def _handle_tool_calls(
    content: list[Any],
    accumulator: ChunkAccumulator,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[str]]:
    """Process tool_use blocks; return tool_results and optional submit payload."""
    tool_results: list[dict[str, Any]] = []
    submit_payload: dict[str, Any] | None = None
    warnings: list[str] = []

    for block in content:
        if getattr(block, "type", None) != "tool_use":
            continue

        tool_name = block.name
        tool_id = block.id
        raw_input = block.input

        parsed, parse_error = parse_tool_input(raw_input)
        if parse_error:
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": f"Parse error: {parse_error}",
                    "is_error": True,
                }
            )
            warnings.append(f"{tool_name}: {parse_error}")
            continue

        if tool_name == "record_extraction_chunk":
            message = accumulator.record(parsed)
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": message + " " + accumulator.summary(),
                }
            )
        elif tool_name == "submit_extraction":
            submit_payload = parsed
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": "Submission received; validating.",
                }
            )
        else:
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": f"Unknown tool: {tool_name}",
                    "is_error": True,
                }
            )

    return tool_results, submit_payload, warnings


def extract_structured_data(
    client: Anthropic,
    doc: LoadedDocument,
    schema_path: Path | None = None,
) -> ExtractionResponse:
    """
    Run tool-calling extraction with validation retries.

    Never raises on malformed LLM output; returns a structured result with
    validation_status indicating success or failure.
    """
    warnings: list[str] = list(doc.warnings)
    accumulator = ChunkAccumulator()
    tools = get_extraction_tools()

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": format_document_for_prompt(doc)},
    ]

    total_input_tokens = 0
    total_output_tokens = 0
    last_payload: dict[str, Any] | None = None
    last_validation: ValidationOutcome | None = None

    for attempt in range(MAX_VALIDATION_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL_ID,
                max_tokens=EXTRACTION_MAX_OUTPUT_TOKENS,
                system=EXTRACTION_SYSTEM_PROMPT,
                tools=tools,
                messages=messages,
            )
        except (
            anthropic.APIError,
            anthropic.APITimeoutError,
            anthropic.RateLimitError,
        ) as exc:
            raise ExtractionError(str(exc)) from exc

        total_input_tokens += response.usage.input_tokens
        total_output_tokens += response.usage.output_tokens

        content = response.content
        stop_reason = response.stop_reason

        assistant_content = [_serialize_content_block(block) for block in content]
        messages.append({"role": "assistant", "content": assistant_content})

        tool_results, submit_payload, tool_warnings = _handle_tool_calls(
            content, accumulator
        )
        warnings.extend(tool_warnings)

        if submit_payload is not None:
            last_payload = submit_payload
            _ensure_document_fields(last_payload, doc)
            if accumulator.entities or accumulator.dates or accumulator.relationships:
                warnings.append("Merged accumulated chunks into final submission")
                last_payload.setdefault("entities", []).extend(accumulator.entities)
                last_payload.setdefault("dates", []).extend(accumulator.dates)
                last_payload.setdefault("relationships", []).extend(
                    accumulator.relationships
                )

            last_validation = validate_extraction(last_payload, schema_path)
            if last_validation.valid and last_validation.data:
                result = last_validation.data
                result["metadata"]["validation_status"] = "valid"
                _merge_warnings(result, warnings)
                return ExtractionResponse(
                    data=result,
                    valid=True,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    warnings=warnings,
                )

            error_text = format_validation_errors(last_validation.errors)
            warnings.extend(last_validation.errors)

            if tool_results:
                for result in tool_results:
                    if result.get("tool_use_id") and "submit_extraction" in str(
                        result.get("content", "")
                    ):
                        result["content"] = (
                            "Validation failed:\n" + error_text + "\nPlease fix and resubmit."
                        )
                        result["is_error"] = True

            messages.append({"role": "user", "content": tool_results})
            continue

        if tool_results:
            messages.append({"role": "user", "content": tool_results})
            continue

        if stop_reason == "end_turn":
            text = _extract_text_from_response(content)
            parsed, parse_error = extract_json_from_text(text)
            if parsed:
                last_payload = parsed
                _ensure_document_fields(last_payload, doc)
                last_validation = validate_extraction(last_payload, schema_path)
                if last_validation.valid and last_validation.data:
                    result = last_validation.data
                    result["metadata"]["validation_status"] = "valid"
                    warnings.append("Parsed JSON from plain-text response (no tool call)")
                    _merge_warnings(result, warnings)
                    return ExtractionResponse(
                        data=result,
                        valid=True,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        warnings=warnings,
                    )
                warnings.extend(last_validation.errors)
            else:
                warnings.append(parse_error or "Model returned text without tool call")

            if attempt < MAX_VALIDATION_RETRIES:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You must call submit_extraction with valid JSON matching the schema. "
                            "Validation errors:\n"
                            + format_validation_errors(last_validation.errors if last_validation else warnings)
                        ),
                    }
                )
                continue

    failure = _build_failure_result(doc, warnings, last_payload)
    if last_payload:
        failure["entities"] = last_payload.get("entities", [])
        failure["dates"] = last_payload.get("dates", [])
        failure["relationships"] = last_payload.get("relationships", [])
        failure["document"] = last_payload.get("document", failure["document"])
        failure["metadata"]["validation_status"] = "partial"
    return ExtractionResponse(
        data=failure,
        valid=False,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        warnings=warnings,
    )
