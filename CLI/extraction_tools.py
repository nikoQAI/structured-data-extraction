"""Anthropic tool definitions for structured extraction."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from schema_validator import load_json_schema


def _submit_extraction_schema() -> dict[str, Any]:
    """Return the submit_extraction input schema derived from the JSON schema."""
    schema = deepcopy(load_json_schema())
    schema.pop("$schema", None)
    schema.pop("$id", None)
    schema.pop("title", None)
    schema.pop("description", None)
    return schema


RECORD_EXTRACTION_CHUNK_TOOL: dict[str, Any] = {
    "name": "record_extraction_chunk",
    "description": (
        "Record partial extraction results for a section of a long document. "
        "Use before submit_extraction when the document is large."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["id", "name", "type"],
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
                        "type": {
                            "type": "string",
                            "enum": [
                                "person",
                                "organization",
                                "location",
                                "product",
                                "event",
                                "other",
                            ],
                        },
                        "attributes": {"type": "object"},
                        "mentions": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
            "dates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["value", "raw_text"],
                    "properties": {
                        "value": {"type": "string"},
                        "raw_text": {"type": "string"},
                        "context": {"type": "string"},
                        "related_entities": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                },
            },
            "relationships": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["source_id", "target_id", "type"],
                    "properties": {
                        "source_id": {"type": "string"},
                        "target_id": {"type": "string"},
                        "type": {"type": "string"},
                        "evidence": {"type": "string"},
                    },
                },
            },
            "notes": {"type": "string"},
        },
        "required": [],
    },
}


def get_extraction_tools() -> list[dict[str, Any]]:
    """Return Anthropic tool definitions for the extraction agent."""
    return [
        RECORD_EXTRACTION_CHUNK_TOOL,
        {
            "name": "submit_extraction",
            "description": (
                "Submit the final structured extraction result. "
                "Must include document, entities, dates, relationships, and metadata."
            ),
            "input_schema": _submit_extraction_schema(),
        },
    ]
