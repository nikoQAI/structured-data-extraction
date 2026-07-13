"""Pydantic models mirroring the structured extraction JSON schema."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class SourceType(str, Enum):
    PDF = "pdf"
    WEB = "web"
    HTML = "html"
    TEXT = "text"


class EntityType(str, Enum):
    PERSON = "person"
    ORGANIZATION = "organization"
    LOCATION = "location"
    PRODUCT = "product"
    EVENT = "event"
    OTHER = "other"


class ValidationStatus(str, Enum):
    VALID = "valid"
    FAILED = "failed"
    PARTIAL = "partial"


class DocumentInfo(BaseModel):
    source: str
    source_type: SourceType
    title: str | None = None


class Entity(BaseModel):
    id: str
    name: str
    type: EntityType
    attributes: dict[str, Any] = Field(default_factory=dict)
    mentions: list[str] = Field(default_factory=list)


class DateEntry(BaseModel):
    value: str
    raw_text: str
    context: str | None = None
    related_entities: list[str] = Field(default_factory=list)


class Relationship(BaseModel):
    source_id: str
    target_id: str
    type: str
    evidence: str | None = None


class Metadata(BaseModel):
    extracted_at: str
    model: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
    validation_status: ValidationStatus | None = None


class ExtractionResult(BaseModel):
    document: DocumentInfo
    entities: list[Entity] = Field(default_factory=list)
    dates: list[DateEntry] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    metadata: Metadata

    @model_validator(mode="after")
    def validate_relationship_references(self) -> ExtractionResult:
        entity_ids = {entity.id for entity in self.entities}
        errors: list[str] = []

        for rel in self.relationships:
            if rel.source_id not in entity_ids:
                errors.append(
                    f"relationship source_id '{rel.source_id}' not found in entities"
                )
            if rel.target_id not in entity_ids:
                errors.append(
                    f"relationship target_id '{rel.target_id}' not found in entities"
                )

        for date_entry in self.dates:
            for entity_id in date_entry.related_entities:
                if entity_id not in entity_ids:
                    errors.append(
                        f"date related_entities '{entity_id}' not found in entities"
                    )

        if errors:
            raise ValueError("; ".join(errors))

        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
