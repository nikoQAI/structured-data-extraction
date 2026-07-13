"""Unit tests for structured extraction components."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

CLI_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CLI_DIR))

from document_loader import (  # noqa: E402
    DocumentLoadError,
    load_document,
    load_local_html,
    load_pdf,
    load_text,
)
from extractor import ChunkAccumulator, extract_structured_data  # noqa: E402
from schema_validator import (  # noqa: E402
    extract_json_from_text,
    parse_tool_input,
    validate_extraction,
)

SAMPLES_DIR = CLI_DIR.parent / "samples"
PROJECT_ROOT = CLI_DIR.parent


def _valid_payload() -> dict:
    return {
        "document": {
            "source": "samples/test.txt",
            "source_type": "text",
            "title": "Test",
        },
        "entities": [
            {"id": "ent_1", "name": "Acme Corp", "type": "organization"},
            {"id": "ent_2", "name": "Sarah Chen", "type": "person"},
        ],
        "dates": [
            {
                "value": "2024-03-15",
                "raw_text": "March 15, 2024",
                "context": "Meeting date",
                "related_entities": ["ent_2"],
            }
        ],
        "relationships": [
            {
                "source_id": "ent_2",
                "target_id": "ent_1",
                "type": "employed_by",
                "evidence": "Sarah Chen (Product Manager, Acme Corp)",
            }
        ],
        "metadata": {
            "extracted_at": "2024-03-15T12:00:00Z",
            "model": "test-model",
            "confidence": 0.9,
            "warnings": [],
        },
    }


class SchemaValidatorTests(unittest.TestCase):
    def test_valid_payload_passes(self) -> None:
        outcome = validate_extraction(_valid_payload())
        self.assertTrue(outcome.valid)
        self.assertIsNotNone(outcome.data)

    def test_missing_required_field_fails(self) -> None:
        payload = _valid_payload()
        del payload["entities"]
        outcome = validate_extraction(payload)
        self.assertFalse(outcome.valid)
        self.assertTrue(any("entities" in err for err in outcome.errors))

    def test_bad_relationship_reference_fails(self) -> None:
        payload = _valid_payload()
        payload["relationships"][0]["target_id"] = "ent_missing"
        outcome = validate_extraction(payload)
        self.assertFalse(outcome.valid)
        self.assertTrue(any("not found" in err for err in outcome.errors))

    def test_parse_tool_input_json_string(self) -> None:
        data, error = parse_tool_input('{"entities": []}')
        self.assertIsNone(error)
        self.assertEqual(data, {"entities": []})

    def test_parse_tool_input_invalid_json(self) -> None:
        data, error = parse_tool_input("{not json")
        self.assertIsNone(data)
        self.assertIsNotNone(error)

    def test_extract_json_from_markdown_fence(self) -> None:
        text = 'Here is data:\n```json\n{"entities": []}\n```'
        data, error = extract_json_from_text(text)
        self.assertIsNone(error)
        self.assertEqual(data, {"entities": []})


class DocumentLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import subprocess

        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "generate_samples.py")],
            check=True,
            capture_output=True,
        )

    def test_load_text_file(self) -> None:
        doc = load_text(SAMPLES_DIR / "meeting_notes.txt")
        self.assertEqual(doc.source_type, "text")
        self.assertIn("Sarah Chen", doc.text)

    def test_load_html_file(self) -> None:
        doc = load_local_html(SAMPLES_DIR / "partnership.html")
        self.assertEqual(doc.source_type, "html")
        self.assertIn("DataStream Inc.", doc.text)

    def test_load_pdf_file(self) -> None:
        doc = load_pdf(SAMPLES_DIR / "invoice.pdf")
        self.assertEqual(doc.source_type, "pdf")
        self.assertIn("INVOICE", doc.text)

    def test_load_document_routing(self) -> None:
        doc = load_document(str(SAMPLES_DIR / "product_page.html"))
        self.assertEqual(doc.source_type, "html")

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(DocumentLoadError):
            load_document(str(SAMPLES_DIR / "does_not_exist.pdf"))


class ExtractorTests(unittest.TestCase):
    def test_chunk_accumulator(self) -> None:
        acc = ChunkAccumulator()
        msg = acc.record(
            {
                "entities": [{"id": "ent_1", "name": "A", "type": "organization"}],
                "dates": [],
                "relationships": [],
            }
        )
        self.assertIn("Recorded chunk", msg)
        self.assertEqual(len(acc.entities), 1)

    def test_malformed_llm_response_does_not_crash(self) -> None:
        from document_loader import LoadedDocument

        doc = LoadedDocument(
            source="test.txt",
            source_type="text",
            title="Test",
            text="Acme Corp meeting on March 15, 2024.",
        )

        mock_response = MagicMock()
        mock_response.usage.input_tokens = 100
        mock_response.usage.output_tokens = 50
        mock_response.stop_reason = "end_turn"
        mock_response.content = [MagicMock(type="text", text="Sorry, I cannot extract.")]

        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_response

        result = extract_structured_data(mock_client, doc)
        self.assertFalse(result.valid)
        self.assertIn("validation_status", result.data["metadata"])
        self.assertEqual(result.data["metadata"]["validation_status"], "failed")

    def test_valid_tool_submission(self) -> None:
        from document_loader import LoadedDocument

        doc = LoadedDocument(
            source="test.txt",
            source_type="text",
            title="Test",
            text="Sample",
        )
        payload = _valid_payload()

        tool_block = MagicMock()
        tool_block.type = "tool_use"
        tool_block.name = "submit_extraction"
        tool_block.id = "toolu_1"
        tool_block.input = payload

        mock_response = MagicMock()
        mock_response.usage.input_tokens = 200
        mock_response.usage.output_tokens = 100
        mock_response.stop_reason = "tool_use"
        mock_response.content = [tool_block]

        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_response

        result = extract_structured_data(mock_client, doc)
        self.assertTrue(result.valid)
        self.assertEqual(result.data["metadata"]["validation_status"], "valid")


class SampleFilesExistTests(unittest.TestCase):
    def test_sample_files_present(self) -> None:
        expected = [
            "meeting_notes.txt",
            "partnership.html",
            "product_page.html",
            "web_article.url",
            "invoice.pdf",
            "press_release.pdf",
        ]
        for name in expected:
            path = SAMPLES_DIR / name
            self.assertTrue(path.exists(), f"Missing sample: {name}")


if __name__ == "__main__":
    unittest.main()
