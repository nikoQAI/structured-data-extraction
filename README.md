# Codebase Q&A & Structured Extraction CLI

A terminal tool with two modes:

1. **`qa`** — Ask natural-language questions about any public GitHub repository (clone, parse, stream answers with cost tracking).
2. **`extract`** — Extract structured data (entities, dates, relationships) from PDFs, web pages, or local HTML/text files into validated JSON.

## Prerequisites

- **Python 3.10+**
- **Git** on your `PATH` (for `qa` mode only)
- **Anthropic API key** ([console.anthropic.com](https://console.anthropic.com))

## Installation

```bash
cd "week2 - structured extraction system"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Create `.env` in the project root or `CLI/`:

```env
ANTHROPIC_API_KEY=your-api-key-here
ANTHROPIC_BASE_URL=https://your-proxy.example/v1   # optional
```

Generate sample PDFs (first time only):

```bash
python3 scripts/generate_samples.py
```

## Quick Start

### Structured extraction

```bash
# PDF
python3 cli.py extract samples/invoice.pdf -o output/invoice.json

# Local HTML
python3 cli.py extract samples/partnership.html

# Plain text
python3 cli.py extract samples/meeting_notes.txt

# Web page (live URL)
python3 cli.py extract "https://en.wikipedia.org/wiki/Structured_data" -o output/web.json

# Validate output against schema
python3 cli.py validate output/invoice.json
```

### Codebase Q&A

```bash
python3 cli.py qa https://github.com/psf/requests
```

Backward compatible: passing a GitHub URL without a subcommand still launches Q&A mode.

```bash
python3 cli.py https://github.com/psf/requests
```

## Sample Documents

| File | Format | Description |
|------|--------|-------------|
| `samples/invoice.pdf` | PDF | Invoice with company, person, dates, amounts |
| `samples/press_release.pdf` | PDF | Product launch press release |
| `samples/meeting_notes.txt` | Text | Meeting attendees, dates, action items |
| `samples/partnership.html` | HTML | Partnership announcement between two orgs |
| `samples/product_page.html` | HTML | Product page with launch date |
| `samples/web_article.url` | URL list | Live web URL for fetch testing |

Run all offline samples:

```bash
for f in samples/invoice.pdf samples/press_release.pdf samples/meeting_notes.txt samples/partnership.html samples/product_page.html; do
  python3 cli.py extract "$f" -o "output/$(basename "$f").json"
done
```

## JSON Schema

Output conforms to [CLI/schemas/extraction_schema.json](CLI/schemas/extraction_schema.json).

### Top-level structure

| Field | Type | Description |
|-------|------|-------------|
| `document` | object | Source metadata (`source`, `source_type`, optional `title`) |
| `entities` | array | Named entities with stable `id`, `name`, `type` |
| `dates` | array | Dates with normalized `value` and original `raw_text` |
| `relationships` | array | Links between entities via `source_id` / `target_id` |
| `metadata` | object | Extraction metadata (`extracted_at`, `model`, `warnings`) |

### Entity types

`person`, `organization`, `location`, `product`, `event`, `other`

### Source types

`pdf`, `web`, `html`, `text`

### Example output

```json
{
  "document": {
    "source": "samples/meeting_notes.txt",
    "source_type": "text",
    "title": "meeting_notes"
  },
  "entities": [
    {"id": "ent_1", "name": "Sarah Chen", "type": "person"},
    {"id": "ent_2", "name": "Acme Corp", "type": "organization"}
  ],
  "dates": [
    {
      "value": "2024-03-15",
      "raw_text": "March 15, 2024",
      "context": "Meeting date",
      "related_entities": ["ent_1"]
    }
  ],
  "relationships": [
    {
      "source_id": "ent_1",
      "target_id": "ent_2",
      "type": "employed_by",
      "evidence": "Sarah Chen (Product Manager, Acme Corp)"
    }
  ],
  "metadata": {
    "extracted_at": "2024-03-15T12:00:00Z",
    "model": "gpt-5-mini",
    "validation_status": "valid",
    "warnings": []
  }
}
```

## Architecture

```
Document (PDF/URL/HTML/txt)
  → document_loader.py
  → extractor.py (Anthropic tool calling)
      → record_extraction_chunk (optional, long docs)
      → submit_extraction (final payload)
  → schema_validator.py (JSON Schema + Pydantic)
  → JSON output
```

## Validation & Error Handling

| Scenario | Behavior |
|----------|----------|
| Schema validation failure | Retry up to 2 times with specific field errors |
| No tool call (plain text) | Attempt JSON parse from text; retry if invalid |
| Invalid JSON in tool input | Return error to model; retry |
| Empty PDF / scanned doc | Continue with empty arrays + warning |
| URL 404 / timeout | Friendly error message, exit code 1 |
| Max retries exhausted | Write partial JSON with `validation_status: failed` |
| Malformed LLM response | Never crashes; returns structured failure payload |

## Testing

```bash
python3 -m unittest CLI.tests.test_extraction -v
```

Tests cover schema validation, document loading (all formats), malformed LLM responses, and tool-call submission — no live API required.

## Project Structure

```
.
├── cli.py                          # Root launcher
├── CLI/
│   ├── cli.py                      # argparse: qa, extract, validate
│   ├── config.py                   # Model and extraction settings
│   ├── document_loader.py          # PDF, web, HTML, text ingestion
│   ├── extractor.py                # Tool-calling agent loop
│   ├── extraction_tools.py         # Anthropic tool definitions
│   ├── schema_validator.py         # JSON Schema + Pydantic validation
│   ├── schemas.py                  # Pydantic models
│   ├── schemas/extraction_schema.json
│   ├── tests/test_extraction.py
│   ├── repo_downloader.py          # Q&A mode
│   ├── repo_parser.py              # Q&A mode
│   └── cost_tracker.py
├── samples/                        # 6 sample documents
├── scripts/generate_samples.py     # PDF generator
└── requirements.txt
```

## Configuration

Key settings in `CLI/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `MODEL_ID` | `gpt-5-mini` | LLM for Q&A and extraction |
| `EXTRACTION_MAX_OUTPUT_TOKENS` | `4096` | Max tokens for extraction |
| `MAX_DOCUMENT_CHARS` | `80,000` | Document truncation limit |
| `MAX_VALIDATION_RETRIES` | `2` | Retries on validation failure |
| `HTTP_TIMEOUT_SECONDS` | `30` | Web fetch timeout |

## License

Internal / educational use.
