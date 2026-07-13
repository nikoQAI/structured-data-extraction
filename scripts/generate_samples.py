#!/usr/bin/env python3
"""Generate sample PDF documents for structured extraction testing."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def _write_pdf(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=letter)
    width, height = letter
    y = height - 72
    for line in lines:
        if y < 72:
            c.showPage()
            y = height - 72
        c.drawString(72, y, line[:100])
        y -= 16
    c.save()


def generate_invoice_pdf() -> None:
    lines = [
        "INVOICE",
        "Invoice #: INV-2024-0847",
        "Date: April 5, 2024",
        "Due Date: May 5, 2024",
        "",
        "Bill From: Acme Corp",
        "123 Market Street, San Francisco, CA",
        "",
        "Bill To: Horizon Health Systems",
        "Contact: Dr. Elena Vasquez, Procurement Director",
        "",
        "Line Items:",
        "Nova Analytics Platform - Enterprise License    $48,000.00",
        "Premium Support (12 months)                   $6,000.00",
        "",
        "Total Due: $54,000.00",
        "",
        "Prepared by: Sarah Chen, Account Executive",
        "Payment terms: Net 30. Contract ref: CNT-2024-0192 signed March 28, 2024.",
    ]
    _write_pdf(SAMPLES_DIR / "invoice.pdf", lines)


def generate_press_release_pdf() -> None:
    lines = [
        "FOR IMMEDIATE RELEASE",
        "",
        "Acme Corp Launches Nova Analytics Platform at Austin Summit",
        "",
        "Austin, Texas — January 10, 2024",
        "",
        "Acme Corp today announced the launch of Nova Analytics Platform,",
        "an enterprise analytics product for healthcare and finance.",
        "",
        "Sarah Chen, CEO of Acme Corp, unveiled the platform alongside",
        "James Okafor, Engineering Lead, during the opening keynote.",
        "",
        "Early access partner Horizon Health Systems will begin pilot",
        "deployment on February 1, 2024.",
        "",
        "Media contact: press@acmecorp.example",
        "About Acme Corp: Enterprise software since 2010.",
    ]
    _write_pdf(SAMPLES_DIR / "press_release.pdf", lines)


def main() -> None:
    generate_invoice_pdf()
    generate_press_release_pdf()
    print(f"Generated PDFs in {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
