import sys
from pathlib import Path

import pytest

INGESTION_DIR = Path(__file__).resolve().parents[2] / "services" / "ingestion"
sys.path.insert(0, str(INGESTION_DIR))

from chunker import chunk_pages  # noqa: E402
from parser import InvalidPDFError, parse_pdf_bytes  # noqa: E402

POLICIES_DIR = Path(__file__).resolve().parents[2] / "datasets" / "policies"


def test_parse_real_domestic_travel_policy_pdf():
    pdf_path = POLICIES_DIR / "Domestic-Air-Travel-Policy-Wording.pdf"
    assert pdf_path.exists(), f"Missing dataset PDF: {pdf_path}"
    pages = parse_pdf_bytes(pdf_path.read_bytes(), pdf_path.name)
    assert len(pages) > 0
    assert pages[0].doc_id == "Domestic-Air-Travel-Policy-Wording"
    assert pages[0].page_number == 1
    assert len(pages[0].file_hash) == 64
    assert len(pages[0].text) > 50


def test_parse_invalid_pdf_raises():
    with pytest.raises(InvalidPDFError):
        parse_pdf_bytes(b"not a pdf file at all", "fake.pdf")


def test_chunk_pages_overlap_and_metadata():
    pdf_path = POLICIES_DIR / "Domestic-Air-Travel-Policy-Wording.pdf"
    pages = parse_pdf_bytes(pdf_path.read_bytes(), pdf_path.name)[:2]
    chunks_no_overlap = chunk_pages(pages, chunk_size_tokens=256, overlap_ratio=0.0)
    chunks_with_overlap = chunk_pages(pages, chunk_size_tokens=256, overlap_ratio=0.20)
    assert len(chunks_with_overlap) >= len(chunks_no_overlap)
    for c in chunks_with_overlap:
        assert c.doc_id == "Domestic-Air-Travel-Policy-Wording"
        assert c.page_number in (1, 2)
        assert c.text
