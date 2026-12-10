import hashlib
import re
from dataclasses import dataclass
from typing import List

import fitz  # PyMuPDF


@dataclass
class ParsedPage:
    doc_id: str
    source: str
    page_number: int
    section: str
    text: str
    file_hash: str


class InvalidPDFError(Exception):
    """Raised when an uploaded file is not a valid or readable PDF."""


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_text(raw: str) -> str:
    # Normalize line breaks and collapse excessive whitespace
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_section(text: str, default: str = "General") -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) <= 80 and (
            stripped.isupper()
            or re.match(r"^(SECTION|PART|ARTICLE|CLAUSE)\s+[A-Z0-9]+", stripped, re.IGNORECASE)
        ):
            return stripped
    return default


def parse_pdf_bytes(data: bytes, filename: str) -> List[ParsedPage]:
    if not data or not data.startswith(b"%PDF"):
        raise InvalidPDFError(f"File '{filename}' is not a valid PDF header.")

    file_hash = compute_sha256(data)
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "_", filename.rsplit(".", 1)[0])

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError(f"Failed to open PDF '{filename}': {exc}") from exc

    pages: List[ParsedPage] = []
    current_section = "General"
    try:
        if doc.page_count == 0:
            raise InvalidPDFError(f"PDF '{filename}' contains 0 pages.")
        for idx in range(doc.page_count):
            raw_text = doc.load_page(idx).get_text("text") or ""
            cleaned = clean_text(raw_text)
            if not cleaned:
                continue
            current_section = detect_section(cleaned, default=current_section)
            pages.append(
                ParsedPage(
                    doc_id=doc_id,
                    source=filename,
                    page_number=idx + 1,
                    section=current_section,
                    text=cleaned,
                    file_hash=file_hash,
                )
            )
    finally:
        doc.close()

    if not pages:
        raise InvalidPDFError(f"PDF '{filename}' yielded no extractable text.")
    return pages
