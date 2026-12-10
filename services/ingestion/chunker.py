from dataclasses import dataclass
from typing import List

from parser import ParsedPage


@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    source: str
    page_number: int
    section: str
    chunk_index: int
    file_hash: str
    text: str


def chunk_pages(
    pages: List[ParsedPage],
    chunk_size_tokens: int = 512,
    overlap_ratio: float = 0.10,
) -> List[TextChunk]:
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be positive")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError("overlap_ratio must be in [0.0, 1.0)")

    overlap_tokens = int(chunk_size_tokens * overlap_ratio)
    step = max(1, chunk_size_tokens - overlap_tokens)
    chunks: List[TextChunk] = []
    global_idx = 0

    for page in pages:
        words = page.text.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            end = min(start + chunk_size_tokens, len(words))
            chunk_text = " ".join(words[start:end])
            chunk_id = f"{page.file_hash[:12]}_{page.page_number}_{global_idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=page.doc_id,
                    source=page.source,
                    page_number=page.page_number,
                    section=page.section,
                    chunk_index=global_idx,
                    file_hash=page.file_hash,
                    text=chunk_text,
                )
            )
            global_idx += 1
            if end == len(words):
                break
            start += step

    return chunks
