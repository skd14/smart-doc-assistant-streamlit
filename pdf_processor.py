from io import BytesIO
from typing import TypedDict

from PyPDF2 import PdfReader


class Chunk(TypedDict):
    text: str
    page_number: int
    chunk_index: int


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def _extract_words_with_pages(pdf_bytes: bytes) -> list[tuple[str, int]]:
    reader = PdfReader(BytesIO(pdf_bytes))
    words_with_pages: list[tuple[str, int]] = []

    for page_index, page in enumerate(reader.pages):
        page_number = page_index + 1
        text = page.extract_text() or ""
        for word in text.split():
            words_with_pages.append((word, page_number))

    return words_with_pages


def _build_chunks(words_with_pages: list[tuple[str, int]]) -> list[Chunk]:
    if not words_with_pages:
        return []

    chunks: list[Chunk] = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunk_index = 0
    start = 0

    while start < len(words_with_pages):
        end = min(start + CHUNK_SIZE, len(words_with_pages))
        segment = words_with_pages[start:end]
        chunk_text = " ".join(word for word, _ in segment)
        page_number = segment[0][1]

        chunks.append(
            {
                "text": chunk_text,
                "page_number": page_number,
                "chunk_index": chunk_index,
            }
        )

        chunk_index += 1
        if end >= len(words_with_pages):
            break
        start += step

    return chunks


def process_pdf(pdf_bytes: bytes) -> tuple[int, list[Chunk]]:
    reader = PdfReader(BytesIO(pdf_bytes))
    page_count = len(reader.pages)
    words_with_pages = _extract_words_with_pages(pdf_bytes)
    chunks = _build_chunks(words_with_pages)
    return page_count, chunks
