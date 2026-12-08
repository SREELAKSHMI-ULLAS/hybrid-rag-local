from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import fitz


@dataclass
class PageText:
    source: str
    page: int  # 1-based PDF page number
    text: str


def extract_pdf_pages(files: Iterable[tuple[str, bytes]]) -> list[PageText]:
    """Extract text page-by-page from uploaded PDF byte streams."""
    pages: list[PageText] = []
    for filename, file_bytes in files:
        try:
            with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
                for page_index, page in enumerate(pdf, start=1):
                    text = page.get_text("text").strip()
                    if text:
                        pages.append(PageText(filename, page_index, text))
        except Exception as exc:
            raise ValueError(f"Could not read '{filename}': {exc}") from exc
    return pages
