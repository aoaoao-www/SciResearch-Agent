"""Document parsing via PyMuPDF. Returns clean per-page text.

Supports PDF (``fitz``) plus plain ``.txt``/``.md`` (handy for tests and for adding
text corpora without PDFs). Chunking is done downstream at the token level.
"""

from __future__ import annotations

import re
from pathlib import Path

import fitz  # PyMuPDF

ParsedDoc = tuple[str, list[tuple[int, str]]]  # (title, [(page_no, text), ...])

_WS_RE = re.compile(r"[ \t]+")
_MULTINL_RE = re.compile(r"\n{3,}")


def _clean(text: str) -> str:
    text = _WS_RE.sub(" ", text)
    text = _MULTINL_RE.sub("\n\n", text)
    return text.strip()


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "doc"


def parse_document(path: Path) -> ParsedDoc:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        text = _clean(path.read_text(encoding="utf-8", errors="ignore"))
        title = text.splitlines()[0][:120] if text else path.stem
        return title, [(1, text)]

    if suffix != ".pdf":
        raise ValueError(f"unsupported document type: {path.suffix}")

    doc = fitz.open(path)
    try:
        meta_title = (doc.metadata or {}).get("title") or ""
        title = meta_title.strip() or path.stem
        pages: list[tuple[int, str]] = []
        for i in range(doc.page_count):
            page = doc.load_page(i)
            text = _clean(page.get_text("text"))
            if text:
                pages.append((i + 1, text))
        return title, pages
    finally:
        doc.close()
