"""Ingest pipeline: corpus files -> parsed pages -> token chunks -> embeddings -> index.

Kept in the package (not just scripts/) so it is importable and testable.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from sciresearch.config import Config
from sciresearch.infra.embeddings import Embedder
from sciresearch.infra.pdf import parse_document, slug
from sciresearch.infra.tokens import chunk_by_tokens, count_tokens
from sciresearch.infra.vectorstore import VectorStore
from sciresearch.schemas.retrieval import StoredChunk

_CORPUS_SUFFIXES = {".pdf", ".txt", ".md"}

# (title, pages[(page_no, text)], outline[{level,heading,page}], figures[{fig_id,kind,page,caption,image_path}])
ParsedRich = tuple[str, list[tuple[int, str]], list[dict[str, Any]], list[dict[str, Any]]]


def discover_corpus(corpus_dir: Path) -> list[Path]:
    if not corpus_dir.exists():
        return []
    return sorted(p for p in corpus_dir.iterdir() if p.suffix.lower() in _CORPUS_SUFFIXES)


def _heading_token_offsets(text: str) -> list[tuple[int, str]]:
    """Token offsets of inline section headings within a page's markdown.

    MinerU emits headings as ``#``-prefixed lines inside the page text. We return
    ``[(token_offset, heading_text), ...]`` so a chunk's section can be resolved by where the
    chunk STARTS in token space (matching ``chunk_by_tokens``), not just which page it's on —
    that's what makes the section accurate on pages that span several sections. PyMuPDF pages
    have no ``#`` headings, so this is empty there (section stays "")."""
    heads: list[tuple[int, str]] = []
    char_offset = 0
    for line in text.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            if heading:
                heads.append((count_tokens(text[:char_offset]), heading))
        char_offset += len(line) + 1  # +1 for the consumed "\n"
    return heads


def _parse_doc(cfg: Config, path: Path) -> ParsedRich:
    """Parse one corpus file. MinerU (layout-aware: outline + tables + figures) for PDFs when
    ``parser: mineru``; otherwise PyMuPDF / plain text (no outline/figures)."""
    if cfg.retrieval.parser == "mineru" and path.suffix.lower() == ".pdf":
        try:
            from sciresearch.infra.mineru import parse_pdf_mineru

            out_root = cfg.abs_path(cfg.retrieval.mineru_cache_dir)
            mdoc = parse_pdf_mineru(
                path, out_root, backend=cfg.retrieval.mineru_backend, lang=cfg.retrieval.mineru_lang
            )
            figures = [
                {"fig_id": f.fig_id, "kind": f.kind, "page": f.page,
                 "caption": f.caption, "image_path": f.image_path}
                for f in mdoc.figures
            ]
            return mdoc.title, mdoc.pages, mdoc.outline, figures
        except Exception as e:  # one bad PDF must not abort the whole ingest
            print(f"[ingest] MinerU failed on {path.name} ({type(e).__name__}: {e}); "
                  "falling back to PyMuPDF for this file.")

    title, pages = parse_document(path)
    return title, pages, [], []


async def build_index(cfg: Config, files: list[Path] | None = None) -> VectorStore:
    """Parse + chunk + embed + index the corpus. Returns the populated store."""
    corpus_dir = cfg.abs_path(cfg.retrieval.corpus_dir)
    paths = files if files is not None else discover_corpus(corpus_dir)
    if not paths:
        raise FileNotFoundError(
            f"No corpus files (.pdf/.txt/.md) found in {corpus_dir}. "
            "Add some papers and re-run."
        )

    embedder = Embedder(cfg.embedding, cfg.abs_path(cfg.embedding.cache_dir))
    store = VectorStore(dim=cfg.embedding.dim)

    seen: dict[str, int] = {}
    for path in paths:
        # MinerU parsing is a blocking subprocess (cached) — run it off the event loop.
        title, pages, outline, figures = await asyncio.to_thread(_parse_doc, cfg, path)
        doc_id = slug(path.stem)
        if doc_id in seen:  # disambiguate duplicate stems
            seen[doc_id] += 1
            doc_id = f"{doc_id}_{seen[doc_id]}"
        else:
            seen[doc_id] = 0

        page_text: dict[int, str] = {p: t for p, t in pages}
        store.set_document(doc_id, title, page_text, outline=outline, figures=figures)

        chunks: list[StoredChunk] = []
        embed_texts: list[str] = []  # contextualized text we embed; StoredChunk.text stays clean
        overlap = max(0, min(cfg.retrieval.chunk_overlap, cfg.retrieval.chunk_tokens - 1))
        step = cfg.retrieval.chunk_tokens - overlap  # token stride between chunk windows
        current_section = ""  # running section; carries across pages until a new heading appears
        for page_no, text in pages:
            pieces = chunk_by_tokens(text, cfg.retrieval.chunk_tokens, cfg.retrieval.chunk_overlap)
            heads = _heading_token_offsets(text)
            page_start_section = current_section
            for ci, piece in enumerate(pieces):
                start_tok = ci * step  # token offset where this chunk window starts
                section = page_start_section
                for tok_off, h in heads:  # most recent heading at/before the chunk's start
                    if tok_off <= start_tok:
                        section = h
                    else:
                        break
                chunks.append(
                    StoredChunk(
                        chunk_id=f"{doc_id}::p{page_no}::c{ci}",
                        doc_id=doc_id,
                        title=title,
                        page=page_no,
                        text=piece,
                        section=section,
                    )
                )
                # Contextual retrieval: prepend doc title + section so a bare chunk
                # ("we reach 53.2 AP") carries which paper/section it belongs to.
                context = f"{title} › {section}" if section else title
                embed_texts.append(f"{context}\n\n{piece}" if cfg.retrieval.contextual_chunks else piece)
            if heads:
                current_section = heads[-1][1]  # last heading on the page carries to the next

        if chunks:
            vectors = await embedder.embed(embed_texts)
            store.add(chunks, vectors)

    store.build_keyword_index()
    return store


async def ingest_to_disk(cfg: Config, files: list[Path] | None = None) -> tuple[VectorStore, int]:
    store = await build_index(cfg, files)
    index_dir = cfg.abs_path(cfg.retrieval.index_dir)
    store.save(index_dir)
    return store, len(store.chunks)
