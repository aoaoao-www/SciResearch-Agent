"""MinerU layout-aware PDF parsing (optional, heavy: needs the ``mineru`` install).

We shell out to the MinerU CLI (its Python API is unstable across versions) and parse the
``*_content_list.json`` it emits — a reading-order list of typed blocks (text/title/table/
image/chart/equation) with 0-based ``page_idx``. From that we build, per document:

* ``pages``   — per-page markdown in CORRECT reading order (fixes 2-column garble), with tables
                (as HTML), equations (LaTeX), and figure/table placeholders inlined.
* ``outline`` — section headings (from ``text_level``) → a real table of contents.
* ``figures`` — extracted figure/table/chart images + captions + page, for the vision tool.

Outputs are cached under ``out_root/<stem>/auto/`` and reused if present (re-ingest is free).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_CAPTION_KEY = {"image": "image_caption", "table": "table_caption", "chart": "chart_caption"}
_KIND = {"image": "figure", "table": "table", "chart": "chart"}
_PREFIX = {"figure": "fig", "table": "tab", "chart": "chart"}
_TABLE_BODY_CAP = 1500


@dataclass
class Figure:
    fig_id: str  # "fig1" | "tab1" | "chart1"
    kind: str  # figure | table | chart
    page: int  # 1-based
    caption: str
    image_path: str  # absolute path to the extracted image


@dataclass
class MineruDoc:
    title: str
    pages: list[tuple[int, str]]  # (page_no 1-based, markdown text) in reading order
    outline: list[dict] = field(default_factory=list)  # [{level, heading, page}]
    figures: list[Figure] = field(default_factory=list)


def _mineru_exe() -> str:
    exe = Path(sys.executable).parent / ("mineru.exe" if os.name == "nt" else "mineru")
    return str(exe) if exe.exists() else "mineru"


def _run_cli(pdf_path: Path, out_root: Path, backend: str, lang: str, method: str) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        _mineru_exe(), "-p", str(pdf_path), "-o", str(out_root),
        "-b", backend, "-m", method, "-l", lang,
    ]
    env = {**os.environ, "MINERU_MODEL_SOURCE": os.environ.get("MINERU_MODEL_SOURCE", "modelscope")}
    subprocess.run(cmd, env=env, check=True, capture_output=True, text=True, timeout=3600)


def _join_caption(block: dict, btype: str) -> str:
    caps = block.get(_CAPTION_KEY.get(btype, ""), []) or []
    return " ".join(c.strip() for c in caps if isinstance(c, str) and c.strip()).strip()


def _build(stem: str, auto_dir: Path, blocks: list[dict]) -> MineruDoc:
    title = stem
    page_parts: dict[int, list[str]] = defaultdict(list)
    outline: list[dict] = []
    figures: list[Figure] = []
    counters = {"figure": 0, "table": 0, "chart": 0}

    for b in blocks:
        btype = b.get("type")
        page = int(b.get("page_idx", 0)) + 1

        if btype == "text":
            text = (b.get("text") or "").strip()
            if not text:
                continue
            lvl = b.get("text_level")
            if lvl:
                lvl = int(lvl)
                outline.append({"level": lvl, "heading": text, "page": page})
                if lvl == 1 and title == stem:
                    title = text  # first level-1 heading == the paper title
                page_parts[page].append("#" * min(lvl, 4) + " " + text)
            else:
                page_parts[page].append(text)

        elif btype == "list":
            items = [str(it).strip() for it in (b.get("list_items") or []) if it]
            if items:
                page_parts[page].append("\n".join(f"- {it}" for it in items))

        elif btype == "equation":
            eq = (b.get("text") or "").strip()
            if eq:
                page_parts[page].append(eq)

        elif btype in _KIND:
            kind = _KIND[btype]
            counters[kind] += 1
            fid = _PREFIX[kind] + str(counters[kind])
            cap = _join_caption(b, btype)
            img = b.get("img_path")
            if img:
                figures.append(Figure(fid, kind, page, cap, str((auto_dir / img).resolve())))
            if btype == "table":
                body = (b.get("table_body") or "")[:_TABLE_BODY_CAP]
                page_parts[page].append(f"[{fid}] Table. {cap}\n{body}".strip())
            else:
                page_parts[page].append(f"[{fid}] {kind.capitalize()}. {cap}".strip())

        elif btype in ("page_footnote", "aside_text"):
            text = (b.get("text") or "").strip()
            if text:
                page_parts[page].append(text)

    pages = [(p, "\n\n".join(parts)) for p, parts in sorted(page_parts.items()) if parts]
    return MineruDoc(title=title, pages=pages, outline=outline, figures=figures)


def parse_pdf_mineru(
    pdf_path: Path,
    out_root: Path,
    backend: str = "pipeline",
    lang: str = "en",
    method: str = "auto",
) -> MineruDoc:
    """Parse a PDF with MinerU (cached). Returns structured pages/outline/figures."""
    stem = pdf_path.stem
    auto_dir = out_root / stem / "auto"
    content_list = auto_dir / f"{stem}_content_list.json"
    if not content_list.exists():
        _run_cli(pdf_path, out_root, backend, lang, method)
    if not content_list.exists():
        raise RuntimeError(f"MinerU produced no content_list at {content_list}")
    blocks = json.loads(content_list.read_text(encoding="utf-8"))
    return _build(stem, auto_dir, blocks)
