"""read_document — open a paper and read fuller content, by page or by section.

Two modes, distinguished by whether you target something:
* TARGETED — pass ``pages`` (e.g. '4-6') or ``section`` ('Method'): returns those whole pages,
  in reading order, up to a token budget. You usually already know the page from a search hit
  (each hit shows ``p{n}``), so prefer this.
* OVERVIEW — omit both: a SHORT doc returns in full; a LONG doc returns a cheap OUTLINE
  (section headings + pages + figure/table list) so you can then read the right pages.

With the MinerU parser the outline is real section structure and pages are correct reading order
(no 2-column garble); with PyMuPDF the outline is synthesized from each page's first line.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from sciresearch.infra.tokens import count_tokens
from sciresearch.tools.base import Tool, ToolContext, ToolResult, error_result

_MAX_OBS_TOKENS = 3500


def _parse_pages(spec: str | int | None) -> list[int] | None:
    if spec is None:
        return None
    if isinstance(spec, int):  # the model often passes a bare integer page
        return [spec]
    spec = spec.strip()
    if not spec:
        return None
    pages: set[int] = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            pages.update(range(int(a), int(b) + 1))
        else:
            pages.add(int(part))
    return sorted(pages)


def _section_to_pages(outline: list[dict[str, Any]], section: str, all_pages: list[int]) -> list[int]:
    """Pages spanned by the first heading matching `section` (until the next same/higher heading)."""
    sl = section.lower()
    idx = next((i for i, o in enumerate(outline) if sl in str(o["heading"]).lower()), None)
    if idx is None:
        return []
    start, lvl = outline[idx]["page"], outline[idx]["level"]
    end = next((o["page"] for o in outline[idx + 1 :] if o["level"] <= lvl), None)
    hi = (end if end is not None else max(all_pages)) if all_pages else start
    return [p for p in all_pages if start <= p <= hi]


class ReadDocArgs(BaseModel):
    doc_id: str = Field(description="The doc_id of the paper to open (from search results).")
    pages: str | int | None = Field(
        default=None,
        description="Target pages: an integer (e.g. 7) or a string ('3', '3-5', '2,4,6'). "
        "Prefer the page(s) you saw in search hits.",
    )
    section: str | None = Field(
        default=None, description="Target a section by heading text, e.g. 'Method' or 'Experiments'."
    )


class ReadDocumentTool(Tool):
    name = "read_document"
    description = (
        "Open a document by doc_id and read fuller content. TARGET what you need: pass `pages` "
        "(you already know the page from each search hit's p{n}) or `section` (e.g. 'Method'). "
        "Omit both for an OVERVIEW: a short doc returns in full, a long one returns an outline "
        "(sections + pages + figures) so you can then read the right pages. Each page lists its "
        "chunk_ids for citing."
    )
    args_model = ReadDocArgs

    async def run(self, args: ReadDocArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        full = ctx.store.get_document(args.doc_id, None)
        if full is None:
            return error_result(
                "DocNotFound",
                f"no document with doc_id '{args.doc_id}'",
                f"available doc_ids: {', '.join(ctx.store.doc_ids()[:30])}",
            )
        title = full["title"]
        sections = full["sections"]  # [{page, text}] all pages, reading order
        all_pages = [s["page"] for s in sections]
        outline = ctx.store.get_outline(args.doc_id)
        figures = ctx.store.get_figures(args.doc_id)
        page_text = {s["page"]: s["text"] for s in sections}

        # --- resolve target -------------------------------------------------
        try:
            want = _parse_pages(args.pages)
        except ValueError:
            return error_result("BadPageSpec", f"could not parse pages={args.pages!r}", "use '3', '3-5', or '2,4,6'")

        if args.section:
            if not outline:
                return error_result(
                    "NoSectionInfo",
                    f"'{args.doc_id}' has no section metadata (parser=pymupdf)",
                    "use `pages` instead, or omit both for an overview",
                )
            want = _section_to_pages(outline, args.section, all_pages)
            if not want:
                names = ", ".join(dict.fromkeys(str(o["heading"]) for o in outline if o["level"] <= 2))[:300]
                return error_result("SectionNotFound", f"no section matching {args.section!r}", f"sections: {names}")

        # --- OVERVIEW (no target) ------------------------------------------
        if want is None:
            total_tokens = sum(count_tokens(t) for t in page_text.values())
            if total_tokens <= _MAX_OBS_TOKENS:
                want = all_pages  # short doc: just return it all
            else:
                return ToolResult(
                    ok=True,
                    observation=self._render_outline(args.doc_id, title, sections, outline, figures),
                    summary=f"outline {args.doc_id} ({len(all_pages)} pp)",
                    data={"outline": outline, "figures": [f["fig_id"] for f in figures]},
                )

        # --- TARGETED read: whole pages up to the token budget --------------
        selected = [p for p in want if p in page_text]
        if not selected:
            return error_result(
                "NoSuchPages", f"'{args.doc_id}' has no pages matching {args.pages or args.section!r}",
                f"valid pages: 1-{max(all_pages) if all_pages else 0}",
            )

        out: list[str] = [f"Document '{args.doc_id}' — {title}"]
        used = count_tokens(out[0])
        rendered: list[int] = []
        cited: list[str] = []
        for page in selected:
            chunk_ids = ctx.store.chunk_ids_on(args.doc_id, page)
            body = page_text[page]
            block = f"\n--- page {page} (chunk_ids: {', '.join(chunk_ids) or 'none'}) ---\n{body}"
            btoks = count_tokens(block)
            if rendered and used + btoks > _MAX_OBS_TOKENS:  # always emit at least one page
                break
            out.append(block)
            used += btoks
            rendered.append(page)
            cited.extend(chunk_ids)

        ctx.state.note_chunks(cited)
        remaining = [p for p in selected if p not in rendered]
        if remaining:
            out.append(f"\n[budget reached — returned pages {rendered}; request {remaining} separately]")
        summary = f"read {args.doc_id} pages={rendered}" + (f" (section={args.section})" if args.section else "")
        return ToolResult(ok=True, observation="".join(out), summary=summary, data={"pages": rendered})

    @staticmethod
    def _render_outline(
        doc_id: str, title: str, sections: list[dict[str, Any]],
        outline: list[dict[str, Any]], figures: list[dict[str, Any]],
    ) -> str:
        n_pages = len(sections)
        lines = [
            f"Document '{doc_id}' — {title} ({n_pages} pages, {len(figures)} figures/tables).",
            "OUTLINE — read in full with read_document(pages='N-M') or section='<heading>':",
        ]
        if outline:
            for o in outline:
                lines.append(f"  p{o['page']:<3} {'#' * min(int(o['level']), 4)} {str(o['heading'])[:90]}")
        else:  # PyMuPDF: synthesize from each page's first line
            for s in sections:
                first = next((ln for ln in s["text"].splitlines() if ln.strip()), "")
                lines.append(f"  p{s['page']:<3} {first[:80]}")
        if figures:
            lines.append("Figures/tables: " + " ".join(f"{f['fig_id']}(p{f['page']})" for f in figures[:40]))
        return "\n".join(lines)
