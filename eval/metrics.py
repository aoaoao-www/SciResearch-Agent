"""Programmatic evaluation metrics: citation precision/recall and confidence calibration.

Citation P/R is computed at the document level (stable across re-chunking, unlike chunk_ids).
Calibration buckets predicted confidence against actual correctness to show whether the
confidence number means anything (§8, §10)."""

from __future__ import annotations


def citation_precision_recall(
    cited_doc_ids: set[str], expected_doc_ids: set[str]
) -> tuple[float | None, float | None]:
    """Doc-level precision/recall. Returns (None, None) when there is no expected evidence
    (insufficient-evidence questions), where citation P/R is not meaningful."""
    if not expected_doc_ids:
        return None, None
    intersection = cited_doc_ids & expected_doc_ids
    precision = len(intersection) / len(cited_doc_ids) if cited_doc_ids else 0.0
    recall = len(intersection) / len(expected_doc_ids)
    return precision, recall


def mean(xs: list[float | None]) -> float:
    vals = [x for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else 0.0


def calibration_curve(
    pairs: list[tuple[float, float]], n_bins: int = 5
) -> list[dict[str, float]]:
    """Bucket (confidence, correctness in {0,1}) pairs into bins; return per-bin avg conf vs
    avg accuracy. A well-calibrated system has avg_confidence ≈ accuracy in each bin."""
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for conf, correct in pairs:
        idx = min(n_bins - 1, int(conf * n_bins))
        bins[idx].append((conf, correct))
    out: list[dict[str, float]] = []
    for i, b in enumerate(bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        if not b:
            out.append({"bin_lo": lo, "bin_hi": hi, "n": 0, "avg_confidence": 0.0, "accuracy": 0.0})
        else:
            out.append(
                {
                    "bin_lo": lo,
                    "bin_hi": hi,
                    "n": len(b),
                    "avg_confidence": round(sum(c for c, _ in b) / len(b), 4),
                    "accuracy": round(sum(a for _, a in b) / len(b), 4),
                }
            )
    return out
