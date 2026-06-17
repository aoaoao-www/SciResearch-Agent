"""Download CV/OD papers from arXiv into eval/corpus/.

Fetches 14 classic/recent computer-vision & object-detection papers to expand
the corpus from the 6 remote-sensing papers to 20 total.  Run after download:

    uv run sciresearch ingest
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

# (arxiv_id, output_filename)  filename stem → doc_id after slug()
PAPERS = [
    # --- foundational end-to-end detectors ---
    ("2005.12872", "detr.pdf"),               # DETR: End-to-End OD with Transformers
    ("2010.04159", "deformable_detr.pdf"),     # Deformable DETR: deformable attention
    ("2203.03605", "dino_det.pdf"),            # DINO: DETR with Denoising Anchor Boxes
    ("2304.08069", "rt_detr.pdf"),             # RT-DETR: DETRs Beat YOLOs on Real-time OD
    # --- open-vocabulary detection ---
    ("2112.03857", "glip.pdf"),               # GLIP: Grounded Language-Image Pre-Training
    ("2205.06230", "owl_vit.pdf"),             # OWL-ViT: Open-Vocabulary OD with ViT
    ("2201.02605", "detic.pdf"),              # DETIC: Detecting 20k Classes
    ("2401.17270", "yolo_world.pdf"),          # YOLO-World: Real-Time Open-Vocabulary OD
    # --- architecture / backbone ---
    ("2203.16527", "vitdet.pdf"),             # ViTDet: Plain ViT Backbone for OD
    ("2112.01527", "mask2former.pdf"),         # Mask2Former: Unified Segmentation
    # --- vision-language region understanding ---
    ("2304.02643", "sam.pdf"),                # SAM: Segment Anything
    ("2112.09106", "regionclip.pdf"),          # RegionCLIP: Region-based Language-Image Pretraining
    # --- improved training / proposals ---
    ("2211.12860", "co_detr.pdf"),            # Co-DETR: Collaborative Hybrid Assignments Training
    ("2011.12450", "sparse_rcnn.pdf"),         # Sparse R-CNN: End-to-End OD with Learnable Proposals
]

CORPUS_DIR = Path(__file__).resolve().parent.parent / "eval" / "corpus"


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    ok, skip, fail = 0, 0, 0
    for arxiv_id, name in PAPERS:
        dest = CORPUS_DIR / name
        if dest.exists():
            print(f"  skip  {name} (exists, {dest.stat().st_size // 1024} KB)")
            skip += 1
            continue
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        print(f"  fetch {arxiv_id} -> {name} ...", end=" ", flush=True)
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "sciresearch-agent/0.1 (research)"}
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            dest.write_bytes(data)
            print(f"{len(data) // 1024} KB")
            ok += 1
            time.sleep(3)  # polite rate-limit for arXiv
        except Exception as e:
            print(f"FAILED: {e}")
            fail += 1

    print(f"\nDone. downloaded={ok} skipped={skip} failed={fail}")
    if ok + skip > 0:
        print("Next step:  uv run sciresearch ingest")


if __name__ == "__main__":
    main()
