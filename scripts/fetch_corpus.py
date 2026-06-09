"""Optional: fetch real arXiv PDFs into eval/corpus/ for a "real paper" corpus (§14).

The repo ships a small curated text corpus so the eval is reproducible offline. This script
is for when you want the agent to read full real PDFs instead. It downloads a fixed list of
classic papers by arXiv id. Re-run `uv run sciresearch ingest` afterwards.

    uv run python scripts/fetch_corpus.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

# (arxiv_id, output_filename). Filenames become doc_id slugs after ingest.
PAPERS = [
    ("1706.03762", "transformer_attention.pdf"),  # Attention Is All You Need
    ("1810.04805", "bert.pdf"),  # BERT
    ("2005.14165", "gpt3.pdf"),  # GPT-3
    ("2005.11401", "rag.pdf"),  # RAG
    ("2106.09685", "lora.pdf"),  # LoRA
    ("2312.00752", "mamba.pdf"),  # Mamba
    ("1512.03385", "resnet.pdf"),  # ResNet
    ("1412.6980", "adam.pdf"),  # Adam
    # --- expanded set (P3) ---
    ("1301.3781", "word2vec.pdf"),  # Word2Vec
    ("1409.3215", "seq2seq.pdf"),  # Sequence to Sequence Learning
    ("1406.2661", "gan.pdf"),  # Generative Adversarial Nets
    ("1312.6114", "vae.pdf"),  # Auto-Encoding Variational Bayes (VAE)
    ("1502.03167", "batchnorm.pdf"),  # Batch Normalization
    ("2010.11929", "vit.pdf"),  # Vision Transformer (ViT)
    ("1910.10683", "t5.pdf"),  # T5
    ("2203.15556", "chinchilla.pdf"),  # Chinchilla (compute-optimal LLMs)
]

CORPUS_DIR = Path(__file__).resolve().parent.parent / "eval" / "corpus"


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for arxiv_id, name in PAPERS:
        dest = CORPUS_DIR / name
        if dest.exists():
            print(f"skip {name} (exists)")
            continue
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        print(f"downloading {arxiv_id} -> {name}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sciresearch-agent/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())
        except Exception as e:
            print(f"  failed: {e}")
    print(f"Done. PDFs in {CORPUS_DIR}. Now run: uv run sciresearch ingest")


if __name__ == "__main__":
    main()
