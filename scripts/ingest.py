"""Build the corpus index. Thin wrapper around sciresearch.infra.indexer.

Usage:
    uv run python scripts/ingest.py [path/to/config.yaml]
"""

from __future__ import annotations

import asyncio
import sys

from sciresearch.config import get_config
from sciresearch.infra.indexer import ingest_to_disk


def main() -> None:
    config = sys.argv[1] if len(sys.argv) > 1 else None
    cfg = get_config(config)
    store, n = asyncio.run(ingest_to_disk(cfg))
    print(f"Indexed {n} chunks across {len(store.doc_ids())} documents: {', '.join(store.doc_ids())}")


if __name__ == "__main__":
    main()
