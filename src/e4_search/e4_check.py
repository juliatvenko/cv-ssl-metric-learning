"""E4 check: how many of the exact top-10 results are the query itself or a noisy copy of the query.

  python -m src.e4_search.e4_check --ckpt checkpoints/metric/<best run>.pt

Uses the same catalog as e4_ann.py (200,000 vectors, noise 0.5, seed 0). Writes logs/e4_check.json.
"""
import argparse
import json

import torch   # noqa: F401  (before faiss, so both use torch's OpenMP library)
import faiss
import numpy as np

from src.core.common import LOG_DIR, CachedImages, embed, eval_tf, load_backbone, load_index_and_splits
from src.e4_search.e4_ann import make_synthetic_catalog
from src.core.retrieval_eval import l2_normalize

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    args = p.parse_args()
    cub, splits = load_index_and_splits()
    emb, _ = embed(load_backbone(args.ckpt), CachedImages(np.arange(len(cub["labels"])), cub["labels"], eval_tf))
    catalog, source = make_synthetic_catalog(emb, 200_000, 0.5, seed=0)
    flat = faiss.IndexFlatIP(catalog.shape[1])
    flat.add(catalog)
    ids = flat.search(l2_normalize(emb[splits["test"]]), 10)[1]
    share = float((source[ids] == splits["test"][:, None]).mean())
    out = {"checkpoint": args.ckpt, "own_copies_in_exact_top10": share}
    (LOG_DIR / "e4_check.json").write_text(json.dumps(out, indent=2))
    print(out)
