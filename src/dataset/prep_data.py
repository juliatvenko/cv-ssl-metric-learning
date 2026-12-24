"""Download CUB-200-2011 (about 1.1 GB) into ./data and build the 256 px image cache (about 2.3 GB).

Run once:  python -m src.dataset.prep_data
"""
import time

import numpy as np

from src.core.common import CACHE_SIZE, CUB_DIR, DATA_ROOT, cache_path, load_index_and_splits
from src.core.retrieval_eval import download_cub, load_cub_images

t0 = time.time()
download_cub(DATA_ROOT)
print(f"data in {CUB_DIR} ({time.time() - t0:.0f} s)", flush=True)

cub, splits = load_index_and_splits()
if not cache_path().exists():
    print("building image cache (decodes all 11,788 JPEGs, a few minutes) ...", flush=True)
images = load_cub_images(CUB_DIR, cub["paths"], size=CACHE_SIZE)
print(f"cache {cache_path().name}: {images.shape} {images.dtype}, {images.nbytes / 2**30:.2f} GB")

labels = cub["labels"]
for name, idx in splits.items():
    t = labels[idx]
    print(f"{name:16s} n={len(idx):6d}  species {t.min()}..{t.max()}  ({len(np.unique(t))} species)")
print(f"done in {time.time() - t0:.0f} s")
