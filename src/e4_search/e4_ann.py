"""E4: exact versus approximate search in a catalog of about 200,000 vectors.

  python -m src.e4_search.e4_ann --ckpt checkpoints/metric/<best run>.pt

make_synthetic_catalog and benchmark_index are copied from the starter notebook without changes.
Index: IndexHNSWFlat (M = 32, efConstruction = 200), inner product on unit vectors = cosine similarity.
efSearch, the number of candidates kept during the search, sets the trade-off between accuracy and speed.
Writes tables/e4.csv and figures/e4_tradeoff.png.
"""
import argparse
import time

import torch   # noqa: F401  (before faiss, so both use torch's OpenMP library)
import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.common import HW_DIR, CachedImages, embed, eval_tf, load_backbone, load_index_and_splits
from src.core.retrieval_eval import l2_normalize


def make_synthetic_catalog(emb, n_total, noise, seed=0):
    """Real embeddings plus noisy copies, all L2-normalized float32.

    Rows 0..len(emb)-1 are the real (normalized) embeddings. Every further row is a copy of a random real row
    plus Gaussian noise with per-dimension std noise / sqrt(D), re-normalized. `noise` is therefore about the
    norm of the perturbation relative to the unit vector, and a copy has an expected cosine of about
    1 / sqrt(1 + noise**2) with its source. Returns (catalog (n_total, D), source (n_total,)),
    where source[i] is the real row that catalog row i was made from.
    """
    emb = l2_normalize(np.asarray(emb))
    n, d = emb.shape
    if n_total < n:
        raise ValueError("n_total must be at least len(emb)")
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n, size=n_total - n)
    catalog = np.empty((n_total, d), dtype=np.float32)
    catalog[:n] = emb
    for s in range(0, len(src), 50_000):   # chunks keep the temporary arrays small
        e = min(s + 50_000, len(src))
        x = emb[src[s:e]] + rng.normal(0.0, noise / np.sqrt(d), size=(e - s, d)).astype(np.float32)
        catalog[n + s:n + e] = l2_normalize(x)
    return catalog, np.concatenate([np.arange(n), src])

def benchmark_index(index, xb, xq, k=10, exact_ids=None, n_single=100):
    """Measure one faiss index. `index` must be empty. Returns a dict with
    build_s, ms_per_query_b1, ms_per_query_b1000, overlap@k (vs exact top-k), size_mb (serialized).
    exact_ids: (len(xq), k) ids from IndexFlatIP; computed here if None."""
    xb = np.ascontiguousarray(xb, dtype=np.float32)
    xq = np.ascontiguousarray(xq, dtype=np.float32)
    if exact_ids is None:
        flat = faiss.IndexFlatIP(xb.shape[1]); flat.add(xb)
        exact_ids = flat.search(xq, k)[1]
    t0 = time.perf_counter()
    if not index.is_trained:
        index.train(xb)
    index.add(xb)
    build_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for i in range(min(n_single, len(xq))):
        index.search(xq[i:i + 1], k)
    ms_b1 = (time.perf_counter() - t0) * 1000 / min(n_single, len(xq))

    big = xq[:1000]
    t0 = time.perf_counter()
    _, ids = index.search(big, k)
    ms_b1000 = (time.perf_counter() - t0) * 1000 / len(big)

    _, ids_all = index.search(xq, k)
    overlap = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(ids_all, exact_ids)]))
    size_mb = faiss.serialize_index(index).nbytes / 2**20
    return {"build_s": build_s, "ms_per_query_b1": ms_b1, "ms_per_query_b1000": ms_b1000,
            f"overlap@{k}": overlap, "size_mb": size_mb}


def plot(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, col, title in zip(axes, ("ms_per_query_b1", "ms_per_query_b1000"), ("batch size 1", "batch size 1,000")):
        h = df.iloc[1:]
        ax.plot(h[col], h["overlap@10"], marker="o", label=h["index"].iloc[0])
        for _, r in h.iterrows():
            ax.annotate(f"ef={r['efSearch']}", (r[col], r["overlap@10"]), xytext=(5, -10),
                        textcoords="offset points", fontsize=8)
        ax.scatter(df[col].iloc[0], df["overlap@10"].iloc[0], marker="*", s=120, color="black", label="Flat (exact)")
        ax.set(xscale="log", xlabel="latency, ms per query (log scale)", title=title)
        ax.margins(x=0.15, y=0.12)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("top-10 overlap with exact search")
    fig.tight_layout()
    fig.savefig(HW_DIR / "figures" / "e4_tradeoff.png", dpi=200)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n_total", type=int, default=200_000)
    p.add_argument("--noise", type=float, default=0.5)
    p.add_argument("--M", type=int, default=32)
    p.add_argument("--ef_construction", type=int, default=200)
    p.add_argument("--ef_search", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    args = p.parse_args()

    cub, splits = load_index_and_splits()
    emb, _ = embed(load_backbone(args.ckpt), CachedImages(np.arange(len(cub["labels"])), cub["labels"], eval_tf))
    catalog, _ = make_synthetic_catalog(emb, args.n_total, args.noise, seed=0)
    xq = l2_normalize(emb[splits["test"]])
    d = catalog.shape[1]
    print("catalog", catalog.shape, "queries", xq.shape, "faiss threads", faiss.omp_get_max_threads(), flush=True)

    flat = faiss.IndexFlatIP(d)
    flat.add(catalog)
    exact_ids = flat.search(xq, 10)[1]
    del flat
    rows = [{"index": "Flat (exact)", "efSearch": "", **benchmark_index(faiss.IndexFlatIP(d), catalog, xq,
                                                                       exact_ids=exact_ids)}]
    print(rows[-1], flush=True)
    for ef in args.ef_search:   # the index is rebuilt for every setting, because benchmark_index needs an empty one
        index = faiss.IndexHNSWFlat(d, args.M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = args.ef_construction
        index.hnsw.efSearch = ef
        rows.append({"index": f"HNSW M={args.M}", "efSearch": ef,
                     **benchmark_index(index, catalog, xq, exact_ids=exact_ids)})
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    for name in ("tables", "figures"):
        (HW_DIR / name).mkdir(exist_ok=True)
    df.to_csv(HW_DIR / "tables" / "e4.csv", index=False)
    print(df.round(4).to_string(index=False))
    plot(df)


if __name__ == "__main__":
    main()
