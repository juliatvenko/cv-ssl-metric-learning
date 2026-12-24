"""
retrieval_eval.py: fixed data splits and evaluation protocol for the
Metric + Self-Supervised Learning homework (CUB-200-2011 open-set retrieval).

DO NOT MODIFY. Every submission is scored with this exact code, so results
are comparable across students. The practice notebooks inline the same code.

Protocol summary (class ids are 0-based: species 1-200 in the files are 0-199 here)
-----------------------------------------------------------------------------------
* Species 0-79    ("seen-train"):  labels may be used for metric learning.
* Species 80-99   ("seen-val"):    labels may be used ONLY for model selection
                                   (early stopping, hyperparameters).
* Species 100-199 ("unseen-test"): never used for training or selection.
                                   Scored once per final model (5,924 images).
* Self-supervised pretraining may use the images of species 0-99 without
  labels (5,864 images). Using the unlabeled test images ('ssl_transductive')
  is allowed only as a clearly labeled ablation, never for the main results.
* The linear probe uses species 0-99 with the official CUB train/test image
  split ('probe_train', 'probe_test'); no label of a test species is used.

This follows the standard deep-metric-learning split of CUB-200-2011
(first 100 species for training, last 100 for testing; Musgrave et al., 2020),
with the training species further divided into train and validation.

Metrics (leave-one-out retrieval: every image is a query, gallery = all others)
* Recall@K: fraction of queries with at least one same-class image in the
  top K. This is the metric-learning definition (Song et al., 2016), not the
  information-retrieval recall.
* mAP@R: mean average precision at R, where R is the number of same-class
  images in the gallery for that query (Musgrave et al., 2020,
  "A Metric Learning Reality Check"). Main leaderboard metric.
"""

from __future__ import annotations

import json
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

import faiss
import numpy as np

SEEN_TRAIN_CLASSES = list(range(0, 80))
SEEN_VAL_CLASSES = list(range(80, 100))
UNSEEN_TEST_CLASSES = list(range(100, 200))

PROTOCOL_VERSION = "cub200-openset-v1"
CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"


# --------------------------------------------------------------------------
# Data: download, index and image cache
# --------------------------------------------------------------------------
def download_cub(data_root) -> Path:
    """Download and extract CUB-200-2011 (about 1.1 GB) into data_root once.

    Returns the dataset folder (data_root / 'CUB_200_2011'). If the Caltech
    server is unavailable, download CUB_200_2011.tgz manually (for example from
    a Kaggle dataset) and extract it into data_root.
    """
    data_root = Path(data_root)
    folder = data_root / "CUB_200_2011"
    if (folder / "images.txt").exists():
        return folder
    data_root.mkdir(parents=True, exist_ok=True)
    archive = data_root / "CUB_200_2011.tgz"
    if not archive.exists():
        print(f"downloading CUB-200-2011 to {archive} ...")
        # The server rejects Python's default user agent, so send an explicit one.
        req = urllib.request.Request(CUB_URL, headers={"User-Agent": "cub-course-downloader/1.0"})
        tmp = archive.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f, length=1 << 20)
        tmp.rename(archive)
    with tarfile.open(archive) as tar:
        tar.extractall(data_root, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(data_root)
    return folder


def load_cub_index(folder) -> dict:
    """Read the CUB metadata files.

    Returns dict with
      'paths'          (N,) relative image paths under folder/images
      'labels'         (N,) int class ids 0-199
      'official_train' (N,) bool, the official classification train/test split
      'class_names'    list of 200 species names
    """
    folder = Path(folder)

    def read(name):
        return [line.split() for line in (folder / name).read_text().splitlines() if line.strip()]

    paths = np.array([p for _, p in read("images.txt")])
    labels = np.array([int(c) - 1 for _, c in read("image_class_labels.txt")], dtype=np.int64)
    official_train = np.array([s == "1" for _, s in read("train_test_split.txt")])
    class_names = [n.split(".", 1)[1] for _, n in read("classes.txt")]
    return {"paths": paths, "labels": labels, "official_train": official_train, "class_names": class_names}


def load_cub_images(folder, paths, size: int = 256, cache: bool = True) -> np.ndarray:
    """Load images as a uint8 array (N, size, size, 3).

    Each image is resized so that its shorter side is `size`, then center
    cropped to size x size. The array is cached as a .npy file next to the data
    (about 2.3 GB for all images at size 256).
    """
    from PIL import Image

    folder = Path(folder)
    cache_file = folder / f"cache_{size}_{len(paths)}.npy"
    if cache and cache_file.exists():
        return np.load(cache_file, mmap_mode=None)
    out = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        img = Image.open(folder / "images" / p).convert("RGB")
        w, h = img.size
        s = size / min(w, h)
        img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        w, h = img.size
        left, top = (w - size) // 2, (h - size) // 2
        out[i] = np.asarray(img.crop((left, top, left + size, top + size)))
    if cache:
        np.save(cache_file, out)
    return out


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
def make_splits(labels, official_train, label_fraction: float = 1.0, seed: int = 0) -> dict:
    """Return index arrays (into the full CUB image list) for every split.

    Args:
        labels: class ids 0-199 of all 11,788 images (from load_cub_index).
        official_train: the official CUB train/test flags (used only for the
            linear-probe split).
        label_fraction: fraction of labelled images kept per seen-train class
            (1.0 or 0.1 in the homework). Stratified and deterministic for a
            given seed.
        seed: seed for the label subsampling only.

    Returns:
        dict with keys
          'ssl'              species 0-99, labels must be ignored (5,864 images)
          'ssl_transductive' all images, labels ignored; ablation only
          'metric_train'     species 0-79, subsampled by label_fraction
          'val'              species 80-99 (all images)
          'test'             species 100-199 (all images)
          'probe_train'      species 0-99, official train images
          'probe_test'       species 0-99, official test images
    """
    labels = np.asarray(labels)
    official_train = np.asarray(official_train, dtype=bool)
    rng = np.random.default_rng(seed)

    metric_train = []
    for c in SEEN_TRAIN_CLASSES:
        idx = np.flatnonzero(labels == c)
        n_keep = max(2, int(round(label_fraction * len(idx))))  # at least one positive pair per class
        metric_train.append(np.sort(rng.choice(idx, size=min(n_keep, len(idx)), replace=False)))
    metric_train = np.concatenate(metric_train)

    seen = np.isin(labels, SEEN_TRAIN_CLASSES + SEEN_VAL_CLASSES)
    return {
        "ssl": np.flatnonzero(seen),
        "ssl_transductive": np.arange(len(labels)),
        "metric_train": metric_train,
        "val": np.flatnonzero(np.isin(labels, SEEN_VAL_CLASSES)),
        "test": np.flatnonzero(np.isin(labels, UNSEEN_TEST_CLASSES)),
        "probe_train": np.flatnonzero(seen & official_train),
        "probe_test": np.flatnonzero(seen & ~official_train),
    }


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def _neighbors_without_self(emb: np.ndarray, k: int) -> np.ndarray:
    """Exact cosine kNN (inner product on L2-normalised vectors), self removed."""
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    _, nn = index.search(emb, k + 1)
    out = np.empty((len(emb), k), dtype=np.int64)
    for i in range(len(emb)):
        row = nn[i][nn[i] != i]  # drop the query itself
        out[i] = row[:k]
    return out


def retrieval_metrics(embeddings, labels, ks=(1, 2, 4, 8)) -> dict:
    """Leave-one-out Recall@K and mAP@R with cosine similarity.

    Args:
        embeddings: (N, D) array. It is L2-normalised here, so cosine and
            Euclidean rankings coincide.
        labels: (N,) integer class labels.
    """
    emb = l2_normalize(np.asarray(embeddings))
    labels = np.asarray(labels)
    counts = {c: int((labels == c).sum()) for c in np.unique(labels)}
    r_per_query = np.array([counts[c] - 1 for c in labels])
    k_max = int(min(len(emb) - 1, max(max(ks), r_per_query.max())))

    nn = _neighbors_without_self(emb, k_max)
    rel = labels[nn] == labels[:, None]  # (N, k_max) boolean relevance

    out = {f"R@{k}": float(rel[:, :k].any(axis=1).mean()) for k in ks}

    ap = np.zeros(len(emb))
    for i, r in enumerate(r_per_query):
        if r == 0:
            continue
        hits = rel[i, :r]
        precision_at_i = np.cumsum(hits) / np.arange(1, r + 1)
        ap[i] = (precision_at_i * hits).sum() / r
    out["mAP@R"] = float(ap.mean())
    return out


def knn_accuracy(bank_emb, bank_labels, query_emb, query_labels, k: int = 20, temperature: float = 0.1) -> float:
    """Weighted kNN classification accuracy (Wu et al., 2018), used as an SSL monitor."""
    bank = l2_normalize(np.asarray(bank_emb))
    query = l2_normalize(np.asarray(query_emb))
    bank_labels = np.asarray(bank_labels)
    n_classes = int(max(bank_labels.max(), np.max(query_labels)) + 1)
    index = faiss.IndexFlatIP(bank.shape[1])
    index.add(bank)
    sim, nn = index.search(query, min(k, len(bank)))
    weights = np.exp(sim / temperature)
    scores = np.zeros((len(query), n_classes))
    for j in range(nn.shape[1]):
        np.add.at(scores, (np.arange(len(query)), bank_labels[nn[:, j]]), weights[:, j])
    return float((scores.argmax(1) == np.asarray(query_labels)).mean())


def collapse_stats(embeddings) -> dict:
    """Diagnostics for representation collapse.

    * std_per_dim: mean over dimensions of the std of L2-normalised embeddings.
      Healthy values are close to 1/sqrt(D); values near 0 mean collapse
      (SimSiam paper, Fig. 2).
    * effective_rank: exp(entropy of normalised singular values)
      (Roy & Vetterli, 2007). Low values mean dimensional collapse.
    * uniformity: log E[exp(-2 ||x - y||^2)] over random pairs
      (Wang & Isola, 2020). Lower is more uniform.
    """
    emb = l2_normalize(np.asarray(embeddings))
    d = emb.shape[1]
    std = float(emb.std(axis=0).mean())
    s = np.linalg.svd(emb - emb.mean(0), compute_uv=False)
    p = s / s.sum()
    eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(emb), size=(2, min(20000, len(emb) * 4)))
    sq = ((emb[i] - emb[j]) ** 2).sum(1)
    uniformity = float(np.log(np.exp(-2 * sq).mean()))
    return {
        "std_per_dim": std,
        "std_healthy_ref": float(1 / np.sqrt(d)),
        "effective_rank": eff_rank,
        "dim": d,
        "uniformity": uniformity,
    }


# --------------------------------------------------------------------------
# Results file (one JSON per submission; used for the leaderboard)
# --------------------------------------------------------------------------
def save_result(path, run_name: str, metrics: dict, **meta) -> None:
    """Append one run to a results JSON file.

    Required meta for leaderboard runs: init ('imagenet' | 'ssl:<method>' |
    'scratch'), loss, label_fraction, epochs, gpu_minutes, seed.
    """
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {"protocol": PROTOCOL_VERSION, "runs": []}
    data["runs"].append({"name": run_name, "time": time.strftime("%Y-%m-%d %H:%M"), **meta, **metrics})
    path.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    # Self-test on synthetic clustered data: metrics must be near 1.0 for
    # well-separated clusters and near chance for random vectors.
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(100), 59)
    centers = rng.normal(size=(100, 64)) * 5
    good = centers[labels] + rng.normal(size=(len(labels), 64))
    rand = rng.normal(size=(len(labels), 64))
    print("separated:", retrieval_metrics(good, labels))
    print("random   :", retrieval_metrics(rand, labels))
    print("collapse :", collapse_stats(good))
    print("knn      :", knn_accuracy(good[::2], labels[::2], good[1::2], labels[1::2]))
    official = rng.random(len(labels) * 2) < 0.5
    sp = make_splits(np.repeat(np.arange(200), 59), official)
    print({k: len(v) for k, v in sp.items()})
