"""Checks of the data pipeline: leaks between splits, labels, batches, and L2 normalization. Nothing is trained.

  python -m src.dataset.check_data

Writes logs/check_data.json, figures/check_ssl_batch.png (two views of each image) and figures/check_pk_batch.png
(one row per species).
"""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.core.common import (HW_DIR, IMAGENET_MEAN, IMAGENET_STD, LOG_DIR, CachedImages, TwoViewDataset, cache_path,
                    load_index_and_splits, seed_everything, ssl_aug, train_tf)
from src.core.retrieval_eval import retrieval_metrics
from src.e2_e3_metric.train_metric import PKBatchSampler, triplet_batch_hard


def show(x):
    x = x * torch.tensor(IMAGENET_STD)[:, None, None] + torch.tensor(IMAGENET_MEAN)[:, None, None]
    return x.clamp(0, 1).permute(1, 2, 0).numpy()


def grid(images, titles, rows, cols, path):
    fig, axes = plt.subplots(rows, cols, figsize=(1.7 * cols, 1.9 * rows))
    for ax, im, t in zip(axes.flat, images, titles):
        ax.imshow(show(im))
        ax.set_title(t, fontsize=6)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    seed_everything(0)
    cub, s = load_index_and_splits()
    _, s10 = load_index_and_splits(label_fraction=0.1)
    labels, paths, out = np.asarray(cub["labels"]), cub["paths"], {}

    # 1. splits: species and shared images
    out["species"] = {k: [int(labels[v].min()), int(labels[v].max()), len(v)] for k, v in s.items()}
    sets = {k: set(map(int, v)) for k, v in s.items()}
    out["shared_images"] = {f"{a}/{b}": len(sets[a] & sets[b]) for a, b in
                            (("metric_train", "val"), ("metric_train", "test"), ("val", "test"), ("ssl", "test"),
                             ("ssl", "val"), ("probe_train", "probe_test"))}
    out["10%_inside_metric_train"] = set(map(int, s10["metric_train"])) <= sets["metric_train"]
    # 2. the label agrees with the folder name (folders are numbered from 1)
    out["wrong_labels"] = int(sum(int(str(p).split("/")[-2][:3]) - 1 != c for p, c in zip(paths, labels)))
    # 3. identical and nearly identical pictures in different parts (8x8 gray thumbnails, correlation > 0.995)
    images = np.load(cache_path(), mmap_mode="r")
    digest = np.array([hashlib.md5(im.tobytes()).hexdigest() for im in images])
    t = images.reshape(len(images), 8, 32, 8, 32, 3).mean((2, 4, 5), dtype=np.float32).reshape(len(images), -1)
    t = t - t.mean(1, keepdims=True)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-6
    for a, b in (("ssl", "test"), ("metric_train", "val"), ("probe_train", "probe_test")):
        i, j = np.where(t[s[a]] @ t[s[b]].T > 0.995)
        out[f"duplicates {a}/{b}"] = {
            "identical": len(set(digest[s[a]]) & set(digest[s[b]])), "nearly": len(i),
            "examples": [[str(paths[s[a][x]]), str(paths[s[b][y]])] for x, y in list(zip(i, j))[:5]]}
    # 4. batches as the training sees them
    x1, x2 = next(iter(DataLoader(TwoViewDataset(s["ssl"], labels, ssl_aug()), batch_size=6, shuffle=True)))
    grid([im for pair in zip(x1, x2) for im in pair], [f"image {i // 2 + 1}, view {i % 2 + 1}" for i in range(12)],
         2, 6, HW_DIR / "figures" / "check_ssl_batch.png")
    train = s["metric_train"]
    x, y = next(iter(DataLoader(CachedImages(train, labels, train_tf),
                                batch_sampler=PKBatchSampler(labels[train], 16, 8, 1, 0))))
    n = torch.unique(y, return_counts=True)[1]
    out["PK_batch"] = {"species": len(n), "images_per_species": sorted(set(n.tolist()))}
    grid(x[:32], [cub["class_names"][c][:24] for c in y[:32].tolist()], 4, 8, HW_DIR / "figures" / "check_pk_batch.png")
    # 5. L2 normalization: random rescaling of every vector must change neither the metric nor the loss
    rng = np.random.default_rng(0)
    e, c = rng.normal(size=(400, 32)).astype(np.float32), np.repeat(np.arange(20), 20)
    e += 0.5 * rng.normal(size=(20, 32)).astype(np.float32)[c]
    k = rng.uniform(0.1, 10, size=(400, 1)).astype(np.float32)
    out["metric_ignores_length"] = bool(np.isclose(retrieval_metrics(e, c)["mAP@R"], retrieval_metrics(e * k, c)["mAP@R"]))
    a, b = (triplet_batch_hard(torch.from_numpy(v), torch.from_numpy(c), 0.2)[0].item() for v in (e, e * k))
    out["triplet_ignores_length"] = bool(np.isclose(a, b, atol=1e-4))
    (LOG_DIR / "check_data.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
