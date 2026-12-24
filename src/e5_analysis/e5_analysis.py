"""E5: t-SNE of 10 unseen species for three models, and failure cases of the best model.

  python -m src.e5_analysis.e5_analysis --ssl_ckpt checkpoints/<run>_best_ssl.pt --best_ckpt checkpoints/metric/<best run>.pt

t-SNE runs in a separate process (e5_tsne.py) without torch and faiss: scikit-learn ships its own OpenMP
library, and loading a second copy next to torch's can crash Python on macOS.
Writes figures/e5_tsne.png, figures/e5_failures.png and tables/e5_failures.csv.
"""
import argparse
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.common import HW_DIR, Evaluator, embed, load_backbone, load_index_and_splits, resnet18_backbone
from src.core.retrieval_eval import l2_normalize

p = argparse.ArgumentParser()
p.add_argument("--ssl_ckpt", required=True)
p.add_argument("--best_ckpt", required=True)
p.add_argument("--n_cases", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

for name in ("tables", "figures"):
    (HW_DIR / name).mkdir(exist_ok=True)
cub, splits = load_index_and_splits()
ev = Evaluator(cub, splits)
names, test_idx = cub["class_names"], splits["test"]
embs = {"B2: ImageNet, frozen": embed(resnet18_backbone(), ev.sets["test"])[0],
        "SSL, frozen": embed(load_backbone(args.ssl_ckpt), ev.sets["test"])[0],
        "Best fine-tuned": embed(load_backbone(args.best_ckpt), ev.sets["test"])[0]}
labels = cub["labels"][test_idx]
rng = np.random.default_rng(args.seed)

# ---- 1. t-SNE: the same 10 random unseen species, all their images, for every model ----
species = np.sort(rng.choice(np.unique(labels), 10, replace=False))
keep = np.isin(labels, species)
npz = HW_DIR / "tables" / "e5_tsne_input.npz"
np.savez(npz, titles=np.array(list(embs)), labels=labels[keep], species=species,
         names=np.array([names[c] for c in species]),
         **{f"emb{i}": l2_normalize(e[keep]) for i, e in enumerate(embs.values())})
subprocess.run([sys.executable, str(HW_DIR / "src" / "e5_analysis" / "e5_tsne.py"), str(npz), str(HW_DIR / "figures" / "e5_tsne.png")],
               check=True)

# ---- 2. failure cases: random queries among those whose nearest neighbor is a wrong species ----
emb = l2_normalize(embs["Best fine-tuned"])
sim = emb @ emb.T
np.fill_diagonal(sim, -np.inf)
top5 = np.argsort(-sim, axis=1)[:, :5]
wrong = np.flatnonzero(labels[top5[:, 0]] != labels)
print(f"{len(wrong)} of {len(labels)} queries have a wrong nearest neighbor")
cases = rng.choice(wrong, min(args.n_cases, len(wrong)), replace=False)
images = ev.sets["test"].images()
fig, axes = plt.subplots(len(cases), 6, figsize=(13, 2.5 * len(cases)), squeeze=False)
rows = []
for r, q in enumerate(cases):
    for c, j in enumerate([q, *top5[q]]):
        ax, ok = axes[r, c], labels[j] == labels[q]
        ax.imshow(images[test_idx[j]])
        ax.set_xticks([])
        ax.set_yticks([])
        name = names[labels[j]].replace("_", " ")
        ax.set_title(f"query: {name}" if c == 0 else f"{name}\ncos {sim[q, j]:.2f}", fontsize=7)
        for s in ax.spines.values():
            s.set(color="black" if c == 0 else "green" if ok else "red", linewidth=3)
        if c:
            rows.append({"case": r + 1, "query_image": cub["paths"][test_idx[q]], "rank": c,
                         "neighbor_image": cub["paths"][test_idx[j]], "cosine": sim[q, j], "same_species": bool(ok)})
fig.tight_layout()
fig.savefig(HW_DIR / "figures" / "e5_failures.png", dpi=200)
pd.DataFrame(rows).to_csv(HW_DIR / "tables" / "e5_failures.csv", index=False)

# ---- species pairs that are confused most often (nearest neighbor) ----
pairs = pd.Series([f"{names[labels[q]]} / {names[labels[top5[q, 0]]]}" for q in wrong]).value_counts()
print("most frequent wrong nearest neighbors (query / neighbor):")
print(pairs.head(10).to_string())
