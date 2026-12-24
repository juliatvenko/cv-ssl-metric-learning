"""t-SNE plot for e5_analysis.py. Must not import torch or faiss (see the note there)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

d = np.load(sys.argv[1])
n = len(d["titles"])
fig, axes = plt.subplots(1, n, figsize=(5 * n, 5.2))
for i, ax in enumerate(axes):
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(d[f"emb{i}"])
    for k, (c, name) in enumerate(zip(d["species"], d["names"])):
        m = d["labels"] == c
        ax.scatter(*xy[m].T, s=10, color=plt.cm.tab10(k), label=str(name).replace("_", " "))
    ax.set(title=str(d["titles"][i]), xticks=[], yticks=[])
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, markerscale=2)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(sys.argv[2], dpi=200)
print("saved", sys.argv[2])
