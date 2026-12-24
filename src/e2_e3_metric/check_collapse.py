"""Collapse check of the B1, E2 and semi-hard tuning checkpoints on the val split (the test split is not used).

  python -m src.e2_e3_metric.check_collapse

Mean cosine is the average cosine similarity over all pairs of val embeddings: close to 1 means that all images
are mapped to almost the same point. std_ratio is std_per_dim divided by its healthy value 1/sqrt(D).
Writes logs/metric_collapse.json.
"""
import json

import numpy as np

from src.core.common import CKPT_DIR, LOG_DIR, Evaluator, collapse_stats, embed, load_backbone, load_index_and_splits
from src.core.common import resnet18_backbone
from src.core.retrieval_eval import l2_normalize

if __name__ == "__main__":
    ev, out = Evaluator(*load_index_and_splits()), {}
    paths = [None, *sorted((CKPT_DIR / "metric").glob("B1_*.pt")), *sorted((CKPT_DIR / "metric").glob("E2_*.pt")),
             *sorted((CKPT_DIR / "metric").glob("tune_triplet_sh_*.pt"))]
    for path in paths:
        name = path.stem if path else "B2_imagenet_frozen"
        emb, _ = embed(load_backbone(path) if path else resnet18_backbone(), ev.sets["val"])
        z, n = l2_normalize(emb), len(emb)
        mean_cos = float((np.square(z.sum(0, dtype=np.float64)).sum() - n) / (n * (n - 1)))   # pairs i != j
        s = collapse_stats(emb)
        out[name] = {"mean_cosine": mean_cos, "std_ratio": s["std_per_dim"] / s["std_healthy_ref"], **s}
        print(f"{name:32s} mean cos {mean_cos:.4f}  std ratio {out[name]['std_ratio']:.3f}  "
              f"effective rank {s['effective_rank']:.0f}", flush=True)
    (LOG_DIR / "metric_collapse.json").write_text(json.dumps(out, indent=2))
