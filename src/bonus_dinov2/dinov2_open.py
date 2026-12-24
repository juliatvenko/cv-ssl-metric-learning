"""Bonus, open track: frozen DINOv2 ViT-S/14 features, with and without a small metric head,
compared with frozen ImageNet ResNet-18 features.

  python -m src.bonus_dinov2.dinov2_open

1. Every image is embedded once by the frozen model (same 224 px center crop for both models).
2. "none": retrieval directly on the frozen features, and the linear probe of E1.
3. "head": one linear layer (512-d) trained with Proxy-Anchor on the saved features of metric_train. Batches, number
   of steps, margin and alpha are the same as in E2. The head's learning rate is tuned on val for each model
   (seed 0, all labels), then 3 seeds with 100% and 10% of the labels. The epoch is selected on val and test is
   scored once per run. The features are saved without augmentation, so the head sees no augmented images.
The full fine-tuning of ResNet-18 (E2, E3) is the third point of comparison; it is read from logs/metric.

DINOv2 is loaded from the local torch.hub folder, nothing is downloaded.
Do not run it together with another training: both write to results.json.
Finished runs are skipped. Writes logs/open/, checkpoints/open/ (heads only), tables/open_track.md.
"""
import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.core.common import (CKPT_DIR, DEVICE_NAME, HW_DIR, LOG_DIR, RESULTS_PATH, CachedImages, Evaluator, device, embed,
                    eval_tf, load_index_and_splits, log_compute, resnet18_backbone, save_checkpoint, save_result,
                    seed_everything, sync)
from src.core.retrieval_eval import retrieval_metrics
from src.e2_e3_metric.train_metric import METRIC_LOG_DIR, N_CLASSES, PKBatchSampler, ProxyAnchor

MODELS = ["resnet18_imagenet", "dinov2_vits14"]
LRS = [1e-4, 1e-3, 1e-2, 3e-2]
SEEDS = [0, 1, 2]
FRACTIONS = [1.0, 0.1]
EPOCHS, P, K, DIM = 30, 16, 8, 512


def load_model(name):
    if name == "resnet18_imagenet":
        m = resnet18_backbone(pretrained=True)
    else:
        repo = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="xFormers")
            m = torch.hub.load(str(repo), name, source="local")   # output: normalized class token, 384-d
    return m.to(device).eval().requires_grad_(False)


@torch.no_grad()
def forward_ms_per_image(model, batch=64, repeats=10):
    x = torch.randn(batch, 3, 224, 224, device=device)
    for _ in range(3):   # warm-up
        model(x)
    sync()
    t0 = time.perf_counter()
    for _ in range(repeats):
        model(x)
    sync()
    return (time.perf_counter() - t0) * 1000 / (batch * repeats)


def features(name, cub, out):
    """Features of all images in dataset order, saved to disk after the first call."""
    path, meta = out / f"features_{name}.npy", out / f"features_{name}.json"
    if path.exists() and meta.exists():
        return np.load(path), json.loads(meta.read_text())
    model = load_model(name)
    t0 = time.time()
    f, _ = embed(model, CachedImages(np.arange(len(cub["labels"])), cub["labels"], eval_tf))
    minutes = (time.time() - t0) / 60
    info = {"params_m": sum(p.numel() for p in model.parameters()) / 1e6, "dim": f.shape[1],
            "forward_ms_per_image": forward_ms_per_image(model), "embed_minutes": minutes}
    np.save(path, f)
    meta.write_text(json.dumps(info, indent=2))
    log_compute(f"open_features_{name}", "bonus: embed all images", minutes)
    return f, info


def train_head(feats, labels, splits, lr, seed):
    """Proxy-Anchor on fixed features. Returns (head on the CPU, best val metrics with epoch, minutes)."""
    seed_everything(seed)
    x, y = torch.from_numpy(feats).to(device), torch.from_numpy(labels).to(device)
    train, val = splits["metric_train"], splits["val"]
    steps = splits["steps"]
    head = nn.Linear(feats.shape[1], DIM).to(device)
    loss_fn = ProxyAnchor(N_CLASSES, DIM).to(device)
    opt = torch.optim.AdamW([*head.parameters(), *loss_fn.parameters()], lr=lr, weight_decay=1e-4)
    total = EPOCHS * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else
                                              0.5 * (1 + math.cos(math.pi * (s - steps) / max(1, total - steps))))
    sampler, best, state, t0 = PKBatchSampler(labels[train], P, K, steps, seed), None, None, time.time()
    for epoch in range(1, EPOCHS + 1):
        for b in sampler:
            idx = torch.from_numpy(train[b]).to(device)
            loss = loss_fn(head(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if not math.isfinite(loss.item()):
            raise SystemExit(f"loss is {loss.item()}")
        if epoch % 2 == 0:
            with torch.no_grad():
                m = retrieval_metrics(head(x[torch.from_numpy(val).to(device)]).cpu().numpy(), labels[val])
            if best is None or m["mAP@R"] > best["mAP@R"]:
                best = {"epoch": epoch, **m}
                state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head = head.cpu()
    head.load_state_dict(state)
    return head, best, (time.time() - t0) / 60


def cached(path, make):
    if path.exists():
        print(path.stem, "already done, skipped")
        return json.loads(path.read_text())
    result = make()
    path.write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    out = LOG_DIR / "open"
    out.mkdir(parents=True, exist_ok=True)

    cub, full = load_index_and_splits()
    labels, steps = np.asarray(cub["labels"]), len(full["metric_train"]) // (P * K)
    split_by_fraction = {f: {**load_index_and_splits(label_fraction=f)[1], "steps": steps} for f in FRACTIONS}
    test, rows = full["test"], []

    for name in MODELS:
        feats, info = features(name, cub, out)
        print(f"\n== {name}: {info}", flush=True)
        cost = {"params_m": info["params_m"], "forward_ms_per_image": info["forward_ms_per_image"]}

        def frozen():
            r = {"val": retrieval_metrics(feats[full["val"]], labels[full["val"]])}
            r["test"] = retrieval_metrics(feats[test], labels[test])
            r["probe"] = Evaluator(cub, full).linear_probe(load_model(name))
            save_result(RESULTS_PATH, f"OPEN_{name}_frozen", r["test"], split="test", device=DEVICE_NAME,
                        init=name, loss="none", label_fraction=0.0, epochs=0,
                        gpu_minutes=round(info["embed_minutes"], 2), seed=0, best_val_mAP_R=r["val"]["mAP@R"],
                        **r["probe"], **cost)
            return r

        r = cached(out / f"{name}_frozen.json", frozen)
        print(f"{name} frozen: val {r['val']['mAP@R']:.4f}", flush=True)
        rows.append({"model": name, "training": "none", "labels": 0.0, "minutes": 0.0, **r["test"]})

        def tune():
            return {str(lr): train_head(feats, labels, split_by_fraction[1.0], lr, 0)[1] for lr in LRS}

        t = cached(out / f"{name}_tune.json", tune)
        lr = max(LRS, key=lambda v: t[str(v)]["mAP@R"])
        print(f"{name} head lr on val:", {k: round(v["mAP@R"], 4) for k, v in t.items()}, "chosen", lr, flush=True)

        for frac in FRACTIONS:
            for seed in args.seeds:
                run = f"OPEN_{name}_head_f{frac}_s{seed}"

                def final():
                    head, best, minutes = train_head(feats, labels, split_by_fraction[frac], lr, seed)
                    r = {"run": run, "lr_head": lr, "best_val": best, "gpu_minutes": minutes}
                    save_checkpoint(CKPT_DIR / "open" / f"{run}.pt", extractor=name, head=head.state_dict())
                    with torch.no_grad():
                        r["test"] = retrieval_metrics(head(torch.from_numpy(feats[test])).numpy(), labels[test])
                    save_result(RESULTS_PATH, run, r["test"], split="test", device=DEVICE_NAME, init=name,
                                loss="proxy_anchor (head only)", label_fraction=frac, epochs=best["epoch"],
                                epochs_trained=EPOCHS, gpu_minutes=round(minutes, 3), seed=seed,
                                best_val_mAP_R=best["mAP@R"], lr_head=lr, **cost)
                    log_compute(run, "bonus: Proxy-Anchor head on frozen features", minutes)
                    return r

                r = cached(out / f"{run}.json", final)
                print(f"{run}: val {r['best_val']['mAP@R']:.4f} at epoch {r['best_val']['epoch']}, "
                      f"{r['gpu_minutes'] * 60:.0f} s", flush=True)
                rows.append({"model": name, "training": "head", "labels": frac, "minutes": r["gpu_minutes"],
                             **r["test"]})

    # full fine-tuning of ResNet-18 from ImageNet, Proxy-Anchor (E2 and E3)
    for path in sorted(METRIC_LOG_DIR.glob("E[23]_proxy_anchor_imagenet_*_summary.json")):
        s = json.loads(path.read_text())
        rows.append({"model": "resnet18_imagenet", "training": "full fine-tuning", "labels": s["label_fraction"],
                     "minutes": s["gpu_minutes"], **s["test"]})

    lines = ["| Model | Training | Labels | Seeds | R@1 | R@8 | test mAP@R | "
             "Train min per run |", "| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |"]
    for (m, tr, lab), g in pd.DataFrame(rows).groupby(["model", "training", "labels"], sort=False):
        cell = lambda k: f"{g[k].mean():.4f}" + (f" ± {g[k].std():.4f}" if len(g) > 1 else "")  # noqa: E731
        lines.append(f"| {m} | {tr} | {lab:.0%} | {len(g)} | {cell('R@1')} | {cell('R@8')} | {cell('mAP@R')} | "
                     f"{g['minutes'].mean():.2f} |")
    table = "\n".join(lines) + "\n"
    print("\n" + table)
    (HW_DIR / "tables").mkdir(exist_ok=True)
    (HW_DIR / "tables" / "open_track.md").write_text(table)


if __name__ == "__main__":
    main()
