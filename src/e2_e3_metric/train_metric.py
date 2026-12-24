"""One supervised run on `metric_train` (species 0-79): baseline B1 and the metric-learning runs of E2 and E3.

Losses
  ce            cross-entropy classifier (B1); embedding = 512-d backbone output, no head
  triplet_bh    triplet loss with batch-hard mining (Hermans et al., 2017)
  triplet_sh    triplet loss with semi-hard mining (Schroff et al., 2015); added because every triplet_bh run collapsed
  proxy_anchor  Proxy-Anchor loss (Kim et al., 2020)

For the metric losses the embedding is a linear head on the backbone output. The backbone output is
non-negative (it is an average of ReLU outputs), so without a head no cosine similarity could be below 0.

Batches: P species x K images for all metric losses, so that the loss is the only difference between them.
An epoch always has the same number of steps (full metric_train size / batch size), also with
label_fraction < 1, so all runs get the same number of updates.

The epoch is selected on `val`; `test` is scored once, on that epoch. With --no_test (tuning) it is not scored.
A run whose logs/metric/<run>_summary.json exists is skipped.

Example
  python -m src.e2_e3_metric.train_metric --loss proxy_anchor --init imagenet --seed 0 --run_name E2_proxy_anchor_imagenet_s0
"""
import argparse
import csv
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.core.common import (CKPT_DIR, DEVICE_NAME, LOG_DIR, CachedImages, Evaluator, checkpoint_state, device,
                    load_backbone, load_index_and_splits, log_compute, resnet18_backbone, save_checkpoint,
                    seed_everything, sync, train_tf)

METRIC_LOG_DIR = LOG_DIR / "metric"
N_CLASSES = 80   # species 0-79


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------
def triplet_batch_hard(emb, labels, margin):
    """For every anchor take the farthest positive and the closest negative in the batch.
    Loss = max(0, d_pos - d_neg + margin), with Euclidean distances between unit vectors.
    Also returns the fraction of anchors with a non-zero loss."""
    z = F.normalize(emb, dim=1)
    dist = (2 - 2 * z @ z.T).clamp(min=1e-8).sqrt()   # ||a - b||^2 = 2 - 2 cos(a, b)
    same = labels[:, None] == labels[None, :]
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    d_pos = dist.masked_fill(~same | self_mask, float("-inf")).max(1).values
    d_neg = dist.masked_fill(same, float("inf")).min(1).values
    loss = F.relu(d_pos - d_neg + margin)
    return loss.mean(), (loss > 0).float().mean().item()


def triplet_semi_hard(emb, labels, margin):
    """For every pair (anchor, positive) in the batch take the closest negative that is farther than the positive.
    If the batch has no such negative, take the farthest negative (the least hard one).
    Loss = max(0, d_pos - d_neg + margin), averaged over all pairs; distances as in triplet_batch_hard.
    Also returns the fraction of pairs with a non-zero loss."""
    z = F.normalize(emb, dim=1)
    dist = (2 - 2 * z @ z.T).clamp(min=1e-8).sqrt()
    same = labels[:, None] == labels[None, :]
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    a, p = torch.nonzero(same & ~self_mask, as_tuple=True)      # all (anchor, positive) pairs
    d_pos, d_all, is_neg = dist[a, p], dist[a], ~same[a]        # (T,), (T, N), (T, N)
    farther = is_neg & (d_all > d_pos[:, None])
    closest_farther = d_all.masked_fill(~farther, float("inf")).min(1).values
    farthest = d_all.masked_fill(~is_neg, float("-inf")).max(1).values
    d_neg = torch.where(farther.any(1), closest_farther, farthest)
    loss = F.relu(d_pos - d_neg + margin)
    return loss.mean(), (loss > 0).float().mean().item()


@torch.no_grad()
def batch_mean_cosine(emb):
    """Average cosine similarity over all pairs of different images in a batch; close to 1 means collapse."""
    z, n = F.normalize(emb.float(), dim=1), len(emb)
    return ((z.sum(0).square().sum() - n) / (n * (n - 1))).item()


TRIPLET_LOSSES = {"triplet_bh": triplet_batch_hard, "triplet_sh": triplet_semi_hard}


class ProxyAnchor(nn.Module):
    """One learned proxy per species; the proxy is the anchor and the images in the batch are compared with it.
    Positives are pulled above cos = margin and negatives are pushed below cos = -margin. Inside each
    log-sum-exp the hardest images get the largest gradient."""

    def __init__(self, n_classes, dim, alpha=32.0, margin=0.1):
        super().__init__()
        self.proxies = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.kaiming_normal_(self.proxies, mode="fan_out")
        self.alpha, self.margin = alpha, margin

    def forward(self, emb, labels):
        cos = F.normalize(emb, dim=1) @ F.normalize(self.proxies, dim=1).T        # (N, C)
        pos = F.one_hot(labels, cos.shape[1]).bool()
        zero = torch.zeros(1, cos.shape[1], device=cos.device)                    # the "1 +" inside the log
        pos_logit = (-self.alpha * (cos - self.margin)).masked_fill(~pos, float("-inf"))
        neg_logit = (self.alpha * (cos + self.margin)).masked_fill(pos, float("-inf"))
        pos_term = torch.logsumexp(torch.cat([zero, pos_logit]), 0)               # (C,), 0 if no positives
        neg_term = torch.logsumexp(torch.cat([zero, neg_logit]), 0)
        n_present = pos.any(0).sum()                                              # species in the batch
        return pos_term.sum() / n_present + neg_term.mean()


# --------------------------------------------------------------------------
# P x K batches
# --------------------------------------------------------------------------
class PKBatchSampler:
    """Every batch: P random species, K images each. Sampled with replacement only when a species has fewer
    than K images (label_fraction 0.1 leaves about 6)."""

    def __init__(self, labels, p, k, steps, seed):
        self.by_class = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        self.p, self.k, self.steps = p, k, steps
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            batch = []
            for c in self.rng.choice(len(self.by_class), self.p, replace=False):
                idx = self.by_class[c]
                batch.extend(self.rng.choice(idx, self.k, replace=len(idx) < self.k).tolist())
            yield batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--loss", choices=["ce", "triplet_bh", "triplet_sh", "proxy_anchor"], required=True)
    p.add_argument("--init", default="imagenet", help="'imagenet' or the path of an SSL checkpoint")
    p.add_argument("--init_name", default=None, help="name for results.json, for example ssl:vicreg")
    p.add_argument("--run_name", required=True)
    p.add_argument("--label_fraction", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps_per_epoch", type=int, default=0, help="0: full metric_train size / batch size")
    p.add_argument("--P", type=int, default=16)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--embed_dim", type=int, default=512)
    p.add_argument("--lr_backbone", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3, help="embedding head, classifier and proxies")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--margin", type=float, default=None, help="default: 0.2 for triplet, 0.1 for proxy_anchor")
    p.add_argument("--alpha", type=float, default=32.0, help="proxy_anchor only")
    p.add_argument("--freeze_bn", action="store_true")
    p.add_argument("--eval_every", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_test", action="store_true", help="tuning run: val only, nothing goes to results.json")
    args = p.parse_args()
    if args.margin is None:
        args.margin = {"triplet_bh": 0.2, "triplet_sh": 0.2, "proxy_anchor": 0.1, "ce": 0.0}[args.loss]
    init_name = args.init_name or ("imagenet" if args.init == "imagenet" else None)
    if init_name is None:
        raise SystemExit("give --init_name (for example ssl:vicreg) together with a checkpoint path")

    METRIC_LOG_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = METRIC_LOG_DIR / f"{args.run_name}_summary.json"
    log_path = METRIC_LOG_DIR / f"{args.run_name}.csv"
    ckpt_path = CKPT_DIR / "metric" / f"{args.run_name}.pt"
    config = {k: v for k, v in vars(args).items() if k not in ("num_workers",)}
    if summary_path.exists():
        saved = json.loads(summary_path.read_text())["config"]
        if saved != config:
            raise SystemExit(f"{summary_path.name} exists with another config; use another --run_name.\nsaved: {saved}")
        print(f"{args.run_name}: already done, skipped", flush=True)
        return

    seed_everything(args.seed)
    cub, splits = load_index_and_splits(label_fraction=args.label_fraction)   # label subset: always split seed 0
    _, full = load_index_and_splits()
    ev = Evaluator(cub, splits)
    train_idx = splits["metric_train"]
    train_set = CachedImages(train_idx, cub["labels"], train_tf)
    batch_size = args.P * args.K
    steps = args.steps_per_epoch or len(full["metric_train"]) // batch_size
    kw = dict(num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    if args.loss == "ce":
        sampler = torch.utils.data.RandomSampler(train_set, replacement=False, num_samples=steps * batch_size,
                                                 generator=torch.Generator().manual_seed(args.seed))
        loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler, **kw)
    else:
        loader = DataLoader(train_set, batch_sampler=PKBatchSampler(cub["labels"][train_idx], args.P, args.K, steps,
                                                                    args.seed), **kw)

    backbone = resnet18_backbone(pretrained=True) if args.init == "imagenet" else load_backbone(args.init)
    if isinstance(backbone, nn.Sequential):
        raise SystemExit("--init must be an SSL checkpoint without an embedding head")
    backbone = backbone.to(device)
    head, loss_module, new_params = None, None, []
    if args.loss == "ce":
        loss_module = nn.Linear(512, N_CLASSES).to(device)
    else:
        head = nn.Linear(512, args.embed_dim).to(device)
        new_params += list(head.parameters())
        if args.loss == "proxy_anchor":
            loss_module = ProxyAnchor(N_CLASSES, args.embed_dim, args.alpha, args.margin).to(device)
    if loss_module is not None:
        new_params += list(loss_module.parameters())
    model = backbone if head is None else nn.Sequential(backbone, head)
    opt = torch.optim.AdamW([{"params": backbone.parameters(), "lr": args.lr_backbone},
                             {"params": new_params, "lr": args.lr_head}], weight_decay=args.weight_decay)
    total, warmup = args.epochs * steps, steps   # one warmup epoch, then cosine decay to 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))

    print(f"run={args.run_name} device={DEVICE_NAME} images={len(train_idx)} steps/epoch={steps} config={config}",
          flush=True)
    rows, best = [], None

    def log_row(row):
        rows.append(row)
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, ["epoch", "loss", "active", "mean_cos", "epoch_s", "val_mAP@R", "val_R@1"], restval="")
            w.writeheader()
            w.writerows(rows)

    t_run = time.time()
    m0 = ev.val_retrieval(model)
    log_row({"epoch": 0, "val_mAP@R": m0["mAP@R"], "val_R@1": m0["R@1"]})
    print(f"epoch 0  val mAP@R {m0['mAP@R']:.4f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        if args.freeze_bn:
            for m in backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        losses, active = [], []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            if args.loss == "ce":
                loss = F.cross_entropy(loss_module(out), y)
            elif args.loss in TRIPLET_LOSSES:
                loss, frac = TRIPLET_LOSSES[args.loss](out, y, args.margin)
                active.append(frac)
            else:
                loss = loss_module(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if not np.isfinite(losses[-1]):
                raise SystemExit(f"loss is {losses[-1]} at epoch {epoch}")
        sync()
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "epoch_s": round(time.time() - t0, 1),
               "mean_cos": batch_mean_cosine(out)}   # last batch of the epoch
        if active:
            row["active"] = float(np.mean(active))
        msg = f"epoch {epoch}/{args.epochs}  loss {row['loss']:.4f}  {row['epoch_s']} s  mean cos {row['mean_cos']:.3f}"
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m = ev.val_retrieval(model)
            row.update({"val_mAP@R": m["mAP@R"], "val_R@1": m["R@1"]})
            msg += f"  val mAP@R {m['mAP@R']:.4f}  R@1 {m['R@1']:.4f}"
            if best is None or m["mAP@R"] > best["mAP@R"]:
                best = {"epoch": epoch, **m}
                save_checkpoint(ckpt_path, **checkpoint_state(backbone, args.loss, epoch, head=head, config=config,
                                                              val=m))
                msg += "  (best)"
        log_row(row)
        print(msg, flush=True)

    minutes = (time.time() - t_run) / 60
    log_compute(args.run_name, f"{args.loss}, init {init_name}, labels {args.label_fraction}"
                               f"{', tuning on val' if args.no_test else ''}", minutes)
    summary = {"run": args.run_name, "loss": args.loss, "init": init_name, "label_fraction": args.label_fraction,
               "seed": args.seed, "best_val": best, "gpu_minutes": minutes, "checkpoint": ckpt_path.name,
               "config": config}
    if not args.no_test:
        summary["test"] = ev.evaluate_and_save(
            load_backbone(ckpt_path), args.run_name, split="test", init=init_name, loss=args.loss,
            label_fraction=args.label_fraction, epochs=best["epoch"], epochs_trained=args.epochs,
            gpu_minutes=round(minutes, 2), seed=args.seed, best_val_mAP_R=best["mAP@R"], config=config)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"{args.run_name}: best val mAP@R {best['mAP@R']:.4f} at epoch {best['epoch']}, {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
