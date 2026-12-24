"""E1: continued self-supervised pretraining of the ImageNet ResNet-18 on the `ssl` split (species 0-99, no labels).

Methods
  simclr : contrastive, NT-Xent loss (Chen et al., 2020)
  vicreg : non-contrastive, variance-invariance-covariance loss (Bardes et al., 2022)

What the script does
  * starts from ImageNet weights, trains backbone + projector with AdamW (warmup, then cosine decay);
    the backbone gets a small learning rate, so SSL adapts the ImageNet features instead of replacing them;
  * evaluates the frozen backbone on `val` (species 80-99) at epoch 0 (= B2) and every --monitor_every epochs,
    logs the curve to logs/<run>_log.csv and keeps the best epoch as checkpoints/<run>_best.pt;
  * saves checkpoints/<run>_last.pt every epoch; running the same command again resumes from it;
  * also keeps the best trained epoch (>= 1) as checkpoints/<run>_best_ssl.pt;
  * at the end, on <run>_best_ssl.pt: linear probe, collapse stats (backbone and projector, val split),
    and test retrieval once, appended to results.json.

Examples
  python -m src.e1_ssl.train_ssl --method simclr --smoke        # 10 steps, speed check, writes nothing to results.json
  python -m src.e1_ssl.train_ssl --method simclr --epochs 100
  python -m src.e1_ssl.train_ssl --method vicreg --epochs 100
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

from src.core.common import (CKPT_DIR, LOG_DIR, DEVICE_NAME, Evaluator, TwoViewDataset, checkpoint_state, collapse_stats,
                    device, embed, load_index_and_splits, log_compute, resnet18_backbone, save_checkpoint,
                    seed_everything, ssl_aug, sync)


# --------------------------------------------------------------------------
# Projectors and losses
# --------------------------------------------------------------------------
def mlp(dims, last_bn=False):
    """Linear-BN-ReLU blocks; the last layer is a plain Linear."""
    layers = []
    for i in range(len(dims) - 2):
        layers += [nn.Linear(dims[i], dims[i + 1], bias=False), nn.BatchNorm1d(dims[i + 1]), nn.ReLU(inplace=True)]
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)


def nt_xent(z1, z2, temperature):
    """SimCLR loss. For 2N views, each view's positive is the other view of the same image;
    the other 2N - 2 views in the batch are negatives. Cross-entropy over cosine similarities / temperature."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n = z1.shape[0]
    sim = z @ z.T / temperature
    self_mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))   # a view is not its own positive or negative
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


def vicreg_loss(z1, z2, sim_coef=25.0, std_coef=25.0, cov_coef=1.0, eps=1e-4):
    """VICReg loss. Invariance: MSE between the two views. Variance: hinge that keeps the std of every
    dimension (over the batch) above 1. Covariance: squared off-diagonal covariances, which decorrelates dimensions."""
    n, d = z1.shape
    inv = F.mse_loss(z1, z2)
    z1 = z1 - z1.mean(0)
    z2 = z2 - z2.mean(0)
    std1 = torch.sqrt(z1.var(0) + eps)
    std2 = torch.sqrt(z2.var(0) + eps)
    std = (F.relu(1 - std1).mean() + F.relu(1 - std2).mean()) / 2
    cov1 = (z1.T @ z1) / (n - 1)
    cov2 = (z2.T @ z2) / (n - 1)
    off = lambda c: c - torch.diag(torch.diag(c))  # noqa: E731
    cov = off(cov1).pow(2).sum() / d + off(cov2).pow(2).sum() / d
    loss = sim_coef * inv + std_coef * std + cov_coef * cov
    return loss, {"inv": inv.item(), "std": std.item(), "cov": cov.item()}


def build_projector(args):
    if args.method == "simclr":
        return mlp([512, args.proj_hidden, args.proj_out])
    if args.method == "vicreg":
        return mlp([512, args.proj_hidden, args.proj_hidden, args.proj_hidden])
    raise ValueError(args.method)


def lr_factor(step, total_steps, warmup_steps):
    """Linear warmup, then cosine decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


# --------------------------------------------------------------------------
# Monitoring
# --------------------------------------------------------------------------
@torch.no_grad()
def monitor(backbone, projector, ev):
    """Frozen-backbone retrieval on val, plus collapse indicators for backbone and projector outputs."""
    feats, labels = embed(backbone, ev.sets["val"])
    from src.core.retrieval_eval import retrieval_metrics
    m = retrieval_metrics(feats, labels)
    projector.eval()
    proj = projector(torch.from_numpy(feats).to(device)).float().cpu().numpy()
    cb, cp = collapse_stats(feats), collapse_stats(proj)
    return {"val_mAP@R": m["mAP@R"], "val_R@1": m["R@1"],
            "bb_std": cb["std_per_dim"], "bb_eff_rank": cb["effective_rank"],
            "proj_std": cp["std_per_dim"], "proj_eff_rank": cp["effective_rank"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["simclr", "vicreg"], required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr_backbone", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.2, help="SimCLR only")
    p.add_argument("--proj_hidden", type=int, default=2048)
    p.add_argument("--proj_out", type=int, default=128, help="SimCLR only; VICReg uses proj_hidden")
    p.add_argument("--aug", default="default", choices=["default", "crop_flip"])
    p.add_argument("--amp", action="store_true", help="bfloat16 autocast for backbone + projector (less memory)")
    p.add_argument("--monitor_every", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run_name", default=None, help="default: the method name")
    p.add_argument("--freeze_bn", action="store_true",
                   help="keep the ImageNet running mean/var in the backbone's BatchNorm layers")
    p.add_argument("--no_test", action="store_true",
                   help="diagnostic run: no final evaluation, nothing goes to results.json")
    p.add_argument("--smoke", action="store_true", help="10 steps of 1 epoch; nothing goes to results.json")
    args = p.parse_args()

    run = args.run_name or args.method
    max_steps = None
    if args.smoke:
        run, args.epochs, max_steps = f"smoke_{run}", 1, 10
    CKPT_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    last_path, best_path = CKPT_DIR / f"{run}_last.pt", CKPT_DIR / f"{run}_best.pt"
    best_ssl_path = CKPT_DIR / f"{run}_best_ssl.pt"   # best epoch >= 1, so always a trained SSL model
    log_path = LOG_DIR / f"{run}_log.csv"

    seed_everything(args.seed)
    cub, splits = load_index_and_splits()
    ev = Evaluator(cub, splits)
    ssl_set = TwoViewDataset(splits["ssl"], cub["labels"], ssl_aug(args.aug))
    loader = DataLoader(ssl_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
                        prefetch_factor=4 if args.num_workers > 0 else None,
                        generator=torch.Generator().manual_seed(args.seed))
    steps_per_epoch = max_steps or len(loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(args.warmup_epochs * steps_per_epoch, total_steps // 2)

    backbone = resnet18_backbone(pretrained=True).to(device)
    projector = build_projector(args).to(device)
    opt = torch.optim.AdamW([{"params": backbone.parameters(), "lr": args.lr_backbone, "base_lr": args.lr_backbone},
                             {"params": projector.parameters(), "lr": args.lr_head, "base_lr": args.lr_head}],
                            weight_decay=args.weight_decay)

    start_epoch, best, best_ssl, minutes, final_done = 1, None, None, 0.0, False
    if last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        now = {k: v for k, v in vars(args).items() if k not in ("num_workers", "no_test")}
        saved = {**{k: p.get_default(k) for k in now}, **ck["config"]}   # options added later count as default
        if saved != now:
            raise SystemExit(f"{last_path} was made with another config; use another --run_name or delete it.\n"
                             f"saved: {ck['config']}")
        backbone.load_state_dict(ck["backbone"])
        projector.load_state_dict(ck["projector"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best, minutes, final_done = ck["epoch"] + 1, ck["best"], ck["minutes"], ck["final_done"]
        best_ssl = ck.get("best_ssl")
        print(f"resumed {run} from epoch {ck['epoch']} (best val mAP@R {best['val_mAP@R']:.4f} "
              f"at epoch {best['epoch']}, {minutes:.1f} min so far)", flush=True)
    config = {k: v for k, v in vars(args).items() if k not in ("num_workers", "no_test")}
    print(f"run={run} device={DEVICE_NAME} ssl images={len(ssl_set)} steps/epoch={steps_per_epoch} config={config}",
          flush=True)

    log_fields = ["epoch", "loss", "lr_backbone", "img_per_s", "epoch_s", "mps_mem_gb", "inv", "std", "cov",
                  "val_mAP@R", "val_R@1", "bb_std", "bb_eff_rank", "proj_std", "proj_eff_rank"]

    def write_log(row):
        new = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=log_fields, restval="")
            if new:
                w.writeheader()
            w.writerow(row)

    def save_best(epoch, mon, path=best_path):
        save_checkpoint(path, **checkpoint_state(backbone, args.method, epoch, projector=projector,
                                                      config=config, val=mon))

    t_run = time.time()
    if start_epoch == 1:   # epoch 0 = the ImageNet backbone (B2 on val)
        mon = monitor(backbone, projector, ev)
        best = {"epoch": 0, **mon}
        save_best(0, mon)
        write_log({"epoch": 0, "loss": "", "lr_backbone": 0.0, "img_per_s": "", "epoch_s": "", **mon})
        print(f"epoch 0  val mAP@R {mon['val_mAP@R']:.4f}  R@1 {mon['val_R@1']:.4f}  "
              f"proj_std {mon['proj_std']:.4f}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        backbone.train()
        if args.freeze_bn:   # eval mode: use and keep the ImageNet statistics; scale and shift still train
            for m in backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        projector.train()
        t0, losses, extra, n_img, t_img = time.time(), [], [], 0, None
        for step, (v1, v2) in enumerate(loader):
            if max_steps and step >= max_steps:
                break
            g = (epoch - 1) * steps_per_epoch + step
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * lr_factor(g, total_steps, warmup_steps)
            x = torch.cat([v1, v2]).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
                z = projector(backbone(x))
            z = z.float()   # the loss is always computed in float32
            z1, z2 = z.chunk(2)
            if args.method == "simclr":
                loss = nt_xent(z1, z2, args.temperature)
            else:
                loss, parts = vicreg_loss(z1, z2)
                extra.append(parts)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if step == 1:          # skip the first steps (worker start-up, kernel compilation) in the speed figure
                sync()
                t_img = time.time()
            elif step > 1:
                n_img += x.shape[0]
            if not np.isfinite(losses[-1]):
                raise SystemExit(f"loss is {losses[-1]} at epoch {epoch} step {step}")
        sync()
        epoch_s = time.time() - t0
        img_s = n_img / (time.time() - t_img) if t_img and n_img else float("nan")

        row = {"epoch": epoch, "loss": float(np.mean(losses)), "lr_backbone": opt.param_groups[0]["lr"],
               "img_per_s": round(img_s, 1), "epoch_s": round(epoch_s, 1)}
        if extra:
            row.update({k: float(np.mean([e[k] for e in extra])) for k in extra[0]})
        if device.type == "mps":
            row["mps_mem_gb"] = round(torch.mps.driver_allocated_memory() / 2**30, 2)
        msg = f"epoch {epoch}/{args.epochs}  loss {row['loss']:.4f}  {img_s:.0f} img/s  {epoch_s:.0f} s"
        if "mps_mem_gb" in row:
            msg += f"  mem {row['mps_mem_gb']} GB"
        if epoch % args.monitor_every == 0 or epoch == args.epochs:
            mon = monitor(backbone, projector, ev)
            row.update(mon)
            msg += f"  val mAP@R {mon['val_mAP@R']:.4f}  R@1 {mon['val_R@1']:.4f}  proj_std {mon['proj_std']:.4f}"
            if mon["val_mAP@R"] > best["val_mAP@R"]:
                best = {"epoch": epoch, **mon}
                save_best(epoch, mon)
                msg += "  (best)"
            if best_ssl is None or mon["val_mAP@R"] > best_ssl["val_mAP@R"]:
                best_ssl = {"epoch": epoch, **mon}
                save_best(epoch, mon, best_ssl_path)
        write_log(row)
        print(msg, flush=True)

        minutes_now = minutes + (time.time() - t_run) / 60
        save_checkpoint(last_path, **checkpoint_state(backbone, args.method, epoch, projector=projector,
                                                      optimizer=opt, config=config, best=best, best_ssl=best_ssl,
                                                      minutes=minutes_now, final_done=False))

    minutes += (time.time() - t_run) / 60
    if args.smoke:
        print(f"smoke run finished; delete {last_path.name}, {best_path.name} and {log_path.name} if you like")
        return
    if final_done:
        print("final evaluation was already done for this run")
        return

    log_compute(run, f"E1 SSL {args.method}, {args.epochs} epochs", minutes)
    if args.no_test:
        print("diagnostic run finished (no test evaluation)")
        return

    # ---- final evaluation of the best trained epoch (>= 1), chosen on val ----
    # Epoch 0 is the ImageNet backbone, already reported as B2, so it is not scored again.
    if best_ssl is None:
        raise SystemExit("no trained epoch was recorded (run made before best_ssl existed)")
    ck = torch.load(best_ssl_path, map_location=device, weights_only=False)
    backbone.load_state_dict(ck["backbone"])
    projector.load_state_dict(ck["projector"])
    t0 = time.time()
    probe = ev.linear_probe(backbone)
    feats, _ = embed(backbone, ev.sets["val"])
    with torch.no_grad():
        projector.eval()
        proj = projector(torch.from_numpy(feats).to(device)).float().cpu().numpy()
    coll = {f"collapse_backbone_{k}": v for k, v in collapse_stats(feats).items()}
    coll.update({f"collapse_projector_{k}": v for k, v in collapse_stats(proj).items()})
    test = ev.evaluate_and_save(backbone, f"E1_{run}_frozen", split="test", init=f"ssl:{args.method}", loss="none",
                                label_fraction=0.0, epochs=ck["epoch"], epochs_trained=args.epochs,
                                gpu_minutes=round(minutes, 2), seed=args.seed, best_val_mAP_R=best_ssl["val_mAP@R"],
                                epoch0_val_mAP_R=ev.val_retrieval(resnet18_backbone(pretrained=True))["mAP@R"],
                                **probe, **coll, config=config)
    log_compute(f"{run}_final_eval", "E1 linear probe + test retrieval", (time.time() - t0) / 60)
    summary = {"run": run, "best_epoch": ck["epoch"], "best_val": best_ssl, "best_val_incl_epoch0": best, "probe": probe, "collapse_val": coll,
               "test": test, "gpu_minutes": minutes}
    (LOG_DIR / f"{run}_summary.json").write_text(json.dumps(summary, indent=2))
    last = torch.load(last_path, map_location=device, weights_only=False)
    last["final_done"] = True
    save_checkpoint(last_path, **last)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
