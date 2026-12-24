"""Runs B1, the E2 tuning, the E2 table and E3 one after another. Finished runs are skipped, so it can be restarted.

  python -m src.e2_e3_metric.run_metric b1
  python -m src.e2_e3_metric.run_metric tune --ssl_ckpt checkpoints/<run>_best_ssl.pt --ssl_name ssl:<method>
  python -m src.e2_e3_metric.run_metric e2   --ssl_ckpt ... --ssl_name ...
  python -m src.e2_e3_metric.run_metric e3   --ssl_ckpt ... --ssl_name ...
  python -m src.e2_e3_metric.run_metric all  --ssl_ckpt ... --ssl_name ...      (everything above, about 5 hours)

tune: backbone learning rate for each of the four cells (loss x init), seed 0, val only.
--losses triplet_sh runs a stage for the semi-hard triplet loss only (see scripts/run_triplet_sh.sh).
e2:   the four cells with their tuned learning rate, 3 seeds, test scored once per run.
e3:   the loss with the higher mean val mAP@R in E2, label_fraction 0.1, 3 seeds, both inits
      (label_fraction 1.0 is taken from E2).
"""
import argparse
import json
import subprocess
import sys

import numpy as np

from src.core.common import HW_DIR
from src.e2_e3_metric.train_metric import METRIC_LOG_DIR

LOSSES = ["triplet_bh", "proxy_anchor"]
LRS = ["3e-5", "1e-4", "3e-4"]
SEEDS = [0, 1, 2]


def summary(run):
    return json.loads((METRIC_LOG_DIR / f"{run}_summary.json").read_text())


def train(run, *extra):
    cmd = [sys.executable, "-m", "src.e2_e3_metric.train_metric", "--run_name", run, *map(str, extra)]
    print("\n$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=HW_DIR, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["b1", "tune", "e2", "e3", "all"])
    p.add_argument("--ssl_ckpt")
    p.add_argument("--ssl_name", help="ssl:simclr or ssl:vicreg")
    p.add_argument("--fractions", type=float, nargs="+", default=[0.1], help="E3 fractions below 1.0")
    p.add_argument("--losses", nargs="+", default=LOSSES)
    p.add_argument("--extra", default="", help="extra train_metric.py options for every run, in one string")
    args = p.parse_args()
    extra = args.extra.split()
    if args.stage != "b1" and not (args.ssl_ckpt and args.ssl_name):
        p.error("--ssl_ckpt and --ssl_name are required for this stage")
    inits = {"imagenet": ["--init", "imagenet"],
             "ssl": ["--init", args.ssl_ckpt, "--init_name", args.ssl_name]}

    def best_lr(loss, init):
        return max(LRS, key=lambda lr: summary(f"tune_{loss}_{init}_lr{lr}")["best_val"]["mAP@R"])

    if args.stage in ("b1", "all"):
        train("B1_supervised_ce", "--loss", "ce", "--seed", 0, *extra)
    if args.stage in ("tune", "all"):
        for loss in args.losses:
            for init, opts in inits.items():
                for lr in LRS:
                    train(f"tune_{loss}_{init}_lr{lr}", "--loss", loss, *opts, "--lr_backbone", lr, "--no_test", *extra)
    if args.stage in ("tune", "e2", "e3", "all"):
        print("\ntuned backbone lr (val):", {(l, i): best_lr(l, i) for l in args.losses for i in inits}, flush=True)
    if args.stage in ("e2", "all"):
        for seed in SEEDS:
            for loss in args.losses:
                for init, opts in inits.items():
                    train(f"E2_{loss}_{init}_s{seed}", "--loss", loss, *opts, "--lr_backbone", best_lr(loss, init),
                          "--seed", seed, *extra)
    if args.stage in ("e3", "all"):
        val = {l: np.mean([summary(f"E2_{l}_{i}_s{s}")["best_val"]["mAP@R"] for i in inits for s in SEEDS])
               for l in args.losses}
        loss = max(val, key=val.get)
        print(f"\nE3 uses {loss} (mean val mAP@R in E2: {val})", flush=True)
        for frac in args.fractions:
            for seed in SEEDS:
                for init, opts in inits.items():
                    train(f"E3_{loss}_{init}_f{frac}_s{seed}", "--loss", loss, *opts, "--label_fraction", frac,
                          "--lr_backbone", best_lr(loss, init), "--seed", seed, *extra)


if __name__ == "__main__":
    main()
