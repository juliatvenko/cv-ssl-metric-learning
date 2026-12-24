"""E1: test retrieval of the last epoch (100) of the chosen setting of each SSL method.

  python -m src.e1_ssl.eval_ssl_final

The setting (lr 1e-5) was chosen on val before this script was run. train_ssl.py scored the runs at their best val
epoch, which was epoch 0 for this pair, so those rows of results.json only repeat B2.
A run that is already in results.json is skipped. The probe comes from make_report.py --e1_probe.
"""
import json
import time

import pandas as pd
import torch

from src.core.common import (CKPT_DIR, LOG_DIR, RESULTS_PATH, Evaluator, load_backbone, load_index_and_splits, log_compute)

RUNS = {"simclr_lr1e-5": "simclr", "vicreg_lr1e-5": "vicreg"}

if __name__ == "__main__":
    ev = Evaluator(*load_index_and_splits())
    done = {r["name"] for r in json.loads(RESULTS_PATH.read_text())["runs"]}
    probes = json.loads((LOG_DIR / "e1_final_epoch.json").read_text())
    for run, method in RUNS.items():
        name = f"E1_{run}_ep100_frozen"
        if name in done:
            print(name, "already done, skipped")
            continue
        path, t0 = CKPT_DIR / f"{run}_last.pt", time.time()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["epoch"] == 100, ck["epoch"]
        log = pd.read_csv(LOG_DIR / f"{run}_log.csv").set_index("epoch").loc[100]
        ev.evaluate_and_save(
            load_backbone(path), name, split="test", init=f"ssl:{method}", loss="none", label_fraction=0.0,
            epochs=100, epochs_trained=100, seed=0, val_mAP_R=float(log["val_mAP@R"]),
            probe_acc=probes[run]["probe_acc"], checkpoint=path.name,
            collapse_backbone_std_per_dim=float(log["bb_std"]),
            collapse_backbone_effective_rank=float(log["bb_eff_rank"]),
            collapse_projector_std_per_dim=float(log["proj_std"]),
            collapse_projector_effective_rank=float(log["proj_eff_rank"]))
        log_compute(name, "E1 test retrieval, epoch 100", (time.time() - t0) / 60)
