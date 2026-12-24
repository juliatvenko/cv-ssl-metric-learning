"""Tables and plots for E1-E3 from the saved logs, and the entry point that reproduces the main table.

  python -m src.report.make_report              tables and figures from the logged runs (no GPU)
  python -m src.report.make_report --recompute  also reload every E2/E3/B1 checkpoint, score it on test again and
                                     compare with the logged number; results.json is not changed
  python -m src.report.make_report --e1_probe   also run the linear probe on the last epoch of every E1 run (few minutes)

Writes figures/e1_curves.png, tables/e1_table.md, figures/e3_label_efficiency.png and tables/main_table.md.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.core.common import CKPT_DIR, HW_DIR, LOG_DIR
from src.e2_e3_metric.train_metric import METRIC_LOG_DIR

FIG, TAB = HW_DIR / "figures", HW_DIR / "tables"


# run name -> (label, colour); the same setting has the same colour in both panels
E1_SETTINGS = {"": ("lr 1e-4", "#257de0"), "_lr1e-5": ("lr 1e-5", "#f47230"),
               "_fbn": ("lr 1e-5, frozen BN", "#00b894"),
               "_fbn_cropflip": ("lr 1e-5, frozen BN, crop+flip only", "#f2a600")}
E1_FINAL = LOG_DIR / "e1_final_epoch.json"


def e1_logs():
    """(method, label, colour, run, validation rows) for every E1 run that has a log."""
    for method in ("simclr", "vicreg"):
        for suffix, (label, colour) in E1_SETTINGS.items():
            path = LOG_DIR / f"{method}{suffix}_log.csv"
            if path.exists():
                d = pd.read_csv(path).dropna(subset=["val_mAP@R"]).set_index("epoch")
                yield method, label, colour, method + suffix, d


def e1_curves():
    logs = list(e1_logs())
    if not logs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, method, title in zip(axes, ("simclr", "vicreg"), ("SimCLR", "VICReg")):
        for m, label, colour, _, d in logs:
            if m == method:
                y = d["val_mAP@R"]
                ax.plot(y.index, y, color=colour, lw=2, marker="o", ms=4, label=label)
        prev = 0.0   # labels of the last epoch, moved up when two lines end close together
        for end in sorted(d["val_mAP@R"].iloc[-1] for m, _, _, _, d in logs if m == method):
            prev = max(end, prev + 0.011)
            ax.text(102, prev, f"{end:.3f}", va="center", fontsize=8, color="#444444")
        base = logs[0][4]["val_mAP@R"].loc[0]
        ax.axhline(base, color="gray", ls="--", lw=1, label=f"ImageNet, epoch 0 ({base:.3f})")
        ax.set(title=title, xlabel="SSL epoch", xlim=(-3, 111), ylim=(0.15, 0.46))
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("val mAP@R, frozen backbone")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "e1_curves.png", dpi=200)
    print("figures/e1_curves.png:", len(logs), "runs")


def e1_final_epoch():
    """Linear probe and collapse check of the last epoch of every E1 run (test split is not used)."""
    import torch
    from src.core.common import Evaluator, load_backbone, load_index_and_splits
    ev, out = Evaluator(*load_index_and_splits()), {}
    for _, _, _, run, d in e1_logs():
        path = CKPT_DIR / f"{run}_last.pt"
        epoch = torch.load(path, map_location="cpu", weights_only=False)["epoch"]
        model = load_backbone(path)
        val, logged = ev.val_retrieval(model)["mAP@R"], d["val_mAP@R"].loc[epoch]
        out[run] = {"epoch": epoch, "val_mAP@R": val, **ev.linear_probe(model)}
        print(f"{run:22s} epoch {epoch} val {val:.4f} (logged {logged:.4f}) "
              f"probe {out[run]['probe_acc']:.4f}", flush=True)
    E1_FINAL.write_text(json.dumps(out, indent=2))


def e1_table():
    logs = list(e1_logs())
    if not logs:
        return
    probe = json.loads(E1_FINAL.read_text()) if E1_FINAL.exists() else {}
    ref = json.loads((LOG_DIR / "e1_reference.json").read_text())
    lines = ["| Method | Setting | val mAP@R ep 5 | ep 20 | ep 100 | val R@1 ep 100 | Probe acc ep 100 | "
             "Backbone eff. rank | Projector std / healthy |",
             "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |"]
    zero = logs[0][4].loc[0]
    lines.append(f"| ImageNet (B2) | no SSL | | | {zero['val_mAP@R']:.3f} | {zero['val_R@1']:.3f} | "
                 f"{find_probe(ref):.3f} | {zero['bb_eff_rank']:.0f} | |")
    for method, label, _, run, d in logs:
        last, healthy = d.iloc[-1], (128 if method == "simclr" else 2048) ** -0.5
        acc = f"{probe[run]['probe_acc']:.3f}" if run in probe else "n/a"
        lines.append(f"| {method} | {label} | {d['val_mAP@R'].loc[5]:.3f} | {d['val_mAP@R'].loc[20]:.3f} | "
                     f"{last['val_mAP@R']:.3f} | {last['val_R@1']:.3f} | {acc} | {last['bb_eff_rank']:.0f} | "
                     f"{last['proj_std'] / healthy:.2f} |")
    (TAB / "e1_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def find_probe(obj):
    """probe_acc of the ImageNet reference, wherever it sits in e1_reference.json."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            r = v if k == "probe_acc" else find_probe(v)
            if r is not None:
                return r
    return None


def final_runs():
    rows = []
    for path in sorted(METRIC_LOG_DIR.glob("*_summary.json")):
        s = json.loads(path.read_text())
        if "test" in s:
            rows.append({"run": s["run"], "exp": s["run"].split("_")[0], "init": s["init"], "loss": s["loss"],
                         "labels": s["label_fraction"], "seed": s["seed"], "min": s["gpu_minutes"],
                         "ckpt": s["checkpoint"], **{k: s["test"][k] for k in ("R@1", "R@8", "mAP@R")}})
    return pd.DataFrame(rows)


def main_table(df):
    lines = ["| Init | Loss | Labels | Seeds | R@1 | R@8 | mAP@R | GPU min per run |",
             "| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |"]
    for (labels, loss, init), g in df.groupby(["labels", "loss", "init"], sort=False):
        # sample standard deviation (n - 1); not defined for one seed
        cell = lambda k: f"{g[k].mean():.4f}" + (f" ± {g[k].std():.4f}" if len(g) > 1 else "")  # noqa: E731
        lines.append(f"| {init} | {loss} | {labels:.0%} | {len(g)} | {cell('R@1')} | {cell('R@8')} | "
                     f"{cell('mAP@R')} | {g['min'].mean():.1f} |")
    text = "\n".join(lines)
    (TAB / "main_table.md").write_text(text + "\n")
    print(text)


def e3_plot(df):
    e3 = df[df["exp"] == "E3"]
    if e3.empty:
        return
    d = df[(df["loss"] == e3["loss"].iloc[0]) & df["exp"].isin(["E2", "E3"])]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for init, g in d.groupby("init"):
        a = g.groupby("labels")["mAP@R"].agg(["mean", "std"])
        ax.errorbar(a.index * 100, a["mean"], yerr=a["std"], marker="o", capsize=3,
                    label={"imagenet": "ImageNet", "ssl:vicreg": "ImageNet + VICReg"}.get(init, init))
    ax.set(xscale="log", xlabel="labels used, % (log scale)", ylabel="test mAP@R",
           title={"proxy_anchor": "Proxy-Anchor"}.get(e3["loss"].iloc[0], e3["loss"].iloc[0]))
    ticks = sorted(d["labels"].unique() * 100)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "e3_label_efficiency.png", dpi=200)
    print("figures/e3_label_efficiency.png")


def recompute(df):
    from src.core.common import Evaluator, embed, load_backbone, load_index_and_splits
    from src.core.retrieval_eval import retrieval_metrics
    ev = Evaluator(*load_index_and_splits())
    for r in df.itertuples():
        m = retrieval_metrics(*embed(load_backbone(CKPT_DIR / "metric" / r.ckpt), ev.sets["test"]))
        logged = df.loc[r.Index, "mAP@R"]
        print(f"{r.run:40s} logged {logged:.4f}  recomputed {m['mAP@R']:.4f}  "
              f"{'ok' if abs(m['mAP@R'] - logged) < 1e-3 else 'DIFFERENT'}", flush=True)
        for k in ("R@1", "R@8", "mAP@R"):
            df.loc[r.Index, k] = m[k]
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--e1_probe", action="store_true")
    args = p.parse_args()
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    if args.e1_probe:
        e1_final_epoch()
    e1_curves()
    e1_table()
    runs = final_runs()
    if runs.empty:
        print("no finished B1/E2/E3 runs yet")
    else:
        if args.recompute:
            runs = recompute(runs)
        main_table(runs)
        e3_plot(runs)
