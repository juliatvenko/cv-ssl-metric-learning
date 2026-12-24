"""LaTeX tables of the report, written from the logs. Nothing is typed by hand and nothing is trained or scored.

  python -m src.report.make_tables

Reads results.json, compute_log.csv, tables/e4.csv and logs/. Writes report/tables/*.tex.
Standard deviations are sample standard deviations (n - 1) over seeds.
"""
import json
from pathlib import Path

import pandas as pd

HW = Path(__file__).resolve().parents[2]
OUT = HW / "report" / "tables"
RUNS = [r for r in json.loads((HW / "results.json").read_text())["runs"] if r["split"] == "test"]
VAL = {r["name"]: r for r in json.loads((HW / "results.json").read_text())["runs"] if r["split"] == "val"}
COMPUTE = pd.read_csv(HW / "compute_log.csv")
MINUTES = COMPUTE.groupby("run_name")["minutes"].last()
SUMMARIES = {p.stem.removesuffix("_summary"): json.loads(p.read_text())
             for p in sorted((HW / "logs" / "metric").glob("*_summary.json"))}

HAS_SH = all(f"E2_triplet_sh_{i}_s{s}" in SUMMARIES for i in ("imagenet", "ssl") for s in (0, 1, 2))   # finished runs


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


def write(name, columns, header, rows, long=False):
    """rows: lists of cells; the string 'mid' is a horizontal line."""
    body = "\n".join(r"\midrule" if r == "mid" else " & ".join(map(str, r)) + r" \\" for r in rows)
    env = "longtable" if long else "tabular"
    head = " & ".join(header) + r" \\ \midrule" + (r" \endhead" if long else "")
    (OUT / f"{name}.tex").write_text(f"\\begin{{{env}}}{{{columns}}}\n\\toprule\n{head}\n{body}\n"
                                     f"\\bottomrule\n\\end{{{env}}}\n")


def group(prefix):
    g = [r for r in RUNS if r["name"].startswith(prefix)]
    assert g, prefix
    return pd.DataFrame(g)


def cell(values, digits=3):
    text = f"{values.mean():.{digits}f}"
    if len(values) > 1:
        text += rf" $\pm$ {values.std():.{digits}f}"
    return text


def score_row(labels, prefix, minutes):
    g = group(prefix)
    return [*labels, len(g), cell(g["R@1"]), cell(g["R@8"]), cell(g["mAP@R"], 4), minutes]


def main_table():
    m = lambda p: f"{group(p)['gpu_minutes'].mean():.1f}"   # noqa: E731
    ssl = lambda run: f"{MINUTES[run]:.0f}"                 # noqa: E731
    pa, tr, sh, vic = "Proxy-Anchor", "triplet (batch-hard)", "triplet (semi-hard)", "ImageNet + VICReg"
    rows = [
        score_row(["random (B0)", "none", "0\\%"], "B0_", "0"),
        score_row(["ImageNet (B2)", "none", "0\\%"], "B2_", "0"),
        score_row(["ImageNet + SimCLR", "none", "0\\%"], "E1_simclr_lr1e-5_ep100", ssl("simclr_lr1e-5")),
        score_row([vic, "none", "0\\%"], "E1_vicreg_lr1e-5_ep100", ssl("vicreg_lr1e-5")),
        "mid",
        score_row(["ImageNet (B1)", "cross-entropy", "100\\%"], "B1_", m("B1_")),
        score_row(["ImageNet", tr, "100\\%"], "E2_triplet_bh_imagenet", m("E2_triplet_bh_imagenet")),
        score_row([vic, tr, "100\\%"], "E2_triplet_bh_ssl", m("E2_triplet_bh_ssl")),
        *([score_row(["ImageNet", sh, "100\\%"], "E2_triplet_sh_imagenet", m("E2_triplet_sh_imagenet")),
           score_row([vic, sh, "100\\%"], "E2_triplet_sh_ssl", m("E2_triplet_sh_ssl"))] if HAS_SH else []),
        score_row(["ImageNet", pa, "100\\%"], "E2_proxy_anchor_imagenet", m("E2_proxy_anchor_imagenet")),
        score_row([vic, pa, "100\\%"], "E2_proxy_anchor_ssl", m("E2_proxy_anchor_ssl")),
        "mid",
        score_row(["ImageNet", pa, "10\\%"], "E3_proxy_anchor_imagenet_f0.1", m("E3_proxy_anchor_imagenet")),
        score_row([vic, pa, "10\\%"], "E3_proxy_anchor_ssl_f0.1", m("E3_proxy_anchor_ssl")),
    ]
    write("main", "lllcrrrr", ["Init", "Loss", "Labels", "Seeds", "R@1", "R@8", "mAP@R", "GPU min"], rows)


def e1_table():
    probe = json.loads((HW / "logs" / "e1_final_epoch.json").read_text())
    ref = json.loads((HW / "logs" / "e1_reference.json").read_text())
    c = ref["collapse_backbone_val"]
    rows = [["ImageNet (B2)", "no SSL", "--", "--", f"{ref['val']['mAP@R']:.3f}", f"{ref['probe_acc']:.3f}",
             f"{c['std_per_dim'] / c['std_healthy_ref']:.2f}", f"{c['effective_rank']:.0f}", "--", "--"], "mid"]
    settings = {"": "lr $10^{-4}$", "_lr1e-5": "lr $10^{-5}$", "_fbn": "lr $10^{-5}$, frozen BN",
                "_fbn_cropflip": "same, crop + flip only"}
    for method, name in (("simclr", "SimCLR"), ("vicreg", "VICReg")):
        for suffix, label in settings.items():
            run = method + suffix
            d = pd.read_csv(HW / "logs" / f"{run}_log.csv").set_index("epoch")
            last, dim = d.loc[100], 128 if method == "simclr" else 2048
            rows.append([name, label, f"{d['val_mAP@R'][5]:.3f}", f"{d['val_mAP@R'][20]:.3f}",
                         f"{last['val_mAP@R']:.3f}", f"{probe[run]['probe_acc']:.3f}",
                         f"{last['bb_std'] * 512 ** 0.5:.2f}", f"{last['bb_eff_rank']:.0f}",
                         f"{last['proj_std'] * dim ** 0.5:.2f}", f"{last['proj_eff_rank']:.0f}"])
        if method == "simclr":
            rows.append("mid")
    write("e1", "llrrrrrrrr", ["Method", "Setting", "ep. 5", "ep. 20", "ep. 100", "Probe", "std", "rank", "std",
                               "rank"], rows)


def e2_diagnostics():
    """Val and test scores next to the collapse check on val (means over seeds)."""
    c = json.loads((HW / "logs" / "metric_collapse.json").read_text())
    rows = []
    for label, prefix in (("ImageNet, frozen (B2)", "B2_"), ("Cross-entropy, ImageNet (B1)", "B1_"),
                          ("Triplet batch-hard, ImageNet", "E2_triplet_bh_imagenet"),
                          ("Triplet batch-hard, VICReg", "E2_triplet_bh_ssl"),
                          *([("Triplet semi-hard, ImageNet", "E2_triplet_sh_imagenet"),
                             ("Triplet semi-hard, VICReg", "E2_triplet_sh_ssl")] if HAS_SH else []),
                          ("Proxy-Anchor, ImageNet", "E2_proxy_anchor_imagenet"),
                          ("Proxy-Anchor, VICReg", "E2_proxy_anchor_ssl")):
        g = group(prefix)
        val = g["best_val_mAP_R"] if "best_val_mAP_R" in g else pd.Series([VAL[n]["mAP@R"] for n in g["name"]])
        d = pd.DataFrame([c[n] for n in g["name"]])
        rows.append([label, cell(val), cell(g["mAP@R"]), f"{d['mean_cosine'].mean():.3f}",
                     f"{d['std_ratio'].mean():.2f}", f"{d['effective_rank'].mean():.0f}"])
    write("e2_diag", "lrrrrr", ["Model", "val mAP@R", "test mAP@R", "mean cos", "std", "rank"], rows)


def e4_table():
    d = pd.read_csv(HW / "tables" / "e4.csv")
    rows = []
    for _, r in d.iterrows():
        exact = pd.isna(r["efSearch"])
        rows.append(["Flat (exact)" if exact else f"HNSW, efSearch {r['efSearch']:.0f}",
                     "1" if exact else f"{r['overlap@10']:.4f}", f"{r['ms_per_query_b1']:.3f}",
                     f"{r['ms_per_query_b1000']:.3f}", f"{r['build_s']:.2f}", f"{r['size_mb']:.0f}"])
    write("e4", "lrrrrr", ["Index", "Overlap@10", "ms, batch 1", "ms, batch 1,000", "Build, s", "MB"], rows)


def e53_table():
    rows = []
    for label, run, prefix in (("crop, flip, colour", "vicreg_fbn", "E53_color"),
                               ("crop, flip", "vicreg_fbn_cropflip", "E53_nocolor")):
        g = group(prefix)
        frozen = pd.read_csv(HW / "logs" / f"{run}_log.csv").set_index("epoch")["val_mAP@R"][100]
        rows.append([label, f"{frozen:.3f}", cell(g["best_val_mAP_R"]), cell(g["R@1"]), cell(g["mAP@R"], 4)])
    write("e53", "lrrrr", ["SSL augmentation", "frozen, val", "fine-tuned, val", "test R@1", "test mAP@R"], rows)


def open_table():
    info = {n: json.loads((HW / "logs" / "open" / f"features_{n}.json").read_text())
            for n in ("resnet18_imagenet", "dinov2_vits14")}
    rows = []
    for name, model in (("ResNet-18", "resnet18_imagenet"), ("DINOv2 ViT-S/14", "dinov2_vits14")):
        ms = f"{info[model]['forward_ms_per_image']:.2f}"
        items = [("none", "0\\%", f"OPEN_{model}_frozen", "0"), ("head", "100\\%", f"OPEN_{model}_head_f1.0", None),
                 ("head", "10\\%", f"OPEN_{model}_head_f0.1", None)]
        if name == "ResNet-18":
            items += [("full", "100\\%", "E2_proxy_anchor_imagenet", None),
                      ("full", "10\\%", "E3_proxy_anchor_imagenet_f0.1", None)]
        for training, labels, prefix, minutes in items:
            g = group(prefix)
            rows.append([name, training, labels, cell(g["R@1"]), cell(g["mAP@R"], 4),
                         minutes or f"{g['gpu_minutes'].mean():.2f}", ms])
        if name == "ResNet-18":
            rows.append("mid")
    write("open", "lllrrrr", ["Model", "Training", "Labels", "R@1", "mAP@R", "Train min", "ms/image"], rows)


def appendix_tables():
    write("compute", "p{0.40\\linewidth}p{0.42\\linewidth}r", ["Run", "Purpose", "Minutes"],
          [[esc(r.run_name), esc(r.purpose), f"{r.minutes:.2f}"] for r in COMPUTE.itertuples()], long=True)
    (OUT / "compute_total.tex").write_text(f"{COMPUTE['minutes'].sum() / 60:.1f}%\n")

    lrs = ("3e-05", "0.0001", "0.0003")
    rows = []
    for loss, name in (("triplet_bh", "Triplet batch-hard"), *([("triplet_sh", "Triplet semi-hard")] if HAS_SH else []),
                       ("proxy_anchor", "Proxy-Anchor")):
        for init, iname in (("imagenet", "ImageNet"), ("ssl", "VICReg")):
            v = {str(s["config"]["lr_backbone"]): s["best_val"] for n, s in SUMMARIES.items()
                 if n.startswith(f"tune_{loss}_{init}_")}
            best = max(lrs, key=lambda k: v[k]["mAP@R"])
            rows.append([name, iname, *[(rf"\textbf{{{v[k]['mAP@R']:.3f}}}" if k == best else f"{v[k]['mAP@R']:.3f}")
                                        + f" ({v[k]['epoch']})" for k in lrs]])
    write("tuning", "llrrr", ["Loss", "Init", r"$3\cdot10^{-5}$", r"$10^{-4}$", r"$3\cdot10^{-4}$"], rows)

    rows = []
    for r in RUNS:
        n = r["name"]
        if n.startswith(("B", "E2", "E3", "E53", "OPEN")) or n.endswith("ep100_frozen"):
            lr = SUMMARIES[n]["config"]["lr_backbone"] if n in SUMMARIES else (r.get("lr_head") or ("1e-05" if n.startswith("E1_") else "--"))
            val = r.get("best_val_mAP_R", r.get("val_mAP_R", VAL.get(n, {}).get("mAP@R")))
            rows.append([esc(n), lr, r["seed"], r["epochs"], f"{val:.4f}", *[f"{r[k]:.4f}" for k in
                         ("R@1", "R@2", "R@4", "R@8", "mAP@R")]])
    write("all_runs", "lrrrrrrrrr", ["Run", "lr", "Seed", "Epoch", "val mAP@R", "R@1", "R@2", "R@4", "R@8", "mAP@R"],
          rows, long=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (main_table, e1_table, e2_diagnostics, e4_table, e53_table, open_table, appendix_tables):
        f()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.tex"))))
