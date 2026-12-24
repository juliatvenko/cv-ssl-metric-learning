# HW4: open-set bird retrieval with SSL pretraining and metric learning

Code for the CUB-200-2011 homework: ResNet-18 from ImageNet weights, SimCLR and VICReg pretraining, triplet and
Proxy-Anchor fine-tuning, approximate search with HNSW, and a comparison with frozen DINOv2 features.

## Reproduce the main table

This reloads every B1, E2, E3 and E5.3 checkpoint from `checkpoints/metric/`, scores it on the test split again and
compares the result with the logged number. `results.json` is not changed.

All commands are run from the main folder of the repository.

First download the checkpoints (see [Checkpoints](#checkpoints)) and the data (`python src/prep_data.py`). Then run:

```bash
python src/make_report.py --recompute
```

It prints one line per run (`ok` or `DIFFERENT`) and writes `tables/main_table.md`.

## Setup

Tested with Python 3.11 on an Apple M4 Pro (24 GB, MPS). The code uses CUDA when it is available.

```bash
pip install -r requirements.txt
```

```bash
python src/prep_data.py
```

`prep_data.py` downloads CUB (1.1 GB) into `data/` and builds the 256 px image cache (2.3 GB). To use another folder,
set the `DATA_ROOT` environment variable.

**macOS only.** `torch` and `faiss-cpu` each bring their own `libomp.dylib`, and loading both can crash Python. The
faiss copy (`site-packages/faiss/.dylibs/libomp.dylib`) was replaced with a symbolic link to
`site-packages/torch/lib/libomp.dylib`.

## Run the experiments from the beginning

Run the commands in this order, one at a time. Finished runs are skipped, so every command can be started again
after a stop. To train again, first move `checkpoints/`, `logs/`, `results.json` and `compute_log.csv` away.

| Step | Command | Time on M4 Pro |
| :-- | :-- | :-- |
| E0: B0 and B2 | `python src/run_baselines.py` | a few minutes |
| E1: lr 1e-4 | `./scripts/run_e1.sh` | 2.6 h |
| E1: lr 1e-5 | `./scripts/run_e1_lowlr.sh` | 3.7 h |
| E1: frozen BN, crop+flip | `./scripts/run_e1_fbn.sh` | 4.9 h |
| E1: probe at epoch 100 | `python src/make_report.py --e1_probe` | a few minutes |
| E1: test at epoch 100 | `python src/eval_ssl_final.py` | 1 min |
| B1, tuning, E2, E3 | `python src/run_metric.py all --ssl_ckpt checkpoints/vicreg_lr1e-5_last.pt --ssl_name ssl:vicreg` | 4.8 h |
| E2: triplet, semi-hard mining | `./scripts/run_triplet_sh.sh pilot`, then `./scripts/run_triplet_sh.sh` | 1.8 h |
| E2: collapse check | `python src/check_collapse.py` | 1 min |
| E4 | `python src/e4_ann.py --ckpt checkpoints/metric/E2_proxy_anchor_ssl_s2.pt` | a few minutes |
| Data checks | `python src/check_data.py` | 15 s |
| E4: share of own copies | `python src/e4_check.py --ckpt checkpoints/metric/E2_proxy_anchor_ssl_s2.pt` | 1 min |
| E5: t-SNE, failures | `python src/e5_analysis.py --ssl_ckpt checkpoints/vicreg_lr1e-5_last.pt --best_ckpt checkpoints/metric/E2_proxy_anchor_ssl_s2.pt` | a few minutes |
| E5: own question | `./scripts/run_e53.sh` | 0.9 h |
| Bonus: DINOv2 | `python src/dinov2_open.py` | a few minutes |
| Tables and plots | `python src/make_report.py` | seconds |

- The `.sh` files use the Python in `~/miniconda3/envs/cv-hw4/bin`. Change that path if your environment is elsewhere.
- `dinov2_open.py` reads DINOv2 from the local `torch.hub` folder and does not download it. Get it once with
  `python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')"`.

## Tables of the report

```bash
python report/make_tables.py
```

`make_tables.py` writes all tables of the report from the logs. No table is typed by hand.

## Files

| Path | Content |
| :-- | :-- |
| `report/` | `make_tables.py` and the tables of the report (LaTeX); the report itself is submitted separately |
| `results.json` | every scored run |
| `compute_log.csv` | minutes and device of every run |
| `src/` | all Python code, see below |
| `scripts/` | shell scripts for the long training runs |
| `logs/` | training curves (CSV), run summaries with the full configuration (JSON), console output |
| `figures/`, `tables/` | plots and tables made by the code |
| `course/` | the assignment and the starter notebook |
| `checkpoints/`, `data/` | not in the repository, see [Checkpoints](#checkpoints) and [Setup](#setup) |

Code in `src/`:

| Step | File | Content |
| :-- | :-- | :-- |
| Shared | `retrieval_eval.py` | course file: splits and metrics, not modified |
| | `common.py` | data, augmentations, checkpoints, linear probe (from the starter notebook) |
| Data | `prep_data.py`, `check_data.py` | download and image cache; leaks between splits, labels, pictures of real batches |
| E0 | `run_baselines.py` | B0 and B2 |
| E1 | `train_ssl.py` | SimCLR and VICReg |
| | `eval_ssl_final.py` | test score of the epoch-100 SSL models |
| E2, E3 | `train_metric.py` | one supervised run: cross-entropy, triplet, Proxy-Anchor |
| | `run_metric.py` | the B1, tuning, E2 and E3 schedule |
| | `check_collapse.py` | collapse check on val |
| E4 | `e4_ann.py`, `e4_check.py` | HNSW against exact search; share of own copies in the top 10 |
| E5 | `e5_analysis.py`, `e5_tsne.py` | t-SNE and failure cases |
| Bonus | `dinov2_open.py` | frozen DINOv2 features |
| Report | `make_report.py` | main table and plots, and `--recompute` |

## Checkpoints

The checkpoints are not in the repository. The link to them is in the submitted report. Put the files into `checkpoints/` in the
main folder and keep the `metric/` subfolder. The download has all files of `checkpoints/metric/` and the two SSL models used in
the report (`simclr_lr1e-5_last.pt`, `vicreg_lr1e-5_last.pt`). The other files listed below are not in it.

All files use the starter's format (`backbone`, optional `head`, ...) and load with `load_backbone`. The exception is
`checkpoints/open/`: these files hold only the linear heads for the frozen features.

- `checkpoints/<ssl run>_last.pt`: epoch 100. `vicreg_lr1e-5_last.pt` is the SSL model used in E2, E3 and E5.
- `checkpoints/<ssl run>_best_ssl.pt`: best validation epoch after epoch 0 (only for the frozen-BN runs).
- `checkpoints/metric/<run>.pt`: best validation epoch of a B1, tuning, E2, E3 or E5.3 run.

## Notes on `results.json`

- `E1_simclr_frozen`, `E1_vicreg_frozen`, `E1_simclr_lr1e-5_frozen` and `E1_vicreg_lr1e-5_frozen` repeat B2. In these
  runs epoch 0 (the ImageNet weights) had the best validation score, so epoch 0 was scored.
- The four `E1_*_fbn*_frozen` rows are from epoch 5.
- The report uses `E1_simclr_lr1e-5_ep100_frozen` and `E1_vicreg_lr1e-5_ep100_frozen`.
- `diag_bn_*` files in `logs/` and `checkpoints/` are short diagnostic runs. They have no test score.
