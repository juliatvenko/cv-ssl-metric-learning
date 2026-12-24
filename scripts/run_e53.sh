#!/bin/sh
# E5.3 own question: does color augmentation in SSL hurt the retrieval of bird species?
# The two VICReg backbones (epoch 100, lr 1e-5, frozen BN, seed 0) differ only in the SSL augmentation:
#   color    crop + flip + color jitter + grayscale   (vicreg_fbn)
#   nocolor  crop + flip only                         (vicreg_fbn_cropflip)
# Each one is fine-tuned with Proxy-Anchor exactly as in E2 (backbone lr 3e-5, 3 seeds), test scored once per run.
# The frozen backbones are already compared on val in tables/e1_table.md.
# If it stops, run it again: finished runs are skipped, the interrupted one starts from the beginning.
cd "$(dirname "$0")/.." || exit 1
PY="$HOME/miniconda3/envs/cv-hw4/bin/python"
for seed in 0 1 2; do
  for v in color nocolor; do
    case $v in color) ck=vicreg_fbn ;; nocolor) ck=vicreg_fbn_cropflip ;; esac
    caffeinate -is "$PY" -m src.e2_e3_metric.train_metric --loss proxy_anchor --lr_backbone 3e-5 --seed $seed \
      --init "checkpoints/${ck}_last.pt" --init_name "ssl:$ck" --run_name "E53_${v}_s$seed" "$@" || exit 1
  done
done 2>&1 | tee -a logs/e53.log
