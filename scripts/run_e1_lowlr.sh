#!/bin/sh
# E1, second pair: the same SimCLR and VICReg runs with a 10x smaller backbone learning rate (1e-5).
# Reason: with lr_backbone 1e-4, SimCLR val mAP@R fell from 0.437 (epoch 0) to 0.277 at epoch 5.
# Waits until run_e1.sh has finished, so the two never share the GPU and memory.
cd "$(dirname "$0")/.."
export PATH="$HOME/miniconda3/envs/cv-hw4/bin:$PATH"   # use the cv-hw4 Python even if the env is not active
mkdir -p logs
while pgrep -f 'run_e1\.sh' >/dev/null; do sleep 60; done
caffeinate -is sh -c '
  python -m src.e1_ssl.train_ssl --method simclr --epochs 100 --batch_size 128 --lr_backbone 1e-5 --run_name simclr_lr1e-5 &&
  python -m src.e1_ssl.train_ssl --method vicreg --epochs 100 --batch_size 128 --lr_backbone 1e-5 --run_name vicreg_lr1e-5
' 2>&1 | tee -a logs/e1_lowlr_night.log
