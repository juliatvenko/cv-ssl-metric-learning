#!/bin/sh
# E1 overnight: SimCLR, then VICReg, 100 epochs each, batch 128 (256 does not fit in 24 GB on MPS), same budget.
# caffeinate keeps the Mac awake while the runs go (keep it on power, lid open).
# If it stops, run the same script again: each run resumes from checkpoints/<method>_last.pt,
# and a finished run only prints "final evaluation was already done".
set -e
cd "$(dirname "$0")/.."
export PATH="$HOME/miniconda3/envs/cv-hw4/bin:$PATH"   # use the cv-hw4 Python even if the env is not active
mkdir -p logs
caffeinate -is sh -c '
  python -m src.e1_ssl.train_ssl --method simclr --epochs 100 --batch_size 128 &&
  python -m src.e1_ssl.train_ssl --method vicreg --epochs 100 --batch_size 128
' 2>&1 | tee -a logs/e1_night.log
