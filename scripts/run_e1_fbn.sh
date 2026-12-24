#!/bin/sh
# E1 with frozen BatchNorm statistics in the backbone (lr_backbone 1e-5, 100 epochs, batch 128 as before).
# Reason: with backbone weights fixed, updating the BN statistics alone lowers val mAP@R from 0.437 to 0.38.
#   pair 1: default augmentations + frozen BN   (compare with *_lr1e-5: effect of BN)
#   pair 2: crop + flip only      + frozen BN   (compare with pair 1: effect of color augmentation)
# If it stops, run it again: unfinished runs resume, finished runs are skipped.
cd "$(dirname "$0")/.."
export PATH="$HOME/miniconda3/envs/cv-hw4/bin:$PATH"   # use the cv-hw4 Python even if the env is not active
mkdir -p logs
caffeinate -is sh -c '
  C="--epochs 100 --batch_size 128 --lr_backbone 1e-5 --freeze_bn"
  python -m src.e1_ssl.train_ssl --method simclr $C --run_name simclr_fbn &&
  python -m src.e1_ssl.train_ssl --method vicreg $C --run_name vicreg_fbn &&
  python -m src.e1_ssl.train_ssl --method simclr $C --aug crop_flip --run_name simclr_fbn_cropflip &&
  python -m src.e1_ssl.train_ssl --method vicreg $C --aug crop_flip --run_name vicreg_fbn_cropflip
' 2>&1 | tee -a logs/e1_fbn_night.log
