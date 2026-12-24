#!/bin/sh
# E2, second version of the triplet loss: semi-hard mining instead of batch-hard.
# Reason: all batch-hard runs collapsed (train loss stays at the margin 0.2, mean cosine of val images 0.996-0.9998).
# The decision was made from the training loss and val. Everything else is as in E2.
#   ./scripts/run_triplet_sh.sh pilot   one tuning run (about 9 min) and the collapse check
#   ./scripts/run_triplet_sh.sh         the other 5 tuning runs and the 6 final runs (about 1 h 40 min)
# If it stops, run it again: finished runs are skipped, the interrupted one starts from the beginning.
cd "$(dirname "$0")/.." || exit 1
PY="$HOME/miniconda3/envs/cv-hw4/bin/python"
SSL="--ssl_ckpt checkpoints/vicreg_lr1e-5_last.pt --ssl_name ssl:vicreg"
{
  if [ "$1" = "pilot" ]; then
    caffeinate -is "$PY" -m src.e2_e3_metric.train_metric --loss triplet_sh --init checkpoints/vicreg_lr1e-5_last.pt \
      --init_name ssl:vicreg --lr_backbone 1e-4 --no_test --run_name tune_triplet_sh_ssl_lr1e-4 &&
    "$PY" -m src.e2_e3_metric.check_collapse
  else
    caffeinate -is "$PY" -m src.e2_e3_metric.run_metric tune --losses triplet_sh $SSL &&
    caffeinate -is "$PY" -m src.e2_e3_metric.run_metric e2 --losses triplet_sh $SSL &&
    "$PY" -m src.e2_e3_metric.check_collapse
  fi
} 2>&1 | tee -a logs/triplet_sh.log
