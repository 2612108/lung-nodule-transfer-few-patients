#!/bin/bash
# Bài 9, post hoc after mock review r6 (07/12/2026): head-retraining arm on the same DLCS folds/subsets (75 runs).
cd ~/paper_tl
for r in 0 1 2; do for f in 0 1 2 3 4; do for s in 100 200 400 800 all; do
  [ -f results/dlcs_runs/head_${s}_${r}_${f}.npz ] && continue
  ~/paper_fm/venv/bin/python src/train_dlcs.py head $s $r $f >> logs/dlcs_head.log 2>&1 || echo "FAIL head $s $r $f" >> logs/dlcs_head.log
done; done; done
echo DLCS_HEAD_DONE >> logs/dlcs_head.log
