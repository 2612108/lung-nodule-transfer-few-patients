#!/bin/bash
# Bài 9 Amendment A6 (post hoc): official LUNA25 3D baseline fine-tuned on DLCS folds (75 runs).
cd ~/paper_tl; PY=~/paper_fm/venv/bin/python
for r in 0 1 2; do for f in 0 1 2 3 4; do for s in 100 200 400 800 all; do
  [ -f results/dlcs_runs/pubft_${s}_${r}_${f}.npz ] && continue
  $PY src/train_dlcs_pub.py $s $r $f >> logs/a6.log 2>&1 || echo "FAIL pubft $s $r $f" >> logs/a6.log
done; done; done
echo A6_DONE >> logs/a6.log
