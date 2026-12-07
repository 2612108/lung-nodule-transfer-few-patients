#!/bin/bash
# Bài 9 Amendment A7 (post hoc): scratch with the quarter-length schedule (45 runs).
cd ~/paper_tl; PY=~/paper_fm/venv/bin/python
for r in 0 1 2; do for f in 0 1 2 3 4; do for s in 100 200 400; do
  [ -f results/dlcs_runs/scratchS_${s}_${r}_${f}.npz ] && continue
  $PY src/train_dlcs.py scratchS $s $r $f >> logs/a7.log 2>&1 || echo "FAIL scratchS $s $r $f" >> logs/a7.log
done; done; done
echo A7_DONE >> logs/a7.log
