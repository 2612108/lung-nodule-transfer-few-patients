#!/bin/bash
# Bài 9 Amendment A8: (1) nested tuning, 225 cells; (2) repeats 3-9 of scratch/last/full, 525 runs.
cd ~/paper_tl; PY=~/paper_fm/venv/bin/python
for s in 100 200 400 800 all; do for r in 0 1 2; do for f in 0 1 2 3 4; do for a in scratch last full; do
  [ -f results/dlcs_runs/${a}N_${s}_${r}_${f}.npz ] && continue
  $PY src/train_dlcs_nested.py $a $s $r $f >> logs/a8.log 2>&1 || echo "FAIL nested $a $s $r $f" >> logs/a8.log
done; done; done; done
echo A8_NESTED_DONE >> logs/a8.log
for r in 3 4 5 6 7 8 9; do for f in 0 1 2 3 4; do for s in 100 200 400 800 all; do for a in scratch last full; do
  [ -f results/dlcs_runs/${a}_${s}_${r}_${f}.npz ] && continue
  $PY src/train_dlcs.py $a $s $r $f >> logs/a8.log 2>&1 || echo "FAIL rep $a $s $r $f" >> logs/a8.log
done; done; done; done
echo A8_DONE >> logs/a8.log
