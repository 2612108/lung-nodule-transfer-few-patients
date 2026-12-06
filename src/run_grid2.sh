#!/bin/bash
# Bài 9 Amendment A2 grid: main arms for subsets k=3..9, then A1 sensitivity arms (headR/lastR/fullR) at 5%/10% for k=0..9.
cd ~/paper_tl
for s in 3 4 5 6 7 8 9; do for f in 0.05 0.1 0.25 0.5 1.0; do for a in scratch head last full; do
  [ -f results/runs/${a}_${f}_${s}.npz ] && continue
  ~/paper_fm/venv/bin/python src/train_tl.py $a $f $s 2>&1 | grep "^{" >> logs/grid2.log
done; done; done
for s in 0 1 2 3 4 5 6 7 8 9; do for f in 0.05 0.1; do for a in headR lastR fullR; do
  [ -f results/runs/${a}_${f}_${s}.npz ] && continue
  ~/paper_fm/venv/bin/python src/train_tl.py $a $f $s 2>&1 | grep "^{" >> logs/grid2.log
done; done; done
echo GRID2_DONE >> logs/grid2.log
