#!/bin/bash
# Bài 9 main grid: 4 arms x 5 fractions x 3 seeds (Protocol_v1 + A1). Skips runs already present.
cd ~/paper_tl
for s in 0 1 2; do for f in 0.05 0.1 0.25 0.5 1.0; do for a in scratch head last full; do
  [ -f results/runs/${a}_${f}_${s}.npz ] && continue
  ~/paper_fm/venv/bin/python src/train_tl.py $a $f $s 2>&1 | grep "^{" >> logs/grid.log
done; done; done
echo GRID_DONE >> logs/grid.log
