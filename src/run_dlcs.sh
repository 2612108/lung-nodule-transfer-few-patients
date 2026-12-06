#!/bin/bash
# Amendment A3 grid: 3 arms x 5 sizes x 3 repeats x 5 folds (one GPU job at a time)
cd ~/paper_tl
for r in 0 1 2; do for f in 0 1 2 3 4; do for s in 100 200 400 800 all; do for a in scratch last full; do
  ~/paper_fm/venv/bin/python src/train_dlcs.py $a $s $r $f >> logs/dlcs_grid.log 2>&1 || echo "FAIL $a $s $r $f" >> logs/dlcs_grid.log
done; done; done; done
echo DLCS_GRID_DONE >> logs/dlcs_grid.log
