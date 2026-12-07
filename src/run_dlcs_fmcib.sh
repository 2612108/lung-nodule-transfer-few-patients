#!/bin/bash
# Bài 9 Amendment A4: FMCIB end-to-end fine-tuning on DLCS folds (75 runs, ~10 h).
cd ~/paper_tl
for r in 0 1 2; do for f in 0 1 2 3 4; do for s in 100 200 400 800 all; do
  [ -f results/dlcs_runs/fmcibft_${s}_${r}_${f}.npz ] && continue
  ~/paper_fm/venv/bin/python src/train_dlcs_fmcib.py $s $r $f >> logs/dlcs_fmcib.log 2>&1 || echo "FAIL fmcibft $s $r $f" >> logs/dlcs_fmcib.log
done; done; done
echo DLCS_FMCIB_DONE >> logs/dlcs_fmcib.log
