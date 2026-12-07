#!/bin/bash
# Bài 9 Amendment A5 (post hoc): LUNA25 source models with saved weights, lunafull arm (75), short schedule lastS/fullS (90).
cd ~/paper_tl; PY=~/paper_fm/venv/bin/python
for s in 0 1 2; do [ -f weights/full_1.0_$s.pt ] || WSAVE=1 RUNDIR=runs_a5 RUNLOG=runs_a5.jsonl $PY src/train_tl.py full 1.0 $s >> logs/a5.log 2>&1 || echo "FAIL luna $s" >> logs/a5.log; done
for r in 0 1 2; do for f in 0 1 2 3 4; do
  for s in 100 200 400 800 all; do [ -f results/dlcs_runs/lunafull_${s}_${r}_${f}.npz ] || $PY src/train_dlcs.py lunafull $s $r $f >> logs/a5.log 2>&1 || echo "FAIL lunafull $s $r $f" >> logs/a5.log; done
  for a in lastS fullS; do for s in 100 200 400; do [ -f results/dlcs_runs/${a}_${s}_${r}_${f}.npz ] || $PY src/train_dlcs.py $a $s $r $f >> logs/a5.log 2>&1 || echo "FAIL $a $s $r $f" >> logs/a5.log; done; done
done; done
echo A5_DONE >> logs/a5.log
