"""Bài 9 Spearman correlation of patient scores with patient diameter (descriptive, r12). Header from A7: the quarter-length schedule (scratchS) vs scratch, lastS/fullS vs scratchS,
scratchS vs zero-shot and diameter at 100/200/400. Output results/summary_a7.json. (Header reused from A5:)
Bài 9 Amendment A5 (post hoc, 07/12/2026): (i) lunafull arm (full fine-tuning from the LUNA25-trained model) vs its
unchanged source, LIDC full fine-tuning, zero-shot, diameter, Lung-RADS, stacking; (ii) short schedule lastS/fullS vs the
standard schedule, scratch and zero-shot at 100/200/400; (iii) two-level (repeat x patient) bootstrap for the primary
comparisons. Output results/summary_a5.json."""

import os, sys, json, numpy as np
sys.argv = ["x"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("a3", f"{H}/src/analyze_dlcs3.py")
src = open(f"{H}/src/analyze_dlcs3.py").read().split("# (1) FMCIB probe on the same subsets")[0]
g = {"__file__": f"{H}/src/analyze_dlcs3.py", "__name__": "a3"}; exec(src, g)
NP, inv, yP, sizeP, LR, pmax, SZ, REP = g["NP"], g["inv"], g["yP"], g["sizeP"], g["LR"], g["pmax"], g["SZ"], g["REP"]
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
CF = {}
def cf(a, s, r):
    sc = np.full(NP, np.nan)
    for f in range(5):
        z = np.load(f"{H}/results/dlcs_runs/{a}_{s}_{r}_{f}.npz"); tp = np.unique(inv[z["test"]]); sp = pmax(z["dlcs"]); sc[tp] = sp[tp]
    return sc
from scipy.stats import spearmanr
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
out = {"zeroshot": float(np.mean([spearmanr(z, sizeP)[0] for z in ZS]))}
for a in ("scratch", "last", "full"):
    for s in SZ: out[f"{a}|{s}"] = float(np.mean([spearmanr(cf(a, s, r), sizeP)[0] for r in REP]))
out["lungrads"] = float(spearmanr(LR, sizeP)[0])
print(json.dumps({k: round(v, 3) for k, v in out.items()}))
json.dump(out, open(f"{H}/results/summary_sizecorr.json", "w"), indent=1)
