"""Bài 9 Amendment A8.1: nested training-only choice of c (scratchN/lastN/fullN) vs the standard arms, vs scratchN, zero-shot and diameter at all sizes; chosen-c distribution. Output results/summary_a8n.json. (Old header:) Bài 9 Amendment A7 (post hoc): scratch with the quarter-length schedule (scratchS) vs scratch, lastS/fullS vs scratchS,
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
for a in ("scratchN", "lastN", "fullN", "scratch", "last", "full"):
    for s in SZ:
        for r in REP: CF[(a, s, r)] = cf(a, s, r)
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
def auc(yy, ss): r = rankdata(ss); n1 = yy.sum(); n0 = len(yy) - n1; return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rng = np.random.RandomState(31); NB = 10000; BS = rng.randint(0, NP, (NB, NP))
def boot(scores):
    pt = np.mean([auc(yP, s) for s in scores]); bs = np.array([np.mean([auc(yP[b], s[b]) for s in scores]) for b in BS]); return pt, bs
def ci(pt, bs): return [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def pv(d): return float(min(1.0, max(2 / (NB + 1), 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (NB + 1))))
def diff(h, o): return ci(h[0] - o[0], h[1] - o[1]), pv(h[1] - o[1])
REF = {"zeroshot": boot(ZS), "size": boot([sizeP])}
L = [json.loads(l) for l in open(f"{H}/logs/nested.jsonl")]
out = {"chosen_c": {}}
for s in SZ:
    hb = {a: boot([CF[(a, s, r)] for r in REP]) for a in ("scratchN", "lastN", "fullN", "scratch", "last", "full")}
    for a in ("scratchN", "lastN", "fullN"):
        e = {"auc": ci(*hb[a])}
        e["vs_standard"], e["p_vs_standard"] = diff(hb[a], hb[a[:-1]])
        for k, v in REF.items(): e[f"vs_{k}"], e[f"p_vs_{k}"] = diff(hb[a], v)
        if a != "scratchN": e["vs_scratchN"], e["p_vs_scratchN"] = diff(hb[a], hb["scratchN"])
        e["repeat_aucs"] = [float(auc(yP, CF[(a, s, r)])) for r in REP]
        cc = [d["chosen_c"] for d in L if d["arm"] == a and d["size"] == s]; e["chosen_c"] = {c: cc.count(c) for c in (15, 30, 60)}
        out[f"{a}_{s}"] = e; print(a, s, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in e.items()}), flush=True)
json.dump(out, open(f"{H}/results/summary_a8n.json", "w"), indent=1)
