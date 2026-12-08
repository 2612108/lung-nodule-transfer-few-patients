"""Bài 9 Amendment A8.2: ten repeats (0-9) of scratch/last/full; patient bootstrap (10,000) and two-level (repeat x patient, 2000) bootstrap; share of repeats below zero-shot / diameter. Output results/summary_a8r.json. (Header from A8.1:) nested training-only choice of c (scratchN/lastN/fullN) vs the standard arms, vs scratchN, zero-shot and diameter at all sizes; chosen-c distribution. Output results/summary_a8n.json. (Old header:) Bài 9 Amendment A7 (post hoc): scratch with the quarter-length schedule (scratchS) vs scratch, lastS/fullS vs scratchS,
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
R10 = list(range(10))
def cf(a, s, r):
    sc = np.full(NP, np.nan)
    for f in range(5):
        z = np.load(f"{H}/results/dlcs_runs/{a}_{s}_{r}_{f}.npz"); tp = np.unique(inv[z["test"]]); sp = pmax(z["dlcs"]); sc[tp] = sp[tp]
    return sc
for a in ("scratch", "last", "full"):
    for s in SZ:
        for r in R10: CF[(a, s, r)] = cf(a, s, r)
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
def auc(yy, ss): r = rankdata(ss); n1 = yy.sum(); n0 = len(yy) - n1; return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rng = np.random.RandomState(31); NB = 10000; BS = rng.randint(0, NP, (NB, NP))
def boot(scores):
    pt = np.mean([auc(yP, s) for s in scores]); bs = np.array([np.mean([auc(yP[b], s[b]) for s in scores]) for b in BS]); return pt, bs
def ci(pt, bs): return [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def pv(d): return float(min(1.0, max(2 / (NB + 1), 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (NB + 1))))
def diff(h, o): return ci(h[0] - o[0], h[1] - o[1]), pv(h[1] - o[1])
REF = {"zeroshot": boot(ZS), "size": boot([sizeP])}
zs_pt = REF["zeroshot"][0]; sz_pt = REF["size"][0]
out = {"single": {}, "twolevel": {}}
HB = {}
for s in SZ:
    for a in ("scratch", "last", "full"): HB[(a, s)] = boot([CF[(a, s, r)] for r in R10])
    for a in ("scratch", "last", "full"):
        h = HB[(a, s)]; e = {"auc": ci(*h)}
        if a != "scratch": e["vs_scratch"], e["p_vs_scratch"] = diff(h, HB[("scratch", s)])
        for k, v in REF.items(): e[f"vs_{k}"], e[f"p_vs_{k}"] = diff(h, v)
        ra = [float(auc(yP, CF[(a, s, r)])) for r in R10]; e["repeat_aucs"] = ra; e["repeat_sd"] = float(np.std(ra, ddof=1))
        e["n_below_zeroshot"] = int(sum(x < zs_pt for x in ra)); e["n_below_size"] = int(sum(x < sz_pt for x in ra))
        e["first3_mean"] = float(np.mean(ra[:3]))
        out["single"][f"{a}|{s}"] = e; print(a, s, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in e.items()}), flush=True)
r2 = np.random.RandomState(77); NB2 = 2000; BP = BS[:NB2]; BR = r2.randint(0, 10, (NB2, 10)); BZ = r2.randint(0, 3, (NB2, 3))
def aucs_boot(scores, idx):
    A = np.array([[auc(yP[b], s[b]) for s in scores] for b in BP]); return np.array([A[i, idx[i]].mean() for i in range(NB2)]), np.mean([auc(yP, s) for s in scores])
zb, zp = aucs_boot(ZS, BZ); sb, sp_ = aucs_boot([sizeP], np.zeros((NB2, 1), int))
AU = {(a, s): aucs_boot([CF[(a, s, r)] for r in R10], BR)[::-1] for a in ("scratch", "last", "full") for s in SZ}
for s in SZ:
    for a in ("scratch", "last", "full"):
        pt, bb = AU[(a, s)]; out["twolevel"][f"{a}|{s}|auc"] = ci(pt, bb)
        out["twolevel"][f"{a}|{s}|vs_zeroshot"] = ci(pt - zp, bb - zb); out["twolevel"][f"{a}|{s}|vs_size"] = ci(pt - sp_, bb - sb)
        if a != "scratch": ps, bs_ = AU[("scratch", s)]; out["twolevel"][f"{a}|{s}|vs_scratch"] = ci(pt - ps, bb - bs_)
print(json.dumps({k: np.round(v, 3).tolist() for k, v in out["twolevel"].items()}), flush=True)
json.dump(out, open(f"{H}/results/summary_a8r.json", "w"), indent=1)
