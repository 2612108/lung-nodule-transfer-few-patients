"""Bài 9 Amendment A5 (post hoc, 07/12/2026): (i) lunafull arm (full fine-tuning from the LUNA25-trained model) vs its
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
for a in ("lunafull", "scratch", "last", "full"):
    for s in SZ:
        for r in REP: CF[(a, s, r)] = cf(a, s, r)
for a in ("lastS", "fullS"):
    for s in SZ[:3]:
        for r in REP: CF[(a, s, r)] = cf(a, s, r)
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
LS = [pmax(np.load(f"{H}/results/runs_a5/full_1.0_{k}.npz")["dlcs"]) for k in range(3)]  # the three LUNA25 source models (unchanged)
ORIG = [pmax(np.load(f"{H}/results/runs/full_1.0_{k}.npz")["dlcs"]) for k in range(3)]
def auc(yy, ss): r = rankdata(ss); n1 = yy.sum(); n0 = len(yy) - n1; return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rng = np.random.RandomState(31); NB = 10000; BS = rng.randint(0, NP, (NB, NP))
def boot(scores):
    pt = np.mean([auc(yP, s) for s in scores]); bs = np.array([np.mean([auc(yP[b], s[b]) for s in scores]) for b in BS]); return pt, bs
def ci(pt, bs): return [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def pv(d): return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
def lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def stack(score, other, seed):
    X = np.c_[other, lg(score)]; o = np.full(NP, np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, yP):
        o[te] = LogisticRegression(C=1e6, max_iter=1000).fit(X[tr], yP[tr]).decision_function(X[te])
    return o
out = {"source_check": {"corr_with_stored": [float(np.corrcoef(a_, b_)[0, 1]) for a_, b_ in zip(LS, ORIG)],
                        "auc_new": [float(auc(yP, x)) for x in LS], "auc_stored": [float(auc(yP, x)) for x in ORIG]}, "lunafull": {}, "short": {}, "twolevel": {}}
print(out["source_check"], flush=True)
REF = {"zeroshot": boot(ZS), "lunasource": boot(LS), "size": boot([sizeP]), "lungrads": boot([LR])}
out["lunasource_auc"] = ci(*REF["lunasource"])
def diff(h, o): return ci(h[0] - o[0], h[1] - o[1]), pv(h[1] - o[1])
for s in SZ:
    h = boot([CF[("lunafull", s, r)] for r in REP]); e = {"auc": ci(*h)}
    for a in ("scratch", "full"): e[f"vs_{a}"], e[f"p_vs_{a}"] = diff(h, boot([CF[(a, s, r)] for r in REP]))
    for k, v in REF.items(): e[f"vs_{k}"], e[f"p_vs_{k}"] = diff(h, v)
    st = boot([stack(CF[("lunafull", s, r)], np.log(sizeP)[:, None], 5000 + r) for r in REP]); e["stack_vs_size"] = ci(st[0] - REF["size"][0], st[1] - REF["size"][1])
    e["repeat_aucs"] = [float(auc(yP, CF[("lunafull", s, r)])) for r in REP]
    out["lunafull"][s] = e; print("lunafull", s, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in e.items()}), flush=True)
for a, base in (("lastS", "last"), ("fullS", "full")):
    for s in SZ[:3]:
        h = boot([CF[(a, s, r)] for r in REP]); e = {"auc": ci(*h)}
        e["vs_standard"], e["p_vs_standard"] = diff(h, boot([CF[(base, s, r)] for r in REP]))
        e["vs_scratch"], e["p_vs_scratch"] = diff(h, boot([CF[("scratch", s, r)] for r in REP]))
        e["vs_zeroshot"], e["p_vs_zeroshot"] = diff(h, REF["zeroshot"])
        out["short"][f"{a}|{s}"] = e; print(a, s, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in e.items()}), flush=True)
# two-level bootstrap: resample the 3 repeats (and the 3 zero-shot source models) with replacement, then patients
r2 = np.random.RandomState(77); NB2 = 2000; BP = r2.randint(0, NP, (NB2, NP)); BR = r2.randint(0, 3, (NB2, 3)); BZ = r2.randint(0, 3, (NB2, 3))
AU = {}
def aucs_boot(scores, idx):  # per-replicate mean AUC over resampled members
    A = np.array([[auc(yP[b], s[b]) for s in scores] for b in BP]); return A, np.array([A[i, idx[i]].mean() for i in range(NB2)]), np.mean([auc(yP, s) for s in scores])
zA, zb, zp = aucs_boot(ZS, BZ); sA, sb, sp_ = aucs_boot([sizeP] * 3, BR)
for a in ("scratch", "last", "full"):
    for s in SZ:
        _, bb, pt = aucs_boot([CF[(a, s, r)] for r in REP], BR); AU[(a, s)] = (pt, bb)
for s in SZ:
    for a in ("last", "full"):
        pt, bb = AU[(a, s)]; ps, bs_ = AU[("scratch", s)]
        out["twolevel"][f"{a}|{s}|vs_scratch"] = ci(pt - ps, bb - bs_); out["twolevel"][f"{a}|{s}|vs_zeroshot"] = ci(pt - zp, bb - zb)
    for a in ("scratch", "last", "full"):
        pt, bb = AU[(a, s)]; out["twolevel"][f"{a}|{s}|vs_size"] = ci(pt - sp_, bb - sb); out["twolevel"][f"{a}|{s}|auc"] = ci(pt, bb)
print(json.dumps({k: np.round(v, 3).tolist() for k, v in out["twolevel"].items()}), flush=True)
json.dump(out, open(f"{H}/results/summary_a5.json", "w"), indent=1)
