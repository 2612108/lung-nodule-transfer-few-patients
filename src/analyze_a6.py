"""Bài 9 Amendment A6 (post hoc): official LUNA25 3D baseline (I3D) unchanged (pubzs) and fine-tuned (pubft) on DLCS folds.
Cross-fitted patient AUC (mean of 3 repeats), 10,000 paired patient bootstrap; two-level bootstrap vs pubzs. Output results/summary_a6.json."""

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
for a in ("pubft", "scratch", "last", "full"):
    for s in SZ:
        for r in REP: CF[(a, s, r)] = cf(a, s, r)
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
PZ = pmax(np.load(f"{H}/results/dlcs_runs/pubzs.npz")["dlcs"])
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
def diff(h, o): return ci(h[0] - o[0], h[1] - o[1]), pv(h[1] - o[1])
REF = {"pubzs": boot([PZ]), "zeroshot": boot(ZS), "size": boot([sizeP]), "lungrads": boot([LR])}
out = {"pubzs": {"auc": ci(*REF["pubzs"])}, "pubft": {}, "twolevel": {}}
for k in ("zeroshot", "size", "lungrads"): out["pubzs"][f"vs_{k}"], out["pubzs"][f"p_vs_{k}"] = diff(REF["pubzs"], REF[k])
st = boot([stack(PZ, np.log(sizeP)[:, None], 5200)]); out["pubzs"]["stack_vs_size"] = ci(st[0] - REF["size"][0], st[1] - REF["size"][1])
print("pubzs", json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in out["pubzs"].items()}), flush=True)
for s in SZ:
    h = boot([CF[("pubft", s, r)] for r in REP]); e = {"auc": ci(*h)}
    for a in ("scratch", "last", "full"): e[f"vs_{a}"], e[f"p_vs_{a}"] = diff(h, boot([CF[(a, s, r)] for r in REP]))
    for k, v in REF.items(): e[f"vs_{k}"], e[f"p_vs_{k}"] = diff(h, v)
    st = boot([stack(CF[("pubft", s, r)], np.log(sizeP)[:, None], 5000 + r) for r in REP]); e["stack_vs_size"] = ci(st[0] - REF["size"][0], st[1] - REF["size"][1])
    e["repeat_aucs"] = [float(auc(yP, CF[("pubft", s, r)])) for r in REP]
    out["pubft"][s] = e; print("pubft", s, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in e.items()}), flush=True)
r2 = np.random.RandomState(77); NB2 = 2000; BP = r2.randint(0, NP, (NB2, NP)); BR = r2.randint(0, 3, (NB2, 3))
pz = np.array([auc(yP[b], PZ[b]) for b in BP])
for s in SZ:
    A = np.array([[auc(yP[b], CF[("pubft", s, r)][b]) for r in REP] for b in BP]); bb = np.array([A[i, BR[i]].mean() for i in range(NB2)])
    pt = np.mean([auc(yP, CF[("pubft", s, r)]) for r in REP]); out["twolevel"][s] = ci(pt - auc(yP, PZ), bb - pz)
print("twolevel", json.dumps({k: np.round(v, 3).tolist() for k, v in out["twolevel"].items()}), flush=True)
json.dump(out, open(f"{H}/results/summary_a6.json", "w"), indent=1)
