"""Bài 9 Amendment A4 (07/12/2026): FMCIB end-to-end fine-tuning arm (fmcibft); same analysis as the head-retraining arm on the same DLCS folds (BN statistics frozen,
as in the LUNA25 analysis). Cross-fitted patient AUC (mean of 3 repeats), 10,000 paired patient bootstrap resamples (same
seed as analyze_dlcs3), differences vs scratch, last, full, zero-shot, diameter, Lung-RADS; diameter strata; out-of-fold
stacking with diameter. Output results/summary_dlcs_fmcibft.json."""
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
for a in ("fmcibft", "scratch", "last", "full", "head"):
    for s in SZ:
        for r in REP:
            sc = np.full(NP, np.nan)
            for f in range(5):
                z = np.load(f"{H}/results/dlcs_runs/{a}_{s}_{r}_{f}.npz"); tp = np.unique(inv[z["test"]]); sp = pmax(z["dlcs"]); sc[tp] = sp[tp]
            CF[(a, s, r)] = sc
# frozen FMCIB probe on the same subsets (as analyze_dlcs3)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
FD, G2, y = g["FD"], g["G"], g["y"]
for s in SZ:
    for r in REP:
        sc = np.full(NP, np.nan)
        for f in range(5):
            tr, te, n = G2["subset"](s, r, f)
            pr = make_pipeline(StandardScaler(), LogisticRegression(C=3e-4, max_iter=3000, class_weight="balanced")).fit(FD[tr], y[tr])
            sp = pmax(pr.predict_proba(FD)[:, 1]); tp = np.unique(inv[te]); sc[tp] = sp[tp]
        CF[("fmcibprobe", s, r)] = sc
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
def auc(yy, ss): r = rankdata(ss); n1 = yy.sum(); n0 = len(yy) - n1; return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rng = np.random.RandomState(31); NB = 10000; BS = rng.randint(0, NP, (NB, NP))
def boot(scores, m=None):
    m = np.ones(NP, bool) if m is None else m
    pt = np.mean([auc(yP[m], s[m]) for s in scores]); bs = np.array([np.mean([auc(yP[b][m[b]], s[b][m[b]]) for s in scores]) for b in BS]); return pt, bs
def ci(pt, bs): return [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def pv(d): return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
def lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def stack(score, other, seed):
    X = np.c_[other, lg(score)]; o = np.full(NP, np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, yP):
        o[te] = LogisticRegression(C=1e6, max_iter=1000).fit(X[tr], yP[tr]).decision_function(X[te])
    return o
REF = {"zeroshot": boot(ZS), "size": boot([sizeP]), "lungrads": boot([LR])}
out = {"cells": {}}
STR = {"<8 mm": sizeP < 8, "8-15 mm": (sizeP >= 8) & (sizeP < 15), ">=15 mm": sizeP >= 15}
for s in SZ:
    h = boot([CF[("fmcibft", s, r)] for r in REP]); e = {"auc": ci(*h)}
    for a in ("scratch", "last", "full", "head", "fmcibprobe"):
        o = boot([CF[(a, s, r)] for r in REP]); e[f"vs_{a}"] = ci(h[0] - o[0], h[1] - o[1]); e[f"p_vs_{a}"] = pv(h[1] - o[1])
    for k, v in REF.items(): e[f"vs_{k}"] = ci(h[0] - v[0], h[1] - v[1]); e[f"p_vs_{k}"] = pv(h[1] - v[1])
    st = boot([stack(CF[("fmcibft", s, r)], np.log(sizeP)[:, None], 5000 + r) for r in REP]); e["stack_vs_size"] = ci(st[0] - REF["size"][0], st[1] - REF["size"][1])
    e["strata"] = {t: float(np.mean([auc(yP[m], CF[("fmcibft", s, r)][m]) for r in REP])) for t, m in STR.items()}
    e["repeat_aucs"] = [float(auc(yP, CF[("fmcibft", s, r)])) for r in REP]
    out["cells"][s] = e; print(s, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in e.items() if k != "strata"}), flush=True)
json.dump(out, open(f"{H}/results/summary_dlcs_fmcibft.json", "w"), indent=1)
