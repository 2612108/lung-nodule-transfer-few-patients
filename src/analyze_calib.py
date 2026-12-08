"""Bài 9 Amendment A8.3: calibration intercept/slope and sensitivity at 90% specificity (patient level). Header from A7: the quarter-length schedule (scratchS) vs scratch, lastS/fullS vs scratchS,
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
import glob as _g
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
def lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def calib(yy, p):
    x = lg(p); b = np.zeros(2)  # slope model: logit P = b0 + b1 x
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(b[0] + b[1] * x))); W = mu * (1 - mu); J = np.c_[np.ones_like(x), x]
        b = b + np.linalg.solve(J.T @ (J * W[:, None]) + 1e-9 * np.eye(2), J.T @ (yy - mu))
    a = 0.0  # calibration-in-the-large: logit P = a + x (offset)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + x))); a = a + (yy - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    return a, b[1]
def sens90(yy, s): thr = np.quantile(s[yy == 0], 0.9); return float((s[yy == 1] > thr).mean())
rng = np.random.RandomState(41); BS = rng.randint(0, NP, (2000, NP))
def stat(scores, f):
    pt = np.mean([f(yP, s) for s in scores], axis=0); bs = np.array([np.mean([f(yP[b], s[b]) for s in scores], axis=0) for b in BS])
    return np.asarray(pt), bs
def summarize(scores, prob=True):
    e = {}
    pt, bs = stat(scores, sens90); e["sens90"] = [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    if prob:
        pt, bs = stat(scores, lambda yy, s: np.array(calib(yy, s)))
        for i, k in enumerate(("citl", "slope")): e[k] = [float(pt[i]), float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))]
    return e
out = {"zeroshot": summarize(ZS), "size": summarize([sizeP], False), "lungrads": summarize([LR + 1e-6 * sizeP], False)}
arms = [a for a in ("scratch", "last", "full", "scratchN", "lastN", "fullN") if all(os.path.exists(f"{H}/results/dlcs_runs/{a}_{s}_{r}_{f}.npz") for s in SZ for r in REP for f in range(5))]
for a in arms:
    for s in SZ:
        out[f"{a}|{s}"] = summarize([cf(a, s, r) for r in REP]); print(a, s, {k: np.round(v, 3).tolist() for k, v in out[f"{a}|{s}"].items()}, flush=True)
print("zeroshot", out["zeroshot"], "size", out["size"], "lungrads", out["lungrads"])
json.dump(out, open(f"{H}/results/summary_calib.json", "w"), indent=1)
