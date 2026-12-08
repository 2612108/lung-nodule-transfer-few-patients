"""Bài 9 post hoc (r13): recalibration-only use of the unchanged (zero-shot) model with n local patients, and cross-fitted
operating thresholds. For every repeat r, fold f and size n (same subsets as the primary arms): fit a logistic recalibration
(intercept + slope on the zero-shot logit; source model (5r+f) mod 3) on the n training patients, apply it to the held-out fold;
set the 90%-specificity threshold on the training patients' negatives for zero-shot, diameter and Lung-RADS, apply it to the
held-out fold. Pool held-out folds, average over the three repeats; 2000 patient bootstrap CIs. Output results/summary_recal.json."""
import os, sys, json, numpy as np
sys.argv = ["x"]; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(f"{H}/src/analyze_dlcs3.py").read().split("# (1) FMCIB probe on the same subsets")[0]
g = {"__file__": f"{H}/src/analyze_dlcs3.py", "__name__": "a3"}; exec(src, g)
NP, inv, yP, sizeP, LR, pmax, SZ, REP = g["NP"], g["inv"], g["yP"], g["sizeP"], g["LR"], g["pmax"], g["SZ"], g["REP"]
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
def lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def fit(x, yy):
    b = np.zeros(2)
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(b[0] + b[1] * x))); W = mu * (1 - mu); J = np.c_[np.ones_like(x), x]
        b = b + np.linalg.solve(J.T @ (J * W[:, None]) + 1e-6 * np.eye(2), J.T @ (yy - mu))
    return b
def calib(yy, p):
    x = lg(p); b = fit(x, yy); a = 0.0
    for _ in range(50): mu = 1 / (1 + np.exp(-(a + x))); a = a + (yy - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    return np.array([a, b[1]])
P = {}  # (size, r) -> dict of pooled held-out arrays
for s in SZ:
    for r in REP:
        rec = np.full(NP, np.nan); hit = {k: np.full(NP, np.nan) for k in ("zeroshot", "size", "lungrads")}
        for f in range(5):
            z = np.load(f"{H}/results/dlcs_runs/scratch_{s}_{r}_{f}.npz"); tr = np.unique(inv[z["train"]]); te = np.unique(inv[z["test"]])
            zs = ZS[(5 * r + f) % 3]; b = fit(lg(zs[tr]), yP[tr]); rec[te] = 1 / (1 + np.exp(-(b[0] + b[1] * lg(zs[te]))))
            for k, sc in (("zeroshot", zs), ("size", sizeP), ("lungrads", LR + 1e-6 * sizeP)):
                thr = np.quantile(sc[tr][yP[tr] == 0], 0.9); hit[k][te] = (sc[te] > thr).astype(float)
        P[(s, r)] = (rec, hit)
rng = np.random.RandomState(43); BS = rng.randint(0, NP, (2000, NP))
def ci(pt, bs): return [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def stat(fun, arrays):
    pt = np.mean([fun(np.arange(NP), a) for a in arrays], axis=0); bs = np.array([np.mean([fun(b, a) for a in arrays], axis=0) for b in BS]); return pt, bs
out = {"unrecalibrated_zeroshot": {}}
pt, bs = stat(lambda b, p: calib(yP[b], p[b]), ZS); out["unrecalibrated_zeroshot"] = {"citl": ci(pt[0], bs[:, 0]), "slope": ci(pt[1], bs[:, 1])}
for s in SZ:
    e = {}
    pt, bs = stat(lambda b, p: calib(yP[b], p[b]), [P[(s, r)][0] for r in REP]); e["recal_citl"] = ci(pt[0], bs[:, 0]); e["recal_slope"] = ci(pt[1], bs[:, 1])
    for k in ("zeroshot", "size", "lungrads"):
        H_ = [P[(s, r)][1][k] for r in REP]
        pt, bs = stat(lambda b, h: np.array([h[b][yP[b] == 1].mean(), 1 - h[b][yP[b] == 0].mean()]), H_)
        e[f"{k}_sens"] = ci(pt[0], bs[:, 0]); e[f"{k}_spec"] = ci(pt[1], bs[:, 1])
    out[s] = e; print(s, {k: np.round(v, 3).tolist() for k, v in e.items()}, flush=True)
print("unrecal", out["unrecalibrated_zeroshot"])
json.dump(out, open(f"{H}/results/summary_recal.json", "w"), indent=1)
