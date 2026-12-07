"""Bài 9, after mock review r5 (07/12/2026), CPU only, all post hoc:
(1) FMCIB probe arm on the SAME DLCS folds/subsets as the primary grid (StandardScaler + logistic regression, C = 3e-4,
    class-balanced = the protocol's FMCIB probe settings), cross-fitted patient AUC;
(2) out-of-fold stacking: second-level 5-fold CV (patients, stratified) of logistic [log diameter, logit score] and
    [Lung-RADS, logit score] on the pooled cross-fitted scores (no score is ever from a model that saw the patient);
(3) AUC within Lung-RADS categories 2, 3, 4A, 4B/4X;
(4) 10,000 paired patient bootstrap resamples (fast rank AUC) and Holm adjustment for the primary family (35 tests).
Output results/summary_dlcs3.json."""
import os, sys, json, glob, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_src = open(f"{H}/src/train_dlcs.py").read().split("def main")[0].replace("import train_tl as T", "").replace("R = T.R; dev = T.dev; H = T.H", "")
G = {"__file__": f"{H}/src/train_dlcs.py"}; exec(_src, G)
ids, pid, y = G["ids"], G["pid"], G["y"]
A = pd.read_csv("/media/smart/USB_SSD/duke/DLCSD24_Annotations.csv")
diam = ids.merge(A[["nodule_id", "w", "h"]], on="nodule_id", how="left")[["w", "h"]].max(axis=1).values
pats, inv = np.unique(pid, return_inverse=True); NP = len(pats); yP = np.zeros(NP, int); np.maximum.at(yP, inv, y)
def pmax(s): o = np.full(NP, -np.inf); np.maximum.at(o, inv, s); return o
sizeP = pmax(diam)
D = pd.read_csv(os.path.expanduser("~/paper8/data/dlcs_patient.csv")).set_index("patient-id").reindex(pats); assert (D.y.values == yP).all()
LRc = D.lungrads.astype(str).values; LR = pd.Series(LRc).map({"1": 1, "2": 2, "3": 3, "4A": 4, "4B": 5, "4X": 6}).values.astype(float)
z = np.load(os.path.expanduser("~/paper8/data/dlcs_fmcib_feats.npz"), allow_pickle=True)
FD = pd.DataFrame(z["feats"], index=z["nodule_id"]).reindex(ids.nodule_id).values; assert not np.isnan(FD).any()
SZ = ["100", "200", "400", "800", "all"]; REP = [0, 1, 2]; ARMS = ["scratch", "last", "full"]
# (1) FMCIB probe on the same subsets
CF = {}
for s in SZ:
    for r in REP:
        sc = np.full(NP, np.nan)
        for f in range(5):
            tr, te, n = G["subset"](s, r, f)
            pr = make_pipeline(StandardScaler(), LogisticRegression(C=3e-4, max_iter=3000, class_weight="balanced")).fit(FD[tr], y[tr])
            sp = pmax(pr.predict_proba(FD)[:, 1]); tp = np.unique(inv[te]); sc[tp] = sp[tp]
        CF[("fmcib", s, r)] = sc
    print("fmcib", s, flush=True)
for a in ARMS:
    for s in SZ:
        for r in REP:
            sc = np.full(NP, np.nan)
            for f in range(5):
                zz = np.load(f"{H}/results/dlcs_runs/{a}_{s}_{r}_{f}.npz"); tp = np.unique(inv[zz["test"]]); sp = pmax(zz["dlcs"]); sc[tp] = sp[tp]
            CF[(a, s, r)] = sc
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
def lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
# (2) out-of-fold stacking (second level)
def stack(score, other, seed):
    X = np.c_[other, lg(score)]; o = np.full(NP, np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, yP):
        o[te] = LogisticRegression(C=1e6, max_iter=1000).fit(X[tr], yP[tr]).decision_function(X[te])
    return o
ST_S, ST_L = {}, {}
for k, sc in CF.items():
    ST_S[k] = stack(sc, np.log(sizeP)[:, None], 5000 + k[2]); ST_L[k] = stack(sc, LR[:, None], 6000 + k[2])
ZST_S = [stack(s_, np.log(sizeP)[:, None], 5100 + i) for i, s_ in enumerate(ZS)]
# fast AUC by ranks
def auc(yy, ss):
    r = rankdata(ss); n1 = yy.sum(); n0 = len(yy) - n1; return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rng = np.random.RandomState(31); NB = 10000; BS = rng.randint(0, NP, (NB, NP))
def boot(scores):
    pt = np.mean([auc(yP, s) for s in scores])
    bs = np.array([np.mean([auc(yP[b], s[b]) for s in scores]) for b in BS]); return pt, bs
def ci(pt, bs): return [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def pv(d): return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
REF = {"zeroshot": boot(ZS), "size": boot([sizeP]), "lungrads": boot([LR])}
M = {(a, s): boot([CF[(a, s, r)] for r in REP]) for a in ARMS + ["fmcib"] for s in SZ}
print("boot main done", flush=True)
out = {"ref": {k: ci(*v) for k, v in REF.items()}, "cells": {}}
for (a, s), g in M.items():
    e = {"auc": ci(*g), "vs_zeroshot": ci(g[0] - REF["zeroshot"][0], g[1] - REF["zeroshot"][1]),
         "vs_size": ci(g[0] - REF["size"][0], g[1] - REF["size"][1]), "vs_lungrads": ci(g[0] - REF["lungrads"][0], g[1] - REF["lungrads"][1])}
    if a != "scratch": e["vs_scratch"] = ci(g[0] - M[("scratch", s)][0], g[1] - M[("scratch", s)][1])
    if a == "fmcib":
        for b_ in ("last", "full"): e[f"vs_{b_}"] = ci(g[0] - M[(b_, s)][0], g[1] - M[(b_, s)][1])
    out["cells"][f"{a}|{s}"] = e
# Holm with 10k resamples (same family as before)
fam = {}
for s in SZ:
    for a in ("last", "full"):
        fam[f"{a}|{s}|vs_scratch"] = M[(a, s)][1] - M[("scratch", s)][1]; fam[f"{a}|{s}|vs_zeroshot"] = M[(a, s)][1] - REF["zeroshot"][1]
    for a in ARMS: fam[f"{a}|{s}|vs_size"] = M[(a, s)][1] - REF["size"][1]
P = {k: pv(d) for k, d in fam.items()}; order = sorted(P, key=P.get); mx = 0; PH = {}
for i, k in enumerate(order): mx = max(mx, min(1.0, (len(order) - i) * P[k])); PH[k] = mx
out["family"] = {k: {"p": P[k], "p_holm": PH[k]} for k in P}
# stacking AUCs (point + CI) vs reference
def bt1(s_): return boot([s_])
out["stack_size"] = {}; out["stack_lr"] = {}
for a in ARMS + ["fmcib"]:
    for s in SZ:
        g = boot([ST_S[(a, s, r)] for r in REP]); out["stack_size"][f"{a}|{s}"] = {"auc": ci(*g), "vs_size": ci(g[0] - REF["size"][0], g[1] - REF["size"][1])}
        g = boot([ST_L[(a, s, r)] for r in REP]); out["stack_lr"][f"{a}|{s}"] = {"auc": ci(*g), "vs_lungrads": ci(g[0] - REF["lungrads"][0], g[1] - REF["lungrads"][1])}
    print("stack", a, flush=True)
g = boot(ZST_S); out["stack_size"]["zeroshot"] = {"auc": ci(*g), "vs_size": ci(g[0] - REF["size"][0], g[1] - REF["size"][1])}
# (3) within Lung-RADS categories (point AUCs; counts)
cats = {"2": LRc == "2", "3": LRc == "3", "4A": LRc == "4A", "4B/4X": np.isin(LRc, ["4B", "4X"])}
out["lr_counts"] = {c: int((LRc == c).sum()) for c in ["1", "2", "3", "4A", "4B", "4X"]}
out["lr_cancers"] = {c: int(yP[LRc == c].sum()) for c in ["1", "2", "3", "4A", "4B", "4X"]}
out["within_lr"] = {}
for c, m in cats.items():
    e = {"n": int(m.sum()), "cancers": int(yP[m].sum()), "size": float(auc(yP[m], sizeP[m])), "zeroshot": float(np.mean([auc(yP[m], s_[m]) for s_ in ZS]))}
    for a in ARMS + ["fmcib"]:
        for s in ("100", "all"): e[f"{a}|{s}"] = float(np.mean([auc(yP[m], CF[(a, s, r)][m]) for r in REP]))
    out["within_lr"][c] = e
json.dump(out, open(f"{H}/results/summary_dlcs3.json", "w"), indent=1)
print(json.dumps(out["ref"])); print(json.dumps({k: v for k, v in out["cells"].items() if k.startswith("fmcib")}, indent=0)[:3000])
print("holm<0.05:", sorted(k for k, v in PH.items() if v < 0.05))
print(json.dumps(out["within_lr"], indent=0)); print(out["lr_counts"], out["lr_cancers"])
for k in ("stack_size", "stack_lr"): print(k, {kk: [round(x, 3) for x in v[list(v)[1]]] for kk, v in out[k].items()})
