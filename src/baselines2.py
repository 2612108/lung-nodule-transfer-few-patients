"""Bài 9 A2: size-only and FMCIB probe for subsets k=3..9 (CPU only; reuses cached features and sizes from baselines.npz).
Writes results/baselines2.npz."""
import os, sys, glob, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FM = os.path.expanduser("~/paper_fm/feats"); EXP = os.path.expanduser("~/paper_pathology/exp")
def subset(frac, seed):
    mt = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); pats = np.array(sorted(set(mt["pid"])))
    order = np.random.RandomState(1000 + seed).permutation(pats); keep = set(order[:int(round(frac * len(pats)))])
    return np.where(np.isin(mt["pid"], list(keep)))[0], mt["label"].astype(int)
B = np.load(f"{H}/results/baselines.npz"); szN, szD = B["szN"], B["szD"]
szL = np.cbrt(6 * np.clip(np.load(f"{FM}/auto_vol.npy"), 0, None) / np.pi)
FL = np.load(f"{FM}/fmcib_luna25.npy"); FN = np.load(f"{H}/results/nlst_fmcib_feats.npy")
fs = sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_ids.csv"))); Dids = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
z = np.load(os.path.expanduser("~/paper8/data/dlcs_fmcib_feats.npz"), allow_pickle=True)
FD = pd.DataFrame(z["feats"], index=z["nodule_id"]).reindex(Dids.nodule_id).values
out = {}
for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
    for s in range(3, 10):
        idx, y = subset(frac, s); yy = y[idx]
        lr = LogisticRegression(C=1e9, max_iter=2000).fit(np.log(np.maximum(szL[idx], .5))[:, None], yy)
        out[f"size_{frac}_{s}_nlst"] = lr.predict_proba(np.log(np.maximum(szN, .5))[:, None])[:, 1]; out[f"size_{frac}_{s}_dlcs"] = lr.predict_proba(np.log(np.maximum(szD, .5))[:, None])[:, 1]
        pr = make_pipeline(StandardScaler(), LogisticRegression(C=3e-4, max_iter=3000, class_weight="balanced")).fit(FL[idx], yy)
        out[f"fmcib_{frac}_{s}_nlst"] = pr.predict_proba(FN)[:, 1]; out[f"fmcib_{frac}_{s}_dlcs"] = pr.predict_proba(FD)[:, 1]
        print(frac, s, flush=True)
np.savez(f"{H}/results/baselines2.npz", **out)
