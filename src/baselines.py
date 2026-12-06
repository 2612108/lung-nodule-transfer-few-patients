"""Bài 9 reference arms on the same nested LUNA25 subsets (Protocol_v1 + A1): zero-shot LIDC model (no target training),
size-only logistic (automatic diameter, same measurement in all cohorts), FMCIB frozen features + logistic probe (C=3e-4).
Writes results/baselines.npz with nodule scores per arm/frac/seed for NLST and DLCS."""
import os, sys, glob, json, numpy as np, pandas as pd, torch
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.expanduser("~/paper_rating3_mbec/exp")); import run_exps as R
sys.path.insert(0, os.path.expanduser("~/paper_fm")); import nlst_eval as NE
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from train_tl import subset, score, EXP, FM
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = {}
P = os.path.expanduser("~/paper4/data/patches"); fs = sorted(glob.glob(f"{P}/*_ids.csv"))
Dids = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
Dc = np.concatenate([np.load(f[:-8] + "_cnn.npy", mmap_mode="r") for f in fs]); Nc = np.load(f"{FM}/nlst_cnn.npy", mmap_mode="r")
# zero-shot LIDC (seed checkpoint s), malignant-class probability
for s in range(3):
    m, fwd0 = R.build("resclf"); m.load_state_dict(torch.load(f"{EXP}/ckpt/resclf_3cls_c32_s{s}.pt", map_location="cpu")); m = m.to(R.dev)
    f2 = lambda mm, x: fwd0(mm, x)[:, [0, 2]] * torch.tensor([0.0, 1.0], device=R.dev) + 0  # placeholder replaced below
    def zs(X):
        m.eval(); o = []
        with torch.no_grad():
            for i in range(0, len(X), 128):
                xb = R.crop(torch.tensor(np.asarray(X[i:i + 128]), device=R.dev).float().unsqueeze(1), 32, False); o.append(torch.softmax(fwd0(m, xb).float(), 1)[:, 2].cpu().numpy())
        return np.concatenate(o)
    out[f"zeroshot_{s}_nlst"] = zs(Nc); out[f"zeroshot_{s}_dlcs"] = zs(Dc)
# automatic size (largest inscribed ball within 5 mm of centre, -400 HU), identical in all cohorts
c = np.array([32, 32, 32]); dist = np.sqrt(((np.indices((64, 64, 64)).T - c) ** 2).sum(-1)).T
def diam_hu(a): e = ndi.distance_transform_edt(a > -400); return 2 * float(e[dist <= 5].max())
NR = np.load(f"{FM}/nlst_raw64.npy", mmap_mode="r"); szN = np.array([diam_hu(NR[i]) for i in range(len(NR))])
szD = np.array([diam_hu(np.asarray(Dc[i], np.float32) * 1400 - 1000) for i in range(len(Dc))])
szL = np.cbrt(6 * np.clip(np.load(f"{FM}/auto_vol.npy"), 0, None) / np.pi)
# FMCIB features
FL = np.load(f"{FM}/fmcib_luna25.npy")
cache = f"{H}/results/nlst_fmcib_feats.npy"
if not os.path.exists(cache):
    FN, _ = NE.fm_features("fmcib", np.load(f"{FM}/nlst_fmcib.npy", mmap_mode="r")); np.save(cache, FN)
FN = np.load(cache); z = np.load(os.path.expanduser("~/paper8/data/dlcs_fmcib_feats.npz"), allow_pickle=True)
FD = pd.DataFrame(z["feats"], index=z["nodule_id"]).reindex(Dids.nodule_id).values
for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
    for s in range(3):
        idx, y = subset(frac, s); yy = y[idx]
        lr = LogisticRegression(C=1e9, max_iter=2000).fit(np.log(np.maximum(szL[idx], .5))[:, None], yy)
        out[f"size_{frac}_{s}_nlst"] = lr.predict_proba(np.log(np.maximum(szN, .5))[:, None])[:, 1]; out[f"size_{frac}_{s}_dlcs"] = lr.predict_proba(np.log(np.maximum(szD, .5))[:, None])[:, 1]
        pr = make_pipeline(StandardScaler(), LogisticRegression(C=3e-4, max_iter=3000, class_weight="balanced")).fit(FL[idx], yy)
        out[f"fmcib_{frac}_{s}_nlst"] = pr.predict_proba(FN)[:, 1]; out[f"fmcib_{frac}_{s}_dlcs"] = pr.predict_proba(FD)[:, 1]
        print(frac, s, flush=True)
np.savez(f"{H}/results/baselines.npz", **out, szN=szN, szD=szD)
