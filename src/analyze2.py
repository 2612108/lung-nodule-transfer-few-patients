"""Bài 9 Amendment A2 analysis. Primary estimand: single-run AUC (one model, one patient subset), averaged over runs
k=0..9; 95% CI by two-level bootstrap (resample runs, then test patients; 2000). Paired differences vs scratch and vs the
zero-shot LIDC model (checkpoint k mod 3) use the same k and the same patient resample. Held-out NLST (nodule AUC,
patient clusters), LIDC-protocol subset of held-out NLST, and DLCS (patient AUC, max over nodules).
Output results/summary_a2.json."""
import os, sys, glob, json, numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FM = os.path.expanduser("~/paper_fm/feats")
mt = pd.read_csv(f"{FM}/nlst_meta.csv"); sel = ((mt.label >= 0) & ~mt.in_luna25).values
yN = mt.label.values[sel]; gN = mt.PatientID.values[sel]; lidcN = (mt.source.values[sel] == "lidc_annot_nlst501")
fs = sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_ids.csv"))); Dids = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
D = pd.read_csv(os.path.expanduser("~/paper8/data/dlcs_patient.csv")); yD = D.y.values
def pat(s): return Dids.assign(s=s).groupby("patient-id").s.max().reindex(D["patient-id"]).values
B = dict(np.load(f"{H}/results/baselines.npz")); B.update(dict(np.load(f"{H}/results/baselines2.npz")))
FR = (0.05, 0.1, 0.25, 0.5, 1.0); K = range(10); RUNS = {}
for a in ("scratch", "head", "last", "full", "headR", "lastR", "fullR"):
    for f in FR:
        for k in K:
            p = f"{H}/results/runs/{a}_{f}_{k}.npz"
            if os.path.exists(p): r = np.load(p); RUNS[(a, f, k)] = (r["nlst"][sel], pat(r["dlcs"]))
for a in ("size", "fmcib"):
    for f in FR:
        for k in K: RUNS[(a, f, k)] = (B[f"{a}_{f}_{k}_nlst"][sel], pat(B[f"{a}_{f}_{k}_dlcs"]))
for k in K: RUNS[("zeroshot", 0, k)] = (B[f"zeroshot_{k % 3}_nlst"][sel], pat(B[f"zeroshot_{k % 3}_dlcs"]))
keys = sorted(RUNS, key=str)
rng = np.random.RandomState(9); up = np.unique(gN); grp = {p: np.where(gN == p)[0] for p in up}; NB = 2000
BN = [np.concatenate([grp[p] for p in rng.choice(up, len(up))]) for _ in range(NB)]
BD = [rng.randint(0, len(yD), len(yD)) for _ in range(NB)]
BK = rng.randint(0, 10, (NB, 10))
lid = np.where(lidcN)[0]; upl = np.unique(gN[lid]); grl = {p: lid[gN[lid] == p] for p in upl}
BL = [np.concatenate([grl[p] for p in rng.choice(upl, len(upl))]) for _ in range(NB)]
def auc(y, s): return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
def one(key):
    sn, sd = RUNS[key]
    return key, (auc(yN, sn), auc(yN[lid], sn[lid]), auc(yD, sd),
                 np.array([auc(yN[i], sn[i]) for i in BN]), np.array([auc(yN[i], sn[i]) for i in BL]), np.array([auc(yD[i], sd[i]) for i in BD]))
if __name__ == "__main__":
    with Pool(6) as pool: A = dict(pool.map(one, keys, chunksize=4))
    out = {"n_runs": {f"{a}_{f}": sum((a, f, k) in A for k in K) for a in ("scratch", "head", "last", "full", "headR", "lastR", "fullR") for f in FR}}
    T = {"nlst": (0, 3), "lidc": (1, 4), "dlcs": (2, 5)}
    def ks(a, f): return [k for k in K if (a, f, k) in A]
    def summ(a, f):
        kk = ks(a, f); r = {"k": kk}
        for t, (i0, ib) in T.items():
            pt = np.array([A[(a, f, k)][i0] for k in kk]); bm = np.array([A[(a, f, k)][ib] for k in kk])  # runs x NB
            sel_k = BK[:, :len(kk)] % len(kk); bs = np.nanmean(bm[sel_k, np.arange(NB)[:, None]], 1)
            r[t] = [float(pt.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]; r[t + "_runs"] = pt.round(4).tolist(); r[t + "_sd"] = float(pt.std(ddof=1)) if len(kk) > 1 else 0.0
        return r
    def diff(a, f, b, fb):
        kk = [k for k in ks(a, f) if (b, fb, k) in A]; r = {}
        for t, (i0, ib) in T.items():
            pt = np.array([A[(a, f, k)][i0] - A[(b, fb, k)][i0] for k in kk])
            bm = np.array([A[(a, f, k)][ib] - A[(b, fb, k)][ib] for k in kk]); sel_k = BK[:, :len(kk)] % len(kk)
            bs = np.nanmean(bm[sel_k, np.arange(NB)[:, None]], 1)
            r[t] = [float(pt.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        return r
    out["zeroshot"] = summ("zeroshot", 0)
    for a in ("scratch", "head", "last", "full", "headR", "lastR", "fullR", "size", "fmcib"):
        for f in FR:
            if not ks(a, f): continue
            out[f"{a}_{f}"] = summ(a, f)
            if a != "scratch": out[f"{a}_{f}"]["vs_scratch"] = diff(a, f, "scratch", f)
            out[f"{a}_{f}"]["vs_zeroshot"] = diff(a, f, "zeroshot", 0)
    thr = out["scratch_1.0"]["nlst"][0] - 0.02; out["equiv_threshold"] = thr
    for k2, v in out.items():
        if isinstance(v, dict) and "nlst" in v: v["meets_v1_criterion"] = bool(v["nlst"][1] > thr)
    json.dump(out, open(f"{H}/results/summary_a2.json", "w"), indent=1)
    for k2, v in out.items():
        if isinstance(v, dict) and "nlst" in v:
            print(k2, len(v["k"]), [round(x, 3) for x in v["nlst"]], "sd %.3f" % v["nlst_sd"], "L", [round(x, 3) for x in v["lidc"]], "D", [round(x, 3) for x in v["dlcs"]],
                  "vsS", [round(x, 3) for x in v.get("vs_scratch", {}).get("nlst", [])], "vsZ", [round(x, 3) for x in v.get("vs_zeroshot", {}).get("nlst", [])], "vsZ_D", [round(x, 3) for x in v.get("vs_zeroshot", {}).get("dlcs", [])], v["meets_v1_criterion"])
