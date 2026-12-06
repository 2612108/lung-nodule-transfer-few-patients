"""Bài 9 analysis (Protocol_v1 + A1): seed-averaged scores per arm x fraction; held-out NLST nodule AUC with patient-cluster
bootstrap (2000), DLCS patient AUC (max over nodules) with patient bootstrap; paired differences vs scratch; patients saved.
Output results/summary.json."""
import os, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FM = os.path.expanduser("~/paper_fm/feats")
mt = pd.read_csv(f"{FM}/nlst_meta.csv"); sel = ((mt.label >= 0) & ~mt.in_luna25).values; yN = mt.label.values[sel]; gN = mt.PatientID.values[sel]
fs = sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_ids.csv"))); Dids = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
D = pd.read_csv(os.path.expanduser("~/paper8/data/dlcs_patient.csv")); yD = D.y.values
def pat(s): return Dids.assign(s=s).groupby("patient-id").s.max().reindex(D["patient-id"]).values
B = np.load(f"{H}/results/baselines.npz")
FR = (0.05, 0.1, 0.25, 0.5, 1.0); S = {}
for a in ("scratch", "head", "last", "full"):
    for f in FR:
        r = [np.load(f"{H}/results/runs/{a}_{f}_{s}.npz") for s in range(3)]
        S[(a, f)] = (np.mean([x["nlst"] for x in r], 0)[sel], pat(np.mean([x["dlcs"] for x in r], 0)), [roc_auc_score(yN, x["nlst"][sel]) for x in r])
for a in ("size", "fmcib"):
    for f in FR:
        S[(a, f)] = (np.mean([B[f"{a}_{f}_{s}_nlst"] for s in range(3)], 0)[sel], pat(np.mean([B[f"{a}_{f}_{s}_dlcs"] for s in range(3)], 0)), [roc_auc_score(yN, B[f"{a}_{f}_{s}_nlst"][sel]) for s in range(3)])
S[("zeroshot", 0)] = (np.mean([B[f"zeroshot_{s}_nlst"] for s in range(3)], 0)[sel], pat(np.mean([B[f"zeroshot_{s}_dlcs"] for s in range(3)], 0)), [roc_auc_score(yN, B[f"zeroshot_{s}_nlst"][sel]) for s in range(3)])
rng = np.random.RandomState(9); up = np.unique(gN); grp = {p: np.where(gN == p)[0] for p in up}
BN = [np.concatenate([grp[p] for p in rng.choice(up, len(up))]) for _ in range(2000)]
BD = [rng.randint(0, len(yD), len(yD)) for _ in range(2000)]
def auc_ci(y, s, BB):
    v = [roc_auc_score(y[i], s[i]) for i in BB if 0 < y[i].sum() < len(i)]; return [float(roc_auc_score(y, s)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))], np.array(v)
out = {"n_nlst_nodules": int(sel.sum()), "n_nlst_patients": int(len(up)), "n_nlst_malignant": int(yN.sum())}; boots = {}
for k, (sn, sd, seeds) in S.items():
    a1, bn = auc_ci(yN, sn, BN); a2, bd = auc_ci(yD, sd, BD); boots[k] = (bn, bd)
    out[f"{k[0]}_{k[1]}"] = dict(nlst=a1, dlcs=a2, nlst_seed_aucs=seeds, nlst_seed_sd=float(np.std(seeds)))
ref = out["scratch_1.0"]["nlst"][0]
for a in ("head", "last", "full", "fmcib", "size"):
    for f in FR:
        for t, j in (("nlst", 0), ("dlcs", 1)):
            d = boots[(a, f)][j] - boots[("scratch", f)][j] if len(boots[(a, f)][j]) == len(boots[("scratch", f)][j]) else None
            pt = out[f"{a}_{f}"][t][0] - out[f"scratch_{f}"][t][0]
            out[f"{a}_{f}"][f"diff_vs_scratch_{t}"] = [float(pt), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if d is not None else [float(pt)]
        out[f"{a}_{f}"]["noninf_vs_scratch100"] = bool(out[f"{a}_{f}"]["nlst"][1] > ref - 0.02)
json.dump(out, open(f"{H}/results/summary.json", "w"), indent=1)
for k in sorted(out):
    if isinstance(out[k], dict): print(k, [round(x, 3) for x in out[k]["nlst"]], [round(x, 3) for x in out[k]["dlcs"]], out[k].get("diff_vs_scratch_nlst"), out[k].get("noninf_vs_scratch100"))
