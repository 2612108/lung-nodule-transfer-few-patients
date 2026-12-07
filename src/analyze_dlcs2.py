"""Bài 9, after mock review r4 (07/12/2026); all on existing DLCS run scores except (1).
(1) zero-shot AUC with the A1 decision score (untrained transfer model = malignant minus mean of other logits), GPU scoring only;
(2) mean within-fold AUC (sensitivity to pooling fold models); (3) SD of AUC across the 3 repeats;
(4) radiologist Lung-RADS category (ordinal 1<2<3<4A<4B<4X) as a further clinical reference;
(5) bootstrap two-sided p-values (2000 paired patient resamples, same seed as analyze_dlcs) and Holm adjustment within the primary
family: last/full vs scratch, last/full vs zero-shot, scratch/last/full vs diameter, at 5 sizes (35 tests);
(6) the protocol's logistic combination used model scores on the model's own training patients (in-sample) -> not valid;
only the fit-free rank average is kept. Output results/summary_dlcs2.json."""
import os, sys, json, glob, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = pd.read_csv("/media/smart/USB_SSD/duke/DLCSD24_Annotations.csv")
ids = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_ids.csv")))], ignore_index=True)
ids = ids.merge(A[["nodule_id", "Malignant_lbl", "w", "h"]], on="nodule_id", how="left", validate="one_to_one")
y = ids.Malignant_lbl.values.astype(int); pid = ids["patient-id"].values; diam = ids[["w", "h"]].max(axis=1).values
pats, inv = np.unique(pid, return_inverse=True); NP = len(pats); yP = np.zeros(NP, int); np.maximum.at(yP, inv, y)
def pmax(s): o = np.full(NP, -np.inf); np.maximum.at(o, inv, s); return o
sizeP = pmax(diam)
D = pd.read_csv(os.path.expanduser("~/paper8/data/dlcs_patient.csv")).set_index("patient-id").reindex(pats)
assert (D.y.values == yP).all()
LR = D.lungrads.astype(str).map({"1": 1, "2": 2, "3": 3, "4A": 4, "4B": 5, "4X": 6}).values.astype(float); assert not np.isnan(LR).any()
SZ = ["100", "200", "400", "800", "all"]; ARMS = ["scratch", "last", "full"]; REP = [0, 1, 2]
def auc(a, b): return roc_auc_score(a, b)
# (1) A1 zero-shot scores
import train_tl as T
X = np.concatenate([np.load(x, mmap_mode="r") for x in sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_cnn.npy")))])
ZA1 = []
for s in range(3):
    torch.manual_seed(0); m, fwd, _ = T.model_for("full", s); ZA1.append(pmax(T.score(m, fwd, X)))
B = dict(np.load(f"{H}/results/baselines.npz")); ZS = [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)]
# cross-fitted scores and within-fold AUC
CF, PF = {}, {}
for a in ARMS:
    for s in SZ:
        for r in REP:
            sc = np.full(NP, np.nan); pf = []
            for f in range(5):
                z = np.load(f"{H}/results/dlcs_runs/{a}_{s}_{r}_{f}.npz"); tp = np.unique(inv[z["test"]]); sp = pmax(z["dlcs"]); sc[tp] = sp[tp]
                pf.append(auc(yP[tp], sp[tp]))
            CF[(a, s, r)] = sc; PF[(a, s, r)] = np.mean(pf)
rng = np.random.RandomState(21); NB = 2000; BS = [rng.randint(0, NP, NP) for _ in range(NB)]  # same resamples as analyze_dlcs
def boot(scores):
    pt = np.mean([auc(yP, s) for s in scores]); bs = np.array([np.mean([auc(yP[b], s[b]) for s in scores]) for b in BS]); return pt, bs
REF = {"zeroshot": boot(ZS), "zeroshot_A1": boot(ZA1), "size": boot([sizeP]), "lungrads": boot([LR])}
M = {(a, s): boot([CF[(a, s, r)] for r in REP]) for a in ARMS for s in SZ}
def ci(pt, bs): return [float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def pval(d): return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
out = {"ref": {k: ci(*v) for k, v in REF.items()}}
out["ref_diff"] = {"zeroshot_A1_vs_zeroshot": ci(REF["zeroshot_A1"][0] - REF["zeroshot"][0], REF["zeroshot_A1"][1] - REF["zeroshot"][1]),
                   "lungrads_vs_size": ci(REF["lungrads"][0] - REF["size"][0], REF["lungrads"][1] - REF["size"][1]),
                   "zeroshot_vs_lungrads": ci(REF["zeroshot"][0] - REF["lungrads"][0], REF["zeroshot"][1] - REF["lungrads"][1])}
fam = []
for s in SZ:
    for a in ("last", "full"):
        fam.append((f"{a}|{s}|vs_scratch", M[(a, s)], M[("scratch", s)])); fam.append((f"{a}|{s}|vs_zeroshot", M[(a, s)], REF["zeroshot"]))
    for a in ARMS: fam.append((f"{a}|{s}|vs_size", M[(a, s)], REF["size"]))
P = {}
for nm, g, r in fam:
    d = g[1] - r[1]; P[nm] = {"diff": ci(g[0] - r[0], d), "p": pval(d)}
order = sorted(P, key=lambda k: P[k]["p"]); mx = 0
for i, k in enumerate(order):
    mx = max(mx, min(1.0, (len(order) - i) * P[k]["p"])); P[k]["p_holm"] = mx
out["family"] = P; out["n_family"] = len(P)
out["cells"] = {f"{a}|{s}": {"pooled": float(np.mean([auc(yP, CF[(a, s, r)]) for r in REP])), "within_fold": float(np.mean([PF[(a, s, r)] for r in REP])),
                             "sd_repeats": float(np.std([auc(yP, CF[(a, s, r)]) for r in REP], ddof=1)),
                             "vs_lungrads": ci(M[(a, s)][0] - REF["lungrads"][0], M[(a, s)][1] - REF["lungrads"][1])} for a in ARMS for s in SZ}
json.dump(out, open(f"{H}/results/summary_dlcs2.json", "w"), indent=1)
print(json.dumps(out["ref"]), json.dumps(out["ref_diff"]))
for k in order: print(k, np.round(P[k]["diff"], 3), round(P[k]["p"], 4), round(P[k]["p_holm"], 4))
for k, v in out["cells"].items(): print(k, round(v["pooled"], 3), round(v["within_fold"], 3), round(v["sd_repeats"], 3), np.round(v["vs_lungrads"], 3))
