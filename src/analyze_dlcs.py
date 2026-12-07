"""Amendment A3 analysis: within-DLCS learning curve. Cross-fitted patient-level AUC (max nodule score on held-out
folds, pooled over 5 folds per repeat), mean over 3 repeats, patient bootstrap (2000, paired across arms).
Comparators on the same patients: zero-shot LIDC, LUNA25-trained models (all 2120 patients, no DLCS training),
annotated size (patient max of w,h). Added value beyond size: (a) logistic [log size, logit score] fitted on the
training pool of each fold (protocol A3); (b) fit-free rank average of size and score within each held-out fold.
Also AUC within patient size strata. Output results/summary_dlcs.json (aggregate only)."""
import os, json, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = pd.read_csv("/media/smart/USB_SSD/duke/DLCSD24_Annotations.csv")
ids = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_ids.csv")))], ignore_index=True)
ids = ids.merge(A[["nodule_id", "Malignant_lbl", "w", "h"]], on="nodule_id", how="left", validate="one_to_one")
y = ids.Malignant_lbl.values.astype(int); pid = ids["patient-id"].values; diam = ids[["w", "h"]].max(axis=1).values
pats, inv = np.unique(pid, return_inverse=True); NP = len(pats)
yP = np.zeros(NP, int); np.maximum.at(yP, inv, y)
def pmax(s): o = np.full(NP, -np.inf); np.maximum.at(o, inv, s); return o
sizeP = pmax(diam)
SIZES = ["100", "200", "400", "800", "all"]; ARMS = ["scratch", "last", "full"]; REP = [0, 1, 2]; FO = range(5)
B = dict(np.load(f"{H}/results/baselines.npz"))
def lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
# ---- cross-fitted patient scores per (arm, size, repeat); fold of each patient per repeat
CF, FOLD, COMB, RANK = {}, {}, {}, {}
for a in ARMS:
    for s in SIZES:
        for r in REP:
            sc = np.full(NP, np.nan); fo = np.full(NP, -1); cb = np.full(NP, np.nan); rk = np.full(NP, np.nan); ok = True
            for f in FO:
                p = f"{H}/results/dlcs_runs/{a}_{s}_{r}_{f}.npz"
                if not os.path.exists(p): ok = False; break
                z = np.load(p); te, tr, sn = z["test"], z["train"], z["dlcs"]
                tp = np.unique(inv[te]); sp = pmax(sn); sc[tp] = sp[tp]; fo[tp] = f
                # (a) logistic on training pool (patient level: max score, max size)
                trp = np.unique(inv[tr]); Xtr = np.c_[np.log(sizeP[trp]), lg(sp[trp])]
                clf = LogisticRegression(C=1e6, max_iter=1000).fit(Xtr, yP[trp])
                cb[tp] = clf.decision_function(np.c_[np.log(sizeP[tp]), lg(sp[tp])])
                # (b) fit-free rank average within the held-out fold
                rk[tp] = rankdata(sizeP[tp]) / len(tp) + rankdata(sp[tp]) / len(tp)
            if ok: CF[(a, s, r)] = sc; COMB[(a, s, r)] = cb; RANK[(a, s, r)] = rk
# ---- fixed comparators (no DLCS training)
FIX = {"zeroshot": [pmax(B[f"zeroshot_{k}_dlcs"]) for k in range(3)],
       "luna_scratch": [pmax(np.load(f"{H}/results/runs/scratch_1.0_{k}.npz")["dlcs"]) for k in range(10)],
       "luna_full": [pmax(np.load(f"{H}/results/runs/full_1.0_{k}.npz")["dlcs"]) for k in range(10)],
       "size": [sizeP]}
rng = np.random.RandomState(21); NB = 2000; BS = [rng.randint(0, NP, NP) for _ in range(NB)]
def auc(yy, ss): return roc_auc_score(yy, ss) if 0 < yy.sum() < len(yy) else np.nan
def stat(scores, mask=None):
    """mean AUC over the list of score vectors; returns point and bootstrap vector"""
    m = np.ones(NP, bool) if mask is None else mask
    pt = np.mean([auc(yP[m], s[m]) for s in scores])
    bs = np.array([np.mean([auc(yP[b][m[b]], s[b][m[b]]) for s in scores]) for b in BS])
    return pt, bs
def fmt(pt, bs): return [float(pt), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
STR = {"<8 mm": sizeP < 8, "8-15 mm": (sizeP >= 8) & (sizeP < 15), ">=15 mm": sizeP >= 15}
out = {"n_patients": NP, "n_cancer_patients": int(yP.sum()), "n_nodules": int(len(y)), "n_malignant_nodules": int(y.sum()),
       "strata_counts": {k: [int(v.sum()), int(yP[v].sum())] for k, v in STR.items()}}
cache = {}
def get(name):
    if name in cache: return cache[name]
    if name in FIX: sc = FIX[name]
    else:
        kind, a, s = name.split("|"); D = {"cf": CF, "comb": COMB, "rank": RANK}[kind]; sc = [D[(a, s, r)] for r in REP if (a, s, r) in D]
    r = {"all": stat(sc)}
    for k, m in STR.items(): r[k] = stat(sc, m)
    cache[name] = r; return r
names = list(FIX) + [f"{k}|{a}|{s}" for k in ("cf", "comb", "rank") for a in ARMS for s in SIZES if all((a, s, r) in CF for r in REP)]
for nm in names:
    g = get(nm); e = {t: fmt(*g[t]) for t in g}
    for ref in ("zeroshot", "size", "luna_full"):
        if nm != ref:
            rr = get(ref); e[f"vs_{ref}"] = {t: fmt(g[t][0] - rr[t][0], g[t][1] - rr[t][1]) for t in g}
    if nm.startswith("cf|") and not nm.startswith("cf|scratch"):
        _, a, s = nm.split("|"); sr = get(f"cf|scratch|{s}"); e["vs_scratch"] = {t: fmt(g[t][0] - sr[t][0], g[t][1] - sr[t][1]) for t in g}
    out[nm] = e
# per-repeat cross-fitted AUCs (spread)
out["repeat_aucs"] = {f"{a}|{s}": [float(auc(yP, CF[(a, s, r)])) for r in REP] for a in ARMS for s in SIZES if (a, s, 0) in CF}
json.dump(out, open(f"{H}/results/summary_dlcs.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_patients", "n_cancer_patients", "n_nodules", "n_malignant_nodules", "strata_counts")}))
for nm in names:
    e = out[nm]; f = lambda v: "%.3f (%.3f-%.3f)" % tuple(v)
    print(f"{nm:20s} all {f(e['all'])} | vsZ {f(e['vs_zeroshot']['all']) if 'vs_zeroshot' in e else '-'} | vsSize {f(e['vs_size']['all']) if 'vs_size' in e else '-'}"
          f" | vsS {f(e['vs_scratch']['all']) if 'vs_scratch' in e else '-'} | strata " + " ".join(f(e[k]) for k in STR))
