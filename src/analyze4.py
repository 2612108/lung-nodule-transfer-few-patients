"""Post hoc after mock review r3 (06/12/2026): annotated-diameter reference on held-out NLST (the earlier 'size' baseline
used an automatic diameter). AUC of annotation diameter (diam_mm) at nodule level (patient-cluster bootstrap), on the
LIDC-protocol subset, and at patient level (max diameter); paired differences model - size for zero-shot and for each
arm/fraction (single-run estimand: runs then patients, 2000). Output results/posthoc_r3.json."""
import json, numpy as np
import analyze2 as A2
from analyze2 import RUNS, yN, gN, lidcN, H, FR, BN, BK, NB, roc_auc_score
diam = A2.mt.diam_mm.values[A2.sel]
up, inv = np.unique(gN, return_inverse=True); yP = np.zeros(len(up), int); np.maximum.at(yP, inv, yN)
def patmax(s): o = np.full(len(up), -np.inf); np.maximum.at(o, inv, s); return o
rng = np.random.RandomState(13); BP = [rng.randint(0, len(up), len(up)) for _ in range(NB)]
L = np.where(lidcN)[0]; uL, invL = np.unique(gN[L], return_inverse=True)
BL = [np.concatenate([L[invL == j] for j in rng.randint(0, len(uL), len(uL))]) for _ in range(300)]
def a(y, s): return roc_auc_score(y, s)
def ci(v): return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {}
dP = patmax(diam)
out["size_nodule"] = [float(a(yN, diam))] + ci([a(yN[b], diam[b]) for b in BN])
out["size_patient"] = [float(a(yP, dP))] + ci([a(yP[b], dP[b]) for b in BP])
out["size_lidc"] = [float(a(yN[L], diam[L]))] + ci([a(yN[b], diam[b]) for b in BL])
def diff(arm, f):
    kk = [k for k in range(10) if (arm, f, k) in RUNS]; S = [RUNS[(arm, f, k)][0] for k in kk]
    pt = np.mean([a(yN, s) for s in S]) - out["size_nodule"][0]
    ptP = np.mean([a(yP, patmax(s)) for s in S]) - out["size_patient"][0]
    nb = 300; bs = []; bsP = []
    for i in range(nb):
        b = BN[i]; ks = BK[i, :len(kk)] % len(kk); ds = a(yN[b], diam[b])
        bs.append(np.mean([a(yN[b], S[k][b]) for k in ks]) - ds)
        bp = BP[i]; dsp = a(yP[bp], dP[bp]); bsP.append(np.mean([a(yP[bp], patmax(S[k])[bp]) for k in ks]) - dsp)
    return {"nodule": [float(pt)] + ci(bs), "patient": [float(ptP)] + ci(bsP)}
out["zeroshot_vs_size"] = diff("zeroshot", 0)
for arm in ("scratch", "last", "full"):
    for f in (0.05, 1.0): out[f"{arm}_{f}_vs_size"] = diff(arm, f)
json.dump(out, open(f"{H}/results/posthoc_r3.json", "w"), indent=1); print(json.dumps(out, indent=1))
