"""Post hoc analyses requested by mock review r2 (06/12/2026), all on existing run scores (no new training):
(1) held-out NLST at the patient level (max nodule score; patient positive if any malignant nodule) - robust to the same
cancer being annotated by two projects on different series/examinations; (2) nodule-level AUC within diameter strata;
(3) subsets k=0-2 (original) vs k=3-9 (added under A2). Two-level bootstrap (runs, then patients), 1000 replicates (patient level and strata; strata were 300 before 07/12/2026).
Output results/posthoc_r2.json."""
import json, numpy as np
from multiprocessing import Pool
import analyze2 as A2
from analyze2 import RUNS, yN, gN, H, FR, roc_auc_score
mt = A2.mt[A2.sel].reset_index(drop=True); diam = mt.diam_mm.values; src = mt.source.values
up, inv = np.unique(gN, return_inverse=True); yP = np.zeros(len(up), int); np.maximum.at(yP, inv, yN)
def patmax(s): o = np.full(len(up), -np.inf); np.maximum.at(o, inv, s); return o
NB = 1000; rng = np.random.RandomState(11)
BP = [rng.randint(0, len(up), len(up)) for _ in range(NB)]; BK = rng.randint(0, 10, (NB, 10))
STR = {"<10 mm": diam < 10, "10-20 mm": (diam >= 10) & (diam < 20), ">=20 mm": diam >= 20}
def auc(y, s): return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
def one(key):
    sn = RUNS[key][0]; sp = patmax(sn); r = {"pat": (auc(yP, sp), np.array([auc(yP[b], sp[b]) for b in BP]))}
    for nm, m in STR.items():
        ii = np.where(m)[0]; gi = inv[ii]
        # patient bootstrap restricted to the stratum: reuse BP via patient weights
        bs = []
        for b in BP:
            cnt = np.bincount(b, minlength=len(up)); w = cnt[gi]; keep = np.repeat(ii, w)
            bs.append(auc(yN[keep], sn[keep]))
        r[nm] = (auc(yN[ii], sn[ii]), np.array(bs))
    return key, r
if __name__ == "__main__":
    keys = [k for k in RUNS if k[0] in ("zeroshot", "scratch", "head", "last", "full", "fmcib", "size")]
    with Pool(20) as pool: R = dict(pool.map(one, keys, chunksize=4))
    out = {"n_patients": int(len(up)), "n_cancer_patients": int(yP.sum()),
           "strata_counts": {nm: [int(m.sum()), int(yN[m].sum())] for nm, m in STR.items()},
           "size_by_source": {f"{s_}_{l}": [float(np.percentile(diam[(src == s_) & (yN == l)], q)) for q in (25, 50, 75)]
                              for s_ in np.unique(src) for l in (0, 1) if ((src == s_) & (yN == l)).any()}}
    def ks(a, f): return [k for k in range(10) if (a, f, k) in R]
    def summ(a, f, t, nb):
        kk = ks(a, f); pt = np.array([R[(a, f, k)][t][0] for k in kk]); bm = np.array([R[(a, f, k)][t][1] for k in kk])
        bs = np.nanmean(bm[BK[:nb] % len(kk), np.arange(nb)[:, None]], 1)
        return pt, bm, [float(np.nanmean(pt)), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
    def diff(a, f, b, g, t, nb):
        ka, kb = ks(a, f), ks(b, g); kk = [k for k in ka if k in kb] if b != "zeroshot" else ka
        pa = np.array([R[(a, f, k)][t][0] for k in kk]); pb = np.array([R[(b, g, k)][t][0] for k in kk])
        ba = np.array([R[(a, f, k)][t][1] for k in kk]); bb = np.array([R[(b, g, k)][t][1] for k in kk])
        idx = BK[:nb] % len(kk); bs = np.nanmean(ba[idx, np.arange(nb)[:, None]] - bb[idx, np.arange(nb)[:, None]], 1)
        return [float(np.nanmean(pa - pb)), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
    for a in ("zeroshot", "scratch", "head", "last", "full", "fmcib", "size"):
        for f in ((0,) if a == "zeroshot" else FR):
            e = {}
            for t, nb in [("pat", NB)] + [(nm, NB) for nm in STR]:
                e[t] = summ(a, f, t, nb)[2]
                if a != "zeroshot": e[f"{t}_vs_zeroshot"] = diff(a, f, "zeroshot", 0, t, nb)
                if a not in ("zeroshot", "scratch"): e[f"{t}_vs_scratch"] = diff(a, f, "scratch", f, t, nb)
            out[f"{a}_{f}"] = e
    # original (k 0-2) vs added (k 3-9) subsets: point estimates of the nodule-level difference vs zero-shot
    S = json.load(open(f"{H}/results/summary_a2.json")); z = np.array(S["zeroshot"]["nlst_runs"])
    for a in ("scratch", "head", "last", "full"):
        for f in FR:
            x = np.array(S[f"{a}_{f}"]["nlst_runs"]); out[f"{a}_{f}"]["k0_2_vs_k3_9"] = [float(x[:3].mean()), float(x[3:].mean()),
                                                                                         float((x - z)[:3].mean()), float((x - z)[3:].mean())]
    json.dump(out, open(f"{H}/results/posthoc_r2.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n_patients", "n_cancer_patients", "strata_counts", "size_by_source")}))
    for k, v in out.items():
        if isinstance(v, dict) and "pat" in v:
            print(k, "pat", np.round(v["pat"], 3), "vsZ", np.round(v.get("pat_vs_zeroshot", []), 3), "vsS", np.round(v.get("pat_vs_scratch", []), 3),
                  "| strata", [np.round(v[nm], 3).tolist() for nm in STR], "| strata vsZ", [np.round(v.get(f"{nm}_vs_zeroshot", []), 3).tolist() for nm in STR],
                  "| k", np.round(v.get("k0_2_vs_k3_9", []), 3))
