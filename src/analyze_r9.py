"""Bài 9, post hoc after mock review r9: within-Lung-RADS-category patient AUCs with 95% CIs (2000 patient bootstrap
resamples within category) and paired differences vs diameter. Output results/summary_r9.json."""
import os, json, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(f"{H}/src/analyze_dlcs3.py").read().split("# (2) out-of-fold stacking")[0]
g = {"__file__": f"{H}/src/analyze_dlcs3.py", "__name__": "a3"}; exec(src, g)
from scipy.stats import rankdata
yP, sizeP, LRc, CF, ZS, REP = g["yP"], g["sizeP"], g["LRc"], g["CF"], g["ZS"], g["REP"]
def auc(yy, ss): r = rankdata(ss); n1 = yy.sum(); n0 = len(yy) - n1; return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
cats = {"2": LRc == "2", "3": LRc == "3", "4A": LRc == "4A", "4B/4X": np.isin(LRc, ["4B", "4X"])}
SC = {"zeroshot": ZS}
for a in ("scratch", "last", "full", "fmcib"):
    for s in ("100", "all"): SC[f"{a}|{s}"] = [CF[(a, s, r)] for r in REP]
out = {}
for c, m in cats.items():
    idx = np.where(m)[0]; yy = yP[idx]; rs = np.random.RandomState(91)
    BS = []
    while len(BS) < 2000:
        b = rs.randint(0, len(idx), len(idx))
        if 0 < yy[b].sum() < len(b): BS.append(b)
    def boot(scores):
        pt = np.mean([auc(yy, s[idx]) for s in scores]); bs = np.array([np.mean([auc(yy[b], s[idx][b]) for s in scores]) for b in BS]); return pt, bs
    sz = boot([sizeP]); e = {"n": int(m.sum()), "cancers": int(yy.sum()), "size": [float(sz[0]), float(np.percentile(sz[1], 2.5)), float(np.percentile(sz[1], 97.5))]}
    for k, v in SC.items():
        h = boot(v); d = h[1] - sz[1]
        e[k] = [float(h[0]), float(np.percentile(h[1], 2.5)), float(np.percentile(h[1], 97.5))]
        e[k + "|vs_size"] = [float(h[0] - sz[0]), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    out[c] = e; print(c, {k: np.round(v, 3).tolist() if isinstance(v, list) else v for k, v in e.items()}, flush=True)
json.dump(out, open(f"{H}/results/summary_r9.json", "w"), indent=1)
