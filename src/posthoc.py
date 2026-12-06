"""Bài 9 post hoc (labelled as such in the paper): transfer arms vs the zero-shot LIDC model (no target training),
paired patient-cluster bootstrap (same resamples/seed as analyze.py). Output results/posthoc.json."""
import os, json, numpy as np
import analyze_core as A
out = {}
for a in ("head", "last", "full", "scratch"):
    for f in A.FR:
        r = {}
        for t, j in (("nlst", 0), ("dlcs", 1)):
            d = A.boots[(a, f)][j] - A.boots[("zeroshot", 0)][j]; pt = A.out[f"{a}_{f}"][t][0] - A.out["zeroshot_0"][t][0]
            r[t] = [float(pt), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        out[f"{a}_{f}_vs_zeroshot"] = r
json.dump(out, open(f"{A.H}/results/posthoc.json", "w"), indent=1)
for k, v in out.items(): print(k, {t: [round(x, 3) for x in v[t]] for t in v})
