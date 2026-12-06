"""Fill manuscript_src.md placeholders from results/summary_a2.json (Amendment A2; single-run estimand) and the v1
results/summary.json (secondary), number citations in order of first use (BMEL [1], [1-3, 7]), write manuscript_filled.md."""
import json, os, re, ast, glob, collections, numpy as np, pandas as pd
H = os.path.expanduser("~/paper_tl"); M = f"{H}/manuscript"
d = json.load(open(f"{H}/results/summary_a2.json")); v1 = json.load(open(f"{H}/results/summary.json"))
ph = json.load(open(f"{H}/results/posthoc.json")); p2 = json.load(open(f"{H}/results/posthoc_r2.json"))
R = json.load(open(f"{M}/refs.json")); FR = ["0.05", "0.1", "0.25", "0.5", "1.0"]; NP = dict(zip(FR, [106, 212, 530, 1060, 2120]))
EP = dict(zip(FR, [268, 190, 120, 85, 60]))
def f3(x): return f"{x:.3f}".replace("-", "−")
def sg(x): return ("+" if x >= 0 else "−") + f"{abs(x):.3f}"
def ci(v): return f"{f3(v[1])}–{f3(v[2])}"
def dci(v): return f"{sg(v[0])} (95% CI, {f3(v[1])} to {f3(v[2])})"
def dcis(v): return f"{sg(v[0])}"
def rng(vals): lo = min(vals, key=lambda v: v[0]); hi = max(vals, key=lambda v: v[0]); return f"{sg(lo[0])} to {sg(hi[0])}"
# counts
mt = pd.read_csv(os.path.expanduser("~/paper_fm/feats/nlst_meta.csv")); s = mt[(mt.label >= 0) & ~mt.in_luna25]; l = s[s.source == "lidc_annot_nlst501"]
V = {"nNp": s.PatientID.nunique(), "nNn": len(s), "nNm": int(s.label.sum()), "nLp": l.PatientID.nunique(), "nLn": len(l), "nLm": int(l.label.sum()),
     "nDp": 1613, "nDm": 144}
cnt = collections.defaultdict(dict); runs = collections.defaultdict(dict)
for f in glob.glob(f"{H}/logs/*.log"):
    for line in open(f):
        i = line.find("{")
        if i < 0 or "n_pos" not in line: continue
        try: r = ast.literal_eval(line[i:].strip())
        except Exception: continue
        runs[(r["arm"], str(r["frac"]))][r["seed"]] = r
        if r["arm"] == "scratch": cnt[str(r["frac"])][r["seed"]] = (r["n_patients_nodules"], r["n_pos"])
for f in FR: assert len(cnt[f]) == 10, (f, sorted(cnt[f]))
def rr(f, j): x = [c[j] for c in cnt[f].values()]; return f"{min(x)}" if min(x) == max(x) else f"{min(x)}–{max(x)}"
V["c5"] = rr("0.05", 1).replace("–", " to ")
V["TABLE1"] = "\n".join(f"| LUNA25 {int(float(f)*100)}% | {NP[f]} | {rr(f, 0)} | {rr(f, 1)} | {EP[f]} |" for f in FR)
FT = ("last", "full")
V["rZN"] = rng([d[f"{a}_{f}"]["vs_zeroshot"]["nlst"] for a in FT for f in FR[2:]])
V["rZD"] = rng([d[f"{a}_{f}"]["vs_zeroshot"]["dlcs"] for a in ("head",) + FT for f in FR])
V["rZL"] = rng([d[f"{a}_{f}"]["vs_zeroshot"]["lidc"] for a in ("head",) + FT for f in FR])
V["rSLF"] = rng([d[f"{a}_{f}"]["vs_scratch"]["nlst"] for a in FT for f in FR[2:]])
# claims that the text makes in words: check them here
assert all(d[f"{a}_{f}"]["vs_zeroshot"]["dlcs"][1] < 0 for a in ("head",) + FT for f in FR), "DLCS: some FT beats zero-shot"
assert all(d[f"{a}_{f}"]["vs_zeroshot"]["lidc"][1] < 0 for a in ("head",) + FT for f in FR), "LIDC: some FT beats zero-shot"
assert all(d[f"{a}_{f}"]["vs_zeroshot"]["nlst"][1] < 0 for a in ("head",) + FT for f in ["0.05"])
assert all(d[f"{a}_{f}"]["vs_zeroshot"]["nlst"][1] > 0 for a in FT for f in FR[2:])
assert d["full_0.1"]["vs_zeroshot"]["nlst"][1] > 0 and d["last_0.1"]["vs_zeroshot"]["nlst"][1] < 0
assert all(abs(d[f"{a}_{f}"]["vs_scratch"]["nlst"][0]) < 0.01 for a in FT for f in FR[2:])
assert all(d[f"head_{f}"]["vs_scratch"]["nlst"][2] < 0 for f in FR[2:])
thr = d["equiv_threshold"]; V["thr"] = f3(thr)
assert not any(d[f"{a}_{f}"]["nlst"][1] > thr for a in ("scratch", "head", "last", "full") for f in FR[:4])
assert d["full_1.0"]["nlst"][1] < thr
assert all(d[f"fmcib_{f}"]["nlst"][0] < d[f"full_{f}"]["nlst"][0] for f in FR)
# sensitivity arms
bad = [(a, k, x) for a in ("headR", "lastR") for k, x in enumerate(d[f"{a}_0.05"]["nlst_runs"]) if x < 0.75]
V["nbad"] = {2: "two", 3: "three", 4: "four", 5: "five"}.get(len(bad), str(len(bad)))
inv = sorted(x for a, k, x in bad if x < 0.5); assert len(inv) == 2; V["inv"] = f"AUC {inv[0]:.2f} and {inv[1]:.2f}"
fl = [r for (a, f), rs in runs.items() for r in rs.values() if r.get("flip")]
V["nflip"] = {1: "one", 0: "no"}.get(len(fl), str(len(fl))); assert all(r["frac"] == 0.1 for r in fl)

V["nNcp"] = p2["n_cancer_patients"]
sb = p2["size_by_source"]; V["szS"] = f"{sb['nlst_sybil_1'][1]:.0f}"; V["szG"] = f"{sb['nlstseg_1'][1]:.0f}"; V["szB"] = f"{sb['lidc_annot_nlst501_0'][1]:.0f}"
sc = p2["strata_counts"]; V["nS1"], V["mS1"] = sc["<10 mm"]; V["nS2"], V["mS2"] = sc["10-20 mm"]; V["nS3"], V["mS3"] = sc[">=20 mm"]
TM = ("scratch", "head", "last", "full", "fmcib")
assert all(p2[f"{a}_{f}"]["pat_vs_zeroshot"][1] < 0.0005 for a in ("head", "last", "full") for f in FR[:2])
assert p2["full_0.25"]["pat_vs_zeroshot"][1] >= 0.0005 and all(p2[f"full_{f}"]["pat_vs_zeroshot"][1] >= 0.0005 for f in FR[2:])
assert all(p2[f"{a}_{f}"]["10-20 mm_vs_zeroshot"][2] <= -0.0005 for a in TM for f in FR[:3])
assert all(p2[f"{a}_{f}"]["10-20 mm_vs_zeroshot"][1] < 0.0005 for a in TM for f in FR)
assert all(p2[f"{a}_{f}"]["<10 mm_vs_zeroshot"][1] >= 0.0005 for a in ("scratch", "last", "full") for f in FR[2:])
assert all(p2[f"{a}_{f}"]["<10 mm_vs_zeroshot"][1] < 0.0005 for a in ("head", "last", "full") for f in FR[:2])
assert all(abs(p2[f"{a}_{f}"]["k0_2_vs_k3_9"][2] - p2[f"{a}_{f}"]["k0_2_vs_k3_9"][3]) < 0.03 for a in ("last", "full") for f in FR)
assert ph["full_0.05_vs_zeroshot"]["nlst"][1] > 0 and ph["full_0.05_vs_zeroshot"]["dlcs"][1] < 0
def runrange(k): x = d[k]["nlst_runs"]; return f"{min(x):.2f} to {max(x):.2f}"
def tok(m):
    t = m.group(1)
    if t in V: return str(V[t])
    k, _, a = t.partition(":")
    if a == "zeroshot": a = "zeroshot"
    e = d.get(a)
    if k == "N": return f"{f3(e['nlst'][0])} (95% CI, {ci(e['nlst'])})"
    if k == "n": return f3(e["nlst"][0])
    if k == "L": return f"{f3(e['lidc'][0])} (95% CI, {ci(e['lidc'])})"
    if k == "l": return f3(e["lidc"][0])
    if k == "D": return f"{f3(e['dlcs'][0])} (95% CI, {ci(e['dlcs'])})"
    if k == "d": return f3(e["dlcs"][0])
    if k == "lo": return f3(e["nlst"][1])
    if k == "sd": return f"{e['nlst_sd']:.3f}"
    if k == "runs": return runrange(a)
    if k == "dS": return dci(e["vs_scratch"]["nlst"])
    if k == "dSs": return dcis(e["vs_scratch"]["nlst"])
    if k == "dZ": return dci(e["vs_zeroshot"]["nlst"])
    if k == "dZs": return dcis(e["vs_zeroshot"]["nlst"])
    if k == "dZL": return dci(e["vs_zeroshot"]["lidc"])
    if k == "dZLs": return dcis(e["vs_zeroshot"]["lidc"])
    if k == "dZD": return dci(e["vs_zeroshot"]["dlcs"])
    if k == "dSc": v = e["vs_scratch"]["nlst"]; return f"{sg(v[0])}; 95% CI, {f3(v[1])} to {f3(v[2])}"
    if k == "dZc": v = e["vs_zeroshot"]["nlst"]; return f"{sg(v[0])}; 95% CI, {f3(v[1])} to {f3(v[2])}"
    if k in ("k02", "k39"): return f3(p2[a]["k0_2_vs_k3_9"][0 if k == "k02" else 1])
    if k == "v1z": return dci(ph[f"{a}_vs_zeroshot"]["nlst"])
    if k == "v1zD": return dci(ph[f"{a}_vs_zeroshot"]["dlcs"])
    q = p2.get(a, {})
    if k == "P": return f"{f3(q['pat'][0])} (95% CI, {ci(q['pat'])})"
    if k == "p": return f3(q["pat"][0])
    if k == "pZ": return dci(q["pat_vs_zeroshot"])
    if k == "pZs": return sg(q["pat_vs_zeroshot"][0])
    if k == "s2": return f"{f3(q['10-20 mm'][0])} (95% CI, {ci(q['10-20 mm'])})"
    if k == "sZ1": return dci(q["<10 mm_vs_zeroshot"])
    if k == "sZ2": return dci(q["10-20 mm_vs_zeroshot"])
    if k == "v1": return f3(v1[a]["nlst"][0])
    raise KeyError(t)
def sig(v): return v[1] >= 0.0005 or v[2] <= -0.0005  # must visibly exclude 0 at 3 decimals
def table2():
    rows = ["| Arm | Patients | Held-out NLST AUC (95% CI) | SD | LIDC-protocol subset AUC (95% CI) | DLCS AUC (95% CI) |", "|---|---|---|---|---|---|"]
    z = d["zeroshot"]; rows.append(f"| Zero-shot LIDC | 0 | {f3(z['nlst'][0])} ({ci(z['nlst'])}) | {z['nlst_sd']:.3f} | {f3(z['lidc'][0])} ({ci(z['lidc'])}) | {f3(z['dlcs'][0])} ({ci(z['dlcs'])}) |")
    for a, nm in (("scratch", "Scratch"), ("head", "Head retraining"), ("last", "Last-block fine-tuning"), ("full", "Full fine-tuning"), ("fmcib", "FMCIB probe")):
        for i, f in enumerate(FR):
            if a == "fmcib" and f in ("0.1", "0.25", "0.5"): continue
            r = d[f"{a}_{f}"]; cells = []
            for t in ("nlst", "lidc", "dlcs"):
                mk = ""
                if a != "scratch" and sig(r["vs_scratch"][t]): mk += "a"
                if sig(r["vs_zeroshot"][t]): mk += ("," if mk else "") + "b"
                cells.append(f"{f3(r[t][0])} ({ci(r[t])})" + (f"^{mk}^" if mk else ""))
            rows.append(f"| {nm if i == 0 else ''} | {NP[f]} | {cells[0]} | {r['nlst_sd']:.3f} | {cells[1]} | {cells[2]} |")
    z = d["size_1.0"]; rows.append(f"| Size only | any | {f3(z['nlst'][0])} ({ci(z['nlst'])}) | – | {f3(z['lidc'][0])} ({ci(z['lidc'])}) | {f3(z['dlcs'][0])} ({ci(z['dlcs'])}) |")
    return "\n".join(rows)
def table3():
    rows = ["| Arm | Output layer | 106 patients | 212 patients |", "|---|---|---|---|"]
    for a, nm in (("head", "Head retraining"), ("last", "Last-block fine-tuning"), ("full", "Full fine-tuning")):
        for suf, lab in (("", "A1"), ("R", "Random")):
            c = []
            for f in FR[:2]:
                r = d[f"{a}{suf}_{f}"]; mk = "^a^" if sig(r["vs_scratch"]["nlst"]) else ""
                c.append(f"{f3(r['nlst'][0])} ({ci(r['nlst'])}){mk}; {runrange(f'{a}{suf}_{f}')}")
            rows.append(f"| {nm if suf == '' else ''} | {lab} | {c[0]} | {c[1]} |")
    r = [d[f"scratch_{f}"] for f in FR[:2]]
    rows.append(f"| Scratch | Random | {f3(r[0]['nlst'][0])} ({ci(r[0]['nlst'])}); {runrange('scratch_0.05')} | {f3(r[1]['nlst'][0])} ({ci(r[1]['nlst'])}); {runrange('scratch_0.1')} |")
    return "\n".join(rows)
def table4():
    rows = ["| Arm | Patients | Patient level | Below 10 mm | 10 to 20 mm |", "|---|---|---|---|---|"]
    def cell(q, t):
        mk = "^b^" if (f"{t}_vs_zeroshot" in q and sig(q[f"{t}_vs_zeroshot"])) else ""
        return f"{f3(q[t][0])} ({ci(q[t])}){mk}"
    q = p2["zeroshot_0"]; rows.append(f"| Zero-shot LIDC | 0 | {cell(q, 'pat')} | {cell(q, '<10 mm')} | {cell(q, '10-20 mm')} |")
    for a, nm in (("scratch", "Scratch"), ("last", "Last-block fine-tuning"), ("full", "Full fine-tuning")):
        for i, f in enumerate(FR):
            q = p2[f"{a}_{f}"]; rows.append(f"| {nm if i == 0 else ''} | {NP[f]} | {cell(q, 'pat')} | {cell(q, '<10 mm')} | {cell(q, '10-20 mm')} |")
    return "\n".join(rows)
s = open(f"{M}/manuscript_src.md").read().replace("{{TABLE2}}", table2()).replace("{{TABLE3}}", table3()).replace("{{TABLE4}}", table4())
order = []
def cite(m):
    nums = []
    for k in m.group(1).split(","):
        k = k.strip(); assert k in R, k
        if k not in order: order.append(k)
        nums.append(order.index(k) + 1)
    nums = sorted(set(nums)); out = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ", ".join(str(x) for x in nums[i:j + 1])); i = j + 1
    return ", ".join(out)
s = re.sub(r"\{\{c:([^}]+)\}\}", cite, s)
s = re.sub(r"\{\{([^}]+)\}\}", tok, s)
assert "{{" not in s
s = s.replace("<!--REFERENCES-->", "<!--REFERENCES-->\n" + "\n".join(f"{i + 1}. {R[k]}" for i, k in enumerate(order)) + "\n<!--ENDREFS-->")
open(f"{M}/manuscript_filled.md", "w").write(s)
e = open(f"{M}/esm_src.md").read().replace("{{TABLE3}}", table3()).replace("{{TABLE4}}", table4())
e = re.sub(r"\{\{([^}]+)\}\}", tok, e); assert "{{" not in e
hdr = ("# Online Resource 1\n\n**Fine-tuning a rating-pretrained lung nodule model with few outcome-labeled patients: comparison with training from scratch and with the unchanged model**\n\n"
       "Biomedical Engineering Letters. Quang-Tuyen Lai, Thanh-Nghia Nguyen. Corresponding author: nghiant@hcmute.edu.vn\n\n")
open(f"{M}/esm_filled.md", "w").write(hdr + e)
body = s.split("## Introduction")[1].split("<!--REFERENCES-->")[0]; abst = s.split("## Abstract")[1].split("**Keywords**")[0]
total = len(re.sub(r"<!--\w+-->|[#*|^]", " ", s).split())
long = [x for x in re.split(r"(?<=[.!?])\s+", body) if len(x.split()) > 30 and "|" not in x]
print("refs used", len(order), "unused", [k for k in R if k not in order])
print("abstract words", len(abst.split()), "main text", len(body.split()), "TOTAL", total, "| sentences >30 words:", len(long))
for x in long: print("  >", len(x.split()), x[:110])
