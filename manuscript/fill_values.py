"""Fill manuscript_src.md placeholders from results/summary.json (+ posthoc.json) and number citations in order of
first appearance (BMEL: [1], [1-3, 7]). Writes manuscript_filled.md and prints a word count."""
import json, os, re, numpy as np
H = os.path.expanduser("~/paper_tl"); M = f"{H}/manuscript"
d = json.load(open(f"{H}/results/summary.json")); ph = json.load(open(f"{H}/results/posthoc.json")) if os.path.exists(f"{H}/results/posthoc.json") else {}
R = json.load(open(f"{M}/refs.json")); FR = ["0.05", "0.1", "0.25", "0.5", "1.0"]; NP = dict(zip(FR, [106, 212, 530, 1060, 2120]))
def f3(x): return f"{x:.3f}".replace("-", "−")
def sg(x): return ("+" if x >= 0 else "−") + f"{abs(x):.3f}"
def ci(v): return f"{f3(v[1])}–{f3(v[2])}"
def dci(v): return f"{sg(v[0])} (95% CI, {f3(v[1])} to {f3(v[2])})"
def dcis(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
def sd(k): s = d[k]["nlst_seed_aucs"]; return f"{np.mean(s):.3f} ± {np.std(s, ddof=1):.3f}"
V = {"nNp": d["n_nlst_patients"], "nNn": d["n_nlst_nodules"], "nNm": d["n_nlst_malignant"], "nDp": 1613, "nDm": 144}
lf = [d[f"{a}_{f}"]["diff_vs_scratch_nlst"][0] for a in ("last", "full") for f in FR[2:]]
V["rangeLF"] = f"{sg(min(lf))} and {sg(max(lf))}"
dl = [d[f"{a}_{f}"]["dlcs"][0] for a in ("scratch", "head", "last", "full") for f in FR[1:]]
V["rangeD"] = f"{min(dl):.2f} and {max(dl):.2f}"
V["gap1"] = f"{np.mean(d['full_0.05']['nlst_seed_aucs']) - np.mean(d['scratch_0.05']['nlst_seed_aucs']):.2f}"
V["gapE"] = f"{d['full_0.05']['nlst'][0] - d['scratch_0.05']['nlst'][0]:.2f}"
V["thr"] = f3(d["scratch_1.0"]["nlst"][0] - 0.02)
def tok(m):
    t = m.group(1)
    if t in V: return str(V[t])
    k, _, a = t.partition(":")
    if k == "c": return None
    if k == "N": return f"{f3(d[a]['nlst'][0])} (95% CI, {ci(d[a]['nlst'])})"
    if k == "n": return f3(d[a]["nlst"][0])
    if k == "D": return f"{f3(d[a]['dlcs'][0])} (95% CI, {ci(d[a]['dlcs'])})"
    if k == "d": return f3(d[a]["dlcs"][0])
    if k == "lo": return f3(d[a]["nlst"][1])
    if k == "dN": return dci(d[a]["diff_vs_scratch_nlst"])
    if k == "dNs": return dcis(d[a]["diff_vs_scratch_nlst"])
    if k == "dD": return dci(d[a]["diff_vs_scratch_dlcs"])
    if k == "dDs": return dcis(d[a]["diff_vs_scratch_dlcs"])
    if k == "s": return sd(a)
    if k == "seeds": s = [f"{x:.2f}" for x in d[a]["nlst_seed_aucs"]]; return f"{s[0]}, {s[1]}, and {s[2]}"
    if k == "zN": return dci(ph[f"{a}_vs_zeroshot"]["nlst"]) if ph else "PENDING"
    if k == "zD": return dci(ph[f"{a}_vs_zeroshot"]["dlcs"])
    if k == "zNs": return sg(ph[f"{a}_vs_zeroshot"]["nlst"][0])
    raise KeyError(t)
def table2():
    rows = ["| Arm | Patients | Held-out NLST AUC (95% CI) | Single-run AUC | DLCS AUC (95% CI) |", "|---|---|---|---|---|"]
    for a, nm in (("scratch", "Scratch"), ("head", "Head retraining"), ("last", "Last-block fine-tuning"), ("full", "Full fine-tuning"), ("fmcib", "FMCIB probe")):
        for i, f in enumerate(FR):
            r = d[f"{a}_{f}"]; mN = mD = ""
            if a != "scratch":
                if r["diff_vs_scratch_nlst"][1] > 0 or r["diff_vs_scratch_nlst"][2] < 0: mN = "^a^"
                if r["diff_vs_scratch_dlcs"][1] > 0 or r["diff_vs_scratch_dlcs"][2] < 0: mD = "^a^"
            rows.append(f"| {nm if i == 0 else ''} | {NP[f]} | {f3(r['nlst'][0])} ({ci(r['nlst'])}){mN} | {sd(f'{a}_{f}')} | {f3(r['dlcs'][0])} ({ci(r['dlcs'])}){mD} |")
    return "\n".join(rows)
s = open(f"{M}/manuscript_src.md").read().replace("{{TABLE2}}", table2())
order = []
def cite(m):
    ks = m.group(1).split(","); nums = []
    for k in ks:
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
s = re.sub(r"\{\{([^}]+)\}\}", lambda m: tok(m), s)
assert "{{" not in s
refs = "\n".join(f"{i + 1}. {R[k]}" for i, k in enumerate(order))
s = s.replace("<!--REFERENCES-->", "<!--REFERENCES-->\n" + refs + "\n<!--ENDREFS-->")
open(f"{M}/manuscript_filled.md", "w").write(s)
unused = [k for k in R if k not in order]
body = s.split("## Introduction")[1].split("<!--REFERENCES-->")[0]
abst = s.split("## Abstract")[1].split("**Keywords**")[0]
total = len(re.sub(r"<!--\w+-->|[#*|^]", " ", s).split())
print("refs used", len(order), "unused", unused); print("abstract words", len(abst.split()), "main text words", len(body.split()), "TOTAL words (all)", total)
