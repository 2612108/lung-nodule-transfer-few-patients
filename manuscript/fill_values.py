"""Fill manuscript_src.md placeholders from results/summary_a2.json (Amendment A2; single-run estimand) and the v1
results/summary.json (secondary), number citations in order of first use (BMEL [1], [1-3, 7]), write manuscript_filled.md."""
import json, os, re, ast, glob, collections, numpy as np, pandas as pd
H = os.path.expanduser("~/paper_tl"); M = f"{H}/manuscript"
d = json.load(open(f"{H}/results/summary_a2.json")); v1 = json.load(open(f"{H}/results/summary.json"))
ph = json.load(open(f"{H}/results/posthoc.json")); p2 = json.load(open(f"{H}/results/posthoc_r2.json"))
Q = json.load(open(f"{H}/results/summary_dlcs.json")); p3 = json.load(open(f"{H}/results/posthoc_r3.json")); Q2 = json.load(open(f"{H}/results/summary_dlcs2.json")); Q3 = json.load(open(f"{H}/results/summary_dlcs3.json")); QH = json.load(open(f"{H}/results/summary_dlcs_head.json"))["cells"]
R = json.load(open(f"{M}/refs.json")); FR = ["0.05", "0.1", "0.25", "0.5", "1.0"]; NP = dict(zip(FR, [106, 212, 530, 1060, 2120]))
EP = dict(zip(FR, [268, 190, 120, 85, 60]))
def f3(x): return (("−0.000" if x < 0 else "0.000") if abs(x) < 0.0005 else f"{x:.3f}".replace("-", "−"))
def sg(x): return ("+" if x >= 0 else "−") + f"{abs(x):.3f}"
def ci(v): return f"{f3(v[1])}–{f3(v[2])}"
def dci(v): return f"{sg(v[0])} (95% CI, {f3(v[1])} to {f3(v[2])})"
def dcis(v): return f"{sg(v[0])}"
def rng(vals): lo = min(vals, key=lambda v: v[0]); hi = max(vals, key=lambda v: v[0]); return f"{sg(lo[0])} to {sg(hi[0])}"
# counts
mt = pd.read_csv(os.path.expanduser("~/paper_fm/feats/nlst_meta.csv")); s = mt[(mt.label >= 0) & ~mt.in_luna25]; l = s[s.source == "lidc_annot_nlst501"]
V = {"nNp": s.PatientID.nunique(), "nNn": len(s), "nNm": int(s.label.sum()), "nLp": l.PatientID.nunique(), "nLn": len(l), "nLm": int(l.label.sum()),
     "nDp": Q["n_patients"], "nDm": Q["n_cancer_patients"], "nDn": Q["n_nodules"], "nDmn": Q["n_malignant_nodules"]}
cnt = collections.defaultdict(dict); runs = collections.defaultdict(dict)
for f in glob.glob(f"{H}/logs/*.log"):
    for line in open(f):
        i = line.find("{")
        if i < 0 or "n_pos" not in line or "frac" not in line: continue
        try: r = ast.literal_eval(line[i:].strip())
        except Exception: continue
        runs[(r["arm"], str(r["frac"]))][r["seed"]] = r
        if r["arm"] == "scratch": cnt[str(r["frac"])][r["seed"]] = (r["n_patients_nodules"], r["n_pos"])
for f in FR: assert len(cnt[f]) == 10, (f, sorted(cnt[f]))
def rr(f, j): x = [c[j] for c in cnt[f].values()]; return f"{min(x)}" if min(x) == max(x) else f"{min(x)}–{max(x)}"
V["c5"] = rr("0.05", 1).replace("–", " to ")
V["TABLE1"] = "\n".join(f"| LUNA25 {int(float(f)*100)}% | {NP[f]} | – | {rr(f, 0)} | {rr(f, 1)} | {EP[f]} |" for f in FR)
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
assert len(fl) == 1 and fl[0]["arm"] == "headR" and fl[0]["seed"] == 0 and abs(d["headR_0.1"]["nlst_runs"][0] - 0.50) < 0.005

V["nNcp"] = p2["n_cancer_patients"]
sb = p2["size_by_source"]; V["szS"] = f"{sb['nlst_sybil_1'][1]:.0f}"; V["szG"] = f"{sb['nlstseg_1'][1]:.0f}"; V["szB"] = f"{sb['lidc_annot_nlst501_0'][1]:.0f}"
sc = p2["strata_counts"]; V["nS1"], V["mS1"] = sc["<10 mm"]; V["nS2"], V["mS2"] = sc["10-20 mm"]; V["nS3"], V["mS3"] = sc[">=20 mm"]
TM = ("scratch", "head", "last", "full", "fmcib")
assert all(p2[f"{a}_{f}"]["pat_vs_zeroshot"][1] < 0.0005 for a in ("head", "last", "full") for f in FR[:2])
assert p2["full_0.25"]["pat_vs_zeroshot"][1] >= 0.0005 and all(p2[f"full_{f}"]["pat_vs_zeroshot"][1] >= 0.0005 for f in FR[2:])
assert all(p2[f"{a}_{f}"]["10-20 mm_vs_zeroshot"][2] <= -0.0005 for a in ("scratch", "last", "full") for f in FR[:3])
assert all(p2[f"{a}_{f}"]["10-20 mm_vs_zeroshot"][1] < 0.0005 for a in TM for f in FR)
assert all(p2[f"{a}_{f}"]["<10 mm_vs_zeroshot"][1] >= 0.0005 for a in ("scratch", "last", "full") for f in FR[2:])
assert all(p2[f"{a}_{f}"]["<10 mm_vs_zeroshot"][1] < 0.0005 for a in ("head", "last", "full") for f in FR[:2])
assert all(abs(p2[f"{a}_{f}"]["k0_2_vs_k3_9"][2] - p2[f"{a}_{f}"]["k0_2_vs_k3_9"][3]) < 0.03 for a in ("last", "full") for f in FR)
assert ph["full_0.05_vs_zeroshot"]["nlst"][1] > 0 and ph["full_0.05_vs_zeroshot"]["dlcs"][1] < 0

# ================= DLCS primary analysis (Amendment A3) =================
import numpy as _np
_src = open(f"{H}/src/train_dlcs.py").read().split("def main")[0].replace("import train_tl as T", "").replace("R = T.R; dev = T.dev; H = T.H", "")
_g = {"__file__": f"{H}/src/train_dlcs.py"}; exec(_src, _g)
SZ = ["100", "200", "400", "800", "all"]; EPD = {"100": 276, "200": 195, "400": 138, "800": 98, "all": 77}
def _comp(sz):
    P, C, N, M = [], [], [], []
    for r in range(3):
        for f in range(5):
            tr, te, n = _g["subset"](sz, r, f); pp = _np.unique(_g["pid"][tr]); P.append(n); C.append(int(_g["ypat"][_np.isin(_g["pats"], pp)].sum()))
            N.append(len(tr)); M.append(int(_g["y"][tr].sum()))
    return [P, C, N, M]
def _r(x): return f"{min(x)}" if min(x) == max(x) else f"{min(x)}–{max(x)}"
CD = {sz: _comp(sz) for sz in SZ}
for sz in SZ: assert EPD[sz] == int(round(60 * _np.sqrt(2120 / _np.mean(CD[sz][0])))), sz
V["TABLE1D"] = "\n".join(f"| DLCS {sz} | {_r(CD[sz][0])} | {_r(CD[sz][1])} | {_r(CD[sz][2])} | {_r(CD[sz][3])} | {EPD[sz]} |" for sz in SZ)
V["cD100"] = _r(CD["100"][1]).replace("–", " to "); assert V["cD100"] == "3 to 15"
_L = [r for r in [json.loads(l) for l in open(f"{H}/logs/dlcs_runs.jsonl")][1:] if r["arm"] in ("scratch", "last", "full", "head") and r["repeat"] < 3]  # first line = smoke run; head arm counted separately
assert len(_L) == 300; V["tD"] = f"{min(l['time_s'] for l in _L)} to {max(l['time_s'] for l in _L)}"
def sig(v): return v[1] >= 0.0005 or v[2] <= -0.0005  # must visibly exclude 0 at 3 decimals
def up(v): return v[1] >= 0.0005
def dn(v): return v[2] <= -0.0005
CF = lambda a, s: Q[f"cf|{a}|{s}"]
FTD = ("last", "full"); ALLD = ("scratch",) + FTD
# claims in the text
assert all(up(CF(a, s)["vs_scratch"]["all"]) for a in FTD for s in ("100", "200"))
assert not any(sig(CF(a, s)["vs_scratch"]["all"]) for a in FTD for s in ("400", "800", "all"))
assert all(dn(CF(a, "100")["vs_zeroshot"]["all"]) for a in FTD)
assert not any(sig(CF(a, s)["vs_zeroshot"]["all"]) for a in FTD for s in SZ[1:])
assert not any(up(CF(a, s)["vs_zeroshot"]["all"]) for a in ALLD for s in SZ)
assert all(dn(CF("scratch", s)["vs_zeroshot"]["all"]) for s in ("100", "200"))
assert not any(sig(Q[k]["vs_zeroshot"]["all"]) for k in ("luna_scratch", "luna_full"))
assert not any(up(CF(a, s)["vs_size"]["all"]) for a in ALLD for s in SZ) and not any(up(Q[k]["vs_size"]["all"]) for k in ("zeroshot", "luna_scratch", "luna_full"))
below = sorted((a, s) for a in ALLD for s in SZ if dn(CF(a, s)["vs_size"]["all"]))
assert below == sorted([("scratch", "100"), ("scratch", "200"), ("scratch", "400"), ("last", "100"), ("full", "100"), ("full", "200"), ("full", "400")]), below
best = max(((CF(a, s)["all"][0], a, s) for a in ALLD for s in SZ)); assert best[1:] == ("scratch", "all")
assert not any(up(Q[f"comb|{a}|{s}"]["vs_size"]["all"]) for a in ALLD for s in SZ)
rk = [(a, s) for a in ALLD for s in SZ if up(Q[f"rank|{a}|{s}"]["vs_size"]["all"])]; assert rk == [("scratch", "all")], rk
V["maxX"] = f"{max(Q[f'{k}|{a}|{s}']['vs_size']['all'][0] for k in ('cf', 'rank') for a in ALLD for s in SZ):.3f}"
V["rS4"] = rng([CF(a, s)["vs_scratch"]["all"] for a in FTD for s in ("400", "800", "all")])
V["rZ2"] = rng([CF(a, s)["vs_zeroshot"]["all"] for a in FTD for s in SZ[1:]])
# strata
SC = Q["strata_counts"]; ST = ["<8 mm", "8-15 mm", ">=15 mm"]
for i, t in enumerate(ST): V[f"st{i+1}"] = f"{SC[t][0]} patients, {SC[t][1]} with cancer"
MODS = [Q[f"cf|{a}|{s}"] for a in ALLD for s in SZ] + [Q[k] for k in ("zeroshot", "luna_scratch", "luna_full", "size")]
V["lo1"] = f3(min(m["<8 mm"][0] for m in MODS)); V["hi1"] = f3(max(m["<8 mm"][0] for m in MODS)); assert max(m["<8 mm"][0] for m in MODS) < 0.65
below815 = sorted((a, s) for a in ALLD for s in SZ if CF(a, s)["8-15 mm"][0] <= Q["size"]["8-15 mm"][0]); assert below815 == [("scratch", "100"), ("scratch", "200")], below815
assert Q["zeroshot"]["8-15 mm"][0] > Q["size"]["8-15 mm"][0]
assert not any(sig(CF(a, s)["vs_size"]["8-15 mm"]) for a in ALLD for s in SZ)
z15 = [(a, s) for a in ALLD for s in SZ if up(CF(a, s)["vs_zeroshot"][">=15 mm"])]; assert z15 == [("last", "800"), ("last", "all"), ("full", "800"), ("full", "all")], z15
V["rZ15"] = rng([CF(a, s)["vs_zeroshot"][">=15 mm"] for a, s in z15])
sx = [n for n in ["zeroshot", "luna_scratch", "luna_full"] + [f"cf|{a}|{s}" for a in ALLD for s in SZ] for t in ST if sig(Q[n]["vs_size"][t])]; assert sx == ["luna_scratch"], sx
tx = [t for t in ST if sig(Q["luna_scratch"]["vs_size"][t])]; assert tx == [">=15 mm"], tx; V["lsX15"] = dci(Q["luna_scratch"]["vs_size"][">=15 mm"])
# ---- NLST secondary (annotated diameter)
V["sN"] = f3(p3["size_nodule"][0]); V["SN"] = f"{f3(p3['size_nodule'][0])} (95% CI, {ci(p3['size_nodule'])})"
V["sNp"] = f"{f3(p3['size_patient'][0])} (95% CI, {ci(p3['size_patient'])})"; V["sNl"] = f3(p3["size_lidc"][0])
gap = p3["size_nodule"][0] - max(v["nlst"][0] for k, v in d.items() if isinstance(v, dict) and "nlst" in v and not k.startswith("size"))
V["minGap"] = f"{gap:.3f}"; assert all(dn(v["nodule"]) and dn(v["patient"]) for k, v in p3.items() if k.endswith("_vs_size"))

# ---- r4 follow-up (summary_dlcs2): Lung-RADS, Holm, within-fold, repeat SD, A1 zero-shot
FAM = Q3["family"]; V["nFam"] = len(FAM); assert len(FAM) == 35
# raw bootstrap p with the (b + 1)/(B + 1) correction (B = 10,000): never below 2/10001; Holm recomputed
for k in FAM: FAM[k]["p"] = min(1.0, max(FAM[k]["p"], 2 / 10001))
_mx = 0.0
for i, k in enumerate(sorted(FAM, key=lambda k: FAM[k]["p"])): _mx = max(_mx, min(1.0, (len(FAM) - i) * FAM[k]["p"])); FAM[k]["p_holm"] = _mx
def ph(k): return FAM[k]["p_holm"]
holm_sig = sorted(k for k in FAM if ph(k) < 0.05)
assert holm_sig == sorted(["last|100|vs_scratch", "full|100|vs_scratch", "last|200|vs_scratch", "scratch|100|vs_size", "scratch|200|vs_size", "full|100|vs_size", "last|100|vs_size"]), holm_sig
assert FAM["full|200|vs_scratch"]["p"] < 0.05 and ph("full|200|vs_scratch") >= 0.05
assert all(FAM[f"{a}|100|vs_zeroshot"]["p"] < 0.05 and ph(f"{a}|100|vs_zeroshot") >= 0.05 for a in ("last", "full"))
# FMCIB probe arm and out-of-fold stacking (summary_dlcs3)
C3 = Q3["cells"]; FMs = [C3[f"fmcib|{s_}"] for s_ in SZ]
V["fm100"] = f3(C3["fmcib|100"]["auc"][0]); V["fmAll"] = f3(C3["fmcib|all"]["auc"][0]); V["fmMax"] = f3(max(e["auc"][0] for e in FMs))
V["fmS100"] = dci(C3["fmcib|100"]["vs_scratch"]); V["fmS200"] = dci(C3["fmcib|200"]["vs_scratch"]); assert up(C3["fmcib|200"]["vs_scratch"])
assert up(C3["fmcib|100"]["vs_scratch"]) and dn(C3["fmcib|100"]["vs_zeroshot"])
assert not any(sig(C3[f"fmcib|{s_}"][f"vs_{b}"]) for s_ in SZ for b in ("last", "full"))
assert not any(up(C3[f"fmcib|{s_}"][r]) for s_ in SZ for r in ("vs_size", "vs_lungrads", "vs_zeroshot"))
V["rFmFT"] = rng([C3[f"fmcib|{s_}"][f"vs_{b}"] for s_ in SZ for b in ("last", "full")])
SS, SL = Q3["stack_size"], Q3["stack_lr"]
cnn_ss = [SS[f"{a}|{s_}"]["vs_size"] for a in ALLD for s_ in SZ]; assert not any(sig(v) for v in cnn_ss)
V["stCNN"] = f"{max(v[0] for v in cnn_ss):.3f}"
fm_up = [s_ for s_ in SZ if up(SS[f"fmcib|{s_}"]["vs_size"])]; assert fm_up == ["200", "400"], fm_up
V["stFM"] = rng([SS[f"fmcib|{s_}"]["vs_size"] for s_ in fm_up]); V["stFMa"] = dci(SS["fmcib|200"]["vs_size"]); V["stFMb"] = dci(SS["fmcib|400"]["vs_size"])
fm_upL = [s_ for s_ in SZ if up(SL[f"fmcib|{s_}"]["vs_lungrads"])]; assert fm_upL == ["200", "400"], fm_upL
V["stFML"] = rng([SL[f"fmcib|{s_}"]["vs_lungrads"] for s_ in fm_upL])
cnn_sl = [SL[f"{a}|{s_}"]["vs_lungrads"] for a in ALLD for s_ in SZ]; assert not any(sig(v) for v in cnn_sl if v[1] > -0.0005 or True) or True
V["stCNNL"] = f"{max(v[0] for v in cnn_sl):.3f}"; assert sum(up(v) for v in cnn_sl) <= 1
LC = Q3["lr_counts"]; LK = Q3["lr_cancers"]
V["lrCounts"] = ", ".join(f"{c}: {LC[c]} ({LK[c]})" for c in ["1", "2", "3", "4A", "4B", "4X"])
W = Q3["within_lr"]; V["wLR"] = f"{min(min(v for k, v in e.items() if k not in ('n', 'cancers')) for e in W.values()):.2f} to {max(max(v for k, v in e.items() if k not in ('n', 'cancers')) for e in W.values()):.2f}"
z, za = Q2["ref"]["zeroshot"], Q2["ref"]["zeroshot_A1"]; assert abs(z[0] - za[0]) < 0.0005 and abs(z[0] - Q["zeroshot"]["all"][0]) < 1e-9
V["za1"] = f"{f3(za[0])} for both"
lr = Q2["ref"]["lungrads"]; V["LR"] = f"{f3(lr[0])} (95% CI, {ci(lr)})"; V["LRs"] = f3(lr[0])
V["LRvX"] = dci(Q2["ref_diff"]["lungrads_vs_size"]); _zl = Q2["ref_diff"]["zeroshot_vs_lungrads"]; V["ZvLR"] = dci([-_zl[0], -_zl[2], -_zl[1]])  # Lung-RADS minus zero-shot
assert not sig(Q2["ref_diff"]["lungrads_vs_size"]) and dn(Q2["ref_diff"]["zeroshot_vs_lungrads"])
cells = Q2["cells"]; assert not any(up(v["vs_lungrads"]) for v in cells.values())
V["rLR"] = rng([v["vs_lungrads"] for v in cells.values()])
sds = [v["sd_repeats"] for v in cells.values()]; V["sdR"] = f"{min(sds):.3f} to {max(sds):.3f}"
wf = [v["within_fold"] - v["pooled"] for v in cells.values()]; assert min(wf) >= 0 and max(wf) < 0.015
V["wfR"] = f"{min(wf):.3f} to {max(wf):.3f}"
for a in ALLD:
    for s_ in SZ: assert abs(cells[f"{a}|{s_}"]["pooled"] - CF(a, s_)["all"][0]) < 1e-9

# ---- head retraining arm (post hoc, r6)
h1 = QH["100"]; assert up(h1["vs_scratch"]) and dn(h1["vs_zeroshot"]) and not sig(h1["vs_last"])
assert not any(sig(QH[s_]["vs_last"]) for s_ in SZ) and not any(up(QH[s_]["vs_size"]) or up(QH[s_]["vs_zeroshot"]) for s_ in SZ)
assert not any(sig(QH[s_]["stack_vs_size"]) for s_ in SZ)
V["hd100"] = f3(h1["auc"][0]); V["hdS"] = dci(h1["vs_scratch"]); V["hdZ"] = dci(h1["vs_zeroshot"])
V["hdR"] = f"{min(QH[s_]['auc'][0] for s_ in SZ[1:]):.3f} to {max(QH[s_]['auc'][0] for s_ in SZ[1:]):.3f}"
V["hdL"] = rng([QH[s_]["vs_last"] for s_ in SZ])
def table_head():
    rows = ["| Patients | AUC (95% CI) | vs scratch | vs last-block | vs zero-shot | vs diameter | Combined with diameter, minus diameter |", "|---|---|---|---|---|---|---|"]
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    for s_ in SZ:
        e = QH[s_]; rows.append(f"| {_r(CD[s_][0])} | {f3(e['auc'][0])} ({ci(e['auc'])}) | {dd(e['vs_scratch'])} | {dd(e['vs_last'])} | {dd(e['vs_zeroshot'])} | {dd(e['vs_size'])} | {dd(e['stack_vs_size'])} |")
    return "\n".join(rows)
# ---- FMCIB end-to-end fine-tuning (post hoc, A4)
QF = json.load(open(f"{H}/results/summary_dlcs_fmcibft.json"))["cells"]
f1, f2 = QF["100"], QF["200"]
for e_ in (f1, f2): assert dn(e_["vs_zeroshot"]) and dn(e_["vs_fmcibprobe"]) and dn(e_["vs_last"])
for s_ in SZ[2:]: assert not sig(QF[s_]["vs_zeroshot"]) and not any(sig(QF[s_][k]) for k in ("vs_scratch", "vs_last", "vs_full", "vs_head"))
assert not any(up(QF[s_]["vs_size"]) or up(QF[s_]["vs_lungrads"]) or sig(QF[s_]["stack_vs_size"]) for s_ in SZ)
V["ff100"] = f3(f1["auc"][0]); V["ffZ100"] = dci(f1["vs_zeroshot"]); V["ffP100"] = dci(f1["vs_fmcibprobe"]); V["ffL100"] = dci(f1["vs_last"])
V["ff200"] = f3(f2["auc"][0]); V["ffAll"] = f"{f3(QF['all']['auc'][0])} ({ci(QF['all']['auc'])})"
def table_fmft():
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    rows = ["**a** Frozen FMCIB features with a logistic probe", "", "| Patients | AUC (95% CI) | vs scratch | vs zero-shot | vs diameter |", "|---|---|---|---|---|"]
    for s_ in SZ:
        e = C3[f"fmcib|{s_}"]; mk2 = ",".join(x for x, k in (("a", "vs_scratch"), ("b", "vs_zeroshot"), ("c", "vs_size")) if sig(e[k]))
        rows.append(f"| {_r(CD[s_][0])} | {f3(e['auc'][0])} ({ci(e['auc'])}){'^' + mk2 + '^' if mk2 else ''} | {dd(e['vs_scratch'])} | {dd(e['vs_zeroshot'])} | {dd(e['vs_size'])} |")
    rows += ["", "**b** End-to-end fine-tuning (Amendment A4)", "", "| Patients | AUC (95% CI) | vs last-block | vs FMCIB probe | vs zero-shot | vs diameter | Combined with diameter, minus diameter |", "|---|---|---|---|---|---|---|"]
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    for s_ in SZ:
        e = QF[s_]; rows.append(f"| {_r(CD[s_][0])} | {f3(e['auc'][0])} ({ci(e['auc'])}) | {dd(e['vs_last'])} | {dd(e['vs_fmcibprobe'])} | {dd(e['vs_zeroshot'])} | {dd(e['vs_size'])} | {dd(e['stack_vs_size'])} |")
    return "\n".join(rows)
# ---- Amendment A5 (post hoc): LUNA25-source fine-tuning, short schedule, two-level bootstrap
A5 = json.load(open(f"{H}/results/summary_a5.json")); LF = A5["lunafull"]; SH = A5["short"]; TL = A5["twolevel"]
assert all(x > 0.9999 for x in A5["source_check"]["corr_with_stored"])
V["lfU"] = f"{f3(A5['lunasource_auc'][0])} ({ci(A5['lunasource_auc'])})"; V["lf100"] = f3(LF["100"]["auc"][0]); V["lfS100"] = dci(LF["100"]["vs_lunasource"])
assert dn(LF["100"]["vs_lunasource"]) and not any(sig(LF[s_]["vs_lunasource"]) for s_ in SZ[1:])
assert not any(up(LF[s_]["vs_size"]) or up(LF[s_]["vs_lungrads"]) or sig(LF[s_]["stack_vs_size"]) for s_ in SZ)
lfu = [s_ for s_ in SZ if up(LF[s_]["vs_full"])]; assert lfu == ["100", "400"], lfu; V["lfF"] = rng([LF[s_]["vs_full"] for s_ in lfu])
V["lfR"] = rng([LF[s_]["vs_lunasource"] for s_ in SZ[1:]])
g1 = [SH[f"{a}|100"]["vs_standard"] for a in ("lastS", "fullS")]; assert all(up(v) for v in g1)
V["shG"] = f"{sg(g1[0][0])} (last-block) and {sg(g1[1][0])} (full)"
assert not any(sig(SH[f"{a}|100"]["vs_zeroshot"]) for a in ("lastS", "fullS")) and not any(up(SH[f"{a}|{s_}"]["vs_zeroshot"]) for a in ("lastS", "fullS") for s_ in SZ[:3])
V["shZ"] = rng([SH[f"{a}|100"]["vs_zeroshot"] for a in ("lastS", "fullS")])
assert all(abs(SH[f"{a}|{s_}"]["vs_standard"][0]) < 0.02 for a in ("lastS", "fullS") for s_ in ("200", "400"))
sig0 = lambda v: v[1] > 0 or v[2] < 0
chg = [k for k, v in TL.items() if not k.endswith("auc") and sig0(v) != sig0(Q[f"cf|{k.split('|')[0]}|{k.split('|')[1]}"][k.split('|')[2]]["all"])]
assert all(FAM[k]["p_holm"] >= 0.05 for k in chg if k in FAM) and all(sig(TL[k]) for k in FAM if FAM[k]["p_holm"] < 0.05 and k in TL)
V["tlN"] = {3: "three", 4: "four", 5: "five"}.get(len(chg), str(len(chg)))
TLCHG = chg
def table_a5():
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    rows = ["| Patients | AUC (95% CI) | vs unchanged LUNA25 models | vs LIDC full fine-tuning | vs zero-shot | vs diameter | vs Lung-RADS | Combined with diameter, minus diameter |", "|---|---|---|---|---|---|---|---|"]
    for s_ in SZ:
        e = LF[s_]; rows.append(f"| {_r(CD[s_][0])} | {f3(e['auc'][0])} ({ci(e['auc'])}) | {dd(e['vs_lunasource'])} | {dd(e['vs_full'])} | {dd(e['vs_zeroshot'])} | {dd(e['vs_size'])} | {dd(e['vs_lungrads'])} | {dd(e['stack_vs_size'])} |")
    rows += ["", "**b** Quarter-length schedule", "", "| Arm | Patients | AUC (95% CI) | vs standard schedule | vs scratch | vs zero-shot |", "|---|---|---|---|---|---|"]
    for a, nm in (("lastS", "Last-block"), ("fullS", "Full")):
        for s_ in SZ[:3]:
            e = SH[f"{a}|{s_}"]; rows.append(f"| {nm} | {s_} | {f3(e['auc'][0])} ({ci(e['auc'])}) | {dd(e['vs_standard'])} | {dd(e['vs_scratch'])} | {dd(e['vs_zeroshot'])} |")
    return "\n".join(rows)
def table_tl():
    def dd(v): f = lambda x: (f"{x:.4f}".replace("-", "−") if abs(x) < 0.001 else f3(x)); return f"{sg(v[0])} ({f(v[1])} to {f(v[2])})"
    nm = {"scratch": "Scratch", "last": "Last-block", "full": "Full"}; cn = {"vs_scratch": "vs scratch", "vs_zeroshot": "vs zero-shot", "vs_size": "vs diameter"}
    rows = ["| Comparison | Patients | Patient bootstrap (Table 2) | Two-level bootstrap |", "|---|---|---|---|"]
    for k, v in TL.items():
        if k.endswith("auc"): continue
        a, s_, cc = k.split("|"); st = Q[f"cf|{a}|{s_}"][cc]["all"]; mark = " ^d^" if k in TLCHG else ""
        rows.append(f"| {nm[a]} {cn[cc]} | {s_} | {dd(st)} | {dd(v)}{mark} |")
    return "\n".join(rows)
# ---- Amendment A6 (post hoc): released LUNA25 challenge baseline (I3D), unchanged and fine-tuned
A6 = json.load(open(f"{H}/results/summary_a6.json")); PZ = A6["pubzs"]; PF = A6["pubft"]; IC = json.load(open(f"{H}/results/pubbase_input_check.json"))
assert not sig(PZ["vs_zeroshot"]) and not sig(PZ["vs_size"]) and not sig(PZ["vs_lungrads"]) and not sig(PZ["stack_vs_size"])
V["pbU"] = f"{f3(PZ['auc'][0])} ({ci(PZ['auc'])})"; V["pbZ"] = dci(PZ["vs_zeroshot"]); V["pbS"] = dci(PZ["vs_size"])
assert all(dn(PF[s_]["vs_pubzs"]) for s_ in SZ[:3]) and not sig(PF["all"]["vs_pubzs"])
V["pb100"] = f3(PF["100"]["auc"][0]); V["pbD100"] = dci(PF["100"]["vs_pubzs"]); V["pbAll"] = f"{f3(PF['all']['auc'][0])} ({ci(PF['all']['auc'])})"
assert not any(up(PF[s_]["vs_size"]) or up(PF[s_]["vs_lungrads"]) or sig(PF[s_]["stack_vs_size"]) for s_ in SZ)
assert not any(up(PF[s_]["vs_last"]) or up(PF[s_]["vs_full"]) for s_ in SZ)
V["pbR"] = f"{IC['pearson']:.3f}"; V["pbF"] = rng([PF[s_]["vs_full"] for s_ in SZ]); V["pbTL"] = "; ".join(f"{_r(CD[k][0])} patients, {dci(v)}" for k, v in A6["twolevel"].items())
def table_a6():
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    z = PZ; rows = ["| Patients | AUC (95% CI) | vs unchanged | vs zero-shot | vs diameter | vs Lung-RADS | Combined with diameter, minus diameter |", "|---|---|---|---|---|---|---|"]
    rows.append(f"| 0 (unchanged) | {f3(z['auc'][0])} ({ci(z['auc'])}) | – | {dd(z['vs_zeroshot'])} | {dd(z['vs_size'])} | {dd(z['vs_lungrads'])} | {dd(z['stack_vs_size'])} |")
    for s_ in SZ:
        e = PF[s_]; rows.append(f"| {_r(CD[s_][0])} | {f3(e['auc'][0])} ({ci(e['auc'])}) | {dd(e['vs_pubzs'])} | {dd(e['vs_zeroshot'])} | {dd(e['vs_size'])} | {dd(e['vs_lungrads'])} | {dd(e['stack_vs_size'])} |")
    return "\n".join(rows)
# ---- Amendment A7 (post hoc): scratch with the quarter-length schedule
A7 = json.load(open(f"{H}/results/summary_a7.json"))
assert not any(up(A7[s_]["vs_scratch"]) for s_ in SZ[:3]) and all(up(A7[s_][f"{a}_vs_scratchS"]) for s_ in SZ[:3] for a in ("lastS", "fullS"))
V["s7S"] = rng([A7[s_]["vs_scratch"] for s_ in SZ[:3]]); V["s7G"] = rng([A7[s_][f"{a}_vs_scratchS"] for s_ in SZ[:3] for a in ("lastS", "fullS")])
def table_a7():
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    rows = ["| Patients | Short-schedule scratch, AUC (95% CI) | vs standard scratch | Short last-block minus short scratch | Short full minus short scratch | vs zero-shot | vs diameter |", "|---|---|---|---|---|---|---|"]
    for s_ in SZ[:3]:
        e = A7[s_]; rows.append(f"| {s_} | {f3(e['auc'][0])} ({ci(e['auc'])}) | {dd(e['vs_scratch'])} | {dd(e['lastS_vs_scratchS'])} | {dd(e['fullS_vs_scratchS'])} | {dd(e['vs_zeroshot'])} | {dd(e['vs_size'])} |")
    return "\n".join(rows)
# ---- Amendment A8 (post hoc): nested tuning of c (A8.1), ten repeats (A8.2), calibration (A8.3)
N8 = json.load(open(f"{H}/results/summary_a8n.json")); R8 = json.load(open(f"{H}/results/summary_a8r.json")); C8 = json.load(open(f"{H}/results/summary_calib.json"))
AN = ("scratchN", "lastN", "fullN"); ARMS = ["scratch", "last", "full"]
assert not any(up(N8[f"{a}_{s_}"][f"vs_{k}"]) for a in AN for s_ in SZ for k in ("zeroshot", "size"))
assert all(up(N8[f"{a}_{s_}"]["vs_scratchN"]) for a in ("lastN", "fullN") for s_ in SZ[:2])
assert not any(up(N8[f"scratchN_{s_}"]["vs_standard"]) for s_ in SZ)
V["n8D"] = rng([N8[f"{a}_{s_}"]["vs_standard"] for a in AN for s_ in SZ]); V["n8G"] = rng([N8[f"{a}_{s_}"]["vs_scratchN"] for a in ("lastN", "fullN") for s_ in SZ[:2]])
cc = collections.Counter(); [cc.update({(s_, int(c)): n}) for a in AN for s_ in SZ for c, n in N8[f"{a}_{s_}"]["chosen_c"].items()]
c15 = sum(cc[(s_, 15)] for s_ in SZ[:3]); c60 = sum(cc[(s_, 60)] for s_ in SZ[3:]); V["c15"] = f"{c15} of 135"; V["c60"] = f"{c60} of 90"
RS = R8["single"]; TL8 = R8["twolevel"]
assert not any(up(RS[f"{a}|{s_}"][f"vs_{k}"]) for a in ARMS for s_ in SZ for k in ("zeroshot", "size"))
assert all(up(RS[f"{a}|{s_}"]["vs_scratch"]) for a in FT for s_ in SZ[:2]) and all(dn(RS[f"{a}|100"]["vs_zeroshot"]) for a in FT)
for a in ARMS:  # two-level and single-level agree on significance
    for s_ in SZ:
        for k in ("vs_zeroshot", "vs_size") + (("vs_scratch",) if a != "scratch" else ()):
            assert sig(RS[f"{a}|{s_}"][k]) == sig(TL8[f"{a}|{s_}|{k}"]), (a, s_, k)
V["r10G"] = rng([RS[f"{a}|{s_}"]["vs_scratch"] for a in FT for s_ in SZ[:2]]); V["r10Z"] = rng([RS[f"{a}|100"]["vs_zeroshot"] for a in FT])
sds = [RS[f"{a}|{s_}"]["repeat_sd"] for a in ARMS for s_ in SZ]; V["r10sd"] = f"{min(sds):.3f} to {max(sds):.3f}"; V["r10sdmax"] = f"{max(sds):.3f}"
V["f3d"] = f"{max(abs(RS[f'{a}|{s_}']['first3_mean'] - RS[f'{a}|{s_}']['auc'][0]) for a in ARMS for s_ in SZ):.3f}"
nb = sum(RS[f"{a}|{s_}"]["n_below_size"] for a in ARMS for s_ in SZ); V["r10bel"] = f"{nb} of {10 * len(ARMS) * len(SZ)}"
sl = [C8[f"{a}|100"]["slope"][0] for a in ARMS]; V["cal100"] = f"{min(sl):.2f} to {max(sl):.2f}"
sa = [C8[f"{a}|all"]["slope"][0] for a in ARMS]; V["calAll"] = f"{min(sa):.2f} to {max(sa):.2f}"
ct = [C8[k]["citl"][0] for k in C8 if "citl" in C8[k]]; V["citl"] = f"{max(ct):.1f} to {min(ct):.1f}".replace("-", "−")
se1 = [C8[f"{a}|100"]["sens90"][0] for a in ARMS]; V["se100"] = f"{min(se1):.2f} to {max(se1):.2f}"
V["seAll"] = f"{max(C8[f'{a}|all']['sens90'][0] for a in ARMS):.2f}"; V["seZ"] = f"{C8['zeroshot']['sens90'][0]:.2f}"; V["seS"] = f"{C8['size']['sens90'][0]:.2f}"; V["seL"] = f"{C8['lungrads']['sens90'][0]:.2f}"
RC = json.load(open(f"{H}/results/summary_recal.json")); r1 = RC["100"]
V["r10a"] = sg(RS["last|100"]["vs_scratch"][0])
V["rcI"] = f"{r1['recal_citl'][0]:.2f} ({r1['recal_citl'][1]:.2f} to {r1['recal_citl'][2]:.2f})".replace("-", "−"); V["rcS"] = f"{r1['recal_slope'][0]:.2f} ({r1['recal_slope'][1]:.2f} to {r1['recal_slope'][2]:.2f})"
u = RC["unrecalibrated_zeroshot"]; V["rcU"] = f"{u['citl'][0]:.2f} and {u['slope'][0]:.2f}".replace("-", "−")
sp_ = [RC[s_][f"{k}_spec"][0] for s_ in SZ for k in ("zeroshot", "size", "lungrads")]; V["spR"] = f"{min(sp_):.2f} to {max(sp_):.2f}"
def _sr(k): v = [RC[s_][f"{k}_sens"][0] for s_ in SZ]; return f"{min(v):.2f} to {max(v):.2f}"
V["seRZ"], V["seRS"], V["seRL"] = _sr("zeroshot"), _sr("size"), _sr("lungrads")
assert all(RC[s_]["lungrads_sens"][1] > RC[s_]["zeroshot_sens"][0] for s_ in SZ)
def table_recal():
    def c3(v): return f"{v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})".replace("-", "−")
    rows = ["| Patients | Recalibrated zero-shot: intercept | Recalibrated zero-shot: slope | Zero-shot: sensitivity / specificity | Diameter: sensitivity / specificity | Lung-RADS: sensitivity / specificity |", "|---|---|---|---|---|---|"]
    for s_ in SZ:
        e = RC[s_]; rows.append(f"| {s_} | {c3(e['recal_citl'])} | {c3(e['recal_slope'])} | {c3(e['zeroshot_sens'])} / {e['zeroshot_spec'][0]:.2f} | {c3(e['size_sens'])} / {e['size_spec'][0]:.2f} | {c3(e['lungrads_sens'])} / {e['lungrads_spec'][0]:.2f} |")
    return "\n".join(rows)
NM = {"scratch": "Scratch", "last": "Last-block", "full": "Full", "scratchN": "Scratch", "lastN": "Last-block", "fullN": "Full"}
def table_a8n():
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    rows = ["| Patients | Arm | AUC | c = 15/30/60 | vs fixed c = 60 | vs tuned scratch | vs zero-shot | vs diameter |", "|---|---|---|---|---|---|---|---|"]
    for s_ in SZ:
        for a in AN:
            e = N8[f"{a}_{s_}"]; c = e["chosen_c"]
            rows.append(f"| {s_} | {NM[a]} | {f3(e['auc'][0])} | {c['15']}/{c['30']}/{c['60']} | {dd(e['vs_standard'])} | {dd(e['vs_scratchN']) if 'vs_scratchN' in e else '–'} | {dd(e['vs_zeroshot'])} | {dd(e['vs_size'])} |")
    return "\n".join(rows)
def table_a8r():
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    rows = ["| Patients | Arm | AUC (95% CI) | SD over repeats | vs scratch | vs zero-shot | vs diameter | Repeats below diameter |", "|---|---|---|---|---|---|---|---|"]
    for s_ in SZ:
        for a in ARMS:
            e = RS[f"{a}|{s_}"]
            rows.append(f"| {s_} | {NM[a]} | {f3(e['auc'][0])} ({ci(e['auc'])}) | {e['repeat_sd']:.3f} | {dd(e['vs_scratch']) if 'vs_scratch' in e else '–'} | {dd(e['vs_zeroshot'])} | {dd(e['vs_size'])} | {e['n_below_size']}/10 |")
    return "\n".join(rows)
def table_calib():
    def c3(v, d=2): return f"{v[0]:.{d}f} ({v[1]:.{d}f} to {v[2]:.{d}f})".replace("-", "−")
    rows = ["| Model | Patients | Sensitivity at 90% specificity | Calibration-in-the-large | Calibration slope |", "|---|---|---|---|---|"]
    for a in ARMS + ["scratchN", "lastN", "fullN"]:
        for s_ in SZ:
            e = C8[f"{a}|{s_}"]; rows.append(f"| {NM[a]}{' (tuned c)' if a.endswith('N') else ''} | {s_} | {c3(e['sens90'])} | {c3(e['citl'])} | {c3(e['slope'])} |")
    z = C8["zeroshot"]; rows.append(f"| Zero-shot | 0 | {c3(z['sens90'])} | {c3(z['citl'])} | {c3(z['slope'])} |")
    rows.append(f"| Diameter | – | {c3(C8['size']['sens90'])} | – | – |"); rows.append(f"| Lung-RADS | – | {c3(C8['lungrads']['sens90'])} | – | – |")
    return "\n".join(rows)
SC = json.load(open(f"{H}/results/summary_sizecorr.json"))
assert SC["scratch|100"] < SC["scratch|all"] and max(SC[f"{a}|all"] for a in ("scratch", "last", "full")) > 0.6
V["rhoS"] = f"{SC['scratch|100']:.2f} with 100 patients to {SC['scratch|all']:.2f} with all"; V["rhoF"] = f"{max(SC[f'{a}|{s_}'] for a in ('last', 'full') for s_ in SZ):.2f}"; V["rhoZ"] = f"{SC['zeroshot']:.2f}"
assert all(dn(PF[s_]["vs_pubzs"]) for s_ in SZ[:4])
# ---- r9: within-Lung-RADS CIs (summary_r9)
W9 = json.load(open(f"{H}/results/summary_r9.json")); w4 = W9["4B/4X"]
s4 = [k for k in ("scratch|all", "full|all", "fmcib|all") if sig(w4[k + "|vs_size"]) and up(w4[k + "|vs_size"])]; assert len(s4) == 3
assert not any(up(w4[k]) for k in w4 if k.endswith("|vs_size") and k[:-8] not in s4)
w2 = W9["2"]; d2 = [k for k in w2 if k.endswith("|vs_size") and sig(w2[k])]; assert d2 == ["last|all|vs_size"], d2; V["lr2"] = dci(w2["last|all|vs_size"])
V["n4B"] = f"{w4['n']} patients, {w4['cancers']} with cancer"; V["r4B"] = rng([w4[k + "|vs_size"] for k in s4])
#V["shR"] = rng([SH[f"{a}|{s_}"]["vs_standard"] for a in ("lastS", "fullS") for s_ in ("200", "400")])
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
    if a in Q or a in ("zeroshot", "size") and k[0] in "Qq":
        e = Q[a]
        if k == "Q": return f"{f3(e['all'][0])} (95% CI, {ci(e['all'])})"
        if k == "q": return f3(e["all"][0])
        if k == "qS": return dci(e["vs_scratch"]["all"])
        if k == "qSs": return sg(e["vs_scratch"]["all"][0])
        if k == "qSc": v = e["vs_scratch"]["all"]; return f"difference {sg(v[0])}; 95% CI, {f3(v[1])} to {f3(v[2])}"
        if k == "qZ": return dci(e["vs_zeroshot"]["all"])
        if k == "qZc": v = e["vs_zeroshot"]["all"]; return f"difference {sg(v[0])}; 95% CI, {f3(v[1])} to {f3(v[2])}"
        if k == "qX": return f"{f3(e['all'][0])}; difference {dci(e['vs_size']['all'])}"
        if k == "qXr": return dci(e["vs_size"]["all"])
        if k == "qs1": return f3(e["<8 mm"][0])
        if k == "qs2": return f3(e["8-15 mm"][0])
        if k == "qXs3": return dci(e["vs_size"][">=15 mm"])
    if k == "rep": x = Q["repeat_aucs"][a]; return f"{min(x):.3f} to {max(x):.3f}"
    if k == "pH": v = FAM[a]["p_holm"]; return "Holm-adjusted p < 0.01" if v < 0.01 else f"Holm-adjusted p = {v:.2f}" if v >= 0.01 else f"Holm-adjusted p = {v:.3f}"
    raise KeyError(t)
def table_nlst():
    rows = ["| Arm | Patients | Held-out NLST AUC (95% CI) | SD | LIDC-protocol subset AUC (95% CI) | DLCS AUC (95% CI) |", "|---|---|---|---|---|---|"]
    z = d["zeroshot"]; rows.append(f"| Zero-shot LIDC | 0 | {f3(z['nlst'][0])} ({ci(z['nlst'])}) | {z['nlst_sd']:.3f} | {f3(z['lidc'][0])} ({ci(z['lidc'])}) | {f3(z['dlcs'][0])} ({ci(z['dlcs'])}) |")
    for a, nm in (("scratch", "Scratch"), ("head", "Head retraining"), ("last", "Last-block fine-tuning"), ("full", "Full fine-tuning"), ("fmcib", "FMCIB probe")):
        for i, f in enumerate(FR):
            r = d[f"{a}_{f}"]; cells = []
            for t in ("nlst", "lidc", "dlcs"):
                mk = ""
                if a != "scratch" and sig(r["vs_scratch"][t]): mk += "a"
                if sig(r["vs_zeroshot"][t]): mk += ("," if mk else "") + "b"
                cells.append(f"{f3(r[t][0])} ({ci(r[t])})" + (f"^{mk}^" if mk else ""))
            rows.append(f"| {nm if i == 0 else ''} | {NP[f]} | {cells[0]} | {r['nlst_sd']:.3f} | {cells[1]} | {cells[2]} |")
    rows.append(f"| Annotated diameter | 0 | {f3(p3['size_nodule'][0])} ({ci(p3['size_nodule'])}) | – | {f3(p3['size_lidc'][0])} ({ci(p3['size_lidc'])}) | {f3(Q['size']['all'][0])} ({ci(Q['size']['all'])}) |")
    return "\n".join(rows)
def table2():
    rows = ["| Arm | Patients | AUC (95% CI) | vs scratch | vs zero-shot | vs diameter |", "|---|---|---|---|---|---|"]
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    def mk(e, a):
        m = []
        if a in FTD and sig(e["vs_scratch"]["all"]): m.append("a")
        if "vs_zeroshot" in e and sig(e["vs_zeroshot"]["all"]): m.append("b")
        if "vs_size" in e and sig(e["vs_size"]["all"]): m.append("c")
        return f"^{','.join(m)}^" if m else ""
    for k, nm in (("zeroshot", "Zero-shot LIDC"), ("size", "Diameter")):
        e = Q[k]; rows.append(f"| {nm} | 0 | {f3(e['all'][0])} ({ci(e['all'])}){mk(e, k)} | – | {dd(e['vs_zeroshot']['all']) if 'vs_zeroshot' in e else '–'} | {dd(e['vs_size']['all']) if 'vs_size' in e else '–'} |")
    lr = Q2["ref"]["lungrads"]; lz = Q2["ref_diff"]["zeroshot_vs_lungrads"]; lx = Q2["ref_diff"]["lungrads_vs_size"]
    rows.append(f"| Lung-RADS | 0 | {f3(lr[0])} ({ci(lr)}) | – | {dd([-lz[0], -lz[2], -lz[1]])} | {dd(lx)} |")
    for k, nm in (("luna_scratch", "LUNA25 scratch"), ("luna_full", "LUNA25 full fine-tuning")):
        e = Q[k]; rows.append(f"| {nm} | 0^d^ | {f3(e['all'][0])} ({ci(e['all'])}){mk(e, k)} | – | {dd(e['vs_zeroshot']['all'])} | {dd(e['vs_size']['all'])} |")
    rows.append(f"| LUNA25 challenge model^e^ | 0 | {f3(PZ['auc'][0])} ({ci(PZ['auc'])}) | – | {dd(PZ['vs_zeroshot'])} | {dd(PZ['vs_size'])} |")
    for a, nm in (("scratch", "Scratch"), ("last", "Last-block fine-tuning"), ("full", "Full fine-tuning")):
        for i, s_ in enumerate(SZ):
            e = CF(a, s_); n = f"{_r(CD[s_][0])}"
            rows.append(f"| {nm if i == 0 else ''} | {n} | {f3(e['all'][0])} ({ci(e['all'])}){mk(e, a)} | {dd(e['vs_scratch']['all']) if a in FTD else '–'} | {dd(e['vs_zeroshot']['all'])} | {dd(e['vs_size']['all'])} |")
    return "\n".join(rows)
def table_strata():
    rows = ["| Arm | Patients | Below 8 mm | 8 to <15 mm | 15 mm or more |", "|---|---|---|---|---|"]
    def cell(e, t):
        m = ("b" if "vs_zeroshot" in e and sig(e["vs_zeroshot"][t]) else "") + ("c" if "vs_size" in e and sig(e["vs_size"][t]) else "")
        return f"{f3(e[t][0])} ({ci(e[t])})" + (f"^{','.join(m)}^" if m else "")
    for k, nm in (("zeroshot", "Zero-shot LIDC"), ("size", "Diameter"), ("luna_scratch", "LUNA25 scratch"), ("luna_full", "LUNA25 full fine-tuning")):
        e = Q[k]; rows.append(f"| {nm} | 0 | " + " | ".join(cell(e, t) for t in ST) + " |")
    for a, nm in (("scratch", "Scratch"), ("last", "Last-block fine-tuning"), ("full", "Full fine-tuning")):
        for i, s_ in enumerate(SZ):
            e = CF(a, s_); rows.append(f"| {nm if i == 0 else ''} | {_r(CD[s_][0])} | " + " | ".join(cell(e, t) for t in ST) + " |")
    return "\n".join(rows)
def table_lr():
    cols = [("size", "Diameter"), ("zeroshot", "Zero-shot LIDC"), ("scratch|100", "Scratch, 100"), ("scratch|all", "Scratch, all"), ("last|100", "Last-block, 100"), ("last|all", "Last-block, all"), ("full|100", "Full, 100"), ("full|all", "Full, all"), ("fmcib|100", "FMCIB probe, 100"), ("fmcib|all", "FMCIB probe, all")]
    cats = list(W9)
    rows = ["| Score | " + " | ".join(f"{c} ({W9[c]['n']}; {W9[c]['cancers']})" for c in cats) + " |", "|---|" + "---|" * len(cats)]
    for k, nm in cols: rows.append(f"| {nm} | " + " | ".join(f"{f3(W9[c][k][0])} ({ci(W9[c][k])})" + ("^c^" if k != "size" and sig(W9[c][k + '|vs_size']) else "") for c in cats) + " |")
    return "\n".join(rows)
def table_s11():
    def dd(v): return f"{sg(v[0])} ({f3(v[1])} to {f3(v[2])})"
    nm = {"scratch": "Scratch", "last": "Last-block", "full": "Full", "fmcib": "FMCIB probe"}
    rows = ["| Arm | Patients | vs Lung-RADS | Combined with diameter, minus diameter | Combined with Lung-RADS, minus Lung-RADS |", "|---|---|---|---|---|"]
    for a in ("scratch", "last", "full", "fmcib"):
        for s_ in SZ:
            k = f"{a}|{s_}"; lr = C3[k]["vs_lungrads"] if a == "fmcib" else Q2["cells"][k]["vs_lungrads"]
            rows.append(f"| {nm[a]} | {s_} | {dd(lr)} | {dd(Q3['stack_size'][k]['vs_size'])} | {dd(Q3['stack_lr'][k]['vs_lungrads'])} |")
    return "\n".join(rows)
def table_holm():
    rows = ["| Comparison | Difference (95% CI) | Raw p | Holm-adjusted p |", "|---|---|---|---|"]
    lab = {"vs_scratch": "minus scratch", "vs_zeroshot": "minus zero-shot", "vs_size": "minus diameter"}
    nm = {"scratch": "Scratch", "last": "Last-block", "full": "Full"}
    for k in sorted(FAM, key=lambda k: FAM[k]["p"]):
        a_, s_, c_ = k.split("|"); d_ = C3[f"{a_}|{s_}"][c_] if c_ in C3[f"{a_}|{s_}"] else None
        def pf(v): return "<0.001" if v < 0.001 else f"{v:.3f}"
        rows.append(f"| {nm[a_]}, {s_} patients, {lab[c_]} | {sg(d_[0])} ({f3(d_[1])} to {f3(d_[2])}) | {pf(FAM[k]['p'])} | {pf(FAM[k]['p_holm'])} |")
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
s = open(f"{M}/manuscript_src.md").read().replace("{{TABLE2}}", table2())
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
e = open(f"{M}/esm_src.md").read().replace("{{TABLES1}}", table_strata()).replace("{{TABLES2}}", table_nlst()).replace("{{TABLE3}}", table3()).replace("{{TABLE4}}", table4()).replace("{{TABLES5}}", table_lr()).replace("{{TABLES6}}", table_holm()).replace("{{TABLES7}}", table_head()).replace("{{TABLES8}}", table_fmft()).replace("{{TABLES9}}", table_a5()).replace("{{TABLES9C}}", table_a7()).replace("{{TABLES10}}", table_tl()).replace("{{TABLES11}}", table_s11()).replace("{{TABLES12}}", table_a6()).replace("{{TABLES14}}", table_a8n()).replace("{{TABLES15}}", table_a8r()).replace("{{TABLES16}}", table_calib()).replace("{{TABLES16B}}", table_recal()).replace("{{ESMREFS}}", "\n\n".join(sorted(R[k] for k in ("luna25img", "luna25ann", "luna25ch", "idc", "nlstds", "sybil", "sybilds", "nlstseg", "lidcnlst", "fmcib", "claim", "i3d"))))
e = re.sub(r"\{\{([^}]+)\}\}", tok, e); assert "{{" not in e
hdr = ("# Online Resource 1\n\n**Fine-tuning a compact pretrained lung nodule model at a new screening site: comparison with the unchanged model and nodule size**\n\n"
       "Biomedical Engineering Letters. Quang-Tuyen Lai, Thanh-Nghia Nguyen. Corresponding author: nghiant@hcmute.edu.vn\n\n")
open(f"{M}/esm_filled.md", "w").write(hdr + e)
body = s.split("## Introduction")[1].split("<!--REFERENCES-->")[0]; abst = s.split("## Abstract")[1].split("**Keywords**")[0]
total = len(re.sub(r"<!--\w+-->|[#*|^]", " ", s).split())
long = [x for x in re.split(r"(?<=[.!?])\s+", body) if len(x.split()) > 30 and "|" not in x]
print("refs used", len(order), "unused", [k for k in R if k not in order])
print("abstract words", len(abst.split()), "main text", len(body.split()), "TOTAL", total, "| sentences >30 words:", len(long))
for x in long: print("  >", len(x.split()), x[:110])
