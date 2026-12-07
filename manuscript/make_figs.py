"""Bài 9 figures (BMEL): Fig1 design, Fig2 AUC vs target patients (a NLST, b DLCS), Fig3 (a) paired difference vs scratch,
(b) seed-to-seed SD. Distinct marker shapes + line styles for B/W reading; Arial; 600 dpi TIFF + EPS + PNG."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import glob as _g
from matplotlib import font_manager as _fm
for _f in _g.glob(os.path.expanduser("~/.local/lo/root/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf")): _fm.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})  # Arial-metric font (BMEL: Helvetica/Arial lettering)
for f in ("Arial", "Liberation Sans"):
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
H = os.path.expanduser("~/paper_tl"); d = json.load(open(f"{H}/results/summary.json")); O = f"{H}/manuscript/figs"
FR = [0.05, 0.1, 0.25, 0.5, 1.0]; NP = [106, 212, 530, 1060, 2120]
ARMS = [("scratch", "Scratch", "k", "o", "-"), ("head", "Head retraining", "#0072B2", "s", "--"),
        ("last", "Last-block fine-tuning", "#D55E00", "^", "-."), ("full", "Full fine-tuning", "#009E73", "D", ":")]
REFS = [("fmcib", "FMCIB probe", "#7f7f7f", "v", (0, (5, 1, 1, 1)))]
def save(fig, n):
    for ext, kw in (("tif", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"})), ("eps", {}), ("png", dict(dpi=200))):
        fig.savefig(f"{O}/Fig{n}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
# ---------- Fig 2: DLCS learning curves (A3 primary), all + strata
Q = json.load(open(f"{H}/results/summary_dlcs.json")); SZ = ["100", "200", "400", "800", "all"]; XD = [100, 200, 400, 800, 1291]
ARMD = [("scratch", "Scratch", "k", "o", "-"), ("last", "Last-block fine-tuning", "#D55E00", "^", "-."), ("full", "Full fine-tuning", "#009E73", "D", ":")]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=True)
PAN = (("all", "a  All patients"), ("<8 mm", "b  Below 8 mm"), ("8-15 mm", "c  8 to <15 mm"), (">=15 mm", "d  15 mm or more"))
for ax, (t, lab) in zip(axs, PAN):
    z = Q["zeroshot"][t]; ax.axhspan(z[1], z[2], color="#e6e6e6", zorder=0); ax.axhline(z[0], color="#444", lw=0.9, ls=(0, (1, 1.5)), label="Zero-shot LIDC (95% CI)")
    ax.axhline(Q["size"][t][0], color="k", lw=0.9, ls=(0, (6, 3)), label="Diameter")
    ax.axhline(Q["luna_full"][t][0], color="#7f7f7f", lw=0.9, ls=(0, (5, 1, 1, 1)), label="LUNA25 full fine-tuning (2120)")
    if t == "all": ax.axhline(json.load(open(f"{H}/results/summary_dlcs2.json"))["ref"]["lungrads"][0], color="#8c8c8c", lw=1.4, ls="-", label="Lung-RADS (post hoc)")
    off = np.linspace(-0.035, 0.035, len(ARMD))
    for i, (k, name, c, mk, ls) in enumerate(ARMD):
        v = np.array([Q[f"cf|{k}|{s}"][t] for s in SZ]); x = np.array(XD) * 10 ** off[i]
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, marker=mk, ls=ls, lw=1.0, ms=3.8,
                    mfc="white" if k == "last" else c, capsize=1.2, elinewidth=0.6, label=name)
    ax.set_xscale("log"); ax.set_xlim(80, 1700); ax.set_xticks(XD); ax.set_xticklabels(["100", "200", "400", "800", "all"], fontsize=6.5)
    ax.minorticks_off(); ax.set_xlabel("DLCS training patients"); ax.set_ylim(0.45, 0.85)
    ax.set_title(lab, loc="left", fontsize=8, fontweight="bold"); ax.grid(axis="y", lw=0.3, color="#ddd"); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Patient-level AUC (95% CI)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.14, 1, 1)); save(fig, 4)
# ---------- Fig 3: DLCS paired differences
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
SETS = ((axs[0], "vs_scratch", ARMD[1:], "a  vs scratch"), (axs[1], "vs_zeroshot", ARMD, "b  vs zero-shot model"), (axs[2], "vs_size", ARMD, "c  vs diameter"))
for ax, cmp_, arms, lab in SETS:
    for i, (k, name, c, mk, ls) in enumerate(arms):
        v = np.array([Q[f"cf|{k}|{s}"][cmp_]["all"] for s in SZ]); x = np.arange(5) + (i - (len(arms) - 1) / 2) * 0.2
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, marker=mk, ls="none", ms=3.8,
                    mfc="white" if k == "last" else c, capsize=1.5, elinewidth=0.7, label=name)
    ax.axhline(0, color="k", lw=0.7, ls="--"); ax.set_xticks(range(5)); ax.set_xticklabels(["100", "200", "400", "800", "all"], fontsize=6.5)
    ax.set_xlabel("DLCS training patients"); ax.set_title(lab, loc="left", fontsize=8, fontweight="bold"); ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.3, color="#ddd")
axs[0].set_ylabel("Paired AUC difference (95% CI)")
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, 5)
# ---------- Fig 4: secondary LUNA25 curves on held-out NLST and LIDC subset, annotated diameter
d = json.load(open(f"{H}/results/summary_a2.json")); p3 = json.load(open(f"{H}/results/posthoc_r3.json"))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, (t, sk, lab, yl) in zip(axs, (("nlst", "size_nodule", "a  Held-out NLST", (0.70, 1.0)), ("lidc", "size_lidc", "b  LIDC-protocol subset", (0.78, 1.0)))):
    z = d["zeroshot"][t]; ax.axhspan(z[1], z[2], color="#e6e6e6", zorder=0); ax.axhline(z[0], color="#444", lw=0.9, ls=(0, (1, 1.5)), label="Zero-shot LIDC (95% CI)")
    ax.axhline(p3[sk][0], color="k", lw=0.9, ls=(0, (6, 3)), label="Annotated diameter")
    if t == "lidc": ax.annotate(f"diameter {p3[sk][0]:.3f}\nzero-shot {z[0]:.3f}", (95, p3[sk][0]), xytext=(95, 0.80), fontsize=6.3, arrowprops=dict(arrowstyle="-", lw=0.5, color="#555"))
    off = np.linspace(-0.05, 0.05, len(ARMS))
    for i, (k, name, c, mk, ls) in enumerate(ARMS):
        v = np.array([d[f"{k}_{f}"][t] for f in FR]); x = np.array(NP) * 10 ** off[i]
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, marker=mk, ls=ls, lw=1.0, ms=4,
                    mfc="white" if k == "head" else c, capsize=1.2, elinewidth=0.6, label=name)
    ax.set_xscale("log"); ax.set_xlim(85, 2700); ax.set_xticks(NP); ax.set_xticklabels([str(n) for n in NP], fontsize=6.5)
    ax.minorticks_off(); ax.set_xlabel("LUNA25 training patients"); ax.set_ylim(*yl)
    ax.set_title(lab, loc="left", fontsize=8, fontweight="bold"); ax.grid(axis="y", lw=0.3, color="#ddd"); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Mean single-run AUC (95% CI)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, "S1")
# ---------- Fig 1 design
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
def box(x, y, w, h, txt, fc="white", fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec="k", lw=0.7))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.3)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k"))
box(0.5, 33, 27, 15, "Source: LIDC-IDRI\n733 patients, 2259 nodules\nRadiologist ratings (3 classes)\nPretrained 3D CNN\n(0.21 M parameters, 3 models)", fc="#f2f2f2")
box(0.5, 2, 27, 25, "Secondary: LUNA25 (NLST)\n2120 patients, 555 malignant\nNested subsets 106 to 2120\n(10 per size)\n\nTest: held-out NLST\n648 patients, 2617 nodules\nLIDC-protocol subset", fc="#f2f2f2")
box(35, 31.5, 29, 17.5, "Arms\nScratch (random initialization)\nLast-block fine-tuning\nFull fine-tuning\n(post hoc: head retraining, FMCIB\nand LUNA25-source fine-tuning,\nquarter-length schedule)")
box(35, 2, 29, 25, "References\nZero-shot LIDC model\n(no target training)\nModels trained on 2120 LUNA25\nAnnotated diameter\nLung-RADS (post hoc)\nFMCIB probe (post hoc)\n\nFixed epochs, last epoch used")
box(71.5, 33, 28, 15, "Primary: DLCS\n1613 patients, 144 with cancer\nNested subsets 100 to about 1290\n5-fold cross-fitting \u00d7 3 repeats\nPatient-level AUC", fc="#e8e8e8")
box(71.5, 2, 28, 25, "Comparisons (same patients)\nvs scratch\nvs zero-shot model\nvs diameter\n\nWithin diameter strata:\n<8, 8 to <15, \u226515 mm")
arr(28, 40.5, 34.6, 40.5); arr(28, 14.5, 34.6, 36); arr(64.4, 40.5, 71.1, 40.5); arr(64.4, 14.5, 71.1, 14.5); arr(85.5, 32.6, 85.5, 27.4)
save(fig, 1)
print("ok")
