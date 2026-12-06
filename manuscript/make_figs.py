"""Bài 9 figures (BMEL): Fig1 design, Fig2 AUC vs target patients (a NLST, b DLCS), Fig3 (a) paired difference vs scratch,
(b) seed-to-seed SD. Distinct marker shapes + line styles for B/W reading; Arial; 600 dpi TIFF + EPS + PNG."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6})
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
# ---------- Fig 2 (A2: mean single-run AUC, zero-shot band)
d = json.load(open(f"{H}/results/summary_a2.json"))
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
PAN = (("nlst", "a  Held-out NLST", (0.70, 0.96)), ("lidc", "b  LIDC-protocol subset", (0.78, 1.0)), ("dlcs", "c  External DLCS", (0.64, 0.84)))
for ax, (t, lab, yl) in zip(axs, PAN):
    z = d["zeroshot"][t]; ax.axhspan(z[1], z[2], color="#e6e6e6", zorder=0); ax.axhline(z[0], color="#444", lw=0.9, ls=(0, (1, 1.5)), label="Zero-shot LIDC (95% CI)")
    s_ = d["size_1.0"][t]; ax.axhline(s_[0], color="#999", lw=0.9, ls=(0, (6, 3)), label="Size only")
    off = np.linspace(-0.05, 0.05, len(ARMS) + len(REFS))
    for i, (k, name, c, mk, ls) in enumerate(ARMS + REFS):
        v = np.array([d[f"{k}_{f}"][t] for f in FR]); x = np.array(NP) * 10 ** off[i]
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, marker=mk, ls=ls, lw=1.0, ms=4,
                    mfc="white" if k in ("head", "fmcib") else c, capsize=1.2, elinewidth=0.6, label=name)
    ax.set_xscale("log"); ax.set_xlim(85, 2700); ax.set_xticks(NP); ax.set_xticklabels([str(n) for n in NP], fontsize=6.5)
    ax.minorticks_off(); ax.set_xlabel("LUNA25 training patients"); ax.set_ylim(*yl)
    ax.set_title(lab, loc="left", fontsize=8, fontweight="bold"); ax.grid(axis="y", lw=0.3, color="#ddd"); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Mean single-run AUC (95% CI)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.12, 1, 1)); save(fig, 2)
# ---------- Fig 3 paired differences
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=False)
SETS = ((axs[0], "vs_scratch", "nlst", ARMS[1:], "a  vs scratch, held-out NLST"), (axs[1], "vs_zeroshot", "nlst", ARMS, "b  vs zero-shot, held-out NLST"),
        (axs[2], "vs_zeroshot", "dlcs", ARMS, "c  vs zero-shot, external DLCS"))
for ax, cmp_, t, arms, lab in SETS:
    for i, (k, name, c, mk, ls) in enumerate(arms):
        v = np.array([d[f"{k}_{f}"][cmp_][t] for f in FR]); x = np.arange(5) + (i - (len(arms) - 1) / 2) * 0.17
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, marker=mk, ls="none", ms=3.8,
                    mfc="white" if k == "head" else c, capsize=1.5, elinewidth=0.7, label=name)
    ax.axhline(0, color="k", lw=0.7, ls="--"); ax.set_xticks(range(5)); ax.set_xticklabels([str(n) for n in NP], fontsize=6.5)
    ax.set_xlabel("LUNA25 training patients"); ax.set_title(lab, loc="left", fontsize=8, fontweight="bold"); ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.3, color="#ddd")
axs[0].set_ylabel("Paired AUC difference (95% CI)")
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, 3)
# ---------- Fig 4 single runs at 106 and 212
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
A4 = [("scratch", "Scratch", "k", "o"), ("head", "Head\n(A1)", "#0072B2", "s"), ("headR", "Head\n(random)", "#0072B2", "s"),
      ("last", "Last block\n(A1)", "#D55E00", "^"), ("lastR", "Last block\n(random)", "#D55E00", "^"),
      ("full", "Full\n(A1)", "#009E73", "D"), ("fullR", "Full\n(random)", "#009E73", "D")]
rs = np.random.RandomState(0)
for ax, f, lab in ((axs[0], "0.05", "a  106 patients"), (axs[1], "0.1", "b  212 patients")):
    for i, (k, name, c, mk) in enumerate(A4):
        y = np.array(d[f"{k}_{f}"]["nlst_runs"]); x = i + rs.uniform(-0.15, 0.15, len(y))
        ax.scatter(x, y, marker=mk, s=16, facecolors="white" if k.endswith("R") else c, edgecolors=c, linewidths=0.8, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [y.mean()] * 2, color="k", lw=1.2, zorder=4)
    ax.axhline(d["zeroshot"]["nlst"][0], color="#444", lw=0.9, ls="--")
    ax.set_xticks(range(len(A4))); ax.set_xticklabels([a[1] for a in A4], fontsize=6.3); ax.set_xlim(-0.6, len(A4) - 0.4)
    ax.set_title(lab, loc="left", fontsize=8, fontweight="bold"); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", lw=0.3, color="#ddd")
axs[0].set_ylabel("Single-run AUC, held-out NLST"); axs[0].set_ylim(0.35, 0.95)
fig.tight_layout(); save(fig, 4)
# ---------- Fig 1 design
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
def box(x, y, w, h, txt, fc="white", fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec="k", lw=0.7))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.3)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k"))
box(0.5, 33, 27, 15, "Source data: LIDC-IDRI\n733 patients, 2259 nodules\nRadiologist ratings (3 classes)\nPretrained 3D CNN\n(0.21 M parameters, 3 models)", fc="#f2f2f2")
box(0.5, 2, 27, 25, "Target data: LUNA25\n2120 patients, 6163 nodules\n555 malignant (NLST outcome)\n\nNested random patient subsets:\n5, 10, 25, 50, 100%\n(106 to 2120 patients)\n10 subsets per size", fc="#f2f2f2")
box(35, 33, 29, 15, "Transfer arms (LIDC weights)\nHead retraining\nLast-block fine-tuning\nFull fine-tuning")
box(35, 2, 29, 25, "Comparators\nScratch (random initialization)\nZero-shot LIDC model (co-primary)\n(no target training)\nFMCIB features + logistic probe\nSize-only logistic model\n\nFixed epochs, last epoch used")
box(71.5, 33, 28, 15, "Held-out NLST (primary)\n648 patients not in LUNA25\n2617 nodules, 745 malignant\nLIDC-protocol subset:\n356 patients, 66 malignant", fc="#e8e8e8")
box(71.5, 2, 28, 25, "External DLCS (exploratory)\nDuke Lung Cancer Screening\n1613 patients, 144 with cancer\nPatient-level AUC\n(maximum nodule score)")
arr(28, 40.5, 34.6, 40.5); arr(28, 18, 34.6, 36); arr(28, 14.5, 34.6, 14.5)
arr(64.4, 40.5, 71.1, 40.5); arr(64.4, 14.5, 71.1, 14.5); ax.text(67.75, 29.5, "all models,\nall test sets", ha="center", va="center", fontsize=5.8, style="italic")
save(fig, 1)
print("ok")
