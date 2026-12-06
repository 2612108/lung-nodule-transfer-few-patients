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
# ---------- Fig 2
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, t, lab in ((axs[0], "nlst", "a  Held-out NLST (nodule level)"), (axs[1], "dlcs", "b  External DLCS (patient level)")):
    off = np.linspace(-0.045, 0.045, len(ARMS) + len(REFS))
    for i, (k, name, c, mk, ls) in enumerate(ARMS + REFS):
        v = np.array([d[f"{k}_{f}"][t] for f in FR]); x = np.array(NP) * 10 ** off[i]
        ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, marker=mk, ls=ls, lw=1.1, ms=4.5,
                    mfc="white" if k in ("head", "fmcib") else c, capsize=1.5, elinewidth=0.6, label=name)
    z = d["zeroshot_0"][t]; ax.axhline(z[0], color="#555", lw=0.9, ls=(0, (1, 2)), label="Zero-shot LIDC")
    s = d["size_1.0"][t]; ax.axhline(s[0], color="#999", lw=0.9, ls=(0, (6, 3)), label="Size only")
    ax.set_xscale("log"); ax.set_xlim(85, 2700); ax.set_xticks(NP); ax.set_xticklabels([f"{n}\n({int(f*100)}%)" for n, f in zip(NP, FR)])
    ax.minorticks_off(); ax.set_xlabel("LUNA25 training patients (fraction)"); ax.set_ylabel("AUC (95% CI)")
    ax.set_title(lab, loc="left", fontsize=8.5, fontweight="bold"); ax.grid(axis="y", lw=0.3, color="#ddd")
    ax.set_ylim((0.68, 0.96) if t == "nlst" else (0.62, 0.86)); ax.spines[["top", "right"]].set_visible(False)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.11, 1, 1)); save(fig, 2)
# ---------- Fig 3
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
ax = axs[0]
for i, (k, name, c, mk, ls) in enumerate(ARMS[1:]):
    v = np.array([d[f"{k}_{f}"]["diff_vs_scratch_nlst"] for f in FR]); x = np.arange(5) + (i - 1) * 0.22
    ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=c, marker=mk, ls="none", ms=4.5,
                mfc="white" if k == "head" else c, capsize=2, elinewidth=0.8, label=name)
ax.axhline(0, color="k", lw=0.6); ax.axhspan(-0.02, 0.02, color="#eee", zorder=0)
ax.set_xticks(range(5)); ax.set_xticklabels([f"{n}" for n in NP]); ax.set_xlabel("LUNA25 training patients")
ax.set_ylabel("AUC difference vs scratch (95% CI)"); ax.set_title("a  Held-out NLST", loc="left", fontsize=8.5, fontweight="bold")
ax.legend(fontsize=6.5, frameon=False, loc="upper right"); ax.spines[["top", "right"]].set_visible(False)
ax = axs[1]
for i, (k, name, c, mk, ls) in enumerate(ARMS + REFS):
    sd = [np.std(d[f"{k}_{f}"]["nlst_seed_aucs"], ddof=1) for f in FR]
    ax.plot(NP, sd, color=c, marker=mk, ls=ls, lw=1.1, ms=4.5, mfc="white" if k in ("head", "fmcib") else c, label=name)
ax.set_xscale("log"); ax.set_xticks(NP); ax.set_xticklabels(NP); ax.minorticks_off()
ax.set_xlabel("LUNA25 training patients"); ax.set_ylabel("SD of single-run AUC across 3 seeds")
ax.set_title("b  Run-to-run variability (held-out NLST)", loc="left", fontsize=8.5, fontweight="bold")
ax.legend(fontsize=6.5, frameon=False); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", lw=0.3, color="#ddd")
fig.tight_layout(); save(fig, 3)
# ---------- Fig 1 design
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
def box(x, y, w, h, txt, fc="white", fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec="k", lw=0.7))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.3)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k"))
box(0.5, 33, 27, 15, "Source data: LIDC-IDRI\n733 patients, 2259 nodules\nRadiologist ratings (3 classes)\nPretrained 3D CNN\n(0.21 M parameters, 3 seeds)", fc="#f2f2f2")
box(0.5, 2, 27, 25, "Target data: LUNA25\n2120 patients, 6163 nodules\n555 malignant (NLST outcome)\n\nNested random patient subsets:\n5, 10, 25, 50, 100%\n(106 to 2120 patients)\n3 seeds per fraction", fc="#f2f2f2")
box(35, 33, 29, 15, "Transfer arms (LIDC weights)\nHead retraining\nLast-block fine-tuning\nFull fine-tuning")
box(35, 2, 29, 25, "Comparators\nScratch (random initialization)\nZero-shot LIDC model\n(no target training)\nFMCIB features + logistic probe\nSize-only logistic model\n\nFixed epochs, last epoch used")
box(71.5, 33, 28, 15, "Held-out NLST (primary)\n648 patients not in LUNA25\n2617 nodules, 745 malignant\nNodule-level AUC", fc="#e8e8e8")
box(71.5, 2, 28, 25, "External DLCS (secondary)\nDuke Lung Cancer Screening\n1613 patients, 144 with cancer\nPatient-level AUC\n(maximum nodule score)\n\nNo test data used for any\ntraining or design choice")
arr(28, 40.5, 34.6, 40.5); arr(28, 18, 34.6, 36); arr(28, 14.5, 34.6, 14.5)
arr(64.4, 40.5, 71.1, 40.5); arr(64.4, 14.5, 71.1, 14.5); arr(64.4, 36, 71.1, 18); arr(64.4, 18, 71.1, 36)
save(fig, 1)
print("ok")
