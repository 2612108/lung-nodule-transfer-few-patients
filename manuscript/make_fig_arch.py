"""Bài 9: (a) compact 3D CNN, (b) which parts each arm trains, (c) cross-fitting learning-curve procedure.
Writes figs/Fig3_arch.{png,tif,eps}. Grayscale; hatch/fill encode trained vs frozen."""
import os, glob, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib import font_manager as fm
for f in glob.glob(os.path.expanduser("~/.local/lo/root/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf")): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5})
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
fig = plt.figure(figsize=(7.2, 6.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 92); ax.axis("off")
def box(x, y, w, h, t, fc="white", fs=6.6, hatch=None, lw=0.7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.6", fc=fc, ec="k", lw=lw, hatch=hatch))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.25, fontweight="bold" if bold else "normal")
def arr(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="k"))
# (a) network
ax.text(1, 89.5, "a", fontsize=9, fontweight="bold"); ax.text(4, 89.5, "Compact 3D CNN (0.21 M parameters); input 32 × 32 × 32 mm, 1-mm voxels", fontsize=7.5)
B = [("Input\n32³", 0), ("Conv 3³, 16\nBN, ReLU\nmax pool → 16³", 1), ("Residual block\n32 ch\nmax pool → 8³", 2), ("Residual block\n64 ch\nmax pool → 4³", 3),
     ("Global avg\npool, 64", 4), ("FC 64→32\ndropout 0.4", 5), ("3-class head\n(LIDC rating)", 6), ("Binary layer\n3→2 (A1 init.)", 7)]
X0, W, G = 1.5, 10.6, 1.65
for t, i in B:
    x = X0 + i * (W + G); box(x, 74, W, 11, t)
    if i: arr(x - G + 0.05, 79.5, x - 0.15, 79.5)
grp = [("early layers", 1, 2), ("last block", 3, 3), ("fully connected layers", 5, 7)]
for t, a, b in grp:
    xa = X0 + a * (W + G); xb = X0 + b * (W + G) + W
    ax.plot([xa, xa, xb, xb], [72.8, 72, 72, 72.8], color="k", lw=0.6); ax.text((xa + xb) / 2, 70.3, t, ha="center", fontsize=6.5, style="italic")
# (b) arms matrix
ax.text(1, 64.5, "b", fontsize=9, fontweight="bold"); ax.text(4, 64.5, "Training arms (rows) and network parts (columns)", fontsize=7.5)
cols = ["Early layers", "Last block", "Fully connected", "Start weights", "DLCS runs"]
rows = [("Scratch", ["R", "R", "R"], "random", "75"), ("Head retraining*", ["F", "F", "T"], "LIDC", "75"),
        ("Last-block fine-tuning", ["F", "T", "T"], "LIDC", "75"), ("Full fine-tuning", ["T", "T", "T"], "LIDC", "75"),
        ("Full, from LUNA25 model*", ["T", "T", "T"], "LUNA25", "75"), ("Short schedule (¼ epochs)*", ["F/T", "T", "T"], "LIDC", "90")]
cx = [32, 45, 58, 72, 85]; y0 = 60
for j, c in enumerate(cols): ax.text(cx[j], y0, c, ha="center", fontsize=6.8, fontweight="bold")
for i, (nm, cells, sw, n) in enumerate(rows):
    y = y0 - 4.4 * (i + 1); ax.text(3, y, nm, va="center", fontsize=6.8)
    for j, v in enumerate(cells):
        fc, ht, lab = {"T": ("#bdbdbd", None, "trained"), "F": ("white", None, "frozen"), "R": ("white", "////", "trained"), "F/T": ("#e6e6e6", None, "as last/full")}[v]
        ax.add_patch(Rectangle((cx[j] - 5.6, y - 1.7), 11.2, 3.4, fc=fc, ec="k", lw=0.5, hatch=ht))
        ax.text(cx[j], y, lab, ha="center", va="center", fontsize=6.3, bbox=dict(fc="white", ec="none", pad=0.4) if ht else None)
    ax.text(cx[3], y, sw, ha="center", va="center", fontsize=6.5); ax.text(cx[4], y, n, ha="center", va="center", fontsize=6.5)
ax.text(3, y0 - 4.4 * 7 + 0.2, "Gray: trained from pretrained weights; hatched: trained from random initialization; white: frozen. *Post hoc.\n"
        "FMCIB (ResNet-50, 184 M parameters) was used frozen with a logistic probe and fine-tuned end to end (post hoc).", fontsize=6.1, va="center")
# (c) procedure
ax.text(1, 24.5, "c", fontsize=9, fontweight="bold"); ax.text(4, 24.5, "Cross-fitted learning curve on DLCS (whole procedure repeated three times with new folds)", fontsize=7.5)
C = ["DLCS\n1613 patients\n144 with cancer", "5 folds,\nstratified by\ncancer status", "For each fold k = 1…5:\ntraining pool =\nother 4 folds",
     "Random order;\nnested subsets\n100, 200, 400,\n800, all", "Train each arm;\nE = round(60√(2120/n));\nlast epoch used", "Score fold k;\npatient score =\nmax nodule score"]
W3, G3 = 14.2, 2.4
for i, t in enumerate(C):
    x = 1 + i * (W3 + G3); box(x, 9.5, W3, 11.5, t, fc="#f2f2f2" if i == 0 else "white", fs=6.4)
    if i: arr(x - G3 + 0.15, 15.25, x - 0.2, 15.25)
x6 = 1 + 5 * (W3 + G3)
box(x6 - 18, 0.8, W3 + 18, 5.6, "Pool the 5 held-out folds → patient AUC;\nmean over 3 repeats; paired patient bootstrap", fs=6.3)
arr(x6 + W3 / 2, 9.3, x6 + W3 / 2, 6.6)
for ext, kw in (("tif", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"})), ("eps", {}), ("png", dict(dpi=200))):
    fig.savefig(f"{O}/Fig3.{ext}", bbox_inches="tight", **kw)
print("ok")
