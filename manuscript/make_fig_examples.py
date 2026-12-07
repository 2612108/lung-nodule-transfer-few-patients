"""Bài 9: example LIDC-IDRI nodules (CC BY 3.0) by mean radiologist rating and diameter: central axial slice of the
64-mm preprocessed patch with the 32-mm network input marked. Writes figs/Fig2.{png,tif,eps}. No DLCS images."""
import os, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(os.path.expanduser("~/.local/lo/root/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf")): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
H = os.path.dirname(os.path.abspath(__file__)); O = f"{H}/figs"
m = np.load(os.path.expanduser("~/paper_pathology/exp/lidc_meta.npz"), allow_pickle=True)
P = os.path.expanduser("~/lung-nodule-ai-8001/backend/cache/processed_patches")  # read-only cache
SEL = [[103, 423, 4588], [181, 30, 661], [2374, 92, 2]]  # rows: benign, indeterminate, malignant; cols: small, medium, large
ROW = ["Benign (mean rating <2.5)", "Indeterminate (2.5 to <3.5)", "Malignant (≥3.5)"]
ia = {int(a): i for i, a in enumerate(m["ann"])}
fig, axs = plt.subplots(3, 3, figsize=(5.2, 5.6))
for r in range(3):
    for c in range(3):
        a = SEL[r][c]; i = ia[a]; x = np.load(f"{P}/{a}.npz")["patch"]; ax = axs[r, c]
        ax.imshow(x[32], cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        ax.add_patch(plt.Rectangle((15.5, 15.5), 32, 32, fill=False, ec="white", lw=0.9, ls=(0, (3, 2))))
        ax.text(2, 61, f"{m['diam'][i]:.0f} mm, rating {m['mal'][i]:.2f}", color="white", fontsize=6.8, va="bottom",
                bbox=dict(fc="black", ec="none", alpha=0.6, pad=1.2))
        ax.set_xticks([]); ax.set_yticks([])
        if c == 0: ax.set_ylabel(ROW[r], fontsize=7.5)
        if r == 0: ax.set_title(["Small", "Medium", "Large"][c], fontsize=8, fontweight="bold")
for k, ax in enumerate(axs.flat): ax.text(-0.02, 1.02, "abcdefghi"[k], transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")
plt.tight_layout(pad=0.4, w_pad=0.3, h_pad=0.6)
for ext, kw in (("tif", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"})), ("eps", {}), ("png", dict(dpi=200))):
    fig.savefig(f"{O}/Fig2.{ext}", bbox_inches="tight", **kw)
print("ok")
