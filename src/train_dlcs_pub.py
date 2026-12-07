"""Bài 9 Amendment A6: official LUNA25 3D baseline (I3D) on the DLCS learning-curve design.
usage: python src/train_dlcs_pub.py zs            -> results/dlcs_runs/pubzs.npz (released model, unchanged)
       python src/train_dlcs_pub.py SIZE REPEAT FOLD -> results/dlcs_runs/pubft_{size}_{r}_{f}.npz (full fine-tuning, A6 settings)"""
import os, sys, json, time, glob
import numpy as np, pandas as pd, torch, torch.nn.functional as F
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{H}/src")
import pubbase_common as P
_src = open(f"{H}/src/train_dlcs.py").read().split("def main")[0].replace("import train_tl as T", "").replace("R = T.R; dev = T.dev; H = T.H", "")
G = {"__file__": f"{H}/src/train_dlcs.py"}; exec(_src, G)
ids, pid, y, subset = G["ids"], G["pid"], G["y"], G["subset"]
X = np.concatenate([np.load(x, mmap_mode="r") for x in sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_cnn.npy")))]); assert len(X) == len(ids)
os.makedirs(f"{H}/results/dlcs_runs", exist_ok=True)
def score(m):
    with torch.autocast("cuda", dtype=torch.float16): return P.score_derived(m, X)
def main(size, r, f, bs=32):
    seed = 5 * r + f; torch.manual_seed(seed); np.random.seed(seed)
    tr, te, npat = subset(size, r, f); m = P.load_model()
    E = int(round(10 * np.sqrt(2120 / npat)))
    opt = torch.optim.Adam(m.parameters(), lr=1e-4, weight_decay=5e-4); scaler = torch.amp.GradScaler("cuda")
    yt = torch.tensor(y, dtype=torch.float32, device=P.DEV); t0 = time.time(); nan = False
    for ep in range(E):
        m.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm) - bs + 1, bs):
            b = np.sort(perm[i:i + bs]); xb = P.derive(torch.tensor(np.asarray(X[b]), device=P.DEV))
            for ax in (2, 3, 4):
                if np.random.rand() < 0.5: xb = xb.flip(ax)
            k = np.random.randint(4)
            if k: xb = torch.rot90(xb, k, (3, 4))
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.binary_cross_entropy_with_logits(m(xb).float().reshape(-1), yt[b])
            if not torch.isfinite(loss): nan = True; break
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if nan: break
    s = score(m)
    np.savez(f"{H}/results/dlcs_runs/pubft_{size}_{r}_{f}.npz", dlcs=s, test=te, train=tr)
    from sklearn.metrics import roc_auc_score
    sp = pd.Series(s[te]).groupby(pid[te]).max(); yp = pd.Series(y[te]).groupby(pid[te]).max()
    cnt = np.bincount(y[tr], minlength=2)
    rec = dict(arm="pubft", size=size, repeat=r, fold=f, n_patients=int(npat), n_nodules=int(len(tr)), n_pos=int(cnt[1]), epochs=E,
               fold_patient_auc=float(roc_auc_score(yp, sp)), nan=nan, time_s=round(time.time() - t0))
    open(f"{H}/logs/dlcs_runs.jsonl", "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
if __name__ == "__main__":
    a = sys.argv
    if a[1] == "zs":
        s = score(P.load_model()); np.savez(f"{H}/results/dlcs_runs/pubzs.npz", dlcs=s)
        from sklearn.metrics import roc_auc_score
        sp = pd.Series(s).groupby(pid).max(); yp = pd.Series(y).groupby(pid).max(); print("pubzs patient AUC", roc_auc_score(yp, sp))
    else: main(a[1], int(a[2]), int(a[3]))
