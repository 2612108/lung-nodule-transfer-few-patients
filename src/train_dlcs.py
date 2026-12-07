"""Bài 9 Amendment A3: within-DLCS learning curve. One run = arm x size x repeat r x fold f.
usage: python src/train_dlcs.py ARM SIZE REPEAT FOLD   (ARM in scratch|last|full; SIZE in 100|200|400|800|all)
Trains on a nested patient subset of the training pool (other 4 folds), scores ALL DLCS nodules; analysis uses only the
held-out fold. Writes results/dlcs_runs/{arm}_{size}_{r}_{f}.npz and appends logs/dlcs_runs.jsonl.
DLCS data stay local (CC BY-NC-ND); nothing from here goes to git except aggregate results."""
import os, sys, json, time, glob
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_tl as T
R = T.R; dev = T.dev; H = T.H
A = pd.read_csv("/media/smart/USB_SSD/duke/DLCSD24_Annotations.csv")
ids = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_ids.csv")))], ignore_index=True)
ids = ids.merge(A[["nodule_id", "Malignant_lbl"]], on="nodule_id", how="left", validate="one_to_one")
assert ids.Malignant_lbl.notna().all() and len(ids) == 2487
y = ids.Malignant_lbl.values.astype(int); pid = ids["patient-id"].values
pats = np.array(sorted(set(pid))); ypat = pd.Series(y).groupby(pid).max().reindex(pats).values
def folds(r):
    rs = np.random.RandomState(3000 + r); f = np.zeros(len(pats), int)
    for c in (0, 1):
        ii = rs.permutation(np.where(ypat == c)[0]); f[ii] = np.arange(len(ii)) % 5
    return dict(zip(pats, f))
def subset(size, r, f):
    fa = folds(r); pool = np.array([p for p in pats if fa[p] != f]); test = np.array([p for p in pats if fa[p] == f])
    order = np.random.RandomState(4000 + 10 * r + f).permutation(pool)
    keep = order if size == "all" else order[:int(size)]
    return np.where(np.isin(pid, keep))[0], np.where(np.isin(pid, test))[0], len(keep)
def main(arm, size, r, f, bs=32):
    seed = 5 * r + f; torch.manual_seed(seed); np.random.seed(seed)
    tr, te, npat = subset(size, r, f)
    X = np.concatenate([np.load(x, mmap_mode="r") for x in sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_cnn.npy")))])
    assert len(X) == len(ids)
    Xt = torch.tensor(np.asarray(X[tr]), device=dev); yt = torch.tensor(y[tr], device=dev)
    E = int(round((15 if arm in ("lastS", "fullS", "scratchS") else 60) * np.sqrt(2120 / npat)))  # A5 short schedule = 1/4 epochs
    m, fwd, groups = T.model_for(arm, seed)
    cnt = np.bincount(y[tr], minlength=2); w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(groups, weight_decay=1e-3); warm = 5
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, E - warm))))
    t0 = time.time()
    for ep in range(E):
        m.train(); perm = np.random.permutation(len(tr))
        if arm in ("head", "headR"): m.eval()  # frozen trunk keeps BN statistics (as in train_tl.py)
        for i in range(0, len(perm) - bs + 1, bs):
            b = torch.tensor(perm[i:i + bs], device=dev)
            loss = F.cross_entropy(fwd(m, R.augment(R.crop(Xt[b].float().unsqueeze(1), 32, True))), yt[b], weight=w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
    s = T.score(m, fwd, X)
    os.makedirs(f"{H}/results/dlcs_runs", exist_ok=True)
    np.savez(f"{H}/results/dlcs_runs/{arm}_{size}_{r}_{f}.npz", dlcs=s, test=te, train=tr)
    from sklearn.metrics import roc_auc_score
    sp = pd.Series(s[te]).groupby(pid[te]).max(); yp = pd.Series(y[te]).groupby(pid[te]).max()
    rec = dict(arm=arm, size=size, repeat=r, fold=f, n_patients=int(npat), n_nodules=int(len(tr)), n_pos=int(cnt[1]), epochs=E,
               fold_patient_auc=float(roc_auc_score(yp, sp)), time_s=round(time.time() - t0))
    open(f"{H}/logs/dlcs_runs.jsonl", "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
if __name__ == "__main__":
    a = sys.argv; main(a[1], a[2], int(a[3]), int(a[4]))
