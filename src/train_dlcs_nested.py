"""Bài 9 Amendment A8.1: nested, training-only choice of the epoch constant c in {15, 30, 60}.
usage: python src/train_dlcs_nested.py ARM SIZE REPEAT FOLD   (ARM in scratch|last|full)
Inner 3-fold CV by patient inside the training subset (stratified, RandomState(7000 + 10r + f)); pooled inner patient AUC
selects c (ties: larger c). Final model retrained on the whole subset with E = round(c*sqrt(2120/n)); an identical existing
run is reused (c = 60: standard run; c = 15: {arm}S at 100-400). Writes results/dlcs_runs/{arm}N_{size}_{r}_{f}.npz and
appends logs/nested.jsonl. DLCS data stay local."""
import os, sys, json, time, glob, shutil
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_dlcs as D
T = D.T; R = D.R; dev = D.dev; H = D.H; y = D.y; pid = D.pid
from sklearn.metrics import roc_auc_score
CS = (15, 30, 60)
def train_score(arm, idx_tr, E, seed, X, idx_score, bs=32):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.tensor(np.asarray(X[idx_tr]), device=dev); yt = torch.tensor(y[idx_tr], device=dev)
    m, fwd, groups = T.model_for(arm, seed)
    cnt = np.bincount(y[idx_tr], minlength=2); w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(groups, weight_decay=1e-3); warm = 5
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, E - warm))))
    for ep in range(E):
        m.train(); perm = np.random.permutation(len(idx_tr))
        for i in range(0, len(perm) - bs + 1, bs):
            b = torch.tensor(perm[i:i + bs], device=dev)
            loss = F.cross_entropy(fwd(m, R.augment(R.crop(Xt[b].float().unsqueeze(1), 32, True))), yt[b], weight=w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
    return T.score(m, fwd, X[idx_score] if idx_score is not None else X)
def main(arm, size, r, f):
    assert arm in ("scratch", "last", "full")
    out = f"{H}/results/dlcs_runs/{arm}N_{size}_{r}_{f}.npz"
    if os.path.exists(out): return
    seed = 5 * r + f; tr, te, npat = D.subset(size, r, f); t0 = time.time()
    X = np.concatenate([np.load(x, mmap_mode="r") for x in sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_cnn.npy")))])
    sp = np.array(sorted(set(pid[tr]))); yps = pd.Series(y[tr]).groupby(pid[tr]).max().reindex(sp).values
    rs = np.random.RandomState(7000 + 10 * r + f); inner = np.zeros(len(sp), int)
    for c in (0, 1):
        ii = rs.permutation(np.where(yps == c)[0]); inner[ii] = np.arange(len(ii)) % 3
    ip = dict(zip(sp, inner)); fi = np.array([ip[p] for p in pid[tr]])
    inner_auc = {}
    for c in CS:
        sc = np.full(len(tr), np.nan)
        for k in range(3):
            a_tr = tr[fi != k]; a_te = tr[fi == k]; n_in = len(set(pid[a_tr]))
            E = int(round(c * np.sqrt(2120 / n_in)))
            sc[fi == k] = train_score(arm, a_tr, E, seed, X, a_te)
        s_p = pd.Series(sc).groupby(pid[tr]).max(); y_p = pd.Series(y[tr]).groupby(pid[tr]).max()
        inner_auc[c] = float(roc_auc_score(y_p, s_p))
    best = max(CS, key=lambda c: (round(inner_auc[c], 6), c))
    E = int(round(best * np.sqrt(2120 / npat)))
    reuse = None
    if best == 60: reuse = f"{H}/results/dlcs_runs/{arm}_{size}_{r}_{f}.npz"
    elif best == 15 and size in ("100", "200", "400"): reuse = f"{H}/results/dlcs_runs/{arm}S_{size}_{r}_{f}.npz"
    if reuse and os.path.exists(reuse):
        z = np.load(reuse); s = z["dlcs"]; assert np.array_equal(z["test"], te)
    else:
        reuse = None; s = train_score(arm, tr, E, seed, X, None)
    np.savez(out, dlcs=s, test=te, train=tr)
    spt = pd.Series(s[te]).groupby(pid[te]).max(); ypt = pd.Series(y[te]).groupby(pid[te]).max()
    rec = dict(arm=arm + "N", size=size, repeat=r, fold=f, n_patients=int(npat), inner_auc=inner_auc, chosen_c=best, epochs=E,
               reused=os.path.basename(reuse) if reuse else None, fold_patient_auc=float(roc_auc_score(ypt, spt)), time_s=round(time.time() - t0))
    open(f"{H}/logs/nested.jsonl", "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
if __name__ == "__main__":
    a = sys.argv; main(a[1], a[2], int(a[3]), int(a[4]))
