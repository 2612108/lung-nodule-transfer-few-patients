"""Bài 9 Amendment A4: FMCIB end-to-end fine-tuning (LP-FT) on the DLCS learning-curve design.
usage: python src/train_dlcs_fmcib.py SIZE REPEAT FOLD      (SIZE in 100|200|400|800|all)
Same folds/subsets as train_dlcs.py. Head initialised from the protocol FMCIB probe fitted on frozen features of the
training subset; all layers then trained (A4). Writes results/dlcs_runs/fmcibft_{size}_{r}_{f}.npz, appends logs/dlcs_runs.jsonl."""
import os, sys, json, time, glob
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/paper_fm"))
_src = open(f"{H}/src/train_dlcs.py").read().split("def main")[0].replace("import train_tl as T", "").replace("R = T.R; dev = T.dev; H = T.H", "")
G = {"__file__": f"{H}/src/train_dlcs.py"}; exec(_src, G)
ids, pid, y, subset = G["ids"], G["pid"], G["y"], G["subset"]
dev = "cuda"
def main(size, r, f, bs=16):
    seed = 5 * r + f; torch.manual_seed(seed); np.random.seed(seed)
    tr, te, npat = subset(size, r, f)
    X = np.concatenate([np.load(x, mmap_mode="r") for x in sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_fmcib.npy")))])
    assert len(X) == len(ids)
    z = np.load(os.path.expanduser("~/paper8/data/dlcs_fmcib_feats.npz"), allow_pickle=True)
    FD = pd.DataFrame(z["feats"], index=z["nodule_id"]).reindex(ids.nodule_id).values
    pr = make_pipeline(StandardScaler(), LogisticRegression(C=3e-4, max_iter=3000, class_weight="balanced")).fit(FD[tr], y[tr])
    sc, lr_ = pr[0], pr[1]; w = lr_.coef_[0] / sc.scale_; b = lr_.intercept_[0] - (w * sc.mean_).sum()
    from ft_stage import load
    m, _, _, d = load("fmcib"); head = torch.nn.Linear(d, 2)
    with torch.no_grad():
        head.weight.zero_(); head.bias.zero_(); head.weight[1] = torch.tensor(w, dtype=torch.float32); head.bias[1] = float(b)
    m.to(dev); head.to(dev)
    def prep(idx, aug):
        xb = torch.from_numpy(np.asarray(X[idx], np.float32).transpose(0, 3, 2, 1).copy())[:, None].to(dev)
        if aug:
            for ax in (2, 3, 4):
                if np.random.rand() < 0.5: xb = xb.flip(ax)
            k = np.random.randint(4)
            if k: xb = torch.rot90(xb, k, (2, 3))
        return xb
    E = int(round(10 * np.sqrt(2120 / npat)))
    cnt = np.bincount(y[tr], minlength=2); wt = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW([dict(params=m.parameters(), lr=1e-5), dict(params=head.parameters(), lr=1e-4)], weight_decay=1e-3)
    steps = E * (len(tr) // bs); warm = max(1, len(tr) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda"); yt = torch.tensor(y, device=dev); t0 = time.time(); nan = False
    for ep in range(E):
        m.train(); head.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm) - bs + 1, bs):
            bidx = np.sort(perm[i:i + bs])
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(head(m(prep(bidx, True)).float()), yt[bidx], weight=wt)
            if not torch.isfinite(loss): nan = True; break
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if nan: break
    m.eval(); head.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(torch.softmax(head(m(prep(np.arange(i, min(i + 32, len(X))), False)).float()), 1)[:, 1].cpu().numpy())
    s = np.concatenate(out)
    os.makedirs(f"{H}/results/dlcs_runs", exist_ok=True)
    np.savez(f"{H}/results/dlcs_runs/fmcibft_{size}_{r}_{f}.npz", dlcs=s, test=te, train=tr)
    from sklearn.metrics import roc_auc_score
    sp = pd.Series(s[te]).groupby(pid[te]).max(); yp = pd.Series(y[te]).groupby(pid[te]).max()
    rec = dict(arm="fmcibft", size=size, repeat=r, fold=f, n_patients=int(npat), n_nodules=int(len(tr)), n_pos=int(cnt[1]), epochs=E,
               fold_patient_auc=float(roc_auc_score(yp, sp)), nan=nan, time_s=round(time.time() - t0))
    open(f"{H}/logs/dlcs_runs.jsonl", "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
if __name__ == "__main__":
    a = sys.argv; main(a[1], int(a[2]), int(a[3]))
