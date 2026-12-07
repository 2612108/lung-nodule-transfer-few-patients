"""Bài 9 (Protocol_v1): train one arm x fraction x seed on LUNA25 subsets; score held-out NLST and DLCS nodules.
usage: python src/train_tl.py ARM FRACTION SEED   (ARM in scratch|head|last|full)
Writes results/runs/{arm}_{frac}_{seed}.npz (nlst, dlcs nodule scores) and appends logs/runs.jsonl."""
import os, sys, json, time, glob
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.expanduser("~/paper_rating3_mbec/exp")); import run_exps as R
EXP = os.path.expanduser("~/paper_pathology/exp"); FM = os.path.expanduser("~/paper_fm/feats"); dev = R.dev
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def subset(frac, seed):
    mt = np.load(f"{EXP}/luna25_meta.npz", allow_pickle=True); pats = np.array(sorted(set(mt["pid"])))
    order = np.random.RandomState(1000 + seed).permutation(pats)  # nested subsets per seed
    keep = set(order[:int(round(frac * len(pats)))]); return np.where(np.isin(mt["pid"], list(keep)))[0], mt["label"].astype(int)
def model_for(arm, seed):
    if arm == "scratchS": arm = "scratch"  # A7: scratch with the A5 quarter-length schedule
    m, fwd0 = R.build("resclf")
    if arm == "lunafull":  # A5: source = full fine-tuning on all 2120 LUNA25 patients (binary head kept)
        m.bin_head = torch.nn.Linear(3, 2); m.load_state_dict(torch.load(f"{H}/weights/full_1.0_{seed % 3}.pt", map_location="cpu")); m = m.to(dev)
        heads = [p for n, p in m.named_parameters() if n.startswith(("fc_common", "head_", "bin_head"))]
        rest = [p for n, p in m.named_parameters() if not n.startswith(("fc_common", "head_", "bin_head"))]
        return m, (lambda mm, x: mm.bin_head(fwd0(mm, x))), [dict(params=heads, lr=1e-3), dict(params=rest, lr=1e-4)]
    if arm != "scratch": m.load_state_dict(torch.load(f"{EXP}/ckpt/resclf_3cls_c32_s{seed % 3}.pt", map_location="cpu"), strict=False)
    m.bin_head = torch.nn.Linear(3, 2)
    if arm not in ("scratch", "headR", "lastR", "fullR"):  # Amendment A1: start transfer arms at the zero-shot LIDC decision (benign/indeterminate vs malignant)
        with torch.no_grad(): m.bin_head.weight.copy_(torch.tensor([[0.5, 0.5, -1.0], [-0.5, -0.5, 1.0]])); m.bin_head.bias.zero_()
    m = m.to(dev)
    heads = [p for n, p in m.named_parameters() if n.startswith(("fc_common", "head_", "bin_head"))]
    trunk_last = [p for n, p in m.named_parameters() if n.startswith("res2")]
    rest = [p for n, p in m.named_parameters() if not n.startswith(("fc_common", "head_", "bin_head", "res2"))]
    if arm == "scratch": groups = [dict(params=heads + trunk_last + rest, lr=1e-3)]
    elif arm in ("head", "headR"):
        for p in trunk_last + rest: p.requires_grad_(False)
        groups = [dict(params=heads, lr=1e-3)]
    elif arm in ("last", "lastR", "lastS"):
        for p in rest: p.requires_grad_(False)
        groups = [dict(params=heads, lr=1e-3), dict(params=trunk_last, lr=1e-4)]
    else: groups = [dict(params=heads, lr=1e-3), dict(params=trunk_last + rest, lr=1e-4)]
    return m, (lambda mm, x: mm.bin_head(fwd0(mm, x))), groups
def score(m, fwd, X):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            xb = R.crop(torch.tensor(np.asarray(X[i:i + 128]), device=dev).float().unsqueeze(1), 32, False)
            out.append(torch.softmax(fwd(m, xb).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)
def main(arm, frac, seed, epochs=None, bs=32):
    torch.manual_seed(seed); np.random.seed(seed)
    idx, y = subset(frac, seed); X = np.load(f"{EXP}/luna25_X.npy", mmap_mode="r")
    Xt = torch.tensor(np.asarray(X[idx]), device=dev); yt = torch.tensor(y[idx], device=dev)
    E = epochs or int(round(60 / np.sqrt(frac)))
    m, fwd, groups = model_for(arm, seed)
    cnt = np.bincount(y[idx], minlength=2); w = torch.tensor(cnt.sum() / (2 * cnt), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(groups, weight_decay=1e-3); warm = 5
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / warm if e < warm else 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, E - warm))))
    t0 = time.time()
    for ep in range(E):
        m.train()
        if arm in ("head", "headR"): m.eval()  # frozen trunk keeps BN statistics
        perm = np.random.permutation(len(idx))
        for i in range(0, len(perm) - bs + 1, bs):
            b = torch.tensor(perm[i:i + bs], device=dev)
            loss = F.cross_entropy(fwd(m, R.augment(R.crop(Xt[b].float().unsqueeze(1), 32, True))), yt[b], weight=w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
    flip = False
    if arm.endswith("R"):  # A2 sensitivity: sign check on the run's own training patients only (no test data)
        from sklearn.metrics import roc_auc_score as _auc
        flip = _auc(y[idx], score(m, fwd, np.asarray(X[idx]))) < 0.5
    Xn = np.load(f"{FM}/nlst_cnn.npy", mmap_mode="r"); sn = score(m, fwd, Xn)
    D = []
    for f in sorted(glob.glob(os.path.expanduser("~/paper4/data/patches/*_cnn.npy"))): D.append(np.load(f, mmap_mode="r"))
    sd = score(m, fwd, np.concatenate(D))
    if flip: sn, sd = 1 - sn, 1 - sd
    if os.environ.get("WSAVE"): os.makedirs(f"{H}/weights", exist_ok=True); torch.save(m.state_dict(), f"{H}/weights/{arm}_{frac}_{seed}.pt")  # A5
    os.makedirs(f"{H}/results/" + os.environ.get("RUNDIR", "runs"), exist_ok=True); np.savez(f"{H}/results/" + os.environ.get("RUNDIR", "runs") + f"/{arm}_{frac}_{seed}.npz", nlst=sn, dlcs=sd)
    from sklearn.metrics import roc_auc_score
    mt = pd.read_csv(f"{FM}/nlst_meta.csv"); s = ((mt.label >= 0) & ~mt.in_luna25).values
    rec = dict(arm=arm, frac=frac, seed=seed, epochs=E, n_patients_nodules=int(len(idx)), n_pos=int(cnt[1]), nlst_auc=float(roc_auc_score(mt.label[s], sn[s])), flip=bool(flip), time_s=round(time.time() - t0))
    open(f"{H}/logs/" + os.environ.get("RUNLOG", "runs.jsonl"), "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
if __name__ == "__main__":
    a = sys.argv; main(a[1], float(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else None)
