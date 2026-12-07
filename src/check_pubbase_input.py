"""A6 step 2: preprocessing check on 600 random LUNA25 nodules (official extraction vs derived input)."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pubbase_common as P
from sklearn.metrics import roc_auc_score
from scipy.stats import pearsonr, spearmanr
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mt = np.load(f"{P.HOME}/paper_pathology/exp/luna25_meta.npz", allow_pickle=True); X = np.load(f"{P.HOME}/paper_pathology/exp/luna25_X.npy", mmap_mode="r")
LB = f"{P.HOME}/paper_pathology/data/luna25/luna25_nodule_blocks"
idx = np.sort(np.random.RandomState(6).choice(len(X), 600, replace=False)); m = P.load_model(); m.eval()
sd = P.score_derived(m, X[idx] if False else np.asarray(X)[idx])
so = []
with torch.no_grad():
    for i in range(0, 600, 32):
        b = [P.official(np.load(f"{LB}/image/{mt['aid'][j]}.npy"), np.load(f"{LB}/metadata/{mt['aid'][j]}.npy", allow_pickle=True).item()["spacing"]) for j in idx[i:i + 32]]
        assert all(p.shape == (1, 64, 64, 64) for p in b), [p.shape for p in b]; x = torch.from_numpy(np.stack(b)).to(P.DEV)
        so.append(torch.sigmoid(m(x)).float().cpu().numpy().reshape(-1))
so = np.concatenate(so); y = mt["label"][idx]
r = dict(n=600, pearson=float(pearsonr(so, sd)[0]), spearman=float(spearmanr(so, sd)[0]), auc_official=float(roc_auc_score(y, so)), auc_derived=float(roc_auc_score(y, sd)), n_pos=int(y.sum()))
print(r); json.dump(r, open(f"{H}/results/pubbase_input_check.json", "w"), indent=1)
