"""Bài 9 A6: official LUNA25 3D baseline (I3D, Apache-2.0, unchanged code/weights) and our derived input
(central 50 mm of the 64-mm/1-mm patch, already clipped -1000..400 HU and scaled to [0,1], trilinear to 64^3, 3 channels)."""
import os, sys, numpy as np, torch, torch.nn.functional as F
HOME = os.path.expanduser("~"); R = f"{HOME}/paper4/ext/luna25-baseline-public"
sys.path.insert(0, R); _cwd = os.getcwd(); os.chdir(R)
import dataloader as DL
from models.model_3d import I3D
os.chdir(_cwd)
DEV = torch.device("cuda")
W3 = f"{R}/results/LUNA25-baseline-3D-20250225/best_metric_model.pth"
def load_model():
    m = I3D(num_classes=1, pre_trained=False, input_channels=3); m.load_state_dict(torch.load(W3, map_location="cpu")); return m.to(DEV)
def derive(x):  # x: (B,64,64,64) tensor on DEV, values [0,1] at 1 mm -> (B,3,64,64,64)
    c = x[:, 7:57, 7:57, 7:57].float().unsqueeze(1)
    c = F.interpolate(c, size=(64, 64, 64), mode="trilinear", align_corners=False)
    return c.repeat(1, 3, 1, 1, 1)
def official(block, spacing):
    p = DL.extract_patch(CTData=block.astype(np.float32), coord=tuple(np.array([64, 128, 128]) // 2), srcVoxelOrigin=np.zeros(3), srcWorldMatrix=np.eye(3),
                         srcVoxelSpacing=np.asarray(spacing, float), output_shape=(64, 64, 64), voxel_spacing=(50 / 64,) * 3,
                         rotations=None, translations=None, coord_space_world=False, mode="3D")
    return DL.clip_and_scale(p.astype(np.float32))
@torch.no_grad()
def score_derived(m, X, bs=64):
    m.eval(); out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(m(derive(torch.tensor(np.asarray(X[i:i + bs]), device=DEV)))).float().cpu().numpy().reshape(-1))
    return np.concatenate(out)
