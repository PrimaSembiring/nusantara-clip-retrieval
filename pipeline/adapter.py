# Adapter residual teks ID (V1 linear, V2 MLP) + InfoNCE bermask
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdapterLinear(nn.Module):           # varian 1 (linear)
    def __init__(self, dim=512):          # 512 = dimensi ruang bersama CLIP ViT-B/32
        super().__init__()
        self.W = nn.Parameter(torch.zeros(dim, dim))      # awal nol: output = input
    def forward(self, t):
        return F.normalize(t + t @ self.W.T, dim=-1)

class AdapterMLP(nn.Module):              # varian 2 (MLP)
    def __init__(self, d=512, h=256):
        super().__init__()
        self.l1 = nn.Linear(d, h)                         # W1, b1: inisialisasi acak bawaan (bergantung seed)
        self.l2 = nn.Linear(h, d, bias=False)             # W2: awal nol
        nn.init.zeros_(self.l2.weight)
    def forward(self, t):
        return F.normalize(t + self.l2(F.gelu(self.l1(t))), dim=-1)

def buat_adapter(varian, h=None):
    return AdapterLinear() if varian == "V1" else AdapterMLP(h=h)

def n_param(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def infonce(T, E, grup, tau):
    # T: teks ID sesudah adapter, E: gambar, grup: kelompok caption
    logit = T @ E.T / tau
    sama = (grup[:, None] == grup[None, :]) & ~torch.eye(len(grup), dtype=torch.bool, device=grup.device)  # caption identik, bukan diri sendiri
    logit = logit.masked_fill(sama, float("-inf"))
    y = torch.arange(len(grup), device=grup.device)
    return (F.cross_entropy(logit, y) + F.cross_entropy(logit.T, y)) / 2

@torch.no_grad()
def terapkan(model, T):
    model.eval()
    perangkat = next(model.parameters()).device
    return model(torch.from_numpy(T).to(perangkat)).cpu().numpy()


def infonce_v3(A, B, sama, tau):
    # InfoNCE simetris A-B; sama = pasangan yang di-mask
    logit = (A @ B.T / tau).masked_fill(sama, float("-inf"))
    y = torch.arange(len(A), device=A.device)
    return (F.cross_entropy(logit, y) + F.cross_entropy(logit.T, y)) / 2


def mask_sama(*grups):
    # True bila i != j dan salah satu grup sama
    n = len(grups[0])
    m = torch.zeros(n, n, dtype=torch.bool, device=grups[0].device)
    for g in grups:
        m |= g[:, None] == g[None, :]
    return m & ~torch.eye(n, dtype=torch.bool, device=m.device)