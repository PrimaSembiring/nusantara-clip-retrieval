import random 
from pathlib import Path

import numpy as np 
import torch

# path relatif utk folder repo
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
CACHE = REPO / "cache" # embedding hasil hitung (dipakai ulang di M2)

# Model yang kita gunakan dari CLIP 
SEED = 0
MODEL_GAMBAR = "sentence-transformers/clip-ViT-B-32"
MODEL_TEKS_EN = "sentence-transformers/clip-ViT-B-32" 
MODEL_TEKS_ID = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

# Ukuran batch gambar dan teks
BATCH_GAMBAR = 32
BATCH_TEKS = 64

# pringkat utk metrik 
KS = (1, 5, 10)
K_MAP = 10

# pakai GPU 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# terapkan seed yang sudah di setting
def atur_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# --- M2 wak: adapter --- 
SEEDS = (0, 1, 2, 3, 4)                 # S = 5
DEV_PERSEN = 15                         # pilihan sendiri, bukan dari instruksi
BATCH, MAKS_EPOCH, SABAR = 256, 300, 20
N_BOOT = 2000
KOL = ["R@1", "R@5", "R@10", "mAP@10"]

# V3 
LR, WD = 3e-4, 0.1     # V3: dikunci sebelum kisi tau x lambda (hipotesis_v3.md bagian 3)