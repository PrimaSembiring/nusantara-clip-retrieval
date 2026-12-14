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

# --- M3: sistem terbaik M2 (V3 seed 0) dan uji kasus sulit ---
HASIL_M2 = REPO / "results" / "m2"
HASIL_M3 = REPO / "results" / "m3"
KONFIG_V3 = HASIL_M2 / "v3_konfigurasi_terpilih.json"     # identik dengan resmi (md5 a4cab7eb...)
BOBOT_V3 = REPO / "bobot" / "V3_seed0_resmi.pt"            # salinan berkas resmi (CPU, dikunci 19 Nov 2026); tidak di-commit
BOBOT_V3_REPO = HASIL_M2 / "adapter" / "V3_seed0.pt"       # hasil latih ulang repo (GPU); hanya pembanding
MD5_BOBOT_DIKUNCI = "400188592b9c5acc71cfbaeaa30fc4f4"     # md5 berkas resmi saat sistem dikunci
SHA256_W_DIKUNCI = "67a14aed41d3ab3984a2bbc9245793c7e84f406cc6c2fb4b47568baacd384cbf"  # sidik isi tensor W resmi

# --- M4: protokol evaluasi, random vs grouped, leakage akhir, prediksi ---
HASIL_M1 = REPO / "results" / "m1"
HASIL_M4 = REPO / "results" / "m4"
CACHE_DRYRUN = CACHE / "dryrun"            # embedding gambar dev dari berkas (dry-run prediksi); ikut di-ignore
FROBENIUS_W_DIKUNCI = 17.785383224487305  # norma Frobenius tensor W resmi (pembanding sekunder)
ATRIBUSI = "SEA-VL Indonesian subset (KORIKA-AI/SEACrowd; Cahyawijaya et al., ACL 2025), CC BY-SA 4.0"
