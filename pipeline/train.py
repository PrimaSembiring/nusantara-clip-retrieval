"""Pelatihan adapter: skor pemilihan di dev, loop latih dengan early stopping.
Catatan: set CUBLAS_WORKSPACE_CONFIG=:4096:8 sebelum torch di-import bila memakai GPU (determinisme)."""
import time
from dataclasses import dataclass
import numpy as np
import torch
from .adapter import buat_adapter, infonce, terapkan, infonce_v3, mask_sama
from .config import BATCH, DEVICE, MAKS_EPOCH, SABAR, LR, WD
from .metrics import metrik

@dataclass
class Bagian:
    """Bagian train yang dipakai melatih adapter. Val sengaja tidak ada di sini."""
    T_lat: np.ndarray       # teks ID, bagian latih
    E_lat: np.ndarray       # gambar, bagian latih
    grup_lat: np.ndarray    # nomor kelompok caption (untuk masking InfoNCE)
    T_dev: np.ndarray
    E_dev: np.ndarray
    idx_sub: np.ndarray     # sub-sampel latih seukuran dev (untuk skor_latih_sub)
    Te_lat: np.ndarray | None = None    # guru V3: teks EN (CLIP), bagian latih
    grup_en: np.ndarray | None = None   # nomor kelompok caption EN (masking V3)

def skor_cari(T, E):
    # rerata mAP@10 dua arah ID, mode ketat, galeri = himpunan yang diberikan
    I = np.eye(len(T), dtype=bool)
    # gambar -> teks ID dan teks ID -> gambar, relevansi ketat
    return (metrik(E @ T.T, I)[0]["mAP@10"] + metrik(T @ E.T, I)[0]["mAP@10"]) / 2

def latih(bag, varian, seed, lr, tau, wd, h=None, T_tr=None, E_tr=None, g_tr=None, device=DEVICE):
    # Melatih satu adapter. Hanya menerima potongan TRAIN (latih untuk gradien, dev untuk early stopping).
    T_tr = bag.T_lat if T_tr is None else T_tr
    E_tr = bag.E_lat if E_tr is None else E_tr
    g_tr = bag.grup_lat if g_tr is None else g_tr
    t0 = time.perf_counter()
    torch.manual_seed(seed)                               # inisialisasi W1 (V2)
    gen = torch.Generator().manual_seed(seed)             # urutan batch
    model = buat_adapter(varian, h).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Tt, Et, gt = (torch.from_numpy(x).to(device) for x in (T_tr, E_tr, g_tr))
    terbaik = skor_cari(terapkan(model, bag.T_dev), bag.E_dev)    # epoch 0 = baseline
    skor_awal, ep_terbaik = terbaik, 0
    bobot = {k: v.clone() for k, v in model.state_dict().items()}
    for ep in range(1, MAKS_EPOCH + 1):
        model.train()
        perm = torch.randperm(len(Tt), generator=gen)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH].to(device)
            loss = infonce(model(Tt[b]), Et[b], gt[b], tau)
            opt.zero_grad(); loss.backward(); opt.step()
        s = skor_cari(terapkan(model, bag.T_dev), bag.E_dev)
        if s > terbaik + 1e-9:
            terbaik, ep_terbaik = s, ep
            bobot = {k: v.clone() for k, v in model.state_dict().items()}
        elif ep - ep_terbaik >= SABAR:
            break
    model.load_state_dict(bobot)
    info = {"skor_dev": terbaik, "skor_dev_awal": skor_awal, "epoch_terbaik": ep_terbaik, "epoch_jalan": ep,
            "skor_latih_sub": skor_cari(terapkan(model, T_tr[bag.idx_sub]), E_tr[bag.idx_sub]) if T_tr is bag.T_lat else np.nan,
            "detik": time.perf_counter() - t0}
    return model, info

# utk V3
def latih_v3(bag, seed, tau, lam, lr=LR, wd=WD, simpan=None, device=DEVICE):
    # simpan: indeks boolean atas baris latih yang dipakai (None = semua). Hanya potongan TRAIN yang masuk ke sini.
    simpan = np.ones(len(bag.T_lat), dtype=bool) if simpan is None else simpan
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = buat_adapter("V1").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Tt, Et, Gt = (torch.from_numpy(x[simpan]).to(device) for x in (bag.T_lat, bag.E_lat, bag.Te_lat))
    gi, ge = (torch.from_numpy(x[simpan]).to(device) for x in (bag.grup_lat, bag.grup_en))
    terbaik = skor_cari(terapkan(model, bag.T_dev), bag.E_dev)
    skor_awal, ep_terbaik = terbaik, 0
    bobot = {k: v.clone() for k, v in model.state_dict().items()}
    for ep in range(1, MAKS_EPOCH + 1):
        model.train()
        perm = torch.randperm(len(Tt), generator=gen)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH].to(device)
            z = model(Tt[b])
            loss = infonce_v3(z, Et[b], mask_sama(gi[b]), tau)                                # suku gambar (= V1)
            if lam > 0:
                loss = loss + lam * infonce_v3(z, Gt[b], mask_sama(gi[b], ge[b]), tau)        # suku guru EN
            opt.zero_grad(); loss.backward(); opt.step()
        s = skor_cari(terapkan(model, bag.T_dev), bag.E_dev)                                  # early stopping: dev saja
        if s > terbaik + 1e-9:
            terbaik, ep_terbaik = s, ep
            bobot = {k: v.clone() for k, v in model.state_dict().items()}
        elif ep - ep_terbaik >= SABAR:
            break
    model.load_state_dict(bobot)
    info = {"skor_dev": terbaik, "skor_dev_awal": skor_awal, "epoch_terbaik": ep_terbaik, "epoch_jalan": ep,
            "skor_latih_sub": skor_cari(terapkan(model, bag.T_lat[bag.idx_sub]), bag.E_lat[bag.idx_sub]) if simpan.all() else np.nan,
            "detik": time.perf_counter() - t0}
    return model, info