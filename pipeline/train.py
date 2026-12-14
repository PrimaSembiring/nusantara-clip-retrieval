"""Pelatihan adapter: skor pemilihan di dev, loop latih dengan early stopping.
Catatan: set CUBLAS_WORKSPACE_CONFIG=:4096:8 sebelum torch di-import bila memakai GPU (determinisme)."""
import contextlib
import hashlib
import time
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from .adapter import buat_adapter, infonce, terapkan, infonce_v3, mask_sama
from .config import BATCH, DEVICE, MAKS_EPOCH, SABAR, LR, WD
from .metrics import metrik
from .data import _kolom_norm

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


# ===================================== M4: pelatihan V3 berparameter =====================================
# Dipakai verifikasi (c) dan eksperimen random vs grouped. Logika pelatihan = latih_v3 di atas (tidak disalin ulang);
# yang ditambahkan hanya pengaturan run resmi (CPU, 1 thread, deterministik) dan hiperparameter dari konfigurasi terkunci.
# TIDAK pernah menimpa bobot sistem.

@contextlib.contextmanager
def mode_latih_v3(n_thread: int = 1):
    """Pengaturan run V3 M2: 1 thread torch + algoritme deterministik. Dikembalikan seperti semula sesudahnya."""
    lama_thread, lama_det = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(n_thread)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(lama_thread)
        torch.use_deterministic_algorithms(lama_det)


def siapkan_data_latih(d: pd.DataFrame, E: np.ndarray, Ti: np.ndarray, Te: np.ndarray,
                       idx_latih: np.ndarray, idx_dev: np.ndarray) -> dict:
    """Potongan TRAIN untuk latih_v3_terkunci: latih (gradien) dan dev (early stopping). Baris d sejajar dengan E/Ti/Te.
    Sama dengan pipeline.py resmi: T_lat, E_lat, Te_lat (guru EN), T_dev, E_dev, grup_id, grup_en, idx_sub."""
    cap_id_n, cap_en_n = _kolom_norm(d, "caption_id").values, _kolom_norm(d, "caption_en").values
    data = {"T_lat": Ti[idx_latih], "E_lat": E[idx_latih], "Te_lat": Te[idx_latih],
            "T_dev": Ti[idx_dev], "E_dev": E[idx_dev],
            "grup_id": pd.factorize(cap_id_n[idx_latih])[0].astype(np.int64),
            "grup_en": pd.factorize(cap_en_n[idx_latih])[0].astype(np.int64)}
    urut_md5 = np.argsort([hashlib.md5(i.encode()).hexdigest() for i in d["image_id"].values[idx_latih]], kind="stable")
    data["idx_sub"] = np.sort(urut_md5[:len(idx_dev)])   # sub-sampel latih seukuran dev (diagnostik hafalan saja)
    return data


def latih_v3_terkunci(data: dict, seed: int, simpan=None, n_thread: int = 1):
    """latih_v3 dengan hiperparameter V3 yang dikunci (v3_konfigurasi_terpilih.json), di CPU, n_thread thread,
    algoritme deterministik (= latih_v3_terkunci resmi). Tidak ada penyetelan baru."""
    from .sistem import muat_konfig_v3
    k = muat_konfig_v3()
    assert k["optimizer"] == "AdamW", k["optimizer"]
    # latih_v3 repo membaca batch/maks_epoch/sabar dari config: pastikan sama dengan konfigurasi terkunci
    assert (k["batch"], k["maks_epoch"], k["sabar"]) == (BATCH, MAKS_EPOCH, SABAR), (k, BATCH, MAKS_EPOCH, SABAR)
    v = k["V3"]
    bag = Bagian(T_lat=data["T_lat"], E_lat=data["E_lat"], grup_lat=data["grup_id"], T_dev=data["T_dev"],
                 E_dev=data["E_dev"], idx_sub=data["idx_sub"], Te_lat=data["Te_lat"], grup_en=data["grup_en"])
    with mode_latih_v3(n_thread):
        return latih_v3(bag, seed, tau=v["tau"], lam=v["lam"], lr=v["lr"], wd=v["wd"], simpan=simpan, device="cpu")
