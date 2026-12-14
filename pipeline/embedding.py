# Encoder beku + cache embedding
import hashlib
import time 
from functools import lru_cache
from pathlib import Path
import numpy as np 
import pandas as pd
from PIL import Image 
from .config import (DATA, CACHE, DEVICE, MODEL_GAMBAR, MODEL_TEKS_EN, MODEL_TEKS_ID,
                     BATCH_GAMBAR, BATCH_TEKS)

WAKTU: dict[str, float] = {}   # waktu hitung embedding (detik), kosong bila semua dibaca dari cache

# simpan hasil fungsi get_model agar tidak menjalankan proses berulang kali, pakai @lru_cache
@lru_cache(maxsize=None)
def get_model(nama:str):
    from sentence_transformers import SentenceTransformer # memuat model NLP (CLIP) dan menghasilkan embedding
    t = time.time()
    m = SentenceTransformer(nama, device=DEVICE)
    print(f'model dimuat: {nama} ({time.time() - t:.1f} s)')
    return m 

# encoder data gambar; folder = tempat berkas gambar (bawaan DATA). M4: dry-run/test memberi folder eksplisit
def encode_gambar(model, files, chunk: int=128, folder=None) -> np.ndarray:
    folder = DATA if folder is None else Path(folder)
    hasil = []
    for i in range(0, len(files), chunk):
        imgs = [Image.open(folder / f).convert("RGB") for f in files[i:i + chunk]]
        hasil.append(model.encode(imgs, batch_size=BATCH_GAMBAR, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=False))
        # tutup gambar yang sudah di proses
        for im in imgs:
            im.close()
        print(f"gambar {min(i+chunk, len(files))} / {len(files)}", end="\r")
    return np.vstack(hasil)

# encoder data teks
def encode_teks(model, teks):
    return model.encode(list(teks), batch_size=BATCH_TEKS, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False)

# membuat satu identitas utk semua data yang diproses supaya jika ada data baru, cache lama tidak digunakan karena ada perubahan data
def kunci_split(d: pd.DataFrame) -> str:
    return hashlib.md5("|".join(d["image_id"]).encode()).hexdigest()[:8] 

# membuat path cache berdasarkan identitas tersebut, jenis embedding dan model
# folder bawaan CACHE; M4: dry-run/test memakai folder cache terpisah
def path_cache(split: str, d: pd.DataFrame, jenis: str, model: str, folder=None) -> Path:
    folder = CACHE if folder is None else Path(folder)
    return folder / f"{split}_{kunci_split(d)}__{jenis}__{model.split('/')[-1]}.npy"

# muat atau hitung embedding
def muat_atau_hitung(path: Path, fn) -> np.ndarray:
    # cek apakah cache sudah tersedia
    if path.exists():
        return np.load(path)
    # kalau belm tersedia proses; folder dibuat sesuai path (M4: bisa di luar CACHE)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    X = fn().astype(np.float32) # memanggil fungsi fn utk melakukan embedding teks/gambar
    np.save(path, X)
    WAKTU[path.name] = round(time.time() - t, 1)
    print(f"dihitung {path.name} {X.shape} dalam {WAKTU[path.name]} s")
    return X

"""
Disini kita pakai lambda utk menunda pemanggilan encoder, supaya dicek terlebih dahulu
cache dari fungsi muat_atau_hitung ada atau tidak, karena bisa saja sudah ada hasil 
proses sebelumnya dan bisa menghemat waktu
"""
def embed_split(d: pd.DataFrame, split: str, folder_cache=None, folder_data=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # pengaman (M4): hanya train/val yang boleh memakai cache/ bawaan; split lain (mis. test) wajib folder cache terpisah
    assert folder_cache is not None or split in ("train", "val"), f"split '{split}' wajib memakai folder_cache terpisah"
    E = muat_atau_hitung(path_cache(split, d, "gambar", MODEL_GAMBAR, folder_cache),
                         lambda: encode_gambar(get_model(MODEL_GAMBAR), list(d["file"]), folder=folder_data))
    Ti = muat_atau_hitung(path_cache(split, d, "teks_id", MODEL_TEKS_ID, folder_cache),
                          lambda: encode_teks(get_model(MODEL_TEKS_ID), d["caption_id"]))
    Te = muat_atau_hitung(path_cache(split, d, "teks_en", MODEL_TEKS_EN, folder_cache),
                          lambda: encode_teks(get_model(MODEL_TEKS_EN), d["caption_en"]))
    assert E.shape[0] == Ti.shape[0] == Te.shape[0] == len(d)
    return E, Ti, Te


# M4: semua embedding M1 dalam satu dict (kunci sama dengan pipeline.py resmi)
def muat_embedding(train: pd.DataFrame, val: pd.DataFrame) -> dict[str, np.ndarray]:
    """Kunci: E_tr, Ti_tr, Te_tr (train) dan E_va, Ti_va, Te_va (val).
    E = gambar, Ti = teks Indonesia, Te = teks Inggris. Semua 512 dimensi, norma L2 = 1."""
    E_tr, Ti_tr, Te_tr = embed_split(train, "train")
    E_va, Ti_va, Te_va = embed_split(val, "val")
    return {"E_tr": E_tr, "Ti_tr": Ti_tr, "Te_tr": Te_tr, "E_va": E_va, "Ti_va": Ti_va, "Te_va": Te_va}
