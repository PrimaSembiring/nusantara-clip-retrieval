"""Atribusi data: SEA-VL Indonesian subset (KORIKA-AI/SEACrowd; Cahyawijaya et al., ACL 2025), CC BY-SA 4.0."""
from __future__ import annotations

import hashlib
import json
import platform
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .adapter import AdapterLinear
from .config import (REPO, DEVICE, KONFIG_V3, BOBOT_V3, MD5_BOBOT_DIKUNCI, SHA256_W_DIKUNCI, FROBENIUS_W_DIKUNCI,
                     MODEL_GAMBAR, MODEL_TEKS_EN, MODEL_TEKS_ID, BATCH_GAMBAR)
from .embedding import get_model, encode_teks

# --- konstanta sistem (sama dengan resmi) ---
KONFIG = json.loads(KONFIG_V3.read_text())["V3"]
TAU_V3 = float(KONFIG["tau"])          # 0,05 = suhu InfoNCE saat V3 dilatih
SKALA = 1.0 / TAU_V3                   # 20; ditetapkan 26 Nov 2026 SEBELUM query kasus sulit ditulis; tidak disetel
ALASAN_SKALA = ("s = 1/tau = 20, tau = 0,05 adalah suhu InfoNCE yang dipakai melatih V3 (v3_konfigurasi_terpilih.json), "
                "jadi softmax(s*cos) adalah skala yang dioptimalkan sistem ini. Skala CLIP 100 tidak dipakai karena jalur ID "
                "(encoder distilasi + adapter) tidak dilatih dengan skala itu. Ditetapkan sebelum query kasus sulit ditulis; "
                "tidak disetel di val maupun di kasus sulit. Status lolos (argmax) tidak bergantung pada skala.")
SISTEM = ("V3", "baseline")            # baseline = M1 tanpa adapter


# --- bobot adapter ---
def md5_berkas(p) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# M4: sidik isi tensor (pembanding yang sah; md5 berkas berubah bila .pt disimpan ulang)
def sha256_tensor(W) -> str:
    W = W.detach().cpu().contiguous().numpy() if isinstance(W, torch.Tensor) else np.ascontiguousarray(W)
    return hashlib.sha256(W.tobytes()).hexdigest()


# M4: seluruh isi v3_konfigurasi_terpilih.json (batch, maks_epoch, sabar, optimizer, V3, kontrol_lambda_0)
@lru_cache(maxsize=None)
def muat_konfig_v3() -> dict:
    return json.loads(KONFIG_V3.read_text())


def skala_v3() -> float:
    return 1.0 / float(muat_konfig_v3()["V3"]["tau"])    # 20; ditetapkan 26 Nov 2026, tidak disetel


@lru_cache(maxsize=None)
def muat_adapter_v3(berkas: Path = BOBOT_V3) -> AdapterLinear:
    """Muat adapter V3 dari berkas .pt (bawaan: bobot resmi). Selalu di CPU dan beku."""
    berkas = Path(berkas)
    assert berkas.exists(), f"bobot tidak ditemukan: {berkas}"
    sd = torch.load(berkas, map_location="cpu", weights_only=True)
    assert set(sd) == {"W"} and tuple(sd["W"].shape) == (512, 512), \
        f"isi bobot tak terduga: {[(k, tuple(v.shape)) for k, v in sd.items()]}"
    model = AdapterLinear()
    model.load_state_dict(sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)        # beku: modul ini tidak pernah melatih
    return model


def sidik_bobot(berkas: Path = BOBOT_V3) -> dict:
    """md5 berkas berubah bila .pt disimpan ulang (serialization_id acak); sha256 isi tensor tidak."""
    berkas = Path(berkas)
    W = muat_adapter_v3(berkas).W.detach().contiguous().numpy()
    md5 = md5_berkas(berkas)
    sha = hashlib.sha256(W.tobytes()).hexdigest()
    return {"berkas": str(berkas.relative_to(REPO)), "md5_berkas": md5,
            "md5_sama_dengan_dikunci": md5 == MD5_BOBOT_DIKUNCI,
            "sha256_tensor_W": sha, "sha256_sama_dengan_dikunci": sha == SHA256_W_DIKUNCI,
            "norma_frobenius_W": float(np.linalg.norm(W))}


# M4: wajib dipanggil sebelum prediksi; bobot yang dimuat HARUS tensor V3 seed 0 yang dikunci
def pastikan_sistem_dikunci(berkas: Path = BOBOT_V3) -> dict:
    s = sidik_bobot(berkas)
    assert s["sha256_sama_dengan_dikunci"], f"BUKAN sistem yang dikunci: sha256 {s['sha256_tensor_W']}"
    return s


@torch.no_grad()
def terapkan_adapter(T: np.ndarray, berkas: Path = BOBOT_V3) -> np.ndarray:
    T = np.ascontiguousarray(T, dtype=np.float32)
    return muat_adapter_v3(Path(berkas))(torch.from_numpy(T)).numpy()


# --- query dan gambar baru ---
def encode_query(teks, bahasa: str = "id", sistem: str = "V3", berkas: Path = BOBOT_V3) -> np.ndarray:
    """teks (str atau list) -> vektor ternormalisasi (n, 512).
    bahasa 'id': encoder multibahasa, lalu adapter V3 bila sistem='V3' (sistem='baseline' = M1 tanpa adapter).
    bahasa 'en': encoder teks CLIP; adapter tidak pernah dipakai (sama dengan M2)."""
    teks = [teks] if isinstance(teks, str) else list(teks)
    assert bahasa in ("id", "en") and sistem in SISTEM, (bahasa, sistem)
    if bahasa == "en":
        return encode_teks(get_model(MODEL_TEKS_EN), teks).astype(np.float32)
    T = encode_teks(get_model(MODEL_TEKS_ID), teks).astype(np.float32)
    return terapkan_adapter(T, berkas) if sistem == "V3" else T


def encode_gambar_baru(paths) -> np.ndarray:
    """Untuk demo dengan gambar di luar cache. Path absolut atau relatif terhadap folder kerja."""
    from PIL import Image
    model = get_model(MODEL_GAMBAR)
    imgs = [Image.open(p).convert("RGB") for p in paths]
    try:
        X = model.encode(imgs, batch_size=BATCH_GAMBAR, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False)
    finally:
        for im in imgs:
            im.close()
    return X.astype(np.float32)


# --- pencarian dan probabilitas kandidat ---
def cari(teks: str, E: np.ndarray, df: pd.DataFrame, bahasa: str = "id", sistem: str = "V3", k: int = 5,
         berkas: Path = BOBOT_V3) -> pd.DataFrame:
    """Teks -> peringkat gambar di galeri E (baris sejajar dengan df). Selama M3, galeri = train saja."""
    q = encode_query(teks, bahasa, sistem, berkas)[0]
    s = E @ q
    idx = np.argsort(-s, kind="stable")[:k]
    return pd.DataFrame({"peringkat": np.arange(1, len(idx) + 1), "image_id": df["image_id"].values[idx],
                         "kosinus": s[idx].round(4), "caption_id": df["caption_id"].values[idx]})


def peringkat_target(s: np.ndarray, i_target: int) -> int:
    """Peringkat gambar target dengan aturan seri PESIMIS (sama dengan M1): seri dihitung di depan target."""
    return int(1 + (s > s[i_target]).sum() + ((s == s[i_target]).sum() - 1))


def softmax_skala(cos, skala: float = SKALA) -> np.ndarray:
    cos = np.asarray(cos, dtype=np.float64)
    z = skala * (cos - cos.max(axis=-1, keepdims=True))
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def skor_kandidat(v_gambar: np.ndarray, teks, bahasa: str = "id", sistem: str = "V3", skala: float = SKALA,
                  berkas: Path = BOBOT_V3) -> pd.DataFrame:
    """Satu gambar, beberapa teks kandidat -> kosinus dan P = softmax(skala * kosinus) atas kandidat itu saja."""
    teks = [teks] if isinstance(teks, str) else list(teks)
    cos = encode_query(teks, bahasa, sistem, berkas) @ np.asarray(v_gambar, dtype=np.float32).reshape(-1)
    return pd.DataFrame({"teks": teks, "kosinus": cos, "P": softmax_skala(cos, skala)})


# --- lingkungan run ---
def info_lingkungan() -> dict:
    import sentence_transformers
    info = {"python": platform.python_version(), "os": platform.platform(), "device": DEVICE,
            "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__,
            "sentence_transformers": sentence_transformers.__version__, "thread_cpu": torch.get_num_threads()}
    if DEVICE == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info
