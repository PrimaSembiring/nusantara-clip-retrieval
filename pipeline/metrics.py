"""Skor, peringkat, dan metrik retrieval (R@K, mAP@K) dengan seri pesimis."""
import numpy as np 
import pandas as pd 
from .config import SEED, KS, K_MAP
from .data import _kolom_norm

ARAH4 = ["gambar→teks ID", "gambar→teks EN", "teks ID→gambar", "teks EN→gambar"]
A_ID = ("gambar→teks ID", "teks ID→gambar")     # dua arah yang disentuh adapter

# membuat metriknya menggunakan R@K dan mAP@K
def metrik(S, rel, ks=KS, k_map=K_MAP):
    """Catatan:> S: skor (n_query, n_kandidat). rel: boolean, True bila kandidat dianggap benar.
    Skor seri diputus pesimis: kandidat salah dengan skor sama ditaruh di atas kandidat benar."""
    urut = np.lexsort((rel.astype(np.int8), -S), axis=-1)  # kunci utama: skor menurun, seri -> yang salah dulu
    rel_urut = np.take_along_axis(rel, urut, axis=1) # urutkan boolean berdasarkan index
    hasil = {f"R@{k}": float(rel_urut[:, :k].any(axis=1).mean()) for k in ks}
    atas = rel_urut[:, :k_map].astype(float) # mengambil urutan 10 teratas 
    presisi = np.cumsum(atas, axis=1) / np.arange(1, k_map + 1) # menghitung nilai presisi
    n_benar = np.minimum(rel.sum(axis=1), k_map)
    hasil[f"mAP@{k_map}"] = float(((presisi * atas).sum(axis=1) / n_benar).mean())
    peringkat = rel_urut.argmax(axis=1) + 1  # peringkat kandidat benar pertama (1 = teratas)
    return hasil, peringkat

# evaluasi empat arah, mode ketat dan longgar. Ti boleh sudah melewati adapter. Galeri = himpunan d itu sendiri.
# M4: split= menandai bagian yang dievaluasi (bawaan "val" = M1/M2); caption ternormalisasi lewat _kolom_norm
def evaluasi(E, Ti, Te, d, varian=None, seed=SEED, split="val"):
    n = len(d)
    ketat = np.eye(n, dtype=bool) # hanya pasangan aslinya yang benar
    g_id = pd.factorize(_kolom_norm(d, "caption_id"))[0] # memberikan kode angka utk setiap nilai unik
    g_en = pd.factorize(_kolom_norm(d, "caption_en"))[0]
    longgar_id = g_id[:, None] == g_id[None, :] # caption identik juga dianggap benar
    longgar_en = g_en[:, None] == g_en[None, :]
    arah = {
        "gambar→teks ID": (E @ Ti.T, longgar_id),
        "gambar→teks EN": (E @ Te.T, longgar_en),
        "teks ID→gambar": (Ti @ E.T, longgar_id),
        "teks EN→gambar": (Te @ E.T, longgar_en),
    }
    tabel = []
    peringkat = {}
    for nama, (S, longgar) in arah.items():
        for mode, rel in (("ketat", ketat), ("longgar", longgar)):
            m, r = metrik(S, rel)
            baris = {"split": split, "seed": seed, "arah": nama, "mode": mode, **m}
            if varian is not None:
                baris = {"varian": varian, **baris}   # kolom varian paling depan, sama dengan notebook resmi
            tabel.append(baris)
            peringkat[(nama, mode)] = r
    return pd.DataFrame(tabel), peringkat

# Nilai per query dari peringkat (mode ketat, 1 jawaban benar): R@k = [rank<=k]; AP@10 = 1/rank bila rank<=10.
def nilai(r, metrik_):
    if metrik_.startswith("mAP"):
        return np.where(r <= K_MAP, 1.0 / r, 0.0)
    return (r <= int(metrik_.split("@")[1])).astype(float)

# melihat seberapa besar ketidakpastian hasil pengukuran (indo mendekati inggris)
# selisih besar = menunjukkan seberapa jauh performa teks indo dari teks Inggris
# Lebar interval = menunjukkan seberapa besar ketidakpastian estimasi selisih tersebut
def bootstrap_selisih(r_en, r_id, metrik_, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    he = nilai(r_en, metrik_)
    hi = nilai(r_id, metrik_)
    idx = rng.integers(0, len(he), size=(n_boot, len(he))) # resampel query dengan pengembalian
    d = he[idx].mean(axis=1) - hi[idx].mean(axis=1)
    return he.mean(), hi.mean(), np.percentile(d, [2.5, 97.5])