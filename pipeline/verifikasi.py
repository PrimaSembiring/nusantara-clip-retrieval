from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd

from .config import (REPO, DATA, CACHE, HASIL_M1, HASIL_M2, HASIL_M3, HASIL_M4, BOBOT_V3,
                     SHA256_W_DIKUNCI, FROBENIUS_W_DIKUNCI, KOL, ATRIBUSI)
from .data import muat_data
from .embedding import muat_embedding, WAKTU
from .metrics import evaluasi
from .split import muat_dev_split_m2
from .train import siapkan_data_latih, latih_v3_terkunci, skor_cari
from .sistem import (md5_berkas, sha256_tensor, muat_konfig_v3, skala_v3, sidik_bobot, terapkan_adapter,
                     muat_adapter_v3, encode_query, softmax_skala, info_lingkungan)

TOL = 1e-12   # toleransi "identik" (sama dengan pemeriksaan M1/M2)

# Acuan RESMI run M2 (CPU). Di resmi dibaca dari hasil_m2/v3_pencarian_hiperparameter.csv (id_konfig 7, seed 0) dan
# hasil_m2/v3_biaya_latih_per_seed.csv (seed 0). Berkas bernama sama di results/m2/ repo berisi run GPU, jadi BUKAN acuan.
ACUAN_M2_RESMI = {
    "skor_dev": 0.3749539825970548,            # v3_pencarian_hiperparameter.csv: skor dev V3 seed 0
    "skor_dev_awal": 0.245281124497992,        # idem: tanpa adapter (epoch 0)
    "latih_skor_dev": 0.37495398259705487,     # v3_biaya_latih_per_seed.csv seed 0
    "latih_epoch_terbaik": 92,
    "latih_epoch_jalan": 112,
    "latih_skor_latih_sub": 0.8492033610633007,
}


def md5_embedding(emb: dict) -> dict:
    return {k: hashlib.md5(v.tobytes()).hexdigest() for k, v in emb.items()}


def siapkan_data() -> dict:
    """Data train/val + embedding beku dari cache/ + dev split M2. Embedding harus dari cache, tidak dihitung ulang."""
    train, val = muat_data(cek_gambar=(DATA / "images").exists())
    emb = muat_embedding(train, val)
    assert not WAKTU, "embedding harus berasal dari cache/ (tidak dihitung ulang)"
    idx_latih, idx_dev = muat_dev_split_m2(train)
    print(f"train {len(train)} | latih {len(idx_latih)} | dev {len(idx_dev)} | val {len(val)} | "
          f"md5 train.csv {md5_berkas(DATA / 'train.csv')}")
    return {"train": train, "val": val, "emb": emb, "idx_latih": idx_latih, "idx_dev": idx_dev,
            "md5_emb_awal": md5_embedding(emb)}


def verifikasi_a(ctx: dict) -> dict:
    """(a) Tabel val M1 (baseline tanpa adapter, seed 0, 4 arah x ketat/longgar) = results/m1/hasil_val.csv
    (byte-identik dengan hasil_m1/hasil_val.csv resmi)."""
    hasil, _ = evaluasi(ctx["emb"]["E_va"], ctx["emb"]["Ti_va"], ctx["emb"]["Te_va"], ctx["val"], "Baseline M1", 0, "val")
    resmi = pd.read_csv(HASIL_M1 / "hasil_val.csv")
    cek = hasil.merge(resmi, on=["split", "seed", "arah", "mode"], suffixes=("", "_m1"))
    selisih = float(max(np.abs(cek[k] - cek[k + "_m1"]).max() for k in KOL)) if len(cek) else np.inf
    return {"cek": "(a) tabel val M1", "split": "val (275)", "seed": 0, "arah": "4 arah", "mode": "ketat + longgar",
            "n_baris_cocok": int(len(cek)), "n_baris_resmi": int(len(resmi)), "selisih_maks": selisih, "toleransi": TOL,
            "lolos": bool(len(cek) == len(resmi) == 8 and selisih <= TOL),
            "tabel": hasil[["split", "seed", "arah", "mode", *KOL]].to_dict("records")}


def seri_target(S: np.ndarray, ambang: float = 1e-6) -> dict:
    """Diagnostik (bukan bagian metrik): berapa query yang skor targetnya (diagonal) SERI PERSIS dengan >= 1 pesaing,
    dan berapa yang selisihnya < ambang. Query seperti ini bisa berganti peringkat antar-mesin karena pembulatan float32."""
    t = np.diag(S)[:, None]
    lain = ~np.eye(len(S), dtype=bool)
    return {"seri_persis": int(((S == t) & lain).any(axis=1).sum()),
            f"selisih_kurang_dari_{ambang:g}": int(((np.abs(S - t) < ambang) & lain).any(axis=1).sum())}


def verifikasi_b(ctx: dict) -> dict:
    """(b) Skor dev V3 seed 0 dari berkas bobot = 0,374954 dan tanpa adapter = 0,245281 (acuan run M2 resmi)."""
    T_dev, E_dev = ctx["emb"]["Ti_tr"][ctx["idx_dev"]], ctx["emb"]["E_tr"][ctx["idx_dev"]]
    T_v3 = terapkan_adapter(T_dev)
    s_v3, s_base = skor_cari(T_v3, E_dev), skor_cari(T_dev, E_dev)
    d_v3, d_base = s_v3 - ACUAN_M2_RESMI["skor_dev"], s_base - ACUAN_M2_RESMI["skor_dev_awal"]
    return {"cek": "(b) skor dev", "split": f"dev (bagian train, {len(ctx['idx_dev'])})", "seed": 0,
            "arah": "mAP@10 rerata gambar→teks ID dan teks ID→gambar", "mode": "ketat",
            "sidik_bobot": sidik_bobot(),
            "V3": s_v3, "acuan_V3": ACUAN_M2_RESMI["skor_dev"], "selisih_V3": d_v3,
            "tanpa_adapter": s_base, "acuan_tanpa_adapter": ACUAN_M2_RESMI["skor_dev_awal"], "selisih_tanpa_adapter": d_base,
            "diagnostik_seri_V3": {"gambar→teks ID": seri_target(E_dev @ T_v3.T),
                                   "teks ID→gambar": seri_target(T_v3 @ E_dev.T)},
            "toleransi": TOL, "lolos": bool(abs(d_v3) <= TOL and abs(d_base) <= TOL)}


def verifikasi_c(ctx: dict, n_thread: int = 1) -> dict:
    """(c) Latih ulang V3 seed 0 dengan latih_v3_terkunci (CPU, 1 thread, seperti run M2) -> sha256 tensor W.
    Bobot hasil latih ulang TIDAK disimpan ke berkas mana pun; sistem tetap bobot resmi."""
    data = siapkan_data_latih(ctx["train"], ctx["emb"]["E_tr"], ctx["emb"]["Ti_tr"], ctx["emb"]["Te_tr"],
                              ctx["idx_latih"], ctx["idx_dev"])
    model, info = latih_v3_terkunci(data, seed=0, n_thread=n_thread)
    W = model.W.detach().contiguous().numpy()
    sha = sha256_tensor(W)
    W_kunci = muat_adapter_v3().W.detach().numpy()
    a = ACUAN_M2_RESMI
    return {"cek": "(c) latih ulang V3", "split": f"latih {len(ctx['idx_latih'])} / dev {len(ctx['idx_dev'])} (train)",
            "seed": 0, "thread_torch": n_thread, "perangkat_latih": "cpu", "konfigurasi": muat_konfig_v3()["V3"],
            "sha256_tensor_W_ulang": sha, "sha256_dikunci": SHA256_W_DIKUNCI,
            "norma_frobenius_W_ulang": float(np.linalg.norm(W)), "norma_frobenius_dikunci": FROBENIUS_W_DIKUNCI,
            "selisih_abs_maks_W_vs_dikunci": float(np.abs(W - W_kunci).max()),
            "skor_dev_ulang": info["skor_dev"], "skor_dev_acuan": a["latih_skor_dev"],
            "epoch_terbaik_ulang": int(info["epoch_terbaik"]), "epoch_terbaik_acuan": a["latih_epoch_terbaik"],
            "epoch_jalan_ulang": int(info["epoch_jalan"]), "epoch_jalan_acuan": a["latih_epoch_jalan"],
            "skor_latih_sub_ulang": info["skor_latih_sub"], "skor_latih_sub_acuan": a["latih_skor_latih_sub"],
            "detik_latih": round(info["detik"], 1), "bobot_disimpan": False,
            "lolos": bool(sha == SHA256_W_DIKUNCI)}


KOL_M3 = ["no", "image_id", "kelompok", "jenis_kasus", "query_benar", "query_pengecoh",
          "P_benar", "P_pengecoh", "delta_kos", "lolos", "nyaris_seri"]


def tabel_kasus_sulit_v3(train: pd.DataFrame, E_tr: np.ndarray) -> pd.DataFrame:
    """Logika m3_kasus_sulit.ipynb sel 13-14, jalur V3 (ID) saja: gambar→teks, P = softmax(20·kos) atas 3 kandidat.
    Query dibaca dari results/m3/kasus_sulit.csv yang dibekukan (md5 dicek terhadap pembekuan.json)."""
    beku = json.loads((HASIL_M3 / "pembekuan.json").read_text())
    p_kasus = HASIL_M3 / "kasus_sulit.csv"
    assert md5_berkas(p_kasus) == beku["md5"]["kasus_sulit.csv"], "kasus_sulit.csv BERUBAH sesudah dibekukan"
    kasus = pd.read_csv(p_kasus).reset_index(drop=True)
    pos = pd.Series(np.arange(len(train)), index=train["image_id"])
    kasus["idx"] = pos[kasus["image_id"]].to_numpy()
    Q = encode_query(kasus["query_id"].tolist(), "id", "V3")    # (15, 512)
    S_gal = Q @ E_tr.T                                            # (15, 2072)
    baris = []
    for no, d in kasus.groupby("no", sort=True):
        i = int(d["idx"].iloc[0])
        r = d.index.to_numpy()
        cos = S_gal[r, i]                                         # gambar -> 3 kandidat teks miliknya
        P = softmax_skala(cos)
        for j, k in enumerate(r):
            baris.append({"no": no, "image_id": d["image_id"].iloc[0], "peran": kasus.at[k, "peran"],
                          "kelompok": kasus.at[k, "kelompok"], "jenis_kasus": kasus.at[k, "jenis_kasus"],
                          "teks": kasus.at[k, "query_id"], "kosinus": float(cos[j]), "P": float(P[j])})
    L = pd.DataFrame(baris)
    b = L[L["peran"] == "benar"].set_index("no")
    T = L[L["peran"] != "benar"].rename(columns={"teks": "query_pengecoh", "kosinus": "kos_pengecoh",
                                                 "P": "P_pengecoh"}).copy()
    for kol_b, kol_t in (("teks", "query_benar"), ("kosinus", "kos_benar"), ("P", "P_benar")):
        T[kol_t] = [b.loc[n, kol_b] for n in T["no"]]
    T["delta_kos"] = T["kos_benar"] - T["kos_pengecoh"]
    T["lolos"] = T["delta_kos"] > 0                               # seri = gagal (pesimis)
    T["nyaris_seri"] = T["delta_kos"].abs() < 0.01
    return T[KOL_M3].reset_index(drop=True)


def verifikasi_d(ctx: dict) -> dict:
    """(d) Tabel kasus sulit M3 (V3 seed 0, query ID, gambar→teks, dev) = results/m3/tabel_hasil_v3_id.csv.
    Acuan repo = run M3 repo (encoder query di GPU), yang sudah dicocokkan dengan resmi (status lolos 10/10 sama,
    maks |selisih P| 8,5e-7; results/m3/verifikasi_vs_resmi.csv). Butuh encoder teks ID."""
    baru = tabel_kasus_sulit_v3(ctx["train"], ctx["emb"]["E_tr"])
    resmi = pd.read_csv(HASIL_M3 / "tabel_hasil_v3_id.csv")
    kol_float = ["P_benar", "P_pengecoh", "delta_kos"]
    kol_lain = [k for k in KOL_M3 if k not in kol_float]
    sama_bentuk = baru.shape == resmi.shape and list(baru.columns) == list(resmi.columns)
    sama_lain = sama_bentuk and all((baru[k].astype(str).values == resmi[k].astype(str).values).all() for k in kol_lain)
    selisih = float(max(np.abs(baru[k].values - resmi[k].values).max() for k in kol_float)) if sama_bentuk else np.inf
    # repo: encoder query di GPU -> P/delta_kos bisa beda di digit ke-7 antar-run. Status ketat ("lolos", TOL) tetap
    # dilaporkan apa adanya; "keputusan_sama" = semua kolom non-angka (termasuk lolos dan nyaris_seri) sama
    sela = float(np.abs(resmi["delta_kos"]).min()) if sama_bentuk else np.nan
    return {"cek": "(d) tabel kasus sulit M3", "split": "train (bagian dev), 5 gambar", "seed": 0,
            "arah": "gambar→teks ID (3 kandidat per gambar)", "skala_softmax": skala_v3(),
            "acuan": "results/m3/tabel_hasil_v3_id.csv (run M3 repo)",
            "n_baris": int(len(baru)), "kolom_non_angka_sama": bool(sama_lain), "selisih_maks_kolom_angka": selisih,
            "toleransi": TOL, "lolos": bool(sama_lain and selisih <= TOL),
            "keputusan_sama": bool(sama_lain), "delta_kos_terkecil_acuan": sela,
            "tabel": baru.to_dict("records")}


def potret_dilindungi() -> dict[str, str]:
    """md5 semua berkas yang TIDAK boleh berubah di M4 (dibandingkan sebelum vs sesudah run).
    cache/: hanya *.npy di tingkat atas (embedding train/val); subfolder cache/dryrun/ dibuat M4 dan tidak dilindungi."""
    berkas = [p for d in (HASIL_M1, HASIL_M2, HASIL_M3) for p in sorted(d.rglob("*"))
              if p.is_file() and ".ipynb_checkpoints" not in p.parts]
    berkas += sorted(CACHE.glob("*.npy"))
    nb = REPO / "notebooks"
    berkas += [p for p in (nb / "m1_baseline.ipynb", nb / "m2_adapter.ipynb", nb / "m3_kasus_sulit.ipynb",
                           BOBOT_V3, DATA / "train.csv", DATA / "val.csv") if p.exists()]
    return {str(p.relative_to(REPO)): md5_berkas(p) for p in berkas}


def bandingkan_potret(sebelum: dict, sesudah: dict) -> dict:
    return {"n_berkas": len(sebelum),
            "berubah": sorted(k for k in sebelum if k in sesudah and sesudah[k] != sebelum[k]),
            "hilang": sorted(set(sebelum) - set(sesudah)), "baru": sorted(set(sesudah) - set(sebelum))}


def simpan_verifikasi(hasil: dict, ctx: dict, potret_awal: dict, t0: float) -> dict:
    """Menggabungkan hasil (a)-(d) + bukti embedding beku dan berkas dilindungi tidak berubah, lalu menulis
    results/m4/verifikasi_identik.json. Path absolut TIDAK ditulis ke berkas. Tidak ada yang 'diakali':
    bila ada yang tidak identik, statusnya tertulis apa adanya."""
    emb_tetap = md5_embedding(ctx["emb"]) == ctx["md5_emb_awal"]
    banding = bandingkan_potret(potret_awal, potret_dilindungi())
    berkas_tetap = not (banding["berubah"] or banding["hilang"] or banding["baru"])
    laporan = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "lingkungan": info_lingkungan(),
               "sistem": "V3 linear + guru EN, seed 0 (dikunci 19 Nov 2026)",
               "status": {b: h["lolos"] for b, h in hasil.items()}, "hasil": hasil,
               "embedding_beku_tidak_berubah": emb_tetap, "berkas_dilindungi": banding,
               "berkas_dilindungi_tidak_berubah": berkas_tetap,
               "semua_lolos": bool(all(h["lolos"] for h in hasil.values()) and emb_tetap and berkas_tetap),
               "detik": round(time.time() - t0, 1), "atribusi": ATRIBUSI}
    HASIL_M4.mkdir(parents=True, exist_ok=True)
    p = HASIL_M4 / "verifikasi_identik.json"
    p.write_text(json.dumps(laporan, indent=2, ensure_ascii=False, default=float))
    print(f"tersimpan: {p.relative_to(REPO)} | status {laporan['status']} | embedding beku tetap {emb_tetap} | "
          f"berkas dilindungi tetap {berkas_tetap} ({banding['n_berkas']} berkas)")
    return laporan


def jalankan_verifikasi(bagian=("a", "b", "c", "d")) -> dict:
    """Versi satu perintah: (a)-(d) berurutan, lalu simpan_verifikasi."""
    t0 = time.time()
    potret_awal = potret_dilindungi()
    ctx = siapkan_data()
    fungsi = {"a": verifikasi_a, "b": verifikasi_b, "c": verifikasi_c, "d": verifikasi_d}
    hasil = {}
    for b in bagian:
        hasil[b] = fungsi[b](ctx)
        print(f"{hasil[b]['cek']}: {'LOLOS' if hasil[b]['lolos'] else 'TIDAK IDENTIK'}")
    return simpan_verifikasi(hasil, ctx, potret_awal, t0)
