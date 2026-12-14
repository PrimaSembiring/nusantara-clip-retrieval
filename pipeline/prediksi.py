# Data: SEA-VL Indonesian subset (CC BY-SA 4.0), Cahyawijaya et al., ACL 2025
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA, CACHE, CACHE_DRYRUN, HASIL_M4, MODEL_GAMBAR
from .embedding import encode_gambar, get_model, muat_atau_hitung
from .metrics import metrik
from .sistem import pastikan_sistem_dikunci, encode_query, terapkan_adapter, md5_berkas, info_lingkungan
from .verifikasi import seri_target
from .leakage import hash_berkas
from .protokol import md5_kode

ARAH_DIDUKUNG = {   # arah -> (jenis query, bahasa teks, jenis galeri / bahasa teks galeri)
    "teks_ID->gambar": ("teks", "id", "gambar"),
    "teks_EN->gambar": ("teks", "en", "gambar"),
    "gambar->teks_ID": ("gambar", None, "id"),
    "gambar->teks_EN": ("gambar", None, "en"),
}
KOLOM_PENGAJUAN = ("arah", "query_id", "rank", "hasil_id")   # kerangka hasil_test_kelompok_NN.csv = pengumuman LMS
K_TEST = 10
NAMA_PENGAJUAN = "hasil_test_kelompok_08.csv"                # ter-ignore git
BERKAS_BEKU_PRED = "pembekuan_prediksi.json"                 # ter-ignore git
LOG_PRED = "log_prediksi.jsonl"                              # ter-ignore git
BERKAS_DRYRUN = "dryrun_dev.json"
BERKAS_HASH_TEST = "leakage_hash_test.json"                  # ter-ignore git
CACHE_TEST = CACHE / "test"                                  # embedding galeri test (repo: ikut di-ignore)


def _test_dir(test_dir) -> Path:
    assert test_dir is not None, "test_dir wajib diberikan (repo tidak memuat bundle test)"
    return Path(test_dir).expanduser().resolve()


# Encode gambar di luar cache train/val (cache harus terpisah)
def embed_gambar_berkas(ids, files, folder_data, folder_cache, nama: str) -> np.ndarray:
    folder_cache = Path(folder_cache)
    assert folder_cache.resolve() != CACHE.resolve(), "cache prediksi harus terpisah dari cache/ train/val"
    kunci = hashlib.md5("|".join(map(str, ids)).encode()).hexdigest()[:8]
    p = folder_cache / f"{nama}_{kunci}__gambar__{MODEL_GAMBAR.split('/')[-1]}.npy"
    return muat_atau_hitung(p, lambda: encode_gambar(get_model(MODEL_GAMBAR), list(files), folder=folder_data))


# Top-k per query dengan V3 seed 0; seri -> urutan galeri
def buat_prediksi(kueri: pd.DataFrame, galeri: pd.DataFrame, k: int = K_TEST, folder_data=None, folder_cache=None,
                  nama: str = "test", kol_id_galeri: str = "image_id"):
    pastikan_sistem_dikunci()
    hasil, skor = [], {}
    ids = galeri[kol_id_galeri].to_numpy()
    for arah, q in kueri.groupby("arah", sort=False):
        assert arah in ARAH_DIDUKUNG, f"arah tidak dikenal: {arah}"
        jenis_q, bhs_q, jenis_g = ARAH_DIDUKUNG[arah]
        if jenis_q == "teks":
            Q = encode_query(q["teks"].tolist(), bhs_q, "V3")
            G = embed_gambar_berkas(ids, galeri["file"], folder_data, folder_cache, f"{nama}_galeri")
        else:
            Q = embed_gambar_berkas(q["query_id"], q["file"], folder_data, folder_cache, f"{nama}_kueri")
            G = encode_query(galeri["teks"].tolist(), jenis_g, "V3")
        S = Q @ G.T
        top = np.argsort(-S, axis=1, kind="stable")[:, :k]
        hasil.append(pd.DataFrame({"arah": arah, "query_id": np.repeat(q["query_id"].to_numpy(), top.shape[1]),
                                   "rank": np.tile(np.arange(1, top.shape[1] + 1), len(q)), "hasil_id": ids[top].reshape(-1)}))
        skor[arah] = S
    pred = pd.concat(hasil, ignore_index=True)
    urut = {qid: i for i, qid in enumerate(kueri["query_id"])}
    pred = pred.assign(_u=pred["query_id"].map(urut)).sort_values(["_u", "rank"], kind="stable").drop(columns="_u")
    return pred.reset_index(drop=True)[list(KOLOM_PENGAJUAN)], skor


# Cek format berkas pengajuan
def validasi_prediksi(pred: pd.DataFrame, kueri: pd.DataFrame, id_galeri, k: int = K_TEST,
                      kolom=KOLOM_PENGAJUAN) -> dict:
    cek = {"kolom_tepat": list(pred.columns) == list(kolom)}
    p = pred.set_axis(list(KOLOM_PENGAJUAN), axis=1) if len(pred.columns) == len(kolom) else pred
    arah_q = dict(zip(kueri["query_id"], kueri["arah"]))
    cek |= {"tanpa_nilai_kosong": not bool(p.isna().any().any()),
            "jumlah_baris": len(p) == len(kueri) * k,
            "query_id_lengkap_dan_unik": bool(kueri["query_id"].is_unique and set(p["query_id"]) == set(kueri["query_id"])),
            "arah_sesuai_kueri": bool((p["arah"] == p["query_id"].map(arah_q)).all()),
            "arah_dikenal": bool(p["arah"].isin(list(ARAH_DIDUKUNG)).all()),
            "rank_1_sampai_k": bool(p.groupby("query_id")["rank"].apply(
                lambda r: sorted(int(x) for x in r) == list(range(1, k + 1))).all()),
            "hasil_id_di_galeri": bool(p["hasil_id"].isin(set(map(str, id_galeri))).all()),
            "tanpa_duplikat_hasil_per_query": not bool(p.duplicated(["query_id", "hasil_id"]).any())}
    cek["lolos"] = all(cek.values())
    return cek


def baca_pengajuan(p, kolom=KOLOM_PENGAJUAN) -> pd.DataFrame:
    return pd.read_csv(p, dtype={kolom[0]: str, kolom[1]: str, kolom[3]: str}, keep_default_na=False, na_values=[""])


# Uji skrip prediksi di dev (4 arah); test tidak disentuh
def dry_run_dev(ctx: dict, k: int = K_TEST) -> dict:
    t0 = time.time()
    train, emb, idv = ctx["train"], ctx["emb"], ctx["idx_dev"]
    d = train.iloc[idv].reset_index(drop=True)
    fc = CACHE_DRYRUN
    T_v3 = terapkan_adapter(emb["Ti_tr"][idv])
    acuan = {"teks_ID->gambar": T_v3 @ emb["E_tr"][idv].T, "teks_EN->gambar": emb["Te_tr"][idv] @ emb["E_tr"][idv].T,
             "gambar->teks_ID": emb["E_tr"][idv] @ T_v3.T, "gambar->teks_EN": emb["E_tr"][idv] @ emb["Te_tr"][idv].T}
    ringkas, semua_pred = [], []
    for arah, (jenis_q, bhs, jenis_g) in ARAH_DIDUKUNG.items():
        qid = [f"dev_{arah}_{i:03d}" for i in range(len(d))]
        if jenis_q == "teks":
            kueri = pd.DataFrame({"query_id": qid, "arah": arah, "teks": d["caption_id" if bhs == "id" else "caption_en"]})
            galeri = pd.DataFrame({"image_id": d["image_id"], "file": d["file"]})
        else:
            kueri = pd.DataFrame({"query_id": qid, "arah": arah, "file": d["file"]})
            galeri = pd.DataFrame({"image_id": d["image_id"], "teks": d["caption_id" if jenis_g == "id" else "caption_en"]})
        pred, skor = buat_prediksi(kueri, galeri, k, DATA, fc, "dryrun_dev")
        p_csv = fc / f"dryrun_{arah.replace('->', '_ke_')}.csv"
        pred.to_csv(p_csv, index=False, lineterminator="\n")
        baca = baca_pengajuan(p_csv)
        cek = validasi_prediksi(baca, kueri, galeri["image_id"], k)
        # jawaban query ke-i = galeri ke-i
        jawab = dict(zip(qid, d["image_id"]))
        r = baca.assign(benar=baca["hasil_id"] == baca["query_id"].map(jawab))
        rank_csv = r[r.benar].set_index("query_id")["rank"].reindex(qid).fillna(k + 1).to_numpy()
        # gerbang: CSV = top-k dari skor sendiri
        urut = np.argsort(-skor[arah], axis=1, kind="stable")
        rank_skor = np.minimum(np.argmax(urut == np.arange(len(d))[:, None], axis=1) + 1, k + 1)
        m_csv = {f"R@{kk}": float((rank_csv <= kk).mean()) for kk in (1, 5, 10)}
        m_skor = {f"R@{kk}": float((rank_skor <= kk).mean()) for kk in (1, 5, 10)}
        # info: dibanding evaluasi dari cache/
        S_ref = acuan[arah]
        m_ref, _ = metrik(S_ref, np.eye(len(d), dtype=bool))
        top_ref = np.argsort(-S_ref, axis=1, kind="stable")[:, :k]
        ringkas.append({"arah": arah, "n_query": len(kueri), "n_galeri": len(galeri), "format_lolos": cek["lolos"],
                        **{f"cek_{a}": b for a, b in cek.items() if a != "lolos"},
                        "csv_sama_dengan_skor": bool((rank_csv == rank_skor).all()),
                        **{f"{a}_csv": v for a, v in m_csv.items()}, **{f"{a}_dari_skor": v for a, v in m_skor.items()},
                        **{f"{a}_evaluasi_cache_pesimis": m_ref[a] for a in m_csv},
                        "query_seri_di_target_cache": seri_target(S_ref)["seri_persis"],
                        "query_top10_identik_dengan_cache": int((top_ref == urut[:, :k]).all(axis=1).sum()),
                        "selisih_skor_maks_vs_cache": float(np.abs(skor[arah] - S_ref).max())})
        semua_pred.append(baca)
    tab = pd.DataFrame(ringkas)
    lap = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "detik": round(time.time() - t0, 1),
           "split": f"dev (bagian train, {len(d)})", "seed": 0, "sistem": "V3 seed 0 (dikunci)", "k": k,
           "md5_kode": md5_kode(), "lingkungan": info_lingkungan(),
           "lolos": bool(tab["format_lolos"].all() and tab["csv_sama_dengan_skor"].all()),
           "per_arah": tab.to_dict("records"), "catatan": "test tidak dibaca; skrip yang sama dipakai untuk test"}
    HASIL_M4.mkdir(parents=True, exist_ok=True)
    (HASIL_M4 / BERKAS_DRYRUN).write_text(json.dumps(lap, indent=2, ensure_ascii=False, default=float))
    tab.to_csv(HASIL_M4 / "dryrun_dev_ringkasan.csv", index=False)
    print(f"dry-run dev: {'LOLOS' if lap['lolos'] else 'GAGAL'} | 4 arah | {lap['detik']} s -> results/m4/{BERKAS_DRYRUN}")
    return {"ringkasan": tab, "laporan": lap}


def _catat_log(isi: dict) -> None:
    HASIL_M4.mkdir(parents=True, exist_ok=True)
    with open(HASIL_M4 / LOG_PRED, "a", encoding="utf-8") as f:
        f.write(json.dumps({"waktu": time.strftime("%Y-%m-%d %H:%M:%S %Z"), **isi}, ensure_ascii=False) + "\n")


# Prediksi test SATU KALI (tidak dijalankan di repo)
def prediksi_test(test_dir, k: int = K_TEST, kolom=KOLOM_PENGAJUAN, nama: str = NAMA_PENGAJUAN,
                  arah_diizinkan=("teks_ID->gambar",)) -> dict:
    td = _test_dir(test_dir)
    p_beku, p_csv = HASIL_M4 / BERKAS_BEKU_PRED, HASIL_M4 / nama
    assert not p_beku.exists(), f"prediksi test SUDAH dibekukan ({p_beku.name}); tidak boleh dijalankan ulang"
    md5_k = md5_kode()
    dr = json.loads((HASIL_M4 / BERKAS_DRYRUN).read_text()) if (HASIL_M4 / BERKAS_DRYRUN).exists() else {}
    assert dr.get("lolos") and dr.get("md5_kode") == md5_k, "dry-run dev harus LOLOS dengan kode pipeline/ yang sama"
    sidik = pastikan_sistem_dikunci()
    p_k, p_g = td / "kueri-test.csv", td / "galeri-test.csv"
    kueri, galeri = pd.read_csv(p_k, dtype=str), pd.read_csv(p_g, dtype=str)
    assert list(kueri.columns) == ["query_id", "arah", "teks"] and list(galeri.columns) == ["image_id", "file"], "kolom bundle tak terduga"
    assert kueri["query_id"].is_unique and galeri["image_id"].is_unique and not kueri.isna().any().any()
    assert set(kueri["arah"]) <= set(arah_diizinkan), f"arah di kueri di luar yang diizinkan: {sorted(set(kueri['arah']))}"
    hilang = [f for f in galeri["file"] if not (td / f).exists()]
    assert not hilang, f"{len(hilang)} gambar galeri tidak ditemukan"
    _catat_log({"peristiwa": "mulai", "md5_kode": md5_k, "k": k, "kolom": list(kolom)})
    try:
        pred, _ = buat_prediksi(kueri, galeri, k, td, CACHE_TEST, "test")
        pred.columns = list(kolom)
        pred.to_csv(p_csv, index=False, lineterminator="\n")
        cek = validasi_prediksi(baca_pengajuan(p_csv, kolom), kueri, galeri["image_id"], k, kolom)
        assert cek["lolos"], f"validasi format GAGAL: {cek}"
    except Exception as e:
        _catat_log({"peristiwa": "gagal", "galat": f"{type(e).__name__}: {e}"})
        raise
    beku = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "berkas": nama, "kolom": list(kolom), "k": k,
            "arah": sorted(set(kueri["arah"])), "n_query": len(kueri), "n_galeri": len(galeri), "n_baris": len(pred),
            "md5": {"csv": md5_berkas(p_csv), "kueri_test": md5_berkas(p_k), "galeri_test": md5_berkas(p_g),
                    "kode": md5_k},
            "query_id": sorted(kueri["query_id"]), "galeri_id": sorted(galeri["image_id"]),
            "sistem": {"bobot": sidik["berkas"], "sha256_tensor_W": sidik["sha256_tensor_W"]},
            "validasi": cek, "lingkungan": info_lingkungan(), "cache_galeri": "cache/test",
            "catatan": "satu kali jalan; tanpa pelatihan, penyetelan, atau pemilihan; isi hasil tidak ditampilkan"}
    p_beku.write_text(json.dumps(beku, indent=2, ensure_ascii=False))
    _catat_log({"peristiwa": "dibekukan", "md5_csv": beku["md5"]["csv"]})
    print(f"prediksi test selesai dan DIBEKUKAN {beku['waktu']} | {beku['n_query']} query x top-{k} = {beku['n_baris']} baris "
          f"| validasi {'LOLOS' if cek['lolos'] else 'GAGAL'} | md5 {beku['md5']['csv']} -> results/m4/{nama}")
    return beku


# Cek md5 dan format prediksi yang sudah dibekukan
def periksa_prediksi_beku() -> dict | None:
    p_beku = HASIL_M4 / BERKAS_BEKU_PRED
    if not p_beku.exists():
        print("belum ada prediksi test yang dibekukan di folder ini (repo: memang tidak dijalankan)")
        return None
    b = json.loads(p_beku.read_text())
    p = HASIL_M4 / b["berkas"]
    md5_ok = md5_berkas(p) == b["md5"]["csv"]
    kueri = pd.DataFrame({"query_id": b["query_id"], "arah": b["arah"][0] if len(b["arah"]) == 1 else None})
    cek = validasi_prediksi(baca_pengajuan(p, b["kolom"]), kueri, b["galeri_id"], b["k"], b["kolom"])
    print(f"prediksi beku {b['waktu']} | md5 CSV {'SAMA' if md5_ok else 'BERUBAH'} | format {'LOLOS' if cek['lolos'] else 'GAGAL'} "
          f"| {b['n_query']} query x top-{b['k']} = {b['n_baris']} baris")
    assert md5_ok and cek["lolos"], "berkas prediksi beku berubah atau formatnya tidak valid"
    return {"pembekuan": {x: b[x] for x in ("waktu", "berkas", "kolom", "k", "arah", "n_query", "n_galeri", "n_baris", "md5")},
            "validasi": cek}


# Hash gambar train/val vs test, hanya sesudah prediksi dibekukan
def audit_hash_test(test_dir=None, ulang: bool = False) -> dict | None:
    if not (HASIL_M4 / BERKAS_BEKU_PRED).exists():
        print("audit hash test ditunda: prediksi test belum dibekukan di folder ini (repo: memang tidak dijalankan)")
        return None
    p_out = HASIL_M4 / BERKAS_HASH_TEST
    if p_out.exists() and not ulang:
        hasil = json.loads(p_out.read_text())
        print(f"audit hash test (tersimpan {hasil['waktu']}): sama dengan train {hasil['hash_sama_dengan_train']}, "
              f"val {hasil['hash_sama_dengan_val']}, duplikat dalam test {hasil['hash_duplikat_dalam_test']}")
        return hasil
    td = _test_dir(test_dir)
    galeri = pd.read_csv(td / "galeri-test.csv", dtype=str)
    h_test = pd.Series([hash_berkas(td / f) for f in galeri["file"]], index=galeri["image_id"])
    ref = pd.read_csv(HASIL_M4 / "leakage_hash_gambar.csv")
    sama = [{"test_image_id": t, "split": s, "image_id": i} for t, h in h_test.items()
            for s, i in ref.loc[ref.sha256_berkas == h, ["split", "image_id"]].itertuples(index=False)]
    hasil = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "metode": "sha256 isi berkas gambar",
             "dijalankan_sesudah": json.loads((HASIL_M4 / BERKAS_BEKU_PRED).read_text())["waktu"],
             "hash_sama_dengan_train": sum(1 for x in sama if x["split"] == "train"),
             "hash_sama_dengan_val": sum(1 for x in sama if x["split"] == "val"),
             "hash_duplikat_dalam_test": int(h_test.duplicated().sum()), "pasangan_sama": sama,
             "catatan": "hanya dilaporkan; prediksi dan sistem tidak diubah; embedding test tidak dipakai"}
    p_out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False))
    print(f"audit hash test: sama dengan train {hasil['hash_sama_dengan_train']}, val {hasil['hash_sama_dengan_val']}, "
          f"duplikat dalam test {hasil['hash_duplikat_dalam_test']} -> results/m4/{BERKAS_HASH_TEST}")
    return hasil
