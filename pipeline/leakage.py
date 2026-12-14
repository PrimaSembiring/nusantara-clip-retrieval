# Data: SEA-VL Indonesian subset (CC BY-SA 4.0), Cahyawijaya et al., ACL 2025
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO, DATA, HASIL_M2, HASIL_M3, HASIL_M4, SHA256_W_DIKUNCI, ATRIBUSI
from .data import norm
from .split import aturan_dev_split
from .sistem import md5_berkas, muat_konfig_v3, info_lingkungan
from .protokol import KOL_KATEGORI, periksa_rencana, md5_kode

BERKAS_RENCANA_LEAK = ("aturan_leakage_m4.md",)
BERKAS_BEKU_LEAK = "pembekuan_leakage.json"
AMBANG_JACCARD = 0.80
AMBANG_KOS_TINGGI, AMBANG_KOS_SEDANG = 0.95, 0.90
FOLDER_PERAN1 = REPO / "Audit" / "Audit_M4" / "hasil_audit_m4_peran1_revisi"   # repo: lokasi keluaran audit Peran 1
KUNCI_SINKRON = ["n_train", "n_val", "md5_train", "md5_val", "image_id_sama_train_val", "hash_berkas_sama_train_val",
                 "hash_berkas_duplikat_dalam_train", "hash_berkas_duplikat_dalam_val", "hash_piksel_sama_train_val",
                 "caption_id_identik_baris_val", "caption_id_identik_nilai_unik", "caption_id_identik_baris_train",
                 "caption_en_identik_baris_val", "caption_en_identik_nilai_unik", "caption_en_identik_baris_train",
                 "jaccard_id_ge_080_baris_val", "jaccard_en_ge_080_baris_val", "kos_top1_ge_095_baris_val",
                 "kos_top1_ge_090_baris_val", "kos_dalam_train_top1_ge_095_baris_train",
                 "kos_dev_ke_latih_top1_ge_095_baris_dev", "kandidat_pasangan_caption", "kandidat_pasangan_gambar"]


def jaccard(a: set, b: set) -> float:
    gab = a | b
    return len(a & b) / len(gab) if gab else 0.0


# Jaccard terbesar tiap query terhadap ref; seri -> indeks terkecil
def jaccard_terbaik(query: list[str], ref: list[str]) -> tuple[np.ndarray, np.ndarray]:
    tok_r = [set(t.split()) for t in ref]
    skor, idx = np.zeros(len(query)), np.zeros(len(query), dtype=int)
    for i, q in enumerate(query):
        tq = set(q.split())
        js = [jaccard(tq, t) for t in tok_r]
        idx[i] = int(np.argmax(js))          # argmax mengambil indeks pertama bila seri
        skor[i] = js[idx[i]]
    return skor, idx


def caption_identik(c_tr: pd.Series, c_va: pd.Series) -> dict:
    s_tr, s_va = set(c_tr), set(c_va)
    return {"baris_val": int(c_va.isin(s_tr).sum()), "nilai_unik": len(s_tr & s_va),
            "baris_train": int(c_tr.isin(s_va).sum())}


def hash_berkas(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hash_piksel(p) -> str:
    from PIL import Image
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def angka_id(x) -> float:
    m = re.search(r"(\d+)", str(x))
    return float(m.group(1)) if m else np.nan


# Top-k per baris; seri -> indeks kolom terkecil
def top_k_stabil(S: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-S, axis=1, kind="stable")[:, :k]


def _baris_pasangan(jenis, vi, ti, train, val, jac, kos) -> dict:
    return {"jenis": jenis, "val_index": int(vi), "train_index": int(ti),
            "val_image_id": val["image_id"].iat[vi], "train_image_id": train["image_id"].iat[ti],
            "jaccard_id": float(jac), "kos": float(kos),
            "selisih_id": abs(angka_id(val["image_id"].iat[vi]) - angka_id(train["image_id"].iat[ti])),
            "kategori_val": val[KOL_KATEGORI].iat[vi], "kategori_train": train[KOL_KATEGORI].iat[ti],
            "caption_val": val["caption_id"].iat[vi], "caption_train": train["caption_id"].iat[ti],
            "keputusan": "BELUM DIPUTUSKAN", "tindakan": "dibiarkan dan dilaporkan", "catatan": "-"}


# Checklist: adakah penyetelan yang melihat val atau test
def checklist_penyetelan(ctx: dict) -> pd.DataFrame:
    train = ctx["train"]
    cari = pd.read_csv(HASIL_M2 / "pencarian_hiperparameter.csv")
    cari3 = pd.read_csv(HASIL_M2 / "v3_pencarian_hiperparameter.csv").assign(varian="V3")
    k12, k3 = json.loads((HASIL_M2 / "konfigurasi_terpilih.json").read_text()), muat_konfig_v3()
    semua = pd.concat([cari, cari3], ignore_index=True, sort=False)
    dev_saja = bool((semua["split_pemilih"] == "dev (bagian dari train)").all())
    rerata = semua.groupby(["varian", "id_konfig"])["skor_dev"].mean()
    argmax = {v: int(rerata[v].idxmax()) for v in ("V1", "V2", "V3")}
    json_id = {"V1": k12["V1"]["id_konfig"], "V2": k12["V2"]["id_konfig"], "V3": k3["V3"]["id_konfig"]}
    terbaik = {v: float(rerata[v].max()) for v in ("V1", "V2", "V3")}
    lintas = max(terbaik, key=terbaik.get)
    p_hip = HASIL_M2 / "hipotesis_v3.md"
    bukti_hip = ("hipotesis_v3.md: " + " ".join(l.strip() for l in p_hip.read_text(encoding="utf-8").splitlines()[4:6])
                 if p_hip.exists() else "hipotesis_v3.md tidak ada di repo (keputusan M2); urutan ini tercatat di "
                                         "docs/keputusan.md dan laporan (V3 ditulis 17 Nov 2026 setelah val V1/V2 dilihat)")
    verif = json.loads((HASIL_M4 / "verifikasi_identik.json").read_text()) if (HASIL_M4 / "verifikasi_identik.json").exists() else {}
    st = verif.get("status", {})
    d = verif.get("hasil", {}).get("d", {})
    sistem_ok = bool(verif) and all(st.get(b) for b in "abc") and bool(st.get("d") or d.get("keputusan_sama"))
    meta_split = json.loads((HASIL_M4 / "split_metadata.json").read_text()) if (HASIL_M4 / "split_metadata.json").exists() else {}
    kasus = pd.read_csv(HASIL_M3 / "kasus_sulit.csv")
    is_dev = (aturan_dev_split(train)["bagian"] == "dev").values
    kasus_di_dev = bool(set(kasus["image_id"]) <= set(train["image_id"].values[is_dev]))
    tidak_di_repo = ("TIDAK DIJALANKAN DI REPO", "prediksi test hanya dijalankan satu kali, di luar repo ini; repo publik tidak "
                                                 "memuat data, prediksi, atau turunan test")
    b = [
        ("Gradien hanya dari bagian latih", "TERVERIFIKASI",
         "latih_v3 hanya menerima potongan latih; dev untuk early stopping; logika = M2 (verifikasi (c) sha256 "
         f"identik: {st.get('c')})", "pipeline/train.py; results/m4/verifikasi_identik.json"),
        ("Hiperparameter per varian dipilih lewat dev", "TERVERIFIKASI" if dev_saja and argmax == json_id else "TIDAK COCOK",
         f"semua split_pemilih = dev: {dev_saja}; argmax rerata skor_dev {argmax} = id JSON {json_id} (results/m2 = run repo)",
         "results/m2/pencarian_hiperparameter.csv; v3_pencarian_hiperparameter.csv; *konfigurasi_terpilih.json"),
        ("Pemilihan lintas varian lewat rerata skor dev", "TERVERIFIKASI" if lintas == "V3" else "TIDAK COCOK",
         "rerata skor dev konfigurasi terpilih: " + ", ".join(f"{v} {s:.4f}" for v, s in sorted(terbaik.items(), key=lambda x: -x[1]))
         + f" -> {lintas}", "results/m2/pencarian_hiperparameter.csv; v3_pencarian_hiperparameter.csv"),
        ("V3 dirancang setelah hasil val V1/V2 dilihat", "MASIH LOLOS, DIUNGKAPKAN", bukti_hip, "docs/keputusan.md (M2)"),
        ("Pemakaian val lain", "DICATAT",
         "baseline M1 dievaluasi di val; evaluasi akhir sekali per seed setelah konfigurasi dikunci; uji kepekaan B "
         "membuang 18 baris latih berdasarkan val (run audit, bukan angka utama)",
         "results/m2/audit_leakage.csv; results/m2/audit_kepekaan.csv"),
        ("Sistem final = V3 seed 0, bobot identik", "TERVERIFIKASI" if sistem_ok else "BELUM",
         f"sha256 tensor W {SHA256_W_DIKUNCI[:12]}...; verifikasi (a)-(d) {st}; (d) keputusan sama: {d.get('keputusan_sama')}",
         "results/m4/verifikasi_identik.json"),
        ("Random vs grouped M4 hanya memakai train", "TERVERIFIKASI" if meta_split else "BELUM",
         meta_split.get("data", "split_metadata.json belum ada"), "results/m4/split_metadata.json"),
        ("Gambar kasus sulit M3 dari dev (bagian train)", "TERVERIFIKASI" if kasus_di_dev else "TIDAK COCOK",
         f"{kasus['image_id'].nunique()} gambar, semuanya di bagian dev: {kasus_di_dev}", "results/m3/kasus_sulit.csv; results/m2/dev_split.csv"),
        ("Test privat tidak dipakai untuk penyetelan", *tidak_di_repo, "-"),
        ("Duplikat gambar train/val <-> test (hash berkas, sesudah prediksi dibekukan)", *tidak_di_repo, "-"),
    ]
    return pd.DataFrame(b, columns=["pemeriksaan", "status", "bukti", "sumber"])


# Audit leakage akhir sesuai aturan_leakage_m4.md
def audit_leakage(ctx: dict) -> dict:
    beku = periksa_rencana(BERKAS_RENCANA_LEAK, BERKAS_BEKU_LEAK)
    t0 = time.time()
    train, val, emb = ctx["train"], ctx["val"], ctx["emb"]
    R = {"n_train": len(train), "n_val": len(val), "md5_train": md5_berkas(DATA / "train.csv"),
         "md5_val": md5_berkas(DATA / "val.csv"),
         "image_id_sama_train_val": len(set(train["image_id"]) & set(val["image_id"]))}
    # hash gambar
    hs = []
    for split, d in (("train", train), ("val", val)):
        for iid, f in zip(d["image_id"], d["file"]):
            hs.append({"split": split, "image_id": iid, "file": f, "sha256_berkas": hash_berkas(DATA / f),
                       "sha256_piksel": hash_piksel(DATA / f)})
    hs = pd.DataFrame(hs)
    ht, hv = hs[hs.split == "train"], hs[hs.split == "val"]
    R |= {"hash_berkas_sama_train_val": len(set(ht.sha256_berkas) & set(hv.sha256_berkas)),
          "hash_berkas_duplikat_dalam_train": int(ht.sha256_berkas.duplicated().sum()),
          "hash_berkas_duplikat_dalam_val": int(hv.sha256_berkas.duplicated().sum()),
          "hash_piksel_sama_train_val": len(set(ht.sha256_piksel) & set(hv.sha256_piksel))}
    # caption identik dan Jaccard (norm M2)
    n_tr = {k: train[k].map(norm) for k in ("caption_id", "caption_en")}
    n_va = {k: val[k].map(norm) for k in ("caption_id", "caption_en")}
    for k, nama in (("caption_id", "caption_id"), ("caption_en", "caption_en")):
        R |= {f"{nama}_identik_{s}": v for s, v in caption_identik(n_tr[k], n_va[k]).items()}
    j_id, ti_id = jaccard_terbaik(list(n_va["caption_id"]), list(n_tr["caption_id"]))
    j_en, ti_en = jaccard_terbaik(list(n_va["caption_en"]), list(n_tr["caption_en"]))
    R |= {"jaccard_id_ge_080_baris_val": int((j_id >= AMBANG_JACCARD).sum()),
          "jaccard_en_ge_080_baris_val": int((j_en >= AMBANG_JACCARD).sum())}
    # embedding gambar (cache/)
    S = emb["E_va"] @ emb["E_tr"].T
    top3 = top_k_stabil(S, 3)
    kos1 = S[np.arange(len(val)), top3[:, 0]]
    R |= {"kos_top1_ge_095_baris_val": int((kos1 >= AMBANG_KOS_TINGGI).sum()),
          "kos_top1_ge_090_baris_val": int((kos1 >= AMBANG_KOS_SEDANG).sum())}
    St = emb["E_tr"] @ emb["E_tr"].T
    np.fill_diagonal(St, -np.inf)
    tt1 = top_k_stabil(St, 3)
    R["kos_dalam_train_top1_ge_095_baris_train"] = int((St[np.arange(len(train)), tt1[:, 0]] >= AMBANG_KOS_TINGGI).sum())
    il, idv = ctx["idx_latih"], ctx["idx_dev"]
    kos_dev = (emb["E_tr"][idv] @ emb["E_tr"][il].T).max(axis=1)
    R["kos_dev_ke_latih_top1_ge_095_baris_dev"] = int((kos_dev >= AMBANG_KOS_TINGGI).sum())
    # dua daftar untuk tinjauan manual
    tok_tr = [set(t.split()) for t in n_tr["caption_id"]]
    tok_va = [set(t.split()) for t in n_va["caption_id"]]
    p_cap = pd.DataFrame([_baris_pasangan("caption", vi, ti_id[vi], train, val, j_id[vi], S[vi, ti_id[vi]])
                          for vi in np.where(j_id >= AMBANG_JACCARD)[0]])
    p_gam = pd.DataFrame([_baris_pasangan("gambar", vi, top3[vi, 0], train, val,
                                          jaccard(tok_va[vi], tok_tr[top3[vi, 0]]), kos1[vi])
                          for vi in np.where(kos1 >= AMBANG_KOS_SEDANG)[0]])
    p_cap = p_cap.sort_values(["jaccard_id", "kos"], ascending=False).reset_index(drop=True)
    p_gam = p_gam.sort_values(["kos", "jaccard_id"], ascending=False).reset_index(drop=True)
    R |= {"kandidat_pasangan_caption": len(p_cap), "kandidat_pasangan_gambar": len(p_gam)}
    # top-3 val->train (bukti lengkap)
    t3 = pd.DataFrame([{"val_image_id": val["image_id"].iat[vi], "peringkat": r + 1,
                        "train_image_id": train["image_id"].iat[top3[vi, r]], "kos": float(S[vi, top3[vi, r]])}
                       for vi in range(len(val)) for r in range(3)])
    ringkasan = pd.DataFrame({"kunci": KUNCI_SINKRON, "nilai": [R[k] for k in KUNCI_SINKRON]})
    checklist = checklist_penyetelan(ctx)
    keluaran = {"leakage_ringkasan.csv": ringkasan, "leakage_pasangan_caption.csv": p_cap,
                "leakage_pasangan_gambar.csv": p_gam, "leakage_hash_gambar.csv": hs, "leakage_top3_val_train.csv": t3,
                "leakage_checklist_penyetelan.csv": checklist}
    for nama, df in keluaran.items():
        df.to_csv(HASIL_M4 / nama, index=False)
    meta = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "detik": round(time.time() - t0, 1),
            "pembekuan_aturan": beku, "md5_kode": md5_kode(), "lingkungan": info_lingkungan(),
            "data": "train.csv dan val.csv; test tidak dipakai", "embedding": "cache/ (tidak dihitung ulang)",
            "berkas": list(keluaran), "rancangan": "audit Peran 1, diimplementasikan ulang", "atribusi": ATRIBUSI}
    (HASIL_M4 / "leakage_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"selesai: {len(keluaran)} CSV + leakage_metadata.json di results/m4/ | {meta['detik']} s")
    return {**{k.removesuffix(".csv"): v for k, v in keluaran.items()}, "metadata": meta}


# Cocokkan hasil dengan keluaran audit Peran 1
def bandingkan_dengan_peran1(folder=None, ringkasan: pd.DataFrame | None = None) -> pd.DataFrame | None:
    folder = FOLDER_PERAN1 if folder is None else Path(folder)
    wajib = ["ringkasan_sinkron.csv", "pasangan_caption.csv", "pasangan_gambar.csv"]
    if not all((folder / w).exists() for w in wajib):
        lok = folder.relative_to(REPO) if folder.is_relative_to(REPO) else folder.name
        print(f"Peran 1 belum menulis keluaran sesuai kontrak ({', '.join(wajib)}) di {lok}; pencocokan ditunda")
        return None
    kita = (pd.read_csv(HASIL_M4 / "leakage_ringkasan.csv") if ringkasan is None else ringkasan).astype({"nilai": str})
    mereka = pd.read_csv(folder / "ringkasan_sinkron.csv").astype({"nilai": str})
    c = kita.merge(mereka, on="kunci", how="outer", suffixes=("_kita", "_peran1"))
    c["sama"] = c["nilai_kita"] == c["nilai_peran1"]
    c["peran"] = np.where(c["kunci"] == "hash_piksel_sama_train_val", "pendukung", "utama")
    for jenis in ("caption", "gambar"):
        a = pd.read_csv(HASIL_M4 / f"leakage_pasangan_{jenis}.csv")
        b = pd.read_csv(folder / f"pasangan_{jenis}.csv")
        m = a.merge(b, on=["val_image_id", "train_image_id"], how="outer", suffixes=("_kita", "_peran1"), indicator=True)
        sama_daftar = bool((m["_merge"] == "both").all())
        sama_nilai = sama_daftar and bool((m["jaccard_id_kita"] == m["jaccard_id_peran1"]).all()
                                          and (np.abs(m["kos_kita"] - m["kos_peran1"]) <= 1e-6).all())
        c = pd.concat([c, pd.DataFrame([{"kunci": f"daftar pasangan_{jenis} (val_image_id, train_image_id, jaccard, kos)",
                                         "nilai_kita": len(a), "nilai_peran1": len(b), "sama": sama_daftar and sama_nilai,
                                         "peran": "utama"}])], ignore_index=True)
    utama_sama = bool(c.loc[c.peran == "utama", "sama"].all())
    print("SINKRON: semua angka utama dan daftar pasangan sama" if utama_sama else
          "TIDAK SINKRON: lihat baris sama = False, telusuri sebabnya (jangan memilih salah satu)")
    c.to_csv(HASIL_M4 / "leakage_sinkron_peran1.csv", index=False)
    return c
