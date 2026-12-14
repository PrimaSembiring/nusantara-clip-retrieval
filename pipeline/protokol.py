# Data: SEA-VL Indonesian subset (CC BY-SA 4.0), Cahyawijaya et al., ACL 2025
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd

from .config import REPO, HASIL_M4, KOL, ATRIBUSI
from .data import _kolom_norm
from .metrics import evaluasi, A_ID
from .split import aturan_dev_split
from .train import siapkan_data_latih, latih_v3_terkunci
from .adapter import terapkan
from .sistem import md5_berkas, info_lingkungan
from .verifikasi import md5_embedding

KOL_KATEGORI = "category"
K_FOLD_SPLIT = 3
SEEDS_SPLIT = (0, 1, 2, 3, 4)
AMBANG_N_KECIL = 50          # kategori dengan n < 50 baris: "n kecil, deskriptif"
AMBANG_KOS_GAMBAR = 0.95     # indikator gambar mirip latih-uji (ambang audit M1)
BERKAS_RENCANA_SPLIT = ("aturan_split_m4.md", "hipotesis_split_m4.md")
BERKAS_BEKU_SPLIT = "pembekuan_split.json"
TOL = 1e-12


# md5 gabungan semua pipeline/*.py
def md5_kode() -> str:
    h = hashlib.md5()
    for p in sorted((REPO / "pipeline").glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


# Bekukan rencana (md5 + waktu) sekali; berikutnya hanya dicocokkan
def bekukan_rencana(nama_berkas=BERKAS_RENCANA_SPLIT, nama_beku: str = BERKAS_BEKU_SPLIT, catatan: str | None = None) -> dict:
    p_beku = HASIL_M4 / nama_beku
    for nama in nama_berkas:
        assert (HASIL_M4 / nama).exists(), f"{nama} belum ada di results/m4/: tulis dulu sebelum dibekukan"
    if p_beku.exists():
        beku = periksa_rencana(nama_berkas, nama_beku)
        print(f"rencana sudah dibekukan {beku['waktu']}: hanya dicocokkan | md5 {beku['md5']}")
        return beku
    beku = {"waktu": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "md5": {nama: md5_berkas(HASIL_M4 / nama) for nama in nama_berkas},
            "catatan": catatan or f"rencana ({', '.join(nama_berkas)}) dibekukan sebelum pemeriksaan/eksperimen dijalankan"}
    p_beku.write_text(json.dumps(beku, indent=2, ensure_ascii=False))
    print(f"DIBEKUKAN {beku['waktu']} | md5 {beku['md5']}")
    return beku


# Rencana harus sudah dibekukan dan isinya tidak berubah
def periksa_rencana(nama_berkas=BERKAS_RENCANA_SPLIT, nama_beku: str = BERKAS_BEKU_SPLIT) -> dict:
    p_beku = HASIL_M4 / nama_beku
    assert p_beku.exists(), f"{nama_beku} belum ada: bekukan aturan dan hipotesis DULU"
    beku = json.loads(p_beku.read_text())
    for nama in nama_berkas:
        assert md5_berkas(HASIL_M4 / nama) == beku["md5"][nama], f"{nama} berubah sesudah dibekukan"
    return beku


# Kategori terbesar dulu -> fold yang paling kecil
def fold_grouped_kategori(d: pd.DataFrame, k: int = K_FOLD_SPLIT) -> tuple[np.ndarray, pd.DataFrame]:
    n = d[KOL_KATEGORI].value_counts()
    urut = sorted(n.items(), key=lambda x: (-x[1], x[0]))
    isi, peta = [0] * k, {}
    for kat, m in urut:
        f = min(range(k), key=lambda j: (isi[j], j))
        peta[kat] = f
        isi[f] += m
    tabel = pd.DataFrame([{"kategori": kat, "n": int(m), "fold": peta[kat]} for kat, m in urut])
    return d[KOL_KATEGORI].map(peta).to_numpy(), tabel


# Permutasi acak dipotong ke ukuran fold grouped
def fold_random(n_baris: int, ukuran, seed: int) -> np.ndarray:
    assert sum(ukuran) == n_baris
    perm = np.random.default_rng(seed).permutation(n_baris)
    fold, awal = np.empty(n_baris, dtype=int), 0
    for f, m in enumerate(ukuran):
        fold[perm[awal:awal + m]] = f
        awal += m
    return fold


# % caption uji yang ada di latih dan % gambar uji yang mirip latih
def indikator_leakage(d: pd.DataFrame, E: np.ndarray, uji: np.ndarray, latih: np.ndarray) -> dict:
    cap = _kolom_norm(d, "caption_id").values
    cap_sama = np.isin(cap[uji], cap[latih])
    kos_maks = (E[uji] @ E[latih].T).max(axis=1)
    return {"pct_caption_sama_di_latih": float(cap_sama.mean() * 100),
            "pct_gambar_mirip_di_latih": float((kos_maks >= AMBANG_KOS_GAMBAR).mean() * 100)}


# Satu fold uji: latih V3, evaluasi V3 dan baseline
def satu_run_split(train: pd.DataFrame, emb: dict, fold: np.ndarray, f: int, skema: str, seed: int):
    uji, latih_semua = np.where(fold == f)[0], np.where(fold != f)[0]
    d_l = train.iloc[latih_semua].reset_index(drop=True)
    is_dev = (aturan_dev_split(d_l)["bagian"] == "dev").values
    il, idv = np.where(~is_dev)[0], np.where(is_dev)[0]
    data = siapkan_data_latih(d_l, emb["E_tr"][latih_semua], emb["Ti_tr"][latih_semua], emb["Te_tr"][latih_semua], il, idv)
    model, info = latih_v3_terkunci(data, seed)
    d_u = train.iloc[uji].reset_index(drop=True)
    E_u, Ti_u, Te_u = emb["E_tr"][uji], emb["Ti_tr"][uji], emb["Te_tr"][uji]
    baris, perq = [], []
    for sistem, T in (("V3", terapkan(model, Ti_u)), ("baseline", Ti_u)):
        tab, rank = evaluasi(E_u, T, Te_u, d_u, sistem, seed, split=f"train/{skema}/fold{f}")
        for _, r in tab[tab["arah"].isin(A_ID) & (tab["mode"] == "ketat")].iterrows():
            baris.append({"skema": skema, "seed": seed, "fold": f, "sistem": sistem, "arah": r["arah"],
                          "n_galeri": len(uji), **{k: r[k] for k in KOL}})
        for arah in A_ID:
            perq.append(pd.DataFrame({"skema": skema, "seed": seed, "fold": f, "sistem": sistem, "arah": arah,
                                      "image_id": d_u["image_id"].values, "kategori": d_u[KOL_KATEGORI].values,
                                      "peringkat": rank[(arah, "ketat")]}))
    run = {"skema": skema, "seed": seed, "fold": f, "n_uji": len(uji), "n_latih": len(il), "n_dev": len(idv),
           **{k: info[k] for k in ("skor_dev", "skor_dev_awal", "epoch_terbaik", "epoch_jalan")},
           "detik_latih": round(info["detik"], 1), **indikator_leakage(train, emb["E_tr"], uji, latih_semua)}
    return baris, pd.concat(perq, ignore_index=True), run


# Metrik ketat dari peringkat jawaban benar
def metrik_dari_peringkat(r) -> dict:
    r = np.asarray(r)
    return {"R@1": float((r <= 1).mean()), "R@5": float((r <= 5).mean()), "R@10": float((r <= 10).mean()),
            "mAP@10": float(np.where(r <= 10, 1.0 / r, 0.0).mean())}


def _rerata_sd(df: pd.DataFrame, kunci: list[str]) -> pd.DataFrame:
    g = df.groupby(kunci, sort=False)[KOL]
    hasil = g.mean().add_suffix("_rerata").join(g.std(ddof=1).add_suffix("_sd")).reset_index()
    return hasil.join(df.groupby(kunci, sort=False)["seed"].nunique().rename("n_seed").reset_index(drop=True))


# Hipotesis: selisih > 0 di kedua arah ID pada >= 4 dari 5 seed
def evaluasi_hipotesis_split(gab: pd.DataFrame) -> pd.DataFrame:
    p = gab.pivot_table(index=["seed", "arah"], columns=["skema", "sistem"], values="mAP@10")
    kasus = {"H1: V3 random > grouped": p[("random", "V3")] - p[("grouped", "V3")],
             "H2: baseline random > grouped": p[("random", "baseline")] - p[("grouped", "baseline")],
             "H3: (V3-baseline) random > grouped": (p[("random", "V3")] - p[("random", "baseline")])
                                                    - (p[("grouped", "V3")] - p[("grouped", "baseline")])}
    baris = []
    for nama, s in kasus.items():
        per_arah = {a: int((s.xs(a, level="arah") > 0).sum()) for a in A_ID}
        baris.append({"hipotesis": nama, "metrik": "mAP@10 ketat, gabungan semua query",
                      **{f"seed_positif_{a}": v for a, v in per_arah.items()},
                      **{f"selisih_rerata_{a}": float(s.xs(a, level="arah").mean()) for a in A_ID},
                      "status": "terdukung" if all(v >= 4 for v in per_arah.values()) else "tidak terdukung"})
    return pd.DataFrame(baris)


# Eksperimen random vs grouped (2 skema x 3 fold x 5 seed)
def jalankan_random_vs_grouped(ctx: dict, seeds=SEEDS_SPLIT) -> dict:
    beku = periksa_rencana()
    t0 = time.time()
    train, emb = ctx["train"], ctx["emb"]
    md5_emb = md5_embedding(emb)
    fold_g, tabel_g = fold_grouped_kategori(train)
    ukuran = [int((fold_g == f).sum()) for f in range(K_FOLD_SPLIT)]
    tabel_g.to_csv(HASIL_M4 / "split_grouped_kategori.csv", index=False)
    pembagian = pd.DataFrame({"image_id": train["image_id"], "kategori": train[KOL_KATEGORI], "fold_grouped": fold_g})
    semua_baris, semua_perq, semua_run = [], [], []
    for seed in seeds:
        fold_r = fold_random(len(train), ukuran, seed)
        pembagian[f"fold_random_seed{seed}"] = fold_r
        for skema, fold in (("random", fold_r), ("grouped", fold_g)):
            for f in range(K_FOLD_SPLIT):
                b, q, r = satu_run_split(train, emb, fold, f, skema, seed)
                semua_baris += b; semua_perq.append(q); semua_run.append(r)
                print(f"seed {seed} | {skema:7s} | fold {f} | uji {r['n_uji']} latih {r['n_latih']} dev {r['n_dev']} "
                      f"| epoch {r['epoch_terbaik']}/{r['epoch_jalan']} | {r['detik_latih']} s")
    per_fold = pd.DataFrame(semua_baris)
    perq = pd.concat(semua_perq, ignore_index=True)
    runs = pd.DataFrame(semua_run)
    # cek: metrik dari peringkat = metrik per fold
    for (sk, sd, f, si, a), g in perq.groupby(["skema", "seed", "fold", "sistem", "arah"]):
        acuan = per_fold[(per_fold.skema == sk) & (per_fold.seed == sd) & (per_fold.fold == f)
                         & (per_fold.sistem == si) & (per_fold.arah == a)].iloc[0]
        m = metrik_dari_peringkat(g["peringkat"])
        assert all(abs(m[k] - acuan[k]) <= TOL for k in KOL), (sk, sd, f, si, a)
    # gabungan semua query per skema dan seed
    gab = (perq.groupby(["skema", "seed", "sistem", "arah"], sort=False)["peringkat"]
           .apply(lambda r: pd.Series(metrik_dari_peringkat(r))).unstack().reset_index())
    ringkasan = _rerata_sd(gab, ["skema", "sistem", "arah"])
    # tabel utama: random, grouped, selisih
    utama = []
    for (si, a), g in gab.groupby(["sistem", "arah"], sort=False):
        r_, g_ = g[g.skema == "random"].set_index("seed")[KOL], g[g.skema == "grouped"].set_index("seed")[KOL]
        for nama, x in (("random split", r_), ("grouped split", g_), ("selisih (random - grouped)", r_ - g_)):
            utama.append({"sistem": si, "arah": a, "skema": nama, "n_seed": len(x),
                          **{f"{k}_rerata": float(x[k].mean()) for k in KOL}, **{f"{k}_sd": float(x[k].std(ddof=1)) for k in KOL}})
    utama = pd.DataFrame(utama)
    # analisis tambahan: V3 - baseline pada bagian uji yang sama
    pv = gab.set_index(["skema", "seed", "arah", "sistem"])[KOL].unstack("sistem")
    dv = pd.concat({k: pv[(k, "V3")] - pv[(k, "baseline")] for k in KOL}, axis=1).reset_index()
    selisih_adapter = _rerata_sd(dv, ["skema", "arah"])
    # per kategori (dari peringkat per query), n dan tanda n kecil
    pk = (perq.groupby(["skema", "seed", "sistem", "arah", "kategori"], sort=False)["peringkat"]
          .apply(lambda r: pd.Series(metrik_dari_peringkat(r))).unstack().reset_index())
    per_kat = _rerata_sd(pk, ["skema", "sistem", "arah", "kategori"])
    n_kat = train[KOL_KATEGORI].value_counts()
    per_kat.insert(4, "n", per_kat["kategori"].map(n_kat).astype(int))
    per_kat["catatan"] = np.where(per_kat["n"] < AMBANG_N_KECIL, "n kecil, deskriptif", "-")
    hip = evaluasi_hipotesis_split(gab)
    leak = runs.groupby(["skema", "fold"])[["pct_caption_sama_di_latih", "pct_gambar_mirip_di_latih"]].agg(["mean", "std"])
    leak.columns = [f"{a}_{b}" for a, b in leak.columns]
    leak = leak.reset_index()
    assert md5_embedding(emb) == md5_emb, "embedding berubah"
    keluaran = {"split_pembagian.csv": pembagian, "split_hasil_per_fold.csv": per_fold, "split_per_query.csv": perq,
                "split_run.csv": runs, "split_gabungan_per_seed.csv": gab, "split_ringkasan.csv": ringkasan,
                "split_tabel_utama.csv": utama, "split_selisih_v3_baseline.csv": selisih_adapter,
                "split_per_kategori.csv": per_kat, "split_indikator_leakage.csv": leak,
                "split_evaluasi_hipotesis.csv": hip}
    for nama, df in keluaran.items():
        df.to_csv(HASIL_M4 / nama, index=False)
    meta = {"waktu_selesai": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "detik": round(time.time() - t0, 1),
            "lingkungan": info_lingkungan(), "md5_kode": md5_kode(), "perangkat_latih": "cpu, 1 thread, deterministik",
            "pembekuan_rencana": beku, "seeds": list(seeds), "ukuran_fold": ukuran, "n_pelatihan": len(runs),
            "data": "train.csv saja (val dan test tidak dipakai)", "berkas": list(keluaran), "atribusi": ATRIBUSI}
    (HASIL_M4 / "split_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"selesai: {len(runs)} pelatihan, {meta['detik']} s | {len(keluaran)} CSV + split_metadata.json di results/m4/")
    return {**{k.removesuffix(".csv"): v for k, v in keluaran.items()}, "metadata": meta}
