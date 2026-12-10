# M2 — Audit Leakage (Peran 1: Data dan Etika Data)

**Mata kuliah:** IF25-40304 Pembelajaran Mesin Multimodal (Ganjil 2026/2027), Institut Teknologi Sumatera
**Kelompok:** 08
**Arsip:** `Audit_m2.zip`

## 1. Ringkasan

Folder ini memuat audit kebocoran data (*leakage*) untuk varian M2, yaitu encoder multibahasa pengganti dikombinasikan dengan adapter di atas representasi beku. Tujuan audit adalah memastikan bahwa varian M2 tidak melihat `val.csv` saat dilatih maupun disetel. Selain itu, audit menandai baris val yang berisiko membuat skor menjadi terlalu optimistis, sehingga tim dapat melaporkan hasil pada seluruh val dan pada val bersih.

## 2. Struktur Folder

```
Audit_m2/
├── audit_leakage_m2 (1).ipynb      # notebook audit
├── audit_out/
│   ├── ringkasan.json              # ringkasan angka untuk laporan
│   ├── val_dengan_penanda.csv      # seluruh val + kolom penanda audit
│   ├── baris_val_bermasalah.csv    # baris val yang ditandai
│   └── id_val_bersih.txt           # image_id val bersih (untuk Peran 4)
└── anotasi/
    ├── anotasi_label.csv           # hasil tinjauan manual label (30 sampel)
    └── anotasi_terjemahan.csv      # hasil tinjauan manual terjemahan (30 sampel)
```

## 3. Metode Audit

Notebook memeriksa enam hal berurutan, mulai dari data hingga ringkasan laporan.

1. **Gambar:** hash SHA-256 untuk gambar identik, dan dHash 64-bit (ambang jarak Hamming ≤ 6) untuk gambar hampir kembar.
2. **Caption:** kecocokan identik dan kemiripan TF-IDF n-gram karakter (ambang ≥ 0,90) pada caption Indonesia dan Inggris.
3. **Irisan id:** id `fit` dan `dev` tidak boleh beririsan dengan val.
4. **Tinjauan kode:** pencarian baris yang menyebut `val`, *early stopping*, atau pemilihan model; hasilnya ditinjau manual.
5. **Kontrol label diacak:** adapter dilatih dengan pasangan teks–gambar yang diacak, dan Recall@1 pada val harus mendekati tebakan acak 1/N.
6. **Ringkasan:** angka diekspor ke `ringkasan.json`.

## 4. Hasil

Angka berikut berasal dari `audit_out/ringkasan.json` dan keluaran notebook.

| Pemeriksaan | Hasil |
| --- | --- |
| Baris train / val | 2.072 / 275 |
| Gambar val identik dengan train (hash) | 0 |
| Gambar val hampir kembar (dHash ≤ 6) | 1 |
| Caption Indonesia identik train–val (baris val) | 11 |
| Caption Indonesia mirip (≥ 0,90) | 14 |
| Caption Inggris identik / mirip | 11 / 13 |
| Baris val bermasalah | **16 dari 275** |
| Baris val bersih | **259** |
| Baris kode yang ditinjau | 13 |

Dua pemeriksaan **belum dapat dijalankan** pada arsip ini. Pertama, irisan id `fit`/`dev` dengan val berstatus "BELUM ADA" karena berkas `runs/fit_ids.txt` dan `runs/dev_ids.txt` tidak tersedia saat eksekusi. Kedua, kontrol label diacak dilewati karena cache embedding belum ada dan fungsi `latih_adapter` belum dihubungkan dengan pipeline kelompok.

## 5. Anotasi Manual

Dua berkas pada folder `anotasi/` masing-masing berisi 30 sampel yang dinilai manual.

- **Label kategori:** 28 sampel dinilai keliru dan 2 ambigu.
- **Terjemahan caption:** 27 sampel dinilai tepat dan 3 kurang tepat.

## 6. Cara Menjalankan Ulang

1. Siapkan folder `bundle-mahasiswa/` (berisi `train.csv`, `val.csv`, dan `images/`) di direktori kerja.
2. Pasang pustaka: `numpy`, `pandas`, `pillow`, `scikit-learn`.
3. Sesuaikan konfigurasi pada sel 0 (`TRAIN_CSV`, `VAL_CSV`, `IMG_ROOT`, nama kolom, `CAP_THR`, `PHASH_THR`, `FIT_IDS`, `DEV_IDS`, `CODE_DIR`).
4. Jalankan seluruh sel. Untuk kontrol label diacak, sediakan `cache/emb_encoder_pengganti.npz` (berisi `img_tr`, `txt_tr`, `img_va`, `txt_va` yang sudah dinormalisasi L2) dan isi fungsi `latih_adapter`.

## 7. Cara Membaca Hasil

- Hash identik, atau id `fit`/`dev` beririsan dengan val: **GAGAL**, varian terdampak harus diulang.
- Gambar atau caption mirip: **catat dan laporkan**; tabel M2 dilaporkan dua kali (seluruh val dan val bersih dari `id_val_bersih.txt`).
- Kontrol label diacak jauh di atas 1/N: curigai kebocoran atau galat pipeline sebelum angka dipakai.
- Data pra-latih encoder tidak dapat diaudit; hal ini dicatat sebagai keterbatasan.

## 8. Atribusi Data

SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), lisensi **CC BY-SA 4.0**. Cahyawijaya et al. (2025), ACL.
