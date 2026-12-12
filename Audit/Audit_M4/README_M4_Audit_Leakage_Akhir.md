# M4 — Audit Leakage Akhir, Revisi Lengkap (Peran 1: Data dan Etika Data)

**Mata kuliah:** IF25-40304 Pembelajaran Mesin Multimodal (Ganjil 2026/2027), Institut Teknologi Sumatera
**Kelompok:** 08
**Arsip:** `M4_Peran1_Audit_Leakage_Revisi_Lengkap_.zip`

## 1. Ringkasan

Folder ini memuat audit kebocoran akhir untuk protokol M4. Audit mempertahankan pemeriksaan M2, lalu menambahkan verifikasi integritas data, kemiripan caption dan gambar, embedding CLIP dengan cache berbasis *fingerprint*, tinjauan manual kandidat kebocoran, serta checklist penggunaan validation dan test privat. Seluruh bukti diekspor sebagai CSV bernomor di folder `hasil_audit_m4_peran1_revisi/`.

## 2. Struktur Folder

```
├── M4_Peran1_Audit_Leakage_Revisi_Lengkap_FIX1.ipynb   # notebook audit (±16 MB karena keluaran tersimpan)
└── hasil_audit_m4_peran1_revisi/
    ├── 01–01c   identitas dan integritas data
    ├── 02, 02b  kemiripan caption Indonesia dan Inggris (Jaccard)
    ├── 03, 04   hash piksel dan pHash gambar
    ├── 05, 05b  embedding CLIP: top-3 train–val dan dalam train
    ├── 06, 06a, 06b   tinjauan manual (gabungan, caption, gambar)
    ├── 07, 17   checklist penggunaan validation dan test privat
    ├── 08, 09, 10     verifikasi konfigurasi M2, pencarian hiperparameter, uji kepekaan
    ├── 11       ringkasan leakage
    ├── 12, 13   metadata reproduksibilitas dan revision model
    ├── 14–16    audit pipeline dan checkpoint M4 (kosong)
    ├── cache_embedding_clip/       # cache embedding (.npz dan .json)
    └── backup-tidak dipakai/       # versi lama berkas 06; jangan dipakai
```

## 3. Hasil Utama

Bagian ini menyajikan hasil dari `11_ringkasan_leakage.csv`, lalu hasil tinjauan manual.

**Integritas data.** MD5 `train.csv` (2.072 baris) dan `val.csv` (275 baris) cocok dengan metadata M2. Tidak ada `image_id` yang sama lintas split dan tidak ada hash piksel identik lintas split (2.347 dari 2.347 gambar ditemukan).

**Kandidat kebocoran.**

| Pemeriksaan | Jumlah | Status |
| --- | --- | --- |
| Caption ID identik (nilai unik) | 10 | Perlu ditinjau |
| Baris val dengan caption ID identik | 11 | Perlu ditinjau |
| Caption ID Jaccard ≥ 0,80 | 15 | Perlu ditinjau |
| Embedding cosine ≥ 0,95 | 6 | Perlu ditinjau |
| Embedding cosine ≥ 0,90 | 23 | Perlu ditinjau |

Notebook mencatat selisih 2 baris pada Jaccard ID (15 pada M4 dibanding 13 pada M2) yang dikaitkan dengan perbedaan normalisasi tanda hubung dan tanda baca.

**Tinjauan manual.** Pemeriksa (inisial KTG, 4 Desember 2026) menilai 38 pasangan kandidat, terdiri atas 15 caption dan 23 gambar. Hasilnya, 30 pasangan dinyatakan bocor (17 *near-duplicate* dan 13 sesi foto yang sama) dan 8 pasangan bukan bocor. Tindakan yang dicatat adalah menghapus atau memindahkan pasangan bocor ke split yang sama, dan mempertahankan pasangan yang bukan bocor. Perlu dicatat bahwa keluaran notebook yang tersimpan masih menunjukkan kolom keputusan kosong; keputusan tersebut diisi pada CSV setelah notebook dijalankan.

**Uji kepekaan M2 (`10_audit_kepekaan_m2.csv`).** Penghapusan baris bocor tidak menghilangkan keunggulan adapter. Pada V3, R@1 gambar→teks ID naik +0,1084 dari baseline pada pengukuran utama, +0,1114 pada uji A (val tanpa caption yang ada di train), dan +0,0938 pada uji B (latih tanpa caption yang ada di val). Uji B memakai informasi val untuk membuang baris latih sehingga hanya berfungsi sebagai audit, bukan angka utama.

## 4. Butir yang Belum Dapat Diverifikasi

Audit ini jujur membedakan bukti yang tersedia dari klaim yang belum terbukti. Lima butir pada checklist proses menunjukkan tiga terverifikasi dan dua belum, sedangkan checklist yang lebih rinci (`17_checklist_validation_test.csv`) mencatat butir berikut belum dapat diverifikasi karena skrip dan artefak M4 tidak disertakan.

- Skrip training M4 tidak memakai validation untuk gradien atau tuning.
- Test privat tidak dipakai untuk tuning atau pemilihan model.
- Checkpoint yang dipakai prediksi adalah V3 *seed* 0 konfigurasi ID 7, dan skrip prediksi memuat checkpoint yang sama dengan yang diverifikasi.

Selain itu, audit mencatat satu pengecualian pada butir yang terverifikasi: berkas `hipotesis_v3.md` menunjukkan bahwa perumusan hipotesis V3 dipengaruhi pengamatan performa val pada varian sebelumnya (*val-peeking* tingkat desain). Pencarian hiperparameter V3 sendiri tetap memakai dev. Berkas `14_audit_pipeline_m4.csv`, `15_audit_checkpoint_m4.csv`, dan `16_metadata_checkpoint_m4.csv` kosong karena alasan yang sama, dan komponen "Model M4", "Preprocessing M4", serta "Revision sumber kode M4" pada berkas 13 masih berstatus belum dicatat.

## 5. Cara Menjalankan Ulang

1. Siapkan `bundle-mahasiswa/` (berisi `train.csv`, `val.csv`, dan `images/`) serta folder `hasil_m2/` dari tahap M2. Keduanya tidak disertakan dalam arsip, dan path pada notebook saat ini mengarah ke `D:\Multimodal\...`, sehingga perlu disesuaikan di sel 0.
2. Pasang pustaka: `numpy`, `pandas`, `pillow`, `sentence-transformers`, `torch`.
3. Untuk melengkapi butir yang belum terverifikasi, letakkan skrip `.py`/`.ipynb` M4 pada `M4_SOURCE_DIR` dan checkpoint pada `M4_ARTIFACT_DIR`.
4. Jalankan seluruh sel. Embedding CLIP akan memakai cache bila *fingerprint* cocok; perubahan model, preprocessing, versi pustaka, urutan data, atau isi gambar menghasilkan kunci cache baru.
5. Isi kolom keputusan pada `06_tinjauan_manual.csv` bila ada kandidat baru, lalu muat kembali dengan `muat_hasil_tinjauan_manual()`.

## 6. Reproduksibilitas

Eksekusi terakhir tercatat pada 4 Desember 2026 (UTC) dengan Python 3.14.6, Windows 11, `sentence-transformers` 6.3.0, `torch` 2.15.0+cpu, dan `pillow` 12.3.0. Encoder gambar adalah `sentence-transformers/clip-ViT-B-32` (revision `main`, dimensi 512, *batch size* 32). *Fingerprint* cache adalah `42e02020…cf1d4`. Detail lengkap tersimpan di `12_metadata_reproduksibilitas.json`.

## 7. Atribusi Data

SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), lisensi **CC BY-SA 4.0**. Cahyawijaya et al. (2025), ACL.
