# M0 — Pemeriksaan Awal Data (Audit Integritas dan Sebaran)

**Mata kuliah:** IF25-40304 Pembelajaran Mesin Multimodal (Ganjil 2026/2027), Institut Teknologi Sumatera
**Kelompok:** 08

## 1. Ringkasan

Folder ini berisi pemeriksaan awal (M0) terhadap SEA-VL Indonesian subset sebelum data dipakai untuk pencarian lintas modal (gambar ↔ teks). Pemeriksaan dilakukan lewat satu notebook pendek yang menjawab tiga pertanyaan dasar: apakah ada gambar duplikat di dalam maupun lintas split, apakah ada caption yang sama antara train dan val, dan bagaimana sebaran kategori serta wilayah (`loc`) pada kedua split. Temuan awal ini menjadi dasar audit yang lebih mendalam pada M1 (kualitas data), M2 dan M4 (kebocoran), serta M3 (pernyataan etika).

## 2. Struktur Folder

```
Audit_M0/
└── ML.ipynb      # notebook pemeriksaan awal (2 sel berisi kode, 1 sel kosong)
```

Notebook tidak menulis berkas keluaran. Seluruh hasil hanya tercetak di sel notebook.

## 3. Metode

| Sel | Pemeriksaan |
| --- | --- |
| 1 | Membaca `train.csv` dan `val.csv` dari `bundle-mahasiswa/`, menghitung hash MD5 tiap gambar (path gambar digabung dengan folder `bundle-mahasiswa/`), lalu menghitung duplikat gambar dalam train, duplikat dalam val, gambar yang sama lintas split, kolom `caption_id` yang sama lintas split, proporsi `category` per split, dan 10 nilai `loc` terbanyak pada train. |
| 2 | Menampilkan baris train dan val yang `caption_id`-nya muncul di kedua split (berkas, caption, kategori). |

Kolom yang dipakai: `file`, `caption_id`, `category`, `loc`.

## 4. Temuan Utama

Angka berikut diambil dari keluaran notebook.

| Pemeriksaan | Hasil |
| --- | --- |
| Baris train / val | 2.072 / 275 |
| Gambar duplikat dalam train (MD5) | 0 |
| Gambar duplikat dalam val (MD5) | 0 |
| Gambar sama lintas train dan val | 0 |
| Caption (`caption_id`) sama lintas train dan val | **10 caption unik** |
| Baris yang terlibat | 18 baris train dan 11 baris val |

**Sebaran kategori** (proporsi per split):

| Kategori | Train | Val |
| --- | --- | --- |
| kuliner | 0,382 | 0,385 |
| lain-lain | 0,190 | 0,189 |
| tarian | 0,117 | 0,116 |
| arsitektur/bangunan | 0,086 | 0,087 |
| wayang/seni | 0,064 | 0,065 |
| tempat/alam | 0,062 | 0,062 |
| pakaian/tekstil | 0,045 | 0,044 |
| flora/fauna | 0,028 | 0,029 |
| transportasi | 0,014 | 0,015 |
| upacara/ritual | 0,009 | 0,007 |
| alat musik | 0,002 | tidak ada |

**Sebaran wilayah (`loc`, train):** nilai "Indonesia" saja muncul pada 2.010 dari 2.072 baris (sekitar 97,0%). Sisanya berupa kombinasi negara Asia Tenggara, misalnya "Indonesia, Malaysia" (19 baris) dan "Indonesia, Malaysia, Singapore" (17 baris). Kolom ini hampir tidak membedakan daerah di dalam Indonesia.

**Pengamatan dari daftar caption yang bocor** (sel 2):

- Caption yang sama terutama berasal dari objek yang difoto berulang, misalnya Kompleks Candi Prambanan, Pantai Wohkudu, Desa adat Sade, dan Taman Nasional Bromo Tengger Semeru. Karena itu hash gambar berbeda, sedangkan caption identik.
- Beberapa label kategori pada daftar tersebut tampak janggal, misalnya "Taman Nasional Bromo Tengger Semeru" berkategori `kuliner`, "Desa adat Sade" berkategori `pakaian/tekstil`, dan "Coto Makassar" berkategori `lain-lain`. Ini pengamatan awal dan belum diverifikasi manual pada M0.

## 5. Implikasi untuk Tahap Berikutnya

- **Tidak ada kebocoran gambar identik**, tetapi **ada kebocoran caption** (10 caption, 11 baris val atau sekitar 4,0% val). Skor pada val perlu dilaporkan dua kali: seluruh val dan val bersih (ditindaklanjuti pada M1, M2, dan M4).
- Sebaran kategori train dan val hampir sama, sehingga val cukup mewakili train, tetapi kategori jarang (transportasi, upacara/ritual, alat musik) terlalu sedikit untuk dilaporkan per kategori.
- Kolom `loc` tidak bisa dipakai sebagai ukuran keterwakilan daerah. Keterwakilan wilayah perlu diukur dari isi caption (dikerjakan pada M1 dan dirangkum pada M3).
- Pemeriksaan M0 memakai hash MD5, yang hanya menangkap gambar identik byte-per-byte. Gambar hampir kembar baru diperiksa pada M2 dan M4 lewat pHash/dHash.

## 6. Cara Menjalankan Ulang

1. Siapkan folder `bundle-mahasiswa/` (berisi `images/`, `train.csv`, dan `val.csv`) di direktori yang sama dengan notebook. Folder ini **tidak** disertakan dalam arsip.
2. Pasang pustaka: `pandas` (selain itu hanya pustaka standar `hashlib` dan `os`).
3. Jalankan sel 1 dan sel 2 dari atas ke bawah.

## 7. Catatan dan Keterbatasan

- Notebook tidak menetapkan `SEED` karena tidak ada langkah acak.
- Kecocokan caption diukur dengan kesamaan string persis. Caption yang hanya mirip tidak terdeteksi di M0.
- Keluaran `loc` pada notebook terpotong setelah beberapa baris, dan hanya train yang ditampilkan.
- Sel ketiga kosong dan bisa dihapus.

## 8. Atribusi Data

SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), lisensi **CC BY-SA 4.0**. Cahyawijaya et al. (2025), *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*, ACL.
