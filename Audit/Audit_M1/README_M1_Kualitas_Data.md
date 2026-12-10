# M1 — Laporan Kualitas Data (Peran 1: Data dan Etika Data)

**Mata kuliah:** IF25-40304 Pembelajaran Mesin Multimodal (Ganjil 2026/2027), Institut Teknologi Sumatera
**Kelompok:** 08 · **Penyusun:** Kristof Tsunami Ginting (Peran 1)
**Arsip:** `m1_peran1_Kristof.zip`

## 1. Ringkasan

Folder ini berisi hasil pemeriksaan kualitas data SEA-VL Indonesian subset sebelum data dipakai untuk pencarian lintas modal (gambar ↔ teks) pada tahap berikutnya. Pemeriksaan mencakup integritas pembagian data, mutu caption, sebaran kategori, keterwakilan wilayah, dan penyusunan dev split yang bebas kebocoran caption. Seluruh angka dihasilkan oleh notebook dengan `SEED = 42`, lalu diekspor ke folder `hasil_kualitas_data/`.

## 2. Struktur Folder

```
Kualitas data M1/
├── Laporan_Kualitas_Data_M1.ipynb          # notebook utama (sumber semua angka)
├── Laporan Kualitas Data — Tabel Checklist.pdf   # lembar checklist terjemahan dan label
└── hasil_kualitas_data/
    ├── tabel1_ringkasan_integritas.csv
    ├── tabel2_kategori.csv
    ├── tabel4_caption_identik.csv
    ├── tabel_kualitas_caption.csv
    ├── tabel_penyebutan_daerah.csv
    ├── caption_mirip_val_vs_train.csv
    ├── val_flag_bocor.csv
    ├── dev_split.csv
    ├── kandidat_label_janggal.csv
    ├── sampel_cek_label.csv
    └── sampel_cek_terjemahan.csv
```

## 3. Temuan Utama

Bagian ini merangkum angka yang tercatat pada keluaran notebook dan berkas CSV.

- **Ukuran data:** 2.072 baris train dan 275 baris val.
- **Integritas split:** tidak ada gambar duplikat di dalam split maupun lintas split (hash MD5). Namun terdapat 10 caption identik antara train dan val (melibatkan 18 baris train dan 11 baris val, atau 4,0% dari val).
- **Pengulangan caption:** 47 pengulangan di train dan 1 di val.
- **Caption mirip (TF-IDF n-gram karakter):** pada ambang kosinus 0,90 terdapat 15 baris val (5,5%) yang punya caption train mirip. Ambang lain: 0,99 → 11 baris; 0,95 → 12 baris; 0,80 → 24 baris.
- **Mutu caption:** tidak ada caption kosong. Caption Indonesia identik dengan Inggris pada 9 baris train dan 2 baris val; caption Indonesia kurang dari 3 kata ada 16 baris (train).
- **Kategori:** didominasi kuliner (38,2% train). Tujuh dari sebelas kategori memiliki minimal 10 baris val sehingga layak dilaporkan per kategori; kategori jarang adalah flora/fauna, transportasi, upacara/ritual, dan alat musik.
- **Wilayah:** kolom `loc` hanya berisi "Indonesia" pada 97,0% baris train dan 98,2% baris val. Dari daftar nama daerah yang dipindai, hanya 32,6% caption yang menyebut wilayah, dengan dominasi Jawa, Jakarta, dan Bali.
- **Dev split berkelompok:** caption train yang mirip digabung menjadi 2.011 kluster, lalu dibagi dengan `StratifiedGroupKFold` (7 lipatan) menjadi 1.776 baris *fit* dan 296 baris *dev*. Kolom `split_dev` pada `dev_split.csv` menandai bagian dev.
- **Kandidat label janggal:** heuristik kata kunci menghasilkan 181 kandidat (164 train, 17 val). Kandidat ini hanya petunjuk dan harus diverifikasi manual.

## 4. Deskripsi Berkas

| Berkas | Isi |
| --- | --- |
| `tabel1_ringkasan_integritas.csv` | Ringkasan duplikat, pengulangan, dan caption identik lintas split |
| `tabel2_kategori.csv` | Jumlah dan persentase kategori per split, serta penanda kelayakan pelaporan (`MIN_VAL = 10`) |
| `tabel4_caption_identik.csv` | Daftar caption identik train–val beserta kategorinya |
| `tabel_kualitas_caption.csv` | Statistik mutu caption Indonesia dan Inggris |
| `tabel_penyebutan_daerah.csv` | Jumlah caption yang menyebut tiap daerah atau kelompok budaya |
| `caption_mirip_val_vs_train.csv` | Pasangan caption val–train yang mirip pada ambang 0,90 |
| `val_flag_bocor.csv` | Penanda baris val yang bocor; dipakai untuk melaporkan Recall pada seluruh val dan pada val bersih |
| `dev_split.csv` | Pembagian fit/dev berkelompok untuk pemilihan konfigurasi |
| `kandidat_label_janggal.csv` | Kandidat label kategori yang tidak konsisten (belum diverifikasi) |
| `sampel_cek_label.csv`, `sampel_cek_terjemahan.csv` | Sampel 30 baris untuk pemeriksaan manual; kolom penilaian (`keliru?`, `tepat?`) pada arsip ini masih kosong |

## 5. Cara Menjalankan Ulang

1. Siapkan folder `bundle-mahasiswa/` (berisi `images/`, `train.csv`, dan `val.csv`) di direktori yang sama dengan notebook. Folder ini **tidak** disertakan dalam arsip.
2. Pasang pustaka yang dibutuhkan: `numpy`, `pandas`, `scikit-learn`, `scipy`.
3. Jalankan seluruh sel `Laporan_Kualitas_Data_M1.ipynb` dari atas ke bawah.
4. Hasil tabel akan tertulis ke `hasil_kualitas_data/`.

## 6. Catatan dan Keterbatasan

- Ambang kemiripan caption (`THR = 0,90`) ditetapkan sebelum melihat kinerja model.
- Penilaian manual (terjemahan dan label) bersifat sampel kecil (n = 30) sehingga tidak mewakili seluruh data.
- Heuristik label hanya menunjuk kandidat, bukan bukti salah label.
- Persentase cakupan wilayah merupakan batas bawah karena terbatas pada daftar daerah yang dipindai.

## 7. Atribusi Data

SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), lisensi **CC BY-SA 4.0**. Cahyawijaya et al. (2025), *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*, ACL.
