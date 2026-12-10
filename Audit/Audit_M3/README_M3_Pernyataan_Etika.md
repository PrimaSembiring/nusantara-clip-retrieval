# M3 — Pernyataan Etika dan Limitasi Sistem

**Mata kuliah:** IF25-40304 Pembelajaran Mesin Multimodal (Ganjil 2026/2027), Institut Teknologi Sumatera
**Kelompok:** 08
**Dosen pengampu:** I Wayan Wiprayoga Wisesa
**Tahap:** M3 · Pertemuan 13

## 1. Ringkasan

Folder ini berisi pernyataan etika dan limitasi untuk sistem pencarian gambar dan teks budaya Indonesia yang dibangun kelompok. Dokumen merangkum empat hal: kesenjangan kinerja antarbahasa, keterwakilan wilayah dan budaya pada data, kejujuran prosedur evaluasi (benchmark), serta batas penggunaan sistem. Angka audit data pada dokumen ini bersumber dari tahap M0, M1, M2, dan M4.

## 2. Struktur Folder

```
Audit_M3/
└── Pernyataan Etika & Keterwakilan data.docx   # pernyataan etika M3 (5 bagian)
```

## 3. Isi Dokumen

| Bagian | Pokok bahasan | Inti temuan |
| --- | --- | --- |
| 1 | Kesenjangan kinerja bahasa | Bahasa Inggris masih jauh lebih baik daripada bahasa Indonesia, dan adapter M2 hanya mempersempit selisih. |
| 2 | Keterwakilan wilayah dan budaya | Data condong ke Jawa, Bali, dan Sumatra, serta ke kategori kuliner. Indonesia Timur dan kategori ritual dan alat musik sangat sedikit. |
| 3 | Kejujuran benchmark | Pembagian data, penguncian parameter, dan celah kebocoran yang masih tersisa dijelaskan secara terbuka. |
| 4 | Limitasi sistem | Sistem lemah pada penanda budaya, pengikatan atribut, relasi dan negasi, serta bahasa daerah. |
| 5 | Atribusi | Sumber data, sitasi, dan lisensi. |

## 4. Angka Kunci

Angka berikut dikutip dari dokumen.

**Kesenjangan bahasa (val 275, skema ketat; selisih EN − ID pada baseline M1)**

| Metrik | EN | ID | Selisih | CI95 |
| --- | --- | --- | --- | --- |
| R@1 gambar→teks | 0,4400 | 0,2145 | 0,2255 | [0,1636; 0,2873] |
| R@1 teks→gambar | 0,3818 | 0,1964 | 0,1855 | [0,1309; 0,2400] |

- Selisih mAP@10: 0,2634 (gambar→teks) dan 0,2243 (teks→gambar).
- Dengan adapter V3 M2 (pendekatan c, rerata seed 0–4), selisih R@1 turun menjadi 0,1171 dan 0,0756, tetapi belum tertutup.
- Pada uji M3 (`svl_142113428`), CLIP Inggris membedakan Prambanan dari Borobudur (Δkos +0,0257), sedangkan V3 Indonesia gagal (−0,0148).

**Keterwakilan data (2.347 sampel: train 2.072, val 275)**

| Aspek | Temuan |
| --- | --- |
| Kolom `loc` hanya "Indonesia" | 97,0% train, 98,2% val |
| Caption yang menyebut wilayah | 32,6% dari data (43 nama wilayah) |
| Jawa | Jawa 162, Jakarta 102, Yogyakarta 80, Bandung 53 |
| Bali | 97 |
| Indonesia Timur | Kalimantan 14 (0,6%), Sulawesi 12 (0,5%), Papua 2, NTT 1, Maluku 0 |
| Kategori dominan | Kuliner 38,2% (train) |
| Kategori sangat kurang | Upacara/Ritual 0,9% (train); Alat Musik 0,2% (train), 0% (val) |

**Prosedur evaluasi**

- Train (2.072) dibagi menjadi 1.740 latih dan 332 dev (15%), berkelompok berdasarkan MD5 caption ID ternormalisasi, dengan 0 irisan identik.
- Parameter dan V3 seed 0 (dev 0,374954) dikunci lewat dev. Val (275) diuji sekali per seed, dengan 0 irisan `image_id` serta 0 duplikat MD5/SHA-256.
- Lima gambar M3 diambil dari dev dan dibekukan MD5 sebelum dijalankan. Test tidak disentuh.

**Celah yang masih tersisa (diakui dokumen)**

- 18 baris train dan 11 baris val punya caption ID identik lintas split. Uji kepekaan V3 tetap naik +0,0938 sampai +0,1114 pada R@1.
- 13 baris val dengan Jaccard ≥ 0,80.
- 1 kandidat mirip visual (pHash ≤ 6): Barong 143496781.
- Dugaan salah label kategori.
- Dev dipakai untuk *early stopping* M2 dan uji M3.

**Limitasi sistem**

- Arsitektur: adapter linear residual 512×512 (V3 seed 0, pendekatan c) di atas embedding beku, tanpa mengganti encoder (pendekatan a). Dual-encoder tanpa cross-attention tidak memulihkan komposisi atau kosakata lokal yang hilang di encoder asal.
- Penanda budaya: 0 dari 2 lolos (ondel-ondel Betawi→Bali P = 0,659 vs 0,202; Prambanan→Borobudur 0,449 vs 0,334).
- Pengikatan atribut: 3a/3b nyaris seri (|Δkos| < 0,0025).
- Relasi dan negasi: V3 lolos 4 dari 5 dengan selisih tipis (|Δkos| ≤ 0,0229); CLIP Inggris gagal di 1b dan 4b.
- Bahasa daerah: hanya 7 dari 2.072 baris latih berlabel Jawa, dan belum diuji.
- Skor P relatif terhadap tiga kandidat, bukan peluang mutlak, dan bisa tinggi saat salah (P = 0,659 di 5a).

## 5. Penggunaan yang Tidak Dianjurkan

Menurut dokumen, sistem tidak boleh dipercaya untuk:

1. budaya minoritas dan bahasa daerah,
2. kueri relasi atau negasi yang kompleks,
3. kurasi arsip tanpa verifikasi manusia.

Dampak yang diantisipasi: penutur non-Inggris dirugikan pada pencarian arsip museum, katalog wisata, dan edukasi budaya lokal.

## 6. Keterkaitan dengan Tahap Lain

| Angka di dokumen M3 | Sumber pendukung di arsip |
| --- | --- |
| 2.072 train, 275 val; 18/11 baris caption identik | M0 (`ML.ipynb`) dan M1 |
| `loc` hanya "Indonesia" 97,0% train; kuliner 38,2% | M0 dan M1 (`tabel2_kategori.csv`, `tabel_penyebutan_daerah.csv`) |
| 32,6% caption menyebut wilayah | M1 |
| 0 gambar identik, 1 kandidat mirip visual, uji kepekaan | M2 (`audit_out/ringkasan.json`) dan M4 |
| Skor R@1, mAP@10, Δkos, P, hasil uji M3 | Eksperimen model M1–M3; **tidak disertakan** pada arsip ini |

## 7. Catatan dan Keterbatasan

- Folder ini hanya berisi dokumen; tidak ada kode atau berkas data yang dapat dijalankan ulang.
- Angka kinerja model tidak dapat dicocokkan dengan berkas di arsip. Angka audit data (jumlah baris, persentase `loc` dan kategori, caption identik) konsisten dengan M0 dan M1.
- Bagian 3 dokumen berakhir tanpa tanda titik pada kalimat terakhir; perlu dirapikan sebelum pengumpulan.
- Kolom identitas kelompok pada dokumen tampil sebagai "⟦08⟧ · ⟦BADANG⟧" (tanda kurung placeholder tampaknya belum dihapus).

## 8. Atribusi Data

SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan dari SEACrowd/sea-vl_crowdsourcing, lisensi **CC BY-SA 4.0** (creativecommons.org/licenses/by-sa/4.0). Cahyawijaya et al. (2025), *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*, ACL. Seluruh hasil turunan dan kode yang dibagikan menggunakan lisensi yang sama (**CC BY-SA 4.0**).
