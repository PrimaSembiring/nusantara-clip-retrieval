# Log keputusan

Catatan keputusan penting beserta alasannya.

## Repo

| Keputusan | Alasan |
|---|---|
| Kode bersama dipisah ke `pipeline/`; notebook hanya memanggil dan menampilkan | Satu sumber kode untuk semua tahap, jadi perbaikan cukup dilakukan di satu tempat |
| Path relatif terhadap repo (`data/`, `cache/`); dataset dihubungkan dengan symlink `data` | Bisa dijalankan di komputer lain tanpa mengedit kode, dan tidak ada path pribadi di repo |
| Perangkat dipilih otomatis (GPU bila ada, selain itu CPU) | Lebih cepat di laptop sendiri, tetap bisa jalan tanpa GPU |
| Dataset, cache `.npy`, bobot model, dan kredensial tidak di-commit | Dataset bukan milik saya; cache dan bobot bisa dibuat ulang |
| Berkas hasil yang memuat caption atau gambar dataset (per query, contoh query, PNG) tidak di-commit; hanya tabel ringkas | Menjaga repo tetap ringan dan tidak menyebarkan ulang isi dataset |
| Contoh query dan contoh gagal tetap **ditampilkan di notebook** (caption dan gambar), dengan atribusi CC BY-SA 4.0 di judul notebook dan di setiap gambar | Inti analisis kualitatif harus terlihat; lisensi dataset mengizinkannya asal diberi atribusi |
| Notebook final dijalankan dengan `jupyter nbconvert --execute` dari cache kosong | Nomor eksekusi berurutan, tidak ada sisa sesi, dan waktu run dari nol tercatat |

## M1: Baseline

| Keputusan | Alasan |
|---|---|
| Encoder dibekukan; M1 tidak melatih apa pun | M1 mengukur kemampuan model apa adanya sebagai titik awal pembanding |
| Gambar dan teks EN: CLIP ViT-B/32. Teks ID: clip-ViT-B-32-multilingual-v1 | Encoder multibahasa sudah disejajarkan ke ruang CLIP (512 dimensi), jadi teks ID bisa langsung dibandingkan dengan gambar |
| Embedding dinormalisasi; skor = perkalian titik | Dengan norma 1, kosinus sama dengan perkalian titik, sehingga semua skor cukup dihitung dengan satu perkalian matriks |
| Cache embedding `.npy`, nama berkas memuat md5 urutan `image_id` | Encoder cukup dijalankan sekali; cache otomatis tidak terpakai bila data berubah |
| Mode ketat (hanya pasangan asli yang benar) sebagai angka utama; mode longgar (caption identik juga benar) sebagai pelengkap | Mode ketat adalah definisi standar; mode longgar menunjukkan pengaruh caption kembar |
| Skor seri diputus pesimis (kandidat salah ditaruh di atas yang benar) | Angka tidak terbantu oleh kebetulan urutan baris |
| mAP@10; dengan satu jawaban benar per query nilainya sama dengan MRR@10 | Dicatat supaya tidak disalahartikan |
| Language gap EN−ID dengan CI95 bootstrap (2000×, seed 0) | Untuk tahu apakah selisihnya konsisten atau hanya kebetulan sampel |
| 10 contoh query diambil acak dari train (seed 0) | Validation tidak dipakai memilih apa pun; contoh tidak dipilih-pilih |
| Contoh gagal dipilih dengan aturan tetap: 2 kegagalan terdekat ke peringkat 1, ditambah 1 terparah | Supaya contoh tidak dipilih secara manual |
| Diagnostik: caption EN juga di-encode dengan encoder multibahasa | Memisahkan efek encoder dari efek bahasa dalam language gap |
| Contoh query memakai `argsort` stabil, bukan seri pesimis | Mengikuti kode asli; bagian ini ilustrasi, bukan angka resmi, dan seri persis di galeri 2072 gambar praktis tidak terjadi |
| Sel verifikasi di akhir notebook membandingkan hasil dengan angka asli dan **melaporkan** selisihnya, tidak menghentikan notebook | Run di GPU boleh berbeda di digit akhir; perbedaan dicatat, bukan disembunyikan. Hasil: identik (selisih 0) |
| Cache tidak mencatat perangkat; saat ganti CPU ↔ GPU, folder `cache/` dihapus dulu | Kalau tidak, cache dari perangkat lama terbaca dan encoder tidak dijalankan di perangkat baru |

## M2
- Dua notebook resmi (adapter V1/V2 dan V3 guru) dilebur menjadi `notebooks/m2_adapter.ipynb`. Kode bersama dipindah ke `pipeline/` (`adapter.py`, `split.py`, `train.py`).
- Nama bentrok setelah peleburan diganti: `infonce_v3`, `latih_v3`, `cari_v3`, `KISI_V3`, `DETIK_KISI_V3`, `biaya_latih_v3`. Logika tidak berubah.
- Embedding dibangun ulang di CPU (`cache/`), pelatihan di GPU. Cache GPU lama tidak dipakai (alasan: lihat sel C3).
- V2 memilih `wd 0,0` (id 42), resmi `wd 0,1` (id 43). Selisih skor dev sekitar 1e-4, jauh di bawah sd antar-seed, jadi dilaporkan sebagai seri statistik dan tidak dipaksa sama.
- `dev_split.csv` identik dengan resmi pada `image_id`, `bagian`, `hash_mod_100`. Berkas resmi punya satu kolom tambahan (`kelompok_caption`), sehingga md5 berkas berbeda. Identitas dibuktikan pada isi.
- Dihilangkan dari versi resmi: asersi md5 `hipotesis_v3.md` (berkas tidak ada di repo) dan uji kepekaan V3.
- `torch.load(..., map_location="cpu")` ditambahkan karena bobot disimpan dari model GPU. Perangkat di metadata dibaca dari `cfg.DEVICE`.
- Commit `2d8cc4f` menulis "identik dengan hasil resmi". Klaim itu terlalu kuat: epoch dan skor latih_sub sama, skor_dev berbeda 0,000753. Riwayat tidak ditulis ulang. Koreksi ada di sini dan di README.
- Aturan "meyakinkan" (> 2 sd) dan CI95 bootstrap kadang tidak sejalan (mis. R@5/R@10 V3 − V1). Dasar klaim di laporan adalah CI95.