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

## M3: Uji kasus sulit

| Keputusan | Alasan |
|---|---|
| Sistem yang diuji = V3 seed 0 dengan **bobot resmi** (`bobot/V3_seed0_resmi.pt`, salinan byte-identik berkas resmi; md5 `40018859…`, sha256 tensor W `67a14aed…`). Folder `bobot/` tidak di-commit | Bobot hasil latih ulang repo (GPU) tidak identik (sha256 `0154b893…`, norma Frobenius 17,6027 vs 17,7854). Aturan tahap belajar: bobot repo hanya dipakai bila sha256-nya identik. Bobot repo tetap dijalankan sebagai pembanding (bagian 7 notebook) |
| Kode sistem dipindah ke modul baru `pipeline/sistem.py` (salinan logika `m3_pipeline.py` resmi). `AdapterLinear`, `get_model`, `encode_teks`, `muat_data`, `skor_cari` dipakai ulang dari `pipeline/` (definisinya identik) | Satu sumber kode untuk M3, M4, dan demo |
| Path M3 di `config.py` (`HASIL_M2`, `HASIL_M3`, `KONFIG_V3`, `BOBOT_V3`, `BOBOT_V3_REPO`, sidik bobot) | Tidak ada path pribadi; bisa dijalankan dari clone mana pun asal bobot resmi ditaruh di `bobot/` |
| Fungsi `muat_adapter_v3`, `sidik_bobot`, `terapkan_adapter`, `encode_query`, `cari`, `skor_kandidat` menerima argumen `berkas=` (bawaan: bobot resmi) | Supaya bobot repo bisa dijalankan sebagai pembanding tanpa menyalin fungsi. Logika tidak berubah |
| `sidik_bobot` menambah kunci `sha256_sama_dengan_dikunci`; sel verifikasi meng-assert sha256, bukan md5 | md5 berkas berubah bila `.pt` disimpan ulang; sha256 isi tensor adalah pembanding yang sah |
| Perangkat dipilih otomatis (GPU di laptop ini) dengan `CUBLAS_WORKSPACE_CONFIG` + `use_deterministic_algorithms(True)`. Run resmi M3 di CPU | Keputusan Prima: repo memakai GPU dan membandingkan kecepatannya dengan resmi (bagian 8 notebook, `waktu_vs_resmi.csv`). Embedding galeri tetap dari `cache/` (CPU); adapter dan skor selalu di CPU; hanya encoder query/cek yang di GPU |
| Acuan skor dev ditulis sebagai angka resmi (0,3749539825970548 dan 0,245281124497992) | `results/m2/v3_pencarian_hiperparameter.csv` repo berisi angka run GPU (0,375241), bukan acuan untuk bobot resmi |
| Val tidak di-embed sama sekali (resmi: di-embed lalu dibuang) | Notebook ini tidak memakai val; hasil sama |
| Pembacaan kolom `per_query_*.csv` di sel 3 hanya bila berkasnya ada | Berkas itu memuat caption dan tidak di-commit, jadi clone baru tidak punya |
| Kunci `latensi_ms_median_cpu` di `sistem_v3.json` menjadi `latensi_ms_median` + `perangkat_encoder` | Latensi diukur di GPU; label "cpu" akan keliru |
| `rancangan_kasus_sulit.md`, `kasus_sulit.csv`, `pembekuan.json` disalin **byte-identik** dari folder resmi dan di-commit (rancangan memuat "Kelompok 08" dan nama Prima di baris pemeriksaan; keputusan Prima) | Mengedit isinya akan mematahkan md5 pembekuan (26 Nov 2026 20:07:22 WIB). Sel pembekuan hanya mencocokkan md5, tidak menulis ulang |
| Gerbang centang `[x]` di sel pembekuan tidak disertakan | Sesuai keputusan 26 Nov (gerbang dihapus). Catatan: berkas resmi `m3_kasus_sulit.ipynb` di laptop ternyata masih memuat gerbang itu (perubahan tertimpa saat notebook disimpan dari Jupyter); gerbang lolos karena rancangan sudah dicentang, jadi hasil resmi tidak terpengaruh |
| Bagian baru: 7 (pembanding bobot repo) dan 8 (verifikasi vs resmi + perbandingan waktu). Verifikasi **melaporkan** selisih, tidak menghentikan notebook; status lolos harus sama persis, P dan Δkos boleh beda di digit akhir | Query di-encode di GPU (selisih embedding ~1e-6), jadi tabel tidak akan byte-identik dengan resmi |
| `gambar_kasus_sulit.png` dan `hasil_kasus_sulit_lengkap.csv`: PNG di-ignore (memuat gambar dataset), CSV di-commit (hanya query buatan kelompok, bukan caption dataset) | Aturan repo: berkas berisi gambar/caption dataset tidak di-commit |
| Run final dijalankan dengan `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` (encoder dari cache lokal) | Run pertama mencoba menghubungi Hugging Face, koneksi terputus, lalu mengulang permintaan: total 2.691 s, sehingga angka waktu tidak sah. Run resmi CPU juga memakai model dari cache, jadi mode offline membuat perbandingan waktu adil. Kode tidak diubah |
| Temuan reproduksibilitas: skor dev bobot repo dihitung ulang = 0,374488, sedangkan catatan run repo M2 = 0,375241 (selisih −0,00075, kira-kira satu perubahan peringkat) | Skor dev di M2 repo dihitung di GPU saat pelatihan; di sini dihitung di CPU. Tidak memengaruhi hasil M3 (bobot repo juga 6/10, keputusan lolos sama di 10/10 baris) |
| Hasil run final (GPU, offline): keputusan lolos sama 10/10 dengan resmi, maks selisih P 8,5e-7, skor dev identik. Waktu: 5,2 s vs 31,8 s CPU (total sampai metadata); enkode cek 2,8 s vs 28,8 s; 1 query ID 2,6 ms vs 8,9 ms | Dicatat di `results/m3/verifikasi_vs_resmi.csv` dan `waktu_vs_resmi.csv` |
