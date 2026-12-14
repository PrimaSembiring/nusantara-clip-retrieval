# Aturan pemeriksaan leakage akhir (M4, Peran 1)

Kelompok 08 · IF25-40304 Pembelajaran Mesin Multimodal (ITERA). Ditulis dan dibekukan SEBELUM pemeriksaan dijalankan.
Data: SEA-VL Indonesian subset (KORIKA-AI/SEACrowd; Cahyawijaya et al., ACL 2025), CC BY-SA 4.0.

Rancangan pemeriksaan: audit Peran 1 (Kristof, `notebooks/M4_Peran1_Audit_Leakage_Direvisi/`). Berkas ini adalah
DEFINISI BERSAMA: kode Peran 1 dan `notebooks/pipeline.py` (bagian 10) harus mengikuti definisi yang sama persis,
sehingga angkanya sama walaupun kodenya berbeda. Kecocokan diperiksa otomatis (lihat "Kontrak keluaran").

Catatan kejujuran: ambang (Jaccard 0,80; kosinus 0,95 dan 0,90) diwarisi dari audit M1 dan audit Peran 1, dan angka
audit Peran 1 sudah diketahui saat berkas ini ditulis. Pembekuan menjamin definisi tidak diubah sesudahnya; ia tidak
mengklaim definisi ditulis sebelum angka apa pun terlihat. Pemeriksaan ini tidak mengubah data maupun sistem.

## Cakupan (instruksi M4)
1. Gambar duplikat yang tersisa.
2. Caption yang sangat mirip di train dan val.
3. Penyetelan yang melihat val (dan test).
Audit hash gambar train/val <-> test privat TIDAK termasuk di sini: dijalankan terpisah SESUDAH prediksi test dibekukan
(hanya hash berkas, hasil hanya dilaporkan).

## Data
- `dataset/train.csv` (2072 baris, md5 a8f6c20b72e57c5bb88d4de5b01eda24), `dataset/val.csv` (275 baris,
  md5 bedac07788a95f5051a58e98d8ed52c4). Urutan baris = urutan di berkas CSV (indeks 0, 1, 2, ...).
- Embedding gambar: `notebooks/cache_m1/train_d61006e8__gambar__clip-ViT-B-32.npy` dan
  `notebooks/cache_m1/val_7064f53c__gambar__clip-ViT-B-32.npy` (float32, norma L2 = 1). TIDAK dihitung ulang.
- Dev split M2: `notebooks/hasil_m2/dev_split.csv` (kolom `bagian`: latih/dev).

## Normalisasi caption (sama dengan dev split M2)
    norm(s) = " ".join(str(s).lower().split())
Huruf kecil + spasi dirapikan. Tanda baca TIDAK dibuang. Berlaku untuk caption_id dan caption_en.

## Caption identik
- `baris val`: jumlah baris val yang norm(caption)-nya ada di himpunan norm(caption) train.
- `nilai unik`: ukuran irisan himpunan norm(caption) train dan val.
- `baris train`: jumlah baris train yang norm(caption)-nya ada di himpunan norm(caption) val.
Dihitung terpisah untuk caption_id dan caption_en. Selalu sebut satuannya.

## Jaccard caption ("sangat mirip")
- Token: `set(norm(caption).split())` (dipisah spasi; tanda baca tetap menempel pada kata).
- J(A, B) = |A ∩ B| / |A ∪ B|; bila A ∪ B kosong, J = 0.
- Untuk tiap baris val: pasangan train dengan J terbesar; bila seri, baris train dengan indeks TERKECIL.
- Ambang: J >= 0,80. Dihitung terpisah untuk caption_id dan caption_en. Satuan: baris val.

## Kemiripan gambar (embedding)
- kos = E_val @ E_train.T (numpy float32, dari cache di atas).
- Tiap baris val: top-3 train, urut kos menurun; bila seri, indeks train terkecil dulu.
- Ambang pada top-1: kos >= 0,95 (tinggi) dan kos >= 0,90 (sedang). Satuan: baris val.
- Di dalam train: tiap baris train, top-1 train lain (tanpa dirinya); hitung baris train dengan kos >= 0,95.
- Latih <-> dev (dev dipakai early stopping): tiap baris dev, top-1 di bagian latih; hitung baris dev dengan kos >= 0,95.

## Hash gambar
- Utama: sha256 isi berkas gambar (byte apa adanya) -> identik di semua mesin.
- Pendukung: sha256( str(ukuran) + byte piksel RGB ) setelah `PIL.Image.open(p).convert("RGB")` (bisa berbeda antar
  versi dekoder JPEG; selisih pada hash piksel tidak dianggap ketidakcocokan utama).
- Dilaporkan: sama train <-> val, duplikat di dalam train, duplikat di dalam val.
- `image_id` yang sama di train dan val.

## Tabel tinjauan manual (dua daftar terpisah)
- Pasangan caption: baris val dengan J caption_id >= 0,80 -> baris train pasangan J terbaiknya.
- Pasangan gambar: baris val dengan top-1 kos >= 0,90 -> baris train top-1 tersebut.
- Tiap baris memuat val_image_id, train_image_id, jaccard_id DAN kos untuk PASANGAN YANG SAMA itu, selisih_id
  (|angka di image_id val - angka di image_id train|, pola angka `\d+`), caption val dan caption train milik
  baris-baris itu sendiri.
- Keputusan (diisi manusia setelah melihat gambar dan caption berdampingan): duplikat / parafrasa wajar /
  seri foto sama / bukan duplikat. Tindakan: dibiarkan dan dilaporkan (sistem M2-M4 sudah dikunci; data tidak diubah).

## Checklist penyetelan yang melihat val atau test (status + bukti + sumber)
1. Gradien hanya dari bagian latih.
2. Hiperparameter per varian dipilih lewat dev (bagian train).
3. Pemilihan lintas varian (V3) lewat rerata skor dev.
4. V3 dirancang SETELAH hasil val V1/V2 dilihat (`hasil_m2/hipotesis_v3.md` baris 5-6): masih lolos, diungkapkan.
5. Pemakaian val lain: baseline M1 di val, evaluasi akhir per seed, uji kepekaan B (membuang 18 baris latih berdasar
   val; run audit, bukan angka utama).
6. Sistem final = V3 seed 0, bobot identik (sha256 tensor W).
7. Eksperimen random vs grouped M4 hanya memakai train.
8. Gambar kasus sulit M3 berasal dari dev (bagian train), bukan val/test.
9. Test privat tidak dipakai untuk penyetelan: diverifikasi lewat pembekuan prediksi (satu kali jalan); sebelum ada,
   statusnya "menunggu".

## Kontrak keluaran (untuk pencocokan otomatis)
Kode mana pun yang mengikuti aturan ini menulis tiga berkas di foldernya:
- `ringkasan_sinkron.csv`: kolom `kunci,nilai` dengan kunci persis:
  n_train, n_val, md5_train, md5_val, image_id_sama_train_val, hash_berkas_sama_train_val,
  hash_berkas_duplikat_dalam_train, hash_berkas_duplikat_dalam_val, hash_piksel_sama_train_val,
  caption_id_identik_baris_val, caption_id_identik_nilai_unik, caption_id_identik_baris_train,
  caption_en_identik_baris_val, caption_en_identik_nilai_unik, caption_en_identik_baris_train,
  jaccard_id_ge_080_baris_val, jaccard_en_ge_080_baris_val, kos_top1_ge_095_baris_val, kos_top1_ge_090_baris_val,
  kos_dalam_train_top1_ge_095_baris_train, kos_dev_ke_latih_top1_ge_095_baris_dev,
  kandidat_pasangan_caption, kandidat_pasangan_gambar
- `pasangan_caption.csv` dan `pasangan_gambar.csv`: minimal kolom val_image_id, train_image_id, jaccard_id, kos.
Pencocokan: semua nilai ringkasan sama persis (hash_piksel_sama_train_val hanya pendukung); daftar pasangan
(val_image_id, train_image_id) identik; jaccard_id sama persis; kos sama sampai 1e-6.
