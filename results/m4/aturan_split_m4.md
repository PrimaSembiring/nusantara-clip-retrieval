# Aturan random split vs grouped split (M4, langkah 3)

Kelompok 08 · IF25-40304 Pembelajaran Mesin Multimodal (ITERA). Ditulis dan dibekukan SEBELUM eksperimen dijalankan.
Data: SEA-VL Indonesian subset (KORIKA-AI/SEACrowd; Cahyawijaya et al., ACL 2025), CC BY-SA 4.0.

## Tujuan (instruksi M4)
Membandingkan random split dengan grouped split (dikelompokkan menurut kategori), melaporkan kedua angka, dan menjelaskan
selisihnya dikaitkan dengan leakage (gambar/caption mirip yang jatuh di kedua sisi split acak).

## Data
- Hanya `dataset/train.csv` (2072 baris). `val.csv` dan test privat TIDAK dipakai.
- Embedding beku dari `notebooks/cache_m1/` (encoder tidak diubah).
- Kolom pengelompokan: `category` apa adanya (label berbasis kata kunci; label yang keliru tidak diperbaiki).
- Wilayah tidak dipakai: kolom `loc` hanya berisi nama negara.

## Grouped split (per kategori, 3 fold)
Kategori diurutkan dari jumlah baris terbanyak (seri: urut nama), lalu tiap kategori dimasukkan ke fold yang saat itu
paling kecil (seri: nomor fold terkecil). Hasil aturan pada train.csv:
- fold 0 (792 baris): kuliner
- fold 1 (641 baris): lain-lain, wayang/seni, pakaian/tekstil, upacara/ritual, alat musik
- fold 2 (639 baris): tarian, arsitektur/bangunan, tempat/alam, flora/fauna, transportasi
Satu kategori utuh hanya berada di satu fold. Tiap fold menjadi bagian uji satu kali; dua fold lainnya menjadi bagian latih.
Pembagian ini tidak acak (sama untuk semua seed).

## Random split (pembanding)
Untuk seed s: `numpy.random.default_rng(s).permutation(2072)`, lalu dipotong berurutan menjadi 3 fold berukuran SAMA
dengan grouped split (792, 641, 639). Ukuran galeri uji kedua skema sama karena R@K bergantung pada ukuran galeri.

## Dev untuk early stopping (sama untuk kedua skema)
Di dalam bagian latih tiap fold: aturan dev M2 `int(md5(norm(caption_id))[:8], 16) % 100 < 15` -> dev, selain itu latih.

## Pelatihan
- Sistem: V3 (adapter linear residual + guru EN) dengan hiperparameter M2 apa adanya dari
  `hasil_m2/v3_konfigurasi_terpilih.json` (id_konfig 7: lr 3e-4, wd 0,1, tau 0,05, lambda 1,0; AdamW, batch 256,
  maks 300 epoch, sabar 20). Tidak ada penyetelan baru.
- Fungsi `pipeline.latih_v3_terkunci` (terbukti identik dengan M2: sha256 tensor W V3 seed 0 sama).
- Seed pelatihan 0-4; CPU; 1 thread torch (seperti run V3 M2).
- Jumlah run: 2 skema x 3 fold x 5 seed = 30 pelatihan. Bobot hasil eksperimen tidak disimpan; tidak dipakai untuk
  prediksi test (prediksi test tetap V3_seed0.pt yang dikunci).
- Acuan tanpa pelatihan: baseline M1 (tanpa adapter) pada bagian uji yang sama.

## Evaluasi
- Galeri = bagian uji fold itu sendiri (792 / 641 / 639). Query = semua baris bagian uji.
- Arah: gambar->teks ID dan teks ID->gambar. Mode ketat (hanya pasangan asli yang relevan). Seri pesimis.
- Metrik: R@1, R@5, R@10, mAP@10 (fungsi `pipeline.metrik`, sama dengan M1-M3).
- Gabungan per skema per seed: rerata atas SEMUA query dari ketiga fold (tiap baris train diuji tepat sekali);
  lalu rerata +/- sd (ddof=1) atas seed 0-4. Angka per fold juga dilaporkan.
- Catatan variasi: sd grouped hanya dari seed pelatihan; sd random dari seed pelatihan + pengacakan split.

## Penanganan kategori jarang
Hasil per kategori dihitung dari peringkat per query (dikumpulkan dari fold tempat kategori itu diuji), dilaporkan
bersama n. Kategori dengan n < 50 baris (alat musik 4, upacara/ritual 18, transportasi 30) ditandai "n kecil,
deskriptif" dan tidak dipakai menarik kesimpulan.

## Indikator leakage per fold (penjelas selisih)
- Persentase query uji yang caption ID-nya (setelah norm) persis sama dengan caption di bagian latih (latih + dev).
- Persentase gambar uji yang punya gambar di bagian latih dengan kosinus >= 0,95 (ambang yang sama dengan audit M1).

## Bentuk tabel utama (templat protokol M4)
Per arah ID: baris random split, grouped split, selisih (random - grouped); kolom R@1, R@5, R@10, mAP@10 (rerata +/- sd).
Analisis tambahan: baseline tanpa adapter dan selisih V3 - baseline pada bagian uji yang sama.

## Yang tidak dilakukan
Tidak ada penyetelan, pemilihan seed, atau perubahan aturan setelah hasil terlihat. Hasil eksperimen ini tidak mengubah
sistem yang dilaporkan maupun prediksi test.
