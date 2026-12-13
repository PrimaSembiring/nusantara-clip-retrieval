# Rancangan uji kasus sulit M3 (Kelompok 08)

Waktu penulisan draf: Kamis 26 Nov 2026, ~18:00 WIB, SEBELUM sistem dijalankan pada query mana pun di bawah.
Status: DRAF. Dibekukan saat sel "bekukan rancangan" di `m3_kasus_sulit.ipynb` pertama kali dijalankan
(md5 berkas ini dan `kasus_sulit.csv` dicatat di `pembekuan.json`; sesudahnya berkas tidak boleh diubah).
Pemeriksaan kebenaran query terhadap gambar oleh Prima: [x] sudah (dikonfirmasi Prima, Kamis 26 Nov 2026 ~20:04 WIB)
Draf disusun dengan bantuan asisten AI; pemilihan dan penulisan tidak memakai keluaran model apa pun.

## 1. Sistem dan skala
- Sistem diuji: V3 (adapter linear + guru EN), seed 0, `hasil_m2/adapter/V3_seed0.pt` (dikunci 19 Nov 2026).
- Skala softmax s = 1/tau = 20 (tau = 0,05, suhu InfoNCE pelatihan V3). Alasan lengkap di `hasil_m3/sistem_v3.json`.
  Tidak disetel di val maupun di kasus sulit. Status lolos tidak bergantung pada s.

## 2. Aturan memilih gambar
1. Sumber: bagian DEV dari `train.csv` (332 baris, `hasil_m2/dev_split.csv`): tidak pernah dipakai untuk gradien adapter.
   Val dan test tidak dipakai.
2. Lima slot kategori: kuliner, tarian, pakaian/tekstil, arsitektur/bangunan, wayang/seni (lima kategori budaya
   terbesar selain "lain-lain"; satu gambar per slot).
3. Urutan kandidat per slot: md5(image_id) naik (deterministik, tidak bergantung pada skor model).
4. Diambil kandidat PERTAMA yang memenuhi semua syarat (dinilai hanya dari gambar + caption):
   a. `caption_fit` = 1,0 (semua anotator sepakat caption cocok);
   b. isi gambar memang sesuai kategori slot (label `category` berbasis kata kunci dan bisa keliru);
   c. ada >= 2 benda/bagian yang bisa dinamai dan atribut (mis. warna) yang terlihat jelas, sehingga pengecoh
      objek tunggal dan pengecoh struktur bisa ditulis.
5. Kandidat yang dilewati dicatat:
   - pakaian/tekstil: svl_141004396 (caption_fit 0,667, gagal a); svl_141004132 (isi gambar sesajen/persiapan upacara,
     bukan pakaian, gagal b).
   - wayang/seni: svl_147562711 (caption_fit 0,833, gagal a); svl_140084539 (isi gambar pagar alun-alun, bukan
     wayang/seni, gagal b).
   - kuliner, tarian, arsitektur/bangunan: kandidat pertama lolos.
6. Terpilih: 1 svl_143132036 (kuliner), 2 svl_142113428 (tarian), 3 svl_140084773 (pakaian/tekstil),
   4 svl_142644547 (arsitektur/bangunan), 5 svl_146653585 (wayang/seni).

## 3. Aturan menulis query
1. Per gambar: 1 query BENAR + 2 PENGECOH. Semua bahasa Indonesia sehari-hari, 6-10 kata, bukan salinan caption.
2. Query benar harus benar untuk gambar; pengecoh harus SALAH untuk gambar (dicek dengan melihat gambar).
3. Pengecoh_1 "objek tunggal": ganti tepat SATU kata (atribut warna/cuaca, atau penanda budaya/daerah).
4. Pengecoh_2 "struktur": (a) relasi: kata-kata SAMA dengan query benar, hanya urutan/pengikatannya ditukar
   (uji bag-of-words), atau (b) negasi: "dengan X" diganti "tanpa X".
5. Sebaran jenis: atribut 3 (no 1, 3, 4), penanda budaya 2 (no 2, 5), relasi 3 (no 1, 2 spasial; no 3 pengikatan
   atribut-objek), negasi 2 (no 4, 5).
6. Versi Inggris (`query_en`) adalah terjemahan langsung, ditulis bersamaan, hanya untuk pembanding
   (memisahkan masalah bahasa dari masalah arsitektur).
7. Setelah dibekukan, query tidak diubah. Bila kemudian ternyata ada query yang salah terhadap gambar, kesalahannya
   dilaporkan apa adanya, tidak diganti diam-diam.

## 4. Pengukuran
- Utama (V3, query ID, arah gambar -> teks): kandidat = 3 query gambar itu; P = softmax(20 * kosinus) atas 3 kandidat.
- Baris tabel = satu pengecoh (10 baris). Lolos = kosinus(benar) > kosinus(pengecoh); seri = gagal (pesimis, sama
  dengan M1). Lolos gambar = query benar menjadi argmax di antara 3 kandidat.
- "Nyaris seri" (label deskriptif, ditetapkan sekarang): |kosinus(benar) - kosinus(pengecoh)| < 0,01.
- Pelengkap: (i) baseline M1 (teks ID tanpa adapter), (ii) query EN lewat encoder teks CLIP, (iii) arah teks -> gambar:
  peringkat gambar target di galeri train (2072 gambar, seri pesimis) untuk setiap query.
- n = 5 gambar / 10 pengecoh: hasil bersifat deskriptif, tanpa uji statistik.

## 5. Hipotesis (ditulis sebelum menjalankan)
- H1: (V3, ID) jumlah lolos pengecoh objek tunggal > jumlah lolos pengecoh struktur.
- H2: (V3, ID) dari 3 kasus relasi dengan kata yang sama, >= 2 gagal.
- H3: (V3, ID) dari 2 kasus negasi, >= 1 gagal.
- H4: pola H1 juga muncul pada query EN lewat CLIP (lolos objek tunggal EN > lolos struktur EN), artinya kelemahan
  struktur berasal dari arsitektur dual-encoder, bukan hanya dari bahasa.
- H5: adapter V3 tidak menambah jumlah lolos pengecoh struktur dibanding baseline M1 (lolos struktur V3 <= baseline).

## 6. Atribusi
Gambar dan caption: SEA-VL Indonesian subset (KORIKA-AI/SEACrowd; Cahyawijaya et al., ACL 2025), CC BY-SA 4.0.
Query kasus sulit adalah karya turunan kelompok; bila dibagikan, lisensinya CC BY-SA 4.0.
