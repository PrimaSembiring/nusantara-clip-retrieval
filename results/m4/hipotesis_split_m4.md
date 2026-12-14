# Hipotesis random split vs grouped split (M4, langkah 3)

Ditulis dan dibekukan SEBELUM eksperimen dijalankan. Metrik keputusan: mAP@10, mode ketat, gabungan semua query,
dipasangkan per seed (seed 0-4). "Terdukung" = selisih > 0 di KEDUA arah ID pada sedikitnya 4 dari 5 seed.
Selain itu dinyatakan "tidak terdukung". R@1/5/10 dilaporkan sebagai pendukung.

- H1 (leakage pada sistem terlatih): mAP@10 V3 pada random split > grouped split.
  Alasan: pada random split, caption dan gambar yang mirip (kategori sama, bahkan caption sama persis) bisa berada di
  bagian latih dan uji sekaligus; pada grouped split kategori bagian uji tidak pernah dilihat adapter.
- H2 (pengganggu galeri): mAP@10 baseline tanpa adapter pada random split > grouped split, walaupun baseline tidak dilatih.
  Alasan: galeri grouped berisi satu-beberapa kategori utuh, sehingga pengecohnya lebih mirip daripada galeri campuran
  pada random split. Bila terdukung, sebagian selisih H1 bukan leakage melainkan kesulitan galeri (dicatat sebagai limitasi).
- H3 (keuntungan adapter dari kemiripan latih-uji): (V3 - baseline) pada random split > (V3 - baseline) pada grouped split.
  Alasan: bila adapter memanfaatkan kemiripan dengan data latih, peningkatannya lebih besar pada random split.

Kemungkinan lain yang dicatat sebelum run: bila H1 terdukung tetapi H3 tidak, selisih random-grouped lebih banyak
dijelaskan oleh kesulitan galeri daripada oleh adapter yang "menghafal".
