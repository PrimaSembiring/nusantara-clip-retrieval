"""Pipeline bersama nusantara-clip-retrieval.

config     path, seed, model, perangkat, hiperparameter tetap
data       muat train/val dan normalisasi caption
embedding  encoder beku dan cache embedding .npy
metrics    R@K, mAP@10 (seri pesimis), evaluasi empat arah, bootstrap
split      dev split dari train (md5 caption, tanpa bilangan acak)
adapter    adapter residual V1/V2 dan loss InfoNCE bermask (termasuk V3)
train      loop pelatihan dengan early stopping di dev (V1/V2 dan V3)
sistem     sistem terbaik M2 (V3 seed 0): muat bobot, encode query, cari(), skor_kandidat() (M3, M4, demo)
verifikasi M4: verifikasi identik (a)-(d) terhadap hasil resmi + perlindungan berkas M1-M3
"""