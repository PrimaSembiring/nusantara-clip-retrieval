# nusantara-clip-retrieval

**Bilingual image ↔ text retrieval for Indonesian culture, built on frozen CLIP encoders.**

Given a photo from Indonesian culture (food, dance, architecture, textiles, …), find its caption. Given a caption, find the photo. Captions come in **Indonesian (ID)** and **English (EN)**. The main question is the **language gap**: how much worse retrieval gets when searching in Indonesian instead of English, and how to close it.

> Ringkasan bahasa Indonesia ada di [bagian bawah](#ringkasan).

## Overview

| Stage | Notebook | Description | Status |
|---|---|---|---|
| M1: Baseline | `notebooks/m1_baseline.ipynb` | Frozen CLIP encoders, 4 retrieval directions, Recall@K / mAP@10, language gap | done |
| M2: Adapter | `notebooks/m2_adapter.ipynb` | Small trainable adapter on the Indonesian text side | done |
| M3: Hard cases | `notebooks/m3_kasus_sulit.ipynb` | Negation, relations, attributes, cultural markers | done |
| M4: Evaluation | `notebooks/m4_protokol.ipynb` | Random vs grouped split, final leakage check, prediction script | done |

## Task

- **Data:** SEA-VL Indonesian subset, 2072 training and 275 validation image–caption pairs. Each image has an ID and an EN caption.
- **Directions:** image → ID text, image → EN text, ID text → image, EN text → image.
- **Metrics:** Recall@1/5/10 and mAP@10 on the validation split.

## Approach

- Images and English captions are encoded with **CLIP ViT-B/32**. Indonesian captions are encoded with **clip-ViT-B-32-multilingual-v1**, which maps text into the same 512-dimensional space.
- The encoders are **frozen**. Retrieval is a cosine similarity between normalised embeddings.
- From M2 onward, a small adapter is trained on top of the Indonesian text embeddings to close the language gap.

## Project structure

```
nusantara-clip-retrieval/
├── pipeline/                 # shared code, reused by every stage
│   ├── config.py             #   paths, seed, models, device
│   ├── data.py               #   data loading + train/val leakage checks
│   ├── embedding.py          #   frozen encoders + .npy embedding cache
│   ├── metrics.py            #   Recall@K, mAP@10 (pessimistic ties), bootstrap CI
│   ├── split.py              #   deterministic dev split (M2)
│   ├── adapter.py            #   residual adapters + masked InfoNCE loss (M2)
│   ├── train.py              #   training loop with early stopping on dev (M2, M4)
│   ├── sistem.py             #   the locked M2 system as reusable functions: search, candidate scores (M3+)
│   ├── verifikasi.py         #   M4: checks that the pipeline reproduces M1-M3
│   ├── protokol.py           #   M4: random vs grouped split experiment
│   ├── leakage.py            #   M4: final train/val leakage check
│   ├── prediksi.py           #   M4: prediction script (submission format), dry run on dev
│   └── __main__.py           #   M4: command line, python -m pipeline <command>
├── notebooks/
│   ├── m1_baseline.ipynb     # M1: audit, embeddings, results, examples, diagnostic, verification
│   ├── m2_adapter.ipynb      # M2: adapter variants V1-V3, seeds 0-4
│   ├── m3_kasus_sulit.ipynb  # M3: hard-case test of the locked system, verification vs original run
│   └── m4_protokol.ipynb     # M4: evaluation protocol, random vs grouped split, leakage, prediction script
├── results/
│   ├── m1/                   # aggregate tables: metrics, language gap, audit, run metadata
│   ├── m2/                   # aggregate tables per variant and seed
│   ├── m3/                   # frozen hard-case design + result tables
│   └── m4/                   # frozen split/leakage plans + aggregate tables
├── docs/
│   └── keputusan.md          # decision log with reasons (Indonesian)
├── requirements.txt
└── README.md
```

Not in the repository: the dataset (`data/`, a symlink), the embedding cache (`cache/`), model weights (`*.pt`, including `bobot/`), and result files that contain dataset captions or images.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# the dataset is not included: link your copy of it as data/
ln -s /path/to/sea-vl-indonesian data      # must contain train.csv, val.csv and images/
```

Then open the notebooks from the repository root. Encoders are downloaded from Hugging Face on first run, and the device is chosen automatically (GPU if available).

M3 tests the locked M2 system with its original weights, which are not distributed: place them at `bobot/V3_seed0_resmi.pt` (the notebook checks the tensor's sha256). Once the encoders are cached, run offline to avoid network retries:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 jupyter nbconvert --to notebook --execute --inplace notebooks/m3_kasus_sulit.ipynb
```

M4 runs the same way (`notebooks/m4_protokol.ipynb`), or step by step from the command line:

```bash
python -m pipeline verifikasi      # (a)-(d): the M4 pipeline reproduces M1-M3
python -m pipeline split           # random vs grouped split, 30 training runs on CPU
python -m pipeline leakage         # final train/val leakage check
python -m pipeline dryrun          # prediction script on the dev split
```

## Results

### M1: Baseline (frozen encoders, no training)

Validation split (275 pairs), strict mode (only the original pair counts as correct), seed 0.

| Direction | R@1 | R@5 | R@10 | mAP@10 |
|---|---|---|---|---|
| image → ID text | 0.2145 | 0.3745 | 0.5055 | 0.2924 |
| image → EN text | 0.4400 | 0.7127 | 0.8327 | 0.5558 |
| ID text → image | 0.1964 | 0.4182 | 0.5055 | 0.2830 |
| EN text → image | 0.3818 | 0.6727 | 0.7709 | 0.5073 |

Random guessing gives R@1 = 1/275 ≈ 0.0036.

**Language gap (EN − ID, R@1, paired bootstrap 2000×, 95% CI):** image → text 0.2255 [0.1636, 0.2873]; text → image 0.1855 [0.1309, 0.2400]. Neither interval contains zero.

**Diagnostic (R@1, image → text):** CLIP + EN 0.4400 → multilingual encoder + EN 0.2982 → multilingual encoder + ID 0.2145. Swapping the encoder costs more than swapping the language at R@1 and mAP@10; at R@10 the language effect is about as large. Single deterministic run, no CI.

**Reproducibility:** the original results were computed on CPU. Re-running this notebook on a GPU (RTX 4050 Laptop) gives embeddings that differ by about 1e-6, but every ranking, metric and confidence interval is identical. Full run from an empty cache: 111.6 s on CPU, 30.7 s on GPU.

Tables: `results/m1/`.

### M3: Hard cases (locked system, no training)

The best M2 system (V3: linear residual adapter with an English teacher, seed 0, original weights) is tested on 5 images from the **dev part of the training split**. Each image gets one correct Indonesian query and two near-identical distractors: a *single-object* change (one attribute or one cultural marker) and a *structure* change (a relation with exactly the same words in a different order, or negation "dengan" → "tanpa"). Queries and hypotheses were frozen (md5) before the system was run. Image → text, P = softmax(20·cos) over the 3 candidates; a case passes when cos(correct) > cos(distractor), ties count as failures.

| System | Single object passes | Structure passes | Total |
|---|---|---|---|
| **V3 + Indonesian query (tested)** | **2/5** | **4/5** | **6/10** |
| M1 baseline + Indonesian query | 3/5 | 4/5 | 7/10 |
| CLIP + English query | 4/5 | 3/5 | 7/10 |

By case type (V3, Indonesian): attribute 2/3, cultural marker 0/2, relation 2/3, negation 2/2. Five images only, so these are descriptive findings, not statistics.

- **Cultural markers fail, confidently:** "ondel-ondel *Bali*" gets P = 0.659 against 0.202 for the correct "*Betawi*"; "Candi *Borobudur*" beats "Candi *Prambanan*" (0.449 vs 0.334).
- **Structure passes, but by small margins** (Δcos +0.010 to +0.023), and swapping which colour belongs to which garment fails as a near-tie. The English CLIP path fails one relation and one negation, the bag-of-words weakness of dual encoders; the adapter adds no structure passes over the baseline (4/5 vs 4/5).
- Three of five pre-registered hypotheses were not supported; they are reported as written.

**Reproducibility:** with the original weights on GPU, all 10 pass/fail decisions match the original CPU run, probabilities differ by at most 8.5e-7 and the dev score is identical (0.374954). This repo's own retrained M2 weights (GPU, not bit-identical) also pass 6/10 with the same 10 decisions. Runtime with cached encoders and embeddings: 5.2 s on GPU vs 31.8 s on CPU; one Indonesian query (encode + adapter) 2.6 ms vs 8.9 ms.

Tables: `results/m3/` (the figure with dataset images appears only in the notebook output).

### M4: Evaluation protocol (random vs grouped split, leakage, prediction script)

**Protocol.** The training split (2072 pairs) is divided into *train* (1740) and *dev* (332) by an md5 hash of the normalised Indonesian caption, so identical captions always land on the same side. Dev is used for hyperparameters and early stopping, the validation split (275) only for final numbers, and the private test set only once, for a single prediction file (not part of this repository). Metrics: R@1/5/10 and mAP@10, strict mode, pessimistic ties, 5 seeds (0-4) reported as mean ± sd.

**Random vs grouped split.** Training split only. *Grouped* = 3 folds by category (a category never appears in both training and test part of a fold: food 792 / five categories 641 / five categories 639); *random* = random folds of the same sizes. The locked V3 recipe is retrained on each fold (CPU, 1 thread, deterministic), 2 schemes × 3 folds × 5 seeds = 30 runs. Rules and hypotheses were frozen (md5) before running. Strict mode, all queries pooled, mean ± sd over seeds 0-4:

| System · direction | Split | R@1 | R@10 | mAP@10 |
|---|---|---|---|---|
| V3 · ID text → image | random | 0.1949 ± 0.0038 | 0.5352 | 0.2927 ± 0.0024 |
| V3 · ID text → image | grouped | 0.1289 ± 0.0010 | 0.3836 | 0.1993 ± 0.0008 |
| V3 · image → ID text | random | 0.1835 ± 0.0079 | 0.5236 | 0.2800 ± 0.0064 |
| V3 · image → ID text | grouped | 0.1174 ± 0.0025 | 0.3590 | 0.1840 ± 0.0017 |
| baseline · ID text → image | random | 0.1187 ± 0.0032 | 0.3708 | 0.1882 ± 0.0027 |
| baseline · ID text → image | grouped | 0.1004 | 0.3238 | 0.1602 |

- **Why the gap:** grouped mAP@10 is about 0.094 lower for V3. Only about 0.028 of that is a harder gallery (the untrained baseline drops by the same amount); the rest is the adapter's gain disappearing on unseen categories: V3 − baseline mAP@10 is 0.081 / 0.105 on random folds but 0.013 / 0.039 on grouped folds (image → text / text → image). For image → ID text R@1 the adapter's gain on unseen categories is essentially zero (+0.0015).
- **Leakage in random folds:** 2.8-3.3% of test queries have an identical Indonesian caption in the training part and 0.3-0.6% of test images have a near-duplicate (cosine ≥ 0.95); in grouped folds 0% and ≤ 0.16%. Exact duplicates explain only a small part; most of the difference is category familiarity.
- All three pre-registered hypotheses hold in 5/5 seeds and both directions. Random split estimates performance on new photos of known categories; grouped split is the more honest number for unseen categories.

**Final leakage check (train vs val).** 0 shared image ids, 0 identical files (sha256), 0 identical decoded pixels. 11 val rows have an Indonesian caption identical to a training caption (13 with word-Jaccard ≥ 0.80); 6 val images have a training image with cosine ≥ 0.95 (23 at ≥ 0.90). The candidate pairs are listed in the notebook for manual review and reported, not removed. Hyperparameter checklist: all selection on dev; V3 was designed after seeing V1/V2 validation results (disclosed).

**Prediction script.** Writes the submission format (`arah,query_id,rank,hasil_id`, top-10) with the locked V3 system and validates it. Dry run on dev in all four directions: format valid and the file matches its own scores. The test-set commands (`prediksi`, `audit-hash-test`) are included but never run here.

**Reproducibility:** the M4 pipeline reproduces M1-M3: validation table identical (max difference 5.6e-17), dev score of the locked weights 0.374954, retraining V3 seed 0 on CPU gives a bit-identical weight tensor (sha256 `67a14aed…`, 6.7 s), and the M3 hard-case decisions are the same 10/10 (probabilities differ ≤ 4.9e-7 because queries are encoded on GPU). Runtime: 30 training runs 159.7 s (CPU, 1 thread), leakage check 11.5 s, dry run 12.0 s (GPU encoder); whole notebook 193 s.

Tables: `results/m4/` (pair lists with dataset captions and per-query ranks appear only in the notebook output).

## Background

This project started as a university group project. I rebuilt it step by step as a personal project, with help from an AI assistant.

## Data and attribution

**SEA-VL** Indonesian subset, KORIKA-AI / SEACrowd. Cahyawijaya et al., *SEA-VL: A Multicultural Vision-Language Dataset for Southeast Asia*, ACL 2025. Licensed under **CC BY-SA 4.0**. The dataset is not redistributed here.

Encoders: OpenAI CLIP ViT-B/32 and `clip-ViT-B-32-multilingual-v1`, via sentence-transformers.

---

## Ringkasan

Proyek ini membangun sistem **pencarian gambar ↔ teks** untuk konten budaya Indonesia dalam bahasa Indonesia dan Inggris. Encoder CLIP dipakai dalam keadaan beku. Fokus utamanya adalah ***language gap***: seberapa tertinggal pencarian dengan bahasa Indonesia dibanding bahasa Inggris, dan bagaimana cara menutupnya. Alasan tiap keputusan ada di `docs/keputusan.md`.

**M3 (uji kasus sulit):** sistem terbaik M2 (V3 seed 0, bobot resmi) lolos 6 dari 10 pengecoh pada 5 gambar dev (query Indonesia, gambar→teks). Kegagalan terbesar ada pada penanda budaya (0/2, sistem yakin saat salah). Pengecoh struktur (relasi, negasi) lolos 4/5 tetapi dengan selisih kecil. Hasil di GPU identik dengan run resmi CPU untuk semua 10 keputusan lolos/gagal, dengan waktu 5,2 s berbanding 31,8 s.

**M4 (protokol evaluasi):** pada *grouped split* per kategori (hanya train, 5 seed), mAP@10 V3 teks ID→gambar turun dari 0,2927 (random) ke 0,1993. Sebagian kecil karena galeri sekategori lebih sulit; sebagian besar karena keuntungan adapter hilang pada kategori yang belum pernah dilihat. Pemeriksaan leakage akhir: 0 gambar identik train-val, 11 caption ID identik, 6 gambar sangat mirip (dilaporkan, tidak dibuang). Skrip prediksi lolos uji format di dev; bagian test privat tidak ada di repo ini.
