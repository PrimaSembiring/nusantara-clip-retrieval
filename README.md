# nusantara-clip-retrieval

**Bilingual image ↔ text retrieval for Indonesian culture, built on frozen CLIP encoders.**

Given a photo from Indonesian culture (food, dance, architecture, textiles, …), find its caption. Given a caption, find the photo. Captions come in **Indonesian (ID)** and **English (EN)**. The main question is the **language gap**: how much worse retrieval gets when searching in Indonesian instead of English, and how to close it.

> Ringkasan bahasa Indonesia ada di [bagian bawah](#ringkasan).

## Overview

| Stage | Notebook | Description | Status |
|---|---|---|---|
| M1: Baseline | `notebooks/m1_baseline.ipynb` | Frozen CLIP encoders, 4 retrieval directions, Recall@K / mAP@10, language gap | done |
| M2: Adapter | `notebooks/m2_adapter.ipynb` | Small trainable adapter on the Indonesian text side | done |
| M3: Hard cases | `notebooks/m3_kasus_sulit.ipynb` | Negation, relations, attributes, cultural markers | planned |
| M4: Evaluation | `notebooks/m4_protokol.ipynb` | Evaluation protocol and reproduction script | planned |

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
│   └── metrics.py            #   Recall@K, mAP@10 (pessimistic ties), bootstrap CI
├── notebooks/
│   └── m1_baseline.ipynb     # M1: audit, embeddings, results, examples, diagnostic, verification
├── results/
│   └── m1/                   # aggregate tables: metrics, language gap, audit, run metadata
├── docs/
│   └── keputusan.md          # decision log with reasons (Indonesian)
├── requirements.txt
└── README.md
```

Not in the repository: the dataset (`data/`, a symlink), the embedding cache (`cache/`), and result files that contain dataset captions.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# the dataset is not included: link your copy of it as data/
ln -s /path/to/sea-vl-indonesian data      # must contain train.csv, val.csv and images/
```

Then open the notebooks from the repository root. Encoders are downloaded from Hugging Face on first run, and the device is chosen automatically (GPU if available).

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

## Background

This project started as a university group project. I rebuilt it step by step as a personal project, with help from an AI assistant.

## Data and attribution

**SEA-VL** Indonesian subset, KORIKA-AI / SEACrowd. Cahyawijaya et al., *SEA-VL: A Multicultural Vision-Language Dataset for Southeast Asia*, ACL 2025. Licensed under **CC BY-SA 4.0**. The dataset is not redistributed here.

Encoders: OpenAI CLIP ViT-B/32 and `clip-ViT-B-32-multilingual-v1`, via sentence-transformers.

---

## Ringkasan

Proyek ini membangun sistem **pencarian gambar ↔ teks** untuk konten budaya Indonesia dalam bahasa Indonesia dan Inggris. Encoder CLIP dipakai dalam keadaan beku. Fokus utamanya adalah ***language gap***: seberapa tertinggal pencarian dengan bahasa Indonesia dibanding bahasa Inggris, dan bagaimana cara menutupnya. Alasan tiap keputusan ada di `docs/keputusan.md`.
