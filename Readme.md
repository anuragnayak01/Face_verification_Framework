# Age-Invariant Face Verification
### Bidirectional SAM-Based Age Transformation and Multi-Model Score Fusion

This repository contains the complete experimental pipeline for the paper:
**"Age-Invariant Identity Verification Using Bidirectional SAM-Based Age
Transformation and Multi-Model Score Fusion"**

---

## Overview

Automated face verification degrades significantly at large age gaps. At gaps
exceeding 15 years, ArcFace cosine similarity for genuine pairs falls below zero
(mean −0.407 at 16–20 years), indicating a fundamental breakdown of
identity-preserving embeddings. This pipeline addresses that by combining:

- **Bidirectional SAM age normalization** — younger image aged forward, older
  image de-aged backward, producing two independent consistency checks
- **12-score multi-model feature extraction** — ArcFace, EfficientNet-B0,
  VGG16, LPIPS, SSIM across three image-pair sets
- **Per-category Logistic Regression fusion** — separate models for small
  (≤5 yr), medium (6–15 yr), and large (>15 yr) age gaps
- **Neyman–Pearson 3-class decision system** — FAR ≤ 1%, FRR ≤ 5%, with
  Auto-Accept / Manual Review / Auto-Reject routing

**Results:** 96.61% accuracy on MORPH-2 | 72.85% on FG-NET | 74.33% on AgeDB-30

---

## Repository Structure
├── 01_dataset_preparation.ipynb
│     Generates verification pair CSVs for all three datasets.
│     Outputs: morph_val_pairs.csv, morph_test_pairs.csv,
│              fgnet_test_pairs.csv, agedb_test_pairs.csv
│
├── 02a_sam_age_transformation_morph.ipynb
│     Runs bidirectional SAM transformation on MORPH val pairs (GPU heavy).
│     Produces 4 aligned/transformed images per pair with checkpoint resume.
│
├── 02b_sam_age_transformation_cross_dataset.ipynb
│     Continues SAM transformation for MORPH test + FG-NET + AgeDB-30.
│
├── 03a_similarity_extraction_morph.ipynb
│     Extracts 12 similarity scores (ArcFace, EfficientNet-B0, VGG16,
│     LPIPS, SSIM) for MORPH val and test pairs.
│
├── 03b_similarity_extraction_cross_dataset.ipynb
│     Extracts similarity scores for FG-NET and AgeDB-30 pairs.
│
└── 04_fusion_threshold_evaluation.ipynb
Z-score normalization, per-category LogReg training, NP threshold
optimization, ablation studies, and full evaluation across all datasets.

---

## Datasets

| Dataset | Images | Subjects | Age Range | Role |
|---|---|---|---|---|
| MORPH-2 (val) | 34,984 | 13,323 | 0–61 yrs | Threshold optimization + LogReg training |
| MORPH-2 (test) | 15,031 | 5,710 | 0–61 yrs | Primary benchmark |
| FG-NET | 1,002 | 82 | 0–69 yrs | Cross-dataset generalization |
| AgeDB-30 | ~16K | ~570 | 20–70 yrs | Cross-dataset generalization |

Datasets are **not included** in this repository. Download links:
- MORPH-2: [Academic license required](https://uncw.edu/oic/tech/morph.html)
- FG-NET: [Kaggle](https://www.kaggle.com/datasets/mulukentesfaye/fgnet)
- AgeDB-30: [InsightFace release](https://github.com/deepinsight/insightface)

---

## Pipeline Flow
Notebook 1          Notebook 2a/2b         Notebook 3a/3b        Notebook 4
──────────          ──────────────         ──────────────        ──────────
Dataset      →   SAM Bidirectional   →   12-Score Multi-    →   Fusion +
Preparation      Age Transformation      Model Extraction       Evaluation
(pair CSVs)      (4 images/pair)         (similarity CSVs)      (results)

---

## Key Dependencies
torch
torchvision
insightface          # ArcFace (buffalo_l, ResNet-50)
timm                 # EfficientNet-B0
torchvision          # VGG16
lpips
scikit-image         # SSIM
dlib                 # 68-point face alignment
scikit-learn         # Logistic Regression, StandardScaler
pandas / numpy / matplotlib / seaborn

> All notebooks are designed for **Kaggle GPU** sessions (P100/T4).
> Notebooks 02a and 03a are the heaviest (~30 hr GPU budget each).
> Checkpoint/resume is built into notebooks 02a/02b and 03a/03b.

---

## Results Summary

| Dataset | Accuracy | F1 | AUC |
|---|---|---|---|
| MORPH-2 (test) | 96.61% | 0.9652 | — |
| FG-NET | 72.85% | 0.6309 | — |
| AgeDB-30 | 74.33% | 0.6578 | — |

d′ improves from 7.34 → 16.06 after fusion (MORPH-2 small-gap pairs).

---

## Citation

If you use this code or pipeline, please cite the accompanying paper:

```bibtex
@article{aifv2025,
  title   = {Age-Invariant Identity Verification Using Bidirectional
             SAM-Based Age Transformation and Multi-Model Score Fusion},
  year    = {2025}
}
```

---

## License

Code released under MIT License. Model weights (SAM, ArcFace) are subject
to their respective original licenses.