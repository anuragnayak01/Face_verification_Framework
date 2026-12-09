# Age-gap-aware face verification: a controlled evaluation

Code, configuration and saved results for the paper "Age-Gap-Aware Face Verification: A Controlled Evaluation of Score Fusion, Synthetic Age Normalization and Three-Class Decisions".

The first submission is kept under the tag `v1-original-submission` and the branch `original-submission`. This `main` branch holds the revised study.

## What the study does

- Person-disjoint MORPH-2 splits (view_train 35%, fusion_fit 25%, calib 15%, test 25%, seed 42) with identity cleaning.
- Cross-dataset tests on FG-NET. AgeDB-30 is not used, because the release we obtained has no ages or identities. FADING was not evaluated.
- Standard impostors (same gender, gap-matched) and hard look-alike impostors mined with antelopev2.
- Views: direct ArcFace (InsightFace buffalo_l), SAM age editing, an AFN-style head, a texture graph.
- Fusion: logistic regression (per category, global, global with gap), with gradient boosting and Random Forest as comparisons.
- Three-class decision (accept, review, reject) with per-category Neyman-Pearson thresholds (1% FAR, 5% FRR).
- Person-cluster bootstrap, paired AUC differences against raw ArcFace with Holm correction, calibration, cost-sensitive thresholds.

## Layout

| Folder | Content |
|---|---|
| `scripts/` | numbered pipeline steps 00 to 15 and helper scripts |
| `common/` | shared code (metrics, alignment, editors, logging) |
| `tests/` | synthetic tests; run them as scripts, for example `python tests/test_closeout.py` |
| `config.yaml` | paths, split seed, gap categories, operating points |
| `logs/*.sh` | runners such as `closeout.sh` |
| `work/results*/` | saved tables and figures cited in the paper |
| `paper/` | LaTeX source and figures |

## Setup

```bash
pip install -r requirements.txt
```

- Install the PyTorch build that matches your CUDA driver.
- SAM: clone https://github.com/yuval-alaluf/SAM into `third_party/SAM` and place `sam_ffhq_aging.pt` at the path set in `config.yaml`.
- Datasets: download MORPH-2 and FG-NET from their owners (links are in the paper). The face images are not redistributed here.

## Run order

Long jobs should run detached, for example:

```bash
nohup setsid bash logs/closeout.sh > logs/closeout.txt 2>&1 < /dev/null &
```

Main steps: `15_env_report.py`, `11_compute_report.py`, `10_fuse_evaluate.py`, `12_extra_analyses.py`, `14_closeout.py`. Earlier steps (`00` to `09`) download data, build pairs, extract embeddings, edit images with SAM and train the AFN-style and graph heads.

## Model files and SHA-256

| File | SHA-256 |
|---|---|
| `sam_ffhq_aging.pt` (SAM, 2,270,547,237 bytes) | `6fbd6085e2e6001f51f6dee896ae5ba7bd6c3fab5c06fadba75f2a12188ba143` |
| `w600k_r50.onnx` (InsightFace buffalo_l, ArcFace) | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` |
| `glintr100.onnx` (InsightFace antelopev2, recogniser for hard impostors; re-downloaded) | `4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf` |

Software versions and hardware are in `work/results/environment.md`.

## Main results (see the paper for tables and intervals)

- Standard impostors understate the false acceptance rate by about 100 times compared with look-alike impostors.
- Thresholds calibrated on MORPH-2 do not transfer to FG-NET without recalibration.
- Conditioning the fused score on the known age gap gives a small supported AUC gain over raw ArcFace.
- SAM, the AFN-style head, the texture graph and nonlinear fusion give no supported cross-dataset gain.

## Licence

See `LICENSE`.
