# gafnet2 - rebuilt experiments (direct + SAM + FADING + AFN-style + graph)

Read `coding_notes/00-09_*.md` first (rules per part). Everything long runs DETACHED; logs go to `logs/`.

## Run everything (detached, resumable)
```bash
pip install -r requirements.txt            # GPU stack: install the CUDA build matching your driver (Blackwell: recent torch)
# 1) edit config.yaml: AgeDB slug (REPLACE-ME), worker device strings (verify with `nvidia-smi -L`)
# 2) OPTIONAL smoke tests first (look at the outputs!):
#    python scripts/03_edit_sam.py --build-jobs && CUDA_VISIBLE_DEVICES=<dev> python scripts/03_edit_sam.py --worker 4 --smoke 20
nohup scripts/run_pipeline.sh --kaggle-json /path/to/kaggle.json > logs/pipeline.txt 2>&1 &
#    options: --with-fading (only after the FADING adapter is verified) --skip-sam --agedb-ages ages.csv
tail -f logs/pipeline.txt ; tail -f logs/*.log ; nvidia-smi
```
Finished stages leave `work/pipeline_state/<stage>.done` (delete one to re-run it). Stop: `scripts/stop_workers.sh <task>`.
Final outputs: `work/results/report.md` + CSVs, `work/manifest.json`.

## Pipeline stages
| # | script | what | needs |
|---|---|---|---|
| 00 | `00_download_data.py` | kagglehub download (kaggle.json copied to ~/.kaggle, never logged) | network |
| 01 | `01_audit_and_pairs.py` | MORPH age-offset audit, person-disjoint splits (view_train/fusion_fit/calib/test), pairs, matched-gap same-gender impostors, AgeDB ages=unknown unless supplied | CPU |
| 02 | `02_extract_direct.py` | ArcFace embeddings, resize AND canonical alignment, gender/age attrs; `--set orig/sam/fading`, `--pack buffalo_l/antelopev2` | GPU x8 |
| 05 | `05_hard_impostors.py` | look-alike impostors (mined with antelopev2 to avoid ArcFace judging itself) | CPU |
| 03 | `03_edit_sam.py` | SAM edits (fwd img1->age2, bwd img2->age1), multi-step | GPU x8 |
| 04 | `04_edit_fading.py` | FADING edits (**adapter unverified**) | GPU (>=16 GB) |
| 07 | `07_extract_graph_inputs.py` | 68 landmarks + 9 region embeddings | GPU x8 |
| 08 | `08_train_afn.py` | AFN-inspired factorization (+ nohcr, linear controls), 3 seeds | GPU |
| 09 | `09_train_graph.py` | graph transformer (+ geom-only, app-only controls), 3 seeds | GPU |
| 06 | `06_score_views.py` | raw-cosine scores, IPS, skipped flags per pair | CPU |
| 10 | `10_fuse_evaluate.py` | fusion, NP thresholds, calibration, 3-class, bootstrap, paired tests, report | CPU |
| 11 | `11_compute_report.py` | s/pair, passes, GPU peak memory | CPU |

## What was tested here (sandbox: no GPU, no torch, no network, no pyarrow)
`python tests/test_core.py`, `python tests/test_scoring_synthetic.py`, `python tests/test_fuse_synthetic.py` all pass:
metrics, queue (8 processes, stale claims, poisoned chunks), pair/split/impostor logic, 05 + 06 on synthetic embeddings
(key mapping, NaN fallback, skipped flags, hard impostors harder than random), and the full 10 on synthetic scores
with planted truth (an informative view IS flagged as a supported gain, a no-information view is NOT, AgeDB without
ages only gets global models, thresholds land near the NP targets). The pipeline runner's resume/fail logic was
tested with stub stages.
**NOT run (needs your machine): 00, 02, 03, 04, 07, 08, 09 and the real data layout in 01.** 08/09 are only
syntax-checked and desk-checked: expect to fix small things on the first `--epochs 2` run.

## Things to check/decide before the long run
1. **GPU slots.** Your listing shows 2 distinct UUIDs shared by 4 workers each; `config.yaml` divides memory
   (5.9 GB / 23.7 GB per worker). SAM (8 GB) / FADING (16 GB) minimums are ESTIMATES: read the logged peak memory in the smoke run.
2. **AgeDB**: slug in config; ages unknown -> editors skip it; evaluated with direct/AFN/graph + global models only
   (pass `--agedb-ages image,age.csv` or validated estimates to enable categories + editors).
3. **MORPH age**: step 01 logs filename-age minus CSV-age; choose with `01 --morph-age-source filename|csv` (default filename).
4. **FADING**: README read only. Needs source age + gender per image; output naming undocumented; license not stated.
   Replace the CLI call by an in-process call (model loads once per worker).
5. Landmarks come from insightface's 68-pt model (not dlib) - say so in the paper.
6. AFN view is **AFN-inspired** (frozen embeddings), not the published AFN.
7. Paired tests use a normal-approximation p from the bootstrap SE; Holm within each model family
   (per_category x {all,large} is the pre-registered family). McNemar tests are not implemented.
8. Quality-shortcut probe (predict label from image blur/resolution) from notes/09 is NOT implemented; only the gap-only AUC check is.
9. antelopev2 download may need a manual unzip into `$INSIGHTFACE_HOME/models/antelopev2`.
10. /dev/shm is RAM: model caches vanish on reboot and count against memory (script warns when low).

## Review fixes (second line-by-line pass)
Queue: workers now poll until every chunk is done/poisoned (no early exit while a dead worker's claim is still fresh) and free their own stale claims on restart;
job-list fingerprint refuses a queue whose job list changed. IDs are read as strings everywhere. ArcMargin guard for th+m>pi; distance correlation no longer uses cdist (NaN grads).
01: NaN-gender bug in impostor matching fixed, view_train gets no eval pairs. 02: uses insightface's own aligned embedding. 03: SAM outputs resized to 256. 04: reads gender attrs from the right folder.
08: age-leakage probe grouped by person. 08/09: fail loudly if validation AUC is never finite.
Still open: AgeDB relative-path ids / identity clusters (check 01 on the real folder), 05/06/07/10/11 and shell scripts desk-checked only partly, FADING adapter unverified.

SAM: clone https://github.com/yuval-alaluf/SAM into third_party/SAM and place sam_ffhq_aging.pt at the path set in config.yaml.
