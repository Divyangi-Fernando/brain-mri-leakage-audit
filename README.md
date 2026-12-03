# Auditing shortcut learning and data leakage in brain tumor MRI classification

Code and small result files for the report. Python only. No data, model weights or credentials are included.

## Data
Brain Tumor MRI Dataset, **Version 2** (Masoud Nickparvar, Kaggle, CC BY 4.0):
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
1,400 Training and 400 Testing images per class (glioma, meningioma, notumor, pituitary), 7,200 in total.
Get it with `python download_data.py` (needs your own free Kaggle login) or download the zip by hand and
unzip so that `data/Training` and `data/Testing` exist. Check the counts before running anything.

## Setup
```
pip install -r requirements.txt
```
Run every command from this folder. Scripts 03, 05 and 06 need a GPU (we used a free Colab T4;
each full run took on the order of minutes per seed, see the report for our actual timings).

## Software versions
Printed in Google Colab (Python 3.13.18) on 23 Nov 2026: torch 2.14.1, torchvision 0.29.1, numpy 2.4.6,
pandas 2.2.3, scikit-learn 1.6.1, scipy 1.16.3, pillow 11.3.0, matplotlib 3.10.0, imagehash 4.3.2.
The version check was run on a CPU runtime; the training runs used a free Colab T4 GPU, so the torch build
there was a CUDA build and its version string may differ slightly. Scripts 01 and 02 were also run on a Windows laptop.

## Fast check (CPU, seconds, no data needed)
The prediction files from our runs are in `results/`. These scripts rebuild the report tables from them:
```
python scripts/04_twin_analysis.py
python scripts/07_calibration.py
python scripts/08_label_conflicts.py
```
(`dup_utils.py` and `common.py` are helper modules used by the scripts.) They overwrite the files of the same name in `results/`; the numbers should match the saved ones exactly.

## Full reproduction
| Step | Command | Needs | What it produces |
|---|---|---|---|
| 1 | `python scripts/01_explore_metadata_baseline.py` | data | image sizes per class; accuracy of a model that sees only image width/height |
| 2 | `python scripts/02_duplicates.py` | data | exact-duplicate groups; nearest Training image (perceptual hash) for every Testing image |
| 3 | `python scripts/03_train_shipped_split.py` | data, GPU | baseline ResNet18 on the shipped split, seeds 0-2, saved predictions |
| 4 | `python scripts/04_twin_analysis.py` | steps 2, 3 | accuracy with and without near-duplicate "twins" |
| 5 | `python scripts/05_masked_tests.py --experiment test_masked` | data, GPU | normal model tested with border or centre blanked |
| 5b | `python scripts/05_masked_tests.py --experiment train_on_masked --seeds 0` | data, GPU | new models trained on border-only / centre-only images (one seed in our report) |
| 6 | `python scripts/06_grouped_split.py` | data, GPU | random vs. grouped 80/20 split of all 7,200 images, seeds 0-2 |
| 7 | `python scripts/07_calibration.py` | steps 2, 3 | confidence vs. accuracy, ECE, reliability plot |
| 8 | `python scripts/08_label_conflicts.py` | step 6 | near-identical images that carry different labels |
| 9 | `python scripts/09_embedding_duplicates.py` | data, steps 2, 3 (GPU helps) | second duplicate detector (ResNet18 image embeddings, cosine similarity); accuracy with and without its twins |
| 10 | `python scripts/10_threshold_sweep.py` | step 9 output | how the embedding-twin counts and accuracies change with the cut-off (CPU, seconds) |
| 11 | `python scripts/11_make_figures_tables.py` | results files | Table 1, Table 2, Fig. 1 (cropped from `pairs_most_similar.png`) and Fig. 2 (CPU, seconds) |
| 12 | `python scripts/12_pixel_check_pairs.py --data-root data` | data, step 2 | pixel-by-pixel check of the hash-distance-0 pairs, and example pair pictures |

Options: `--seeds`, `--epochs`, `--data-root`, `--results`, `--no-pretrained` (see `--help`).
Common settings in all training scripts: ResNet18 pretrained on ImageNet, greyscale images resized to
224x224 and copied to 3 channels, 5 epochs, AdamW (lr 3e-4), batch size 64, random horizontal flip.
The test set is never used to choose settings.

## Which file supports which result
| Result in the report | Files in `results/` |
|---|---|
| Image size alone predicts class | `metadata_baseline.json`, `image_index.csv` (made by script 01) |
| Exact duplicates | `exact_duplicate_groups.csv` (made by script 02) |
| Near-duplicate twins, Testing vs Training | `near_dup_test_vs_train.csv`; pixel check: `distance0_pairs_checked.csv`, `pairs_most_similar.png`, `pairs_least_similar.png` (script 12) |
| Tables and figures in the report | `table1_evaluation_methods.csv`, `table2_image_regions.csv`, `fig1_twin_pairs.png`, `fig2_accuracy_by_evaluation.png` (script 11) |
| Baseline accuracy, 3 seeds | `test_preds_seed{0,1,2}.csv` |
| Accuracy with twins removed | `twin_analysis_by_seed.csv`, `twin_analysis_summary.csv` |
| Border / centre tests | `masked_*_seed0.csv`, `trained_full_tested_masked_*.csv`, `masked_examples.png`, `top_strips.png` |
| Random vs grouped split | `split_protocols_*.csv`, `pooled_groups_T2.csv`, `split_{random,grouped}_seed{N}.csv` |
| Calibration | `calibration_*.csv`, `reliability.png` |
| First embedding run (cut-off 0.93, judged too loose; kept for transparency) | `embedding_run1_cutoff0.93/` |
| Label conflicts | `mixed_class_groups.csv`, `mixed_groups.png`, `group48.png` |
| Embedding-based twins | `embedding_nn_test_vs_train.csv`, `embedding_threshold_report.json`, `embedding_twin_analysis_*.csv`, `embedding_only_examples.png` (made by script 09), `embedding_threshold_sweep.csv` (script 10) |

## Known limits of reproduction
- GPU training is not bit-for-bit repeatable, so a re-run will give slightly different numbers
  (for example a few tenths of a percentage point of accuracy). The saved files are the numbers the report uses.
- Perceptual-hash grouping is approximate: it can link unrelated images and miss rotated or re-contrasted copies.
  It does not identify patients.
