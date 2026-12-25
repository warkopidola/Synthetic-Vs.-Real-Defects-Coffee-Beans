# Paper-to-code map

| Paper element | Notebook or script | Output |
|---|---|---|
| Dataset extraction and verification | `scripts/prepare_data.py` | `data/usk-coffee/` |
| Data partition (Table II) | `01_data_partition` | `data/splits/*.txt` (verified) |
| N_ref, N_seed, N_in, A_gen, A_test (seed 42) | `01_data_partition` | verified identical to the files used |
| A_gen masks (LabelMe) | `scripts/labelme_to_mask.py` | `data/masks/*.png` |
| Generation manifest and TF-IDG target masks | `01b_prepare_generation_inputs` | manifest verified identical |
| CutPaste | `02_generate_cutpaste` | `$COFFEE_WORK/synthetic/cutpaste/` |
| TF-IDG | `03_generate_tfidg` | `$COFFEE_WORK/S_TFIDG/` |
| SeaS | `04_generate_seas` | `$COFFEE_WORK/S_SEAS/` |
| Detector scores | `05_score_detectors` | `scores_cache/*.npy` |
| Table IV | `06_evaluate` | `Table_IV_image_auroc.csv` |
| Tables V and VI (RQ1, RQ2) | `06_evaluate` | `Table_V_gap_and_ranking_agreement.csv` |
| RQ3 (Friedman, Wilcoxon with Holm) | `06_evaluate` | `Table_RQ3_friedman_wilcoxon_holm.csv` |
| Table VII (threshold sensitivity) | `06_evaluate` | `Table_VII_substitution_sensitivity.csv` |
| Table VIII (ablation) | `08_ablation` | `Table_VIII_ablation_study.csv` |
| Table IX (shape variants) | `06_evaluate` | `Table_IX_non_defective_variants.csv` |
| Figs. 2, 4, 5 | `06_evaluate` | `Fig_2_*.png`, `Fig_4_*.png`, `Fig_5_*.png` |
| Fig. 3 | `07_visualize_samples` | `Fig_3_generator_samples.png` |

## Facts derived from the data

- Each N_seed image is used 9 to 33 times (mean 19.9) and each A_gen reference 184 to 217 times, which is why the cluster bootstrap by seed image is needed.
- A_gen is chosen at random: the first 10 images of the shuffled defect class, using the same random generator that shuffles the premium class first.
- For every synthetic image, TF-IDG receives one reference drawn at random, with replacement, from the 10 A_gen images (`default_rng(777)`). Across the whole set, all 10 defects are used.
