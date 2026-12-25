# Agreement Between Synthetic and Real Defects in Few-Shot Anomaly Detection on Green Coffee Beans

Hazel Raihan Gamisyah, Prasetyo Nurhadi, Farrel Argya Raharjo, Dendy Raffi Nur Achmad Dariswan Department of Statistics, Sepuluh Nopember Institute of Technology, Surabaya, Indonesia

Can a synthetic defect test set replace real defects when evaluating few-shot anomaly detectors? We test this on green coffee beans (USK-Coffee), using premium beans as normal and the defect class as real anomalies.

## Study design

| Component | Setting |
| --- | --- |
| Detectors (training-free) | PatchCore, AnomalyDINO, SubspaceAD |
| Reference images (k) | 2, 4, 8, 16, 32 (5 reference seeds) |
| Synthetic generators | CutPaste, TF-IDG (official repository), SeaS (custom implementation) |
| Metrics | Image-level AUROC gap, Kendall's τb |
| Substitution criterion | Mean absolute gap ≤ 0.05 **and** mean fixed-k τb > 0.5 |

## Main results

| Generator | Real defects used | Mean absolute AUROC gap | Mean fixed-k τb | Adequate substitute |
| --- | --- | --- | --- | --- |
| CutPaste | None | 0.221 | 0.867 | No |
| TF-IDG | References at inference, from a pool of 10 | 0.140 | 0.200 | No |
| SeaS | Fine-tuned on 10 | 0.140 | 0.200 | No |

All synthetic sets were easier than the real test set. CutPaste's ranking agreement should be read with caution: it depends on very small AUROC differences between two detectors near the ceiling.

## Repository structure

```
├── notebooks/        # 01-08, run in order
├── src/              # shared paths, TF-IDG patch and worker
├── scripts/          # dataset extraction, verification, mask conversion
├── data/             # splits, A_gen masks, dataset instructions
├── docs/             # paper-to-code map and release checklist
└── results/          # final tables and figures
```

## Installation

```bash
git clone https://github.com/warkopidola/Synthetic-Vs.-Real-Defects-Coffee-Beans.git
cd Synthetic-Vs.-Real-Defects-Coffee-Beans
pip install -r requirements.txt
```

See `docs/paper_to_code_map.md` for the mapping from paper tables and figures to notebooks.

## Environment

| Stage | Platform | GPU | Python | PyTorch | CUDA |
| --- | --- | --- | --- | --- | --- |
| CutPaste, SeaS, scoring, ablation, evaluation | Google Colab | 1x NVIDIA A100 | 3.13.18 | 2.14.1+cu130 | 13.0 |
| TF-IDG | Kaggle | 2x Tesla T4 | 3.13.16 | 2.11.0+cu130 | 13.0 |

Package versions are pinned in `requirements.txt` (Colab environment). TF-IDG uses commit `579994c` of the official repository, which is also its latest commit at the time of writing.

SeaS is a custom implementation based on the original paper (not from the official SeaS repository). TF-IDG uses the official repository with memory and numerical-stability patches.

## Data

USK-Coffee (Febriana et al., 2022) is available from the authors: <https://comvis.unsyiah.ac.id/usk-coffee/>. Check its license there; the images are not redistributed here. It has 8,000 JPEG images (256 x 256), 2,000 per class (premium, defect, peaberry, longberry). We pool the official train/val/test splits and build our own partition.

```bash
python scripts/prepare_data.py /path/to/USK.zip   # extract to data/usk-coffee/ and verify
```

| Split | Class | Images | Role |
| --- | --- | --- | --- |
| N_ref | Premium | 64 | Reference pool |
| N_seed | Premium | 100 | Seed images for generators |
| N_in | Premium | 1,836 | Normal test images |
| A_gen | Defect | 10 | Given to TF-IDG and SeaS |
| A_test | Defect | 1,990 | Real test anomalies |

Both classes are shuffled once with `np.random.default_rng(42)`. The first 10 shuffled defect images form A_gen, i.e. the generator images are chosen at random. Notebook 01 verifies the result against `data/splits/`. Peaberry and longberry images are evaluated separately as non-defective shape variants. File names repeat across classes, so splits are always stored per class. See `data/README.md`.

## Reproducing the experiments

Set the data locations, then run the notebooks from `notebooks/`:

```bash
export USK_ROOT=/path/to/USK-Coffee
export COFFEE_WORK=/path/to/outputs
```

| Notebook | Purpose |
| --- | --- |
| `01_data_partition` | Rebuild and verify the splits |
| `01b_prepare_generation_inputs` | A_gen masks, generation manifest, TF-IDG target masks |
| `02_generate_cutpaste` | CutPaste set |
| `03_generate_tfidg` | TF-IDG set |
| `04_generate_seas` | SeaS training and generation |
| `05_score_detectors` | Scores for the three detectors |
| `06_evaluate` | Tables, statistics, figures |
| `07_visualize_samples` | Generator sample grid |
| `08_ablation` | Detector ablation (Table VIII) |

The split lists, generation manifest, and A_gen masks are included in `data/`, and notebook 01b regenerates the TF-IDG target masks.

## Citation

The paper is not yet published.

```bibtex
@unpublished{gamisyah2026agreement,
  title  = {Agreement Between Synthetic and Real Defects in Few-Shot Anomaly Detection on Green Coffee Beans},
  author = {Gamisyah, Hazel Raihan and Nurhadi, Prasetyo and Raharjo, Farrel Argya and Dariswan, Dendy Raffi Nur Achmad},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and acknowledgments

Code is released under the MIT License (see `LICENSE`). The dataset and third-party code (TF-IDG, AnyDoor, DINOv2) keep their own licenses.

This work builds on USK-Coffee, PatchCore, AnomalyDINO, SubspaceAD, CutPaste, TF-IDG, and SeaS.
