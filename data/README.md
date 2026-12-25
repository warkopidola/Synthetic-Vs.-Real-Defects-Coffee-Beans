# Data

## USK-Coffee

Febriana, Muchtar, Dawood, and Lin, "USK-COFFEE dataset: A multi-class green Arabica coffee bean dataset for deep learning," CyberneticsCom 2022.

Official sources: <https://comvis.unsyiah.ac.id/usk-coffee/> and <https://coffee.comvislab-usk.org/>. Check the license there before using or redistributing the images. **The images are not included in this repository.**

Expected layout:

```
data/usk-coffee/USK-Coffee/
├── train/{premium,defect,peaberry,longberry}/   # 1,200 images per class
├── val/{...}/                                   #   400 images per class
└── test/{...}/                                  #   400 images per class
```

The dataset has 8,000 JPEG images (256 x 256), 2,000 per class. This study **pools** the three official splits into one set per class and builds its own partition (`splits/`).

File names (`0.jpg` to `1999.jpg`) are unique within a class but **repeat across classes**. Splits are therefore always listed per class, and the code matches file names only within their own class.

```bash
python scripts/prepare_data.py /path/to/USK.zip   # extract and verify
python scripts/prepare_data.py --check            # verify only
```

## Folder contents

| Folder | Contents | Created by |
|---|---|---|
| `splits/` | File lists for N_ref, N_seed, N_in, A_gen, A_test, and `generation_manifest.json` | `notebooks/01_data_partition`, `notebooks/01b_prepare_generation_inputs` |
| `masks/` | Pixel masks of the 10 A_gen images (LabelMe annotations and PNG masks) | Manual annotation, `scripts/labelme_to_mask.py` |
