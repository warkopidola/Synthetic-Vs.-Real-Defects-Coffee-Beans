# A_gen masks

Defect masks of the 10 A_gen images, used by TF-IDG (reference mask) and the SeaS generator.

- `labelme/*.json`: LabelMe annotations (polygons, label `defect`).
- `*.png`: binary 256 x 256 masks (255 = defect), created with `python scripts/labelme_to_mask.py`.
