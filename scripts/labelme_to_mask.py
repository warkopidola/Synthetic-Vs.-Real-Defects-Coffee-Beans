"""Ubah anotasi LabelMe menjadi mask PNG biner (255 = cacat). Logika sama dengan notebook eksperimen asli.

Pakai: python scripts/labelme_to_mask.py [folder_json] [folder_keluaran]
"""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "masks" / "labelme"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "data" / "masks"
dst.mkdir(parents=True, exist_ok=True)

for jf in sorted(src.glob("*.json")):
    d = json.load(open(jf))
    m = Image.new("L", (d["imageWidth"], d["imageHeight"]), 0)
    dr = ImageDraw.Draw(m)
    for sh in d["shapes"]:
        pts = [tuple(p) for p in sh["points"]]
        t = sh.get("shape_type", "polygon")
        if t == "polygon" and len(pts) >= 3:
            dr.polygon(pts, fill=255)
        elif t == "rectangle" and len(pts) == 2:
            dr.rectangle([pts[0], pts[1]], fill=255)
    assert np.array(m).max() == 255, f"Mask kosong: {jf.name}"
    m.save(dst / f"{jf.stem}.png")
    print(jf.name, f"{(np.array(m) > 0).mean():.1%} area cacat")
