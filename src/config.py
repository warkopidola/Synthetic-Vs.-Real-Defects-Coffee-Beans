"""Lokasi data. Ubah lewat environment variable, tanpa mengedit notebook."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
USK_ROOT = Path(os.environ.get("USK_ROOT", REPO / "data" / "usk-coffee"))   # dataset USK-Coffee
WORK = Path(os.environ.get("COFFEE_WORK", REPO / "work"))                   # keluaran (tidak di-commit)

SPLITS_DIR = REPO / "data" / "splits"
MASKS_DIR = Path(os.environ.get("AGEN_MASKS", REPO / "data" / "masks"))
TARGET_MASKS_DIR = WORK / "tfidg_target_masks"
CUTPASTE_DIR = WORK / "synthetic" / "cutpaste"
TFIDG_DIR = WORK / "S_TFIDG"
SEAS_DIR = WORK / "S_SEAS"
RESULTS_DIR = WORK / "results_ieee_access"
SCORES_CACHE_DIR = RESULTS_DIR / "scores_cache"

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def index_class(*class_names):
    """Semua citra di bawah folder kelas tertentu pada USK_ROOT, terurut berdasarkan path."""
    return sorted(
        (str(p) for p in USK_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
        and {s.lower() for s in p.relative_to(USK_ROOT).parts[:-1]} & set(class_names)),
        key=lambda s: Path(s).relative_to(USK_ROOT).as_posix(),
    )


def load_manifest():
    """Baca data/splits/generation_manifest.json (nama file saja) menjadi path lengkap."""
    import json
    with open(SPLITS_DIR / "generation_manifest.json") as f:
        items = json.load(f)
    prem = {Path(p).name: p for p in index_class("premium")}
    defect = {Path(p).name: p for p in index_class("defect", "defects")}
    return [{
        "idx": x["idx"],
        "normal_path": prem[x["normal"]],
        "defect_path": defect[x["reference"]],
        "defect_mask_path": str(MASKS_DIR / x["ref_mask"]),
        "target_mask_path": str(TARGET_MASKS_DIR / x["target_mask"]),
        "class_name": "defect",
        "out_name": f"seas_{x['idx']:05d}.png",
    } for x in items]
