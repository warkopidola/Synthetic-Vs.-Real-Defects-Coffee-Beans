"""Ekstrak USK.zip ke data/usk-coffee/ dan verifikasi struktur dataset.

Pakai:  python scripts/prepare_data.py /path/ke/USK.zip
        python scripts/prepare_data.py --check          # hanya verifikasi
"""
import argparse, sys, zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "data" / "usk-coffee"
CLASSES = ("premium", "defect", "peaberry", "longberry")
EXPECTED_PER_CLASS = 2000  # 1200 train + 400 val + 400 test


def locate_root(base: Path) -> Path:
    for cand in (base, base / "USK-Coffee"):
        if (cand / "train").is_dir():
            return cand
    sys.exit(f"Folder train/ tidak ditemukan di {base}")


def check(root: Path):
    names = {c: [] for c in CLASSES}
    for p in root.rglob("*.jpg"):
        split, cls = p.relative_to(root).parts[:2]
        if cls in names:
            names[cls].append((split, p))
    ok = True
    for c in CLASSES:
        n = len(names[c])
        splits = Counter(s for s, _ in names[c])
        uniq = len({p.name for _, p in names[c]})
        print(f"{c:<10} {n:>5} gambar  {dict(splits)}  nama unik: {uniq}")
        ok &= n == EXPECTED_PER_CLASS and uniq == n
    sample = next(iter(names["premium"]))[1]
    print("ukuran contoh:", Image.open(sample).size)
    print("OK" if ok else "STRUKTUR TIDAK SESUAI")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", nargs="?")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not a.check:
        if not a.zip:
            ap.error("berikan path USK.zip atau gunakan --check")
        DEST.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(a.zip) as z:
            z.extractall(DEST)
    check(locate_root(DEST))
