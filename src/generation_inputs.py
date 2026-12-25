"""Input generator: target mask TF-IDG dan manifest generasi.

Fungsi object_mask, augment_mask, dan place_mask disalin tanpa perubahan dari notebook eksperimen asli.
Kualitas segmentasi Otsu sebaiknya dicek secara visual.
"""
import json
from pathlib import Path

import cv2
import numpy as np

def object_mask(bgr):
    """Segmentasi objek (biji) dengan Otsu; asumsi latar kontras. VERIFIKASI visual pada data Anda."""
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    if (border > 0).mean() > 0.5:                       # latar terdeteksi putih -> balik
        m = 255 - m
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m > 0
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def augment_mask(mask, rng):
    ys, xs = np.where(mask > 0)
    crop = (mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8)
    if rng.random() < 0.5: crop = crop[:, ::-1]
    if rng.random() < 0.5: crop = crop[::-1]
    h, w = crop.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), rng.uniform(0.8, 1.2))
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c) + 1, int(h * c + w * s) + 1
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(np.ascontiguousarray(crop), M, (nw, nh), flags=cv2.INTER_NEAREST)
    ys, xs = np.where(out > 0)
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def place_mask(shape, obj, m, rng, tries=200, min_in=0.9):
    H, W = shape
    if m.shape[0] >= H or m.shape[1] >= W:              # jaga agar muat
        f = 0.5 * min(H / m.shape[0], W / m.shape[1])
        m = cv2.resize(m, (max(1, int(m.shape[1] * f)), max(1, int(m.shape[0] * f))), interpolation=cv2.INTER_NEAREST)
    h, w = m.shape
    best, best_xy = -1.0, (0, 0)
    for _ in range(tries):
        x, y = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
        frac = (m.astype(bool) & obj[y:y + h, x:x + w]).sum() / max(1, m.sum())
        if frac > best:
            best, best_xy = frac, (x, y)
        if frac >= min_in:
            break
    canvas = np.zeros((H, W), np.uint8)
    x, y = best_xy
    canvas[y:y + h, x:x + w] = m * 255
    return canvas


def build_inputs(normal_seed_paths, agen_paths, ref_mask_dir, out_dir, n, seed=777):
    """Bangun n entri manifest dan n target mask. Urutan pemakaian RNG sama dengan eksperimen asli.

    normal_seed_paths : path N_seed, urutan sesuai data/splits/N_seed.txt
    agen_paths        : path A_gen, urutan sesuai data/splits/A_gen.txt
    """
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i in range(n):
        normal = normal_seed_paths[rng.integers(len(normal_seed_paths))]
        ref = agen_paths[rng.integers(len(agen_paths))]
        bgr = cv2.imread(str(normal))
        ref_mask_path = Path(ref_mask_dir) / f"{Path(ref).stem}.png"
        ref_mask = cv2.imread(str(ref_mask_path), cv2.IMREAD_GRAYSCALE)
        tmask = place_mask(bgr.shape[:2], object_mask(bgr), augment_mask(ref_mask, rng), rng)
        name = f"tfidg_{i:05d}.png"
        cv2.imwrite(str(out_dir / name), tmask)
        manifest.append(dict(idx=i, normal=Path(normal).name, reference=Path(ref).name,
                             ref_mask=ref_mask_path.name, target_mask=name))
    return manifest
