from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def find_manifest(data_dir: Path) -> Path:
    candidates = [
        data_dir / "manifest.csv",
        data_dir / "pairs.csv",
        data_dir / "llvip_manifest.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    csvs = sorted(data_dir.rglob("*.csv"))
    if csvs:
        return csvs[0]
    raise FileNotFoundError(f"Manifest CSV bulunamadi: {data_dir}")


def resolve_img(base: Path, raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p
    for cand in (base / p, Path.cwd() / p, Path("data") / p):
        if cand.exists():
            return cand
    return base / p


def pick_cols(fieldnames: list[str]) -> tuple[str, str, str | None]:
    low = {c.lower(): c for c in fieldnames}
    pair_col = low.get("pair_id") or low.get("id") or low.get("name")
    ir_col = (
        low.get("ir_path")
        or low.get("thermal_path")
        or low.get("infrared_path")
        or low.get("ref_path")
    )
    rgb_col = (
        low.get("rgb_path")
        or low.get("visible_path")
        or low.get("vis_path")
        or low.get("mov_path")
    )
    if not ir_col or not rgb_col:
        raise ValueError(f"IR/RGB kolonlari bulunamadi. Mevcut: {fieldnames}")
    return pair_col or "", ir_col, rgb_col


def grad_corr(a: np.ndarray, b: np.ndarray) -> float:
    gx_a = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    gx_b = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    mag_a = np.hypot(gx_a, gy_a).ravel()
    mag_b = np.hypot(gx_b, gy_b).ravel()
    mag_a -= mag_a.mean()
    mag_b -= mag_b.mean()
    denom = float(np.linalg.norm(mag_a) * np.linalg.norm(mag_b))
    return float(np.dot(mag_a, mag_b) / denom) if denom > 1e-8 else 0.0


def orb_spread(ir_g: np.ndarray, rgb_g: np.ndarray) -> tuple[int, int, float]:
    orb = cv2.ORB_create(nfeatures=2000)
    kp1, des1 = orb.detectAndCompute(ir_g, None)
    kp2, des2 = orb.detectAndCompute(rgb_g, None)
    if des1 is None or des2 is None:
        return 0, 0, 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    if not matches:
        return len(kp1), len(kp2), 0.0
    pts = np.float32([kp1[m.queryIdx].pt for m in matches])
    h, w = ir_g.shape[:2]
    bbox_area = (pts[:, 0].max() - pts[:, 0].min()) * (pts[:, 1].max() - pts[:, 1].min())
    spread = float(bbox_area / max(w * h, 1))
    return len(kp1), len(kp2), spread


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--max-pairs", type=int, default=25)
    ap.add_argument("--out", type=Path, default=Path("data/outputs/dataset_audit.csv"))
    args = ap.parse_args()

    manifest = args.manifest or find_manifest(args.data_dir)
    base = manifest.parent

    with manifest.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        pair_col, ir_col, rgb_col = pick_cols(reader.fieldnames or [])
        rows = list(reader)[: args.max_pairs]

    out_rows = []
    size_mismatches = 0
    for i, r in enumerate(rows):
        pid = r.get(pair_col, f"pair_{i:03d}") if pair_col else f"pair_{i:03d}"
        ir_p = resolve_img(base, r[ir_col])
        rgb_p = resolve_img(base, r[rgb_col])
        ir = cv2.imread(str(ir_p), cv2.IMREAD_UNCHANGED)
        rgb = cv2.imread(str(rgb_p), cv2.IMREAD_UNCHANGED)
        if ir is None or rgb is None:
            print(f"[MISSING] {pid}: ir={ir_p.exists()} rgb={rgb_p.exists()}")
            continue

        ir_shape = ir.shape
        rgb_shape = rgb.shape
        if ir_shape[:2] != rgb_shape[:2]:
            size_mismatches += 1

        ir_g = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY) if ir.ndim == 3 else ir
        rgb_g = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if rgb.ndim == 3 else rgb
        if ir_g.shape != rgb_g.shape:
            rgb_g = cv2.resize(rgb_g, (ir_g.shape[1], ir_g.shape[0]), interpolation=cv2.INTER_AREA)

        ir_f = ir_g.astype(np.float32)
        rgb_f = rgb_g.astype(np.float32)
        gray_corr = float(np.corrcoef(ir_f.ravel(), rgb_f.ravel())[0, 1])
        g_corr = grad_corr(ir_f, rgb_f)
        black_ir = float((ir_g <= 3).mean())
        black_rgb = float((rgb_g <= 3).mean())
        kp_ir, kp_rgb, spread = orb_spread(ir_g, rgb_g)

        out_rows.append(
            {
                "pair_id": pid,
                "ir_shape": "x".join(map(str, ir_shape)),
                "rgb_shape": "x".join(map(str, rgb_shape)),
                "ir_mean": f"{ir_f.mean():.1f}",
                "ir_std": f"{ir_f.std():.1f}",
                "rgb_mean": f"{rgb_f.mean():.1f}",
                "rgb_std": f"{rgb_f.std():.1f}",
                "black_ir": f"{black_ir:.3f}",
                "black_rgb": f"{black_rgb:.3f}",
                "gray_corr": f"{gray_corr:.3f}",
                "grad_corr": f"{g_corr:.3f}",
                "kp_ir": kp_ir,
                "kp_rgb": kp_rgb,
                "orb_spread": f"{spread:.3f}",
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    def avg(k: str) -> float:
        return sum(float(x[k]) for x in out_rows) / max(len(out_rows), 1)

    print(f"Manifest: {manifest} | Incelenen cift: {len(out_rows)} | Boyut uyusmazligi: {size_mismatches}")
    print(f"Ort. parlaklik/std -> IR: {avg('ir_mean'):.1f}/{avg('ir_std'):.1f} | RGB: {avg('rgb_mean'):.1f}/{avg('rgb_std'):.1f}")
    print(f"Ort. siyah kenar/piksel -> IR: {avg('black_ir'):.3f} | RGB: {avg('black_rgb'):.3f}")
    print(f"Ort. korelasyon -> gray_corr: {avg('gray_corr'):.3f} | grad_corr: {avg('grad_corr'):.3f} | orb_spread: {avg('orb_spread'):.3f}")
    print(f"Kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
