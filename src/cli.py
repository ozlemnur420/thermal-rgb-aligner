from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.aligner import align_ecc, align_orb_ransac, align_orb_with_ecc_fallback
from src.metrics import compute_metrics
from src.preprocess import to_clahe_gray


def load_config(path: str) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_overlay(ref_gray: np.ndarray, mov_gray: np.ndarray) -> np.ndarray:
    overlay = np.zeros((ref_gray.shape[0], ref_gray.shape[1], 3), dtype=np.uint8)
    overlay[:, :, 0] = ref_gray
    overlay[:, :, 1] = ref_gray
    overlay[:, :, 2] = mov_gray
    return overlay


def _to_ecc_init_warp(H: np.ndarray | None, motion: str) -> np.ndarray | None:
    if H is None:
        return None
    try:
        inv_H = np.linalg.inv(H.astype(np.float64))
        if abs(inv_H[2, 2]) > 1e-9:
            inv_H = inv_H / inv_H[2, 2]
    except np.linalg.LinAlgError:
        return None
    return (inv_H[:2, :] if motion == "affine" else inv_H).astype(np.float32)


def run_pair(ref_path: Path, mov_path: Path, cfg: dict, out_dir: Path, tag: str) -> list[dict]:
    ref_raw = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
    mov_raw = cv2.imread(str(mov_path), cv2.IMREAD_GRAYSCALE)
    if ref_raw is None or mov_raw is None:
        return []

    if ref_raw.shape != mov_raw.shape:
        mov_raw = cv2.resize(
            mov_raw, (ref_raw.shape[1], ref_raw.shape[0]), interpolation=cv2.INTER_LINEAR
        )

    p_cfg = cfg["preprocess"]
    e_cfg = cfg["ecc"]
    o_cfg = cfg["orb"]
    grid = tuple(p_cfg["tile_grid"])
    thresh = int(p_cfg["mask_thresh"])
    motion = str(e_cfg["motion"])

    ref_p = to_clahe_gray(ref_raw, clip_limit=p_cfg["clip_limit"], tile_grid=grid)
    mov_p = to_clahe_gray(mov_raw, clip_limit=p_cfg["clip_limit"], tile_grid=grid)

    rows: list[dict] = []

    # 1. Ham (ayni uzayda: ref_raw vs mov_raw)
    m_raw = compute_metrics(ref_raw, mov_raw, mask_thresh=thresh)
    rows.append({
        "pair_id": tag,
        "method": "raw",
        "mode": "raw",
        "orb_inliers": -1,
        "ms": 0.0,
        "ok": 1,
        **m_raw,
    })

    # 2. CLAHE + ORB-RANSAC
    t0 = time.perf_counter()
    orb_img, H, orb_inliers = align_orb_ransac(
        ref_p,
        mov_p,
        nfeatures=int(o_cfg["nfeatures"]),
        min_matches=int(o_cfg["min_matches"]),
        ransac_thresh=float(o_cfg["ransac_thresh"]),
    )
    dt_orb = (time.perf_counter() - t0) * 1000.0
    m_orb = compute_metrics(ref_p, orb_img, mask_thresh=thresh)
    rows.append({
        "pair_id": tag,
        "method": "clahe_orb_ransac",
        "mode": "orb_ransac",
        "orb_inliers": orb_inliers,
        "ms": dt_orb,
        "ok": int(H is not None),
        **m_orb,
    })

    # 3. CLAHE + ECC
    init_warp = _to_ecc_init_warp(H, motion)
    t0 = time.perf_counter()
    ecc_img, _, ecc_ok = align_ecc(
        ref_p,
        mov_p,
        motion=motion,
        n_iter=int(e_cfg["n_iter"]),
        eps=float(e_cfg["eps"]),
        init_warp=init_warp,
    )
    dt_ecc = (time.perf_counter() - t0) * 1000.0
    m_ecc = compute_metrics(ref_p, ecc_img, mask_thresh=thresh)
    rows.append({
        "pair_id": tag,
        "method": "clahe_ecc",
        "mode": "ecc_init_orb",
        "orb_inliers": orb_inliers,
        "ms": dt_orb + dt_ecc,
        "ok": int(ecc_ok),
        **m_ecc,
    })

    # 4. CLAHE + ORB guard + ECC fallback
    t0 = time.perf_counter()
    fb_img, _, fb_mode, fb_inliers = align_orb_with_ecc_fallback(
        ref_p,
        mov_p,
        min_inliers=int(o_cfg.get("min_matches", 12)),
        ecc_motion=motion,
        ecc_n_iter=int(e_cfg["n_iter"]),
        ecc_eps=float(e_cfg["eps"]),
    )
    dt_fb = (time.perf_counter() - t0) * 1000.0
    m_fb = compute_metrics(ref_p, fb_img, mask_thresh=thresh)
    rows.append({
        "pair_id": tag,
        "method": "clahe_orb_ecc_fallback",
        "mode": fb_mode,
        "orb_inliers": fb_inliers,
        "ms": dt_fb,
        "ok": int(fb_mode != "raw_fallback"),
        **m_fb,
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{tag}_before_overlay.png"), make_overlay(ref_p, mov_p))
    cv2.imwrite(str(out_dir / f"{tag}_after_ecc_overlay.png"), make_overlay(ref_p, ecc_img))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Thermal-RGB alignment benchmark CLI")
    parser.add_argument("--config", default="configs/align.yaml")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--max-pairs", type=int, default=25)
    parser.add_argument("--out-dir", default="data/outputs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)
    all_rows: list[dict] = []

    with manifest_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if args.max_pairs > 0 and idx >= args.max_pairs:
                break
            ref_key = next((k for k in ("infrared_path", "ir_path", "ref_path", "thermal_path") if row.get(k)), None)
            mov_key = next((k for k in ("visible_path", "vis_path", "mov_path", "rgb_path") if row.get(k)), None)
            if ref_key and mov_key:
                ref_path = Path(row[ref_key])
                mov_path = Path(row[mov_key])
            else:
                split = row.get("split", "train")
                stem = Path(row.get("pair_id") or f"{idx:06d}").name.split("_")[-1]
                root = Path("data/raw/LLVIP")
                ref_path = root / "infrared" / split / f"{stem}.jpg"
                mov_path = root / "visible" / split / f"{stem}.jpg"
            tag = row.get("pair_id") or f"{idx:03d}_{ref_path.stem}"
            all_rows.extend(run_pair(ref_path, mov_path, cfg, out_dir, tag))

    if not all_rows:
        print("Islenecek cift bulunamadi.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Kaydedildi: {csv_path} ({len(all_rows)} satir)")


if __name__ == "__main__":
    main()
