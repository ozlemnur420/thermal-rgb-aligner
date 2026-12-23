from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.aligner import align_ecc, align_orb_ransac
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

    # 1. Ham (aynı uzayda: ref_raw vs mov_raw)
    m_raw = compute_metrics(ref_raw, mov_raw, mask_thresh=thresh)
    rows.append({"pair_id": tag, "method": "raw", "ms": 0.0, "ok": 1, **m_raw})

    # 2. CLAHE + ORB-RANSAC
    t0 = time.perf_counter()
    orb_img, H, _ = align_orb_ransac(
        ref_p,
        mov_p,
        nfeatures=int(o_cfg["nfeatures"]),
        min_matches=int(o_cfg["min_matches"]),
        ransac_thresh=float(o_cfg["ransac_thresh"]),
    )
    dt_orb = (time.perf_counter() - t0) * 1000.0
    m_orb = compute_metrics(ref_p, orb_img, mask_thresh=thresh)
    rows.append({"pair_id": tag, "method": "clahe_orb_ransac", "ms": dt_orb, "ok": int(H is not None), **m_orb})

    # 3. CLAHE + ECC (init_warp olmadan saf ECC'yi test etmek için _to_ecc_init_warp(None, motion) yapabilirsin)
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
        "ms": dt_orb + dt_ecc,
        "ok": int(ecc_ok),
        **m_ecc,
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

    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))[: args.max_pairs]
        for idx, row in enumerate(reader):
            pair_rows = run_pair(
                Path(row["visible_path"]),
                Path(row["thermal_path"]),
                cfg,
                out_dir,
                tag=f"{idx:03d}_{row['pair_id']}",
            )
            all_rows.extend(pair_rows)
    else:
        rng = np.random.default_rng(7)
        ref = np.zeros((320, 320), dtype=np.uint8)
        cv2.rectangle(ref, (50, 60), (260, 250), 210, 3)
        cv2.circle(ref, (160, 150), 45, 175, -1)
        ref = np.clip(ref.astype(np.int16) + rng.normal(0, 5, ref.shape), 0, 255).astype(np.uint8)

        M = cv2.getRotationMatrix2D((160, 160), angle=2.5, scale=1.0)
        M[0, 2] += 8.0
        M[1, 2] -= 5.0
        mov = cv2.warpAffine(ref, M, (320, 320), flags=cv2.INTER_LINEAR)

        tmp_dir = out_dir / "_synthetic"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        ref_p, mov_p = tmp_dir / "ref.png", tmp_dir / "mov.png"
        cv2.imwrite(str(ref_p), ref)
        cv2.imwrite(str(mov_p), mov)
        all_rows = run_pair(ref_p, mov_p, cfg, out_dir, tag="synth_000")

    if not all_rows:
        print("Hiç çift işlenemedi.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = out_dir / "benchmark.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["pair_id", "method", "ms", "ok", "ssim", "rmse", "iou", "p95_abs_diff"]
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Kaydedildi: {csv_out} ({len(all_rows)} satır)")
    for method in ("raw", "clahe_orb_ransac", "clahe_ecc"):
        sub = [r for r in all_rows if r["method"] == method]
        if not sub:
            continue
        print(
            f"{method:18s} | SSIM={np.mean([r['ssim'] for r in sub]):.4f} | "
            f"RMSE={np.mean([r['rmse'] for r in sub]):.2f} | "
            f"IoU={np.mean([r['iou'] for r in sub]):.4f} | "
            f"ms={np.mean([r['ms'] for r in sub]):.1f}"
        )


if __name__ == "__main__":
    main()
