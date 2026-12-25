import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def compute_metrics(
    ref_gray: np.ndarray,
    aligned_gray: np.ndarray,
    mask_thresh: int = 30,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    ref_f = ref_gray.astype(np.float32)
    aln_f = aligned_gray.astype(np.float32)

    if valid_mask is None:
        valid_mask = aligned_gray > 0
    valid_mask = valid_mask.astype(bool)

    if np.any(valid_mask):
        diff = np.abs(ref_f[valid_mask] - aln_f[valid_mask])
    else:
        diff = np.abs(ref_f - aln_f)
    rmse = float(np.sqrt(np.mean(diff**2)))
    p95_err = float(np.percentile(diff, 95))

    # SSIM is averaged only over windows that lie inside the valid region.
    _, ssim_map = ssim(ref_f, aln_f, data_range=255.0, full=True)
    core = cv2.erode(valid_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    ssim_val = float(ssim_map[core].mean()) if core.any() else float("nan")

    ref_mask = (ref_gray > mask_thresh) & valid_mask
    aln_mask = (aligned_gray > mask_thresh) & valid_mask
    union = np.logical_or(ref_mask, aln_mask).sum()
    iou = float(np.logical_and(ref_mask, aln_mask).sum() / union) if union > 0 else 0.0

    return {
        "ssim": ssim_val,
        "rmse": rmse,
        "iou": iou,
        "p95_abs_diff": p95_err,
        "coverage": float(valid_mask.mean()),
    }