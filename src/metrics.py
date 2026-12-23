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

    if np.any(valid_mask):
        ref_eval = np.where(valid_mask, ref_f, 0.0)
        aln_eval = np.where(valid_mask, aln_f, 0.0)
        diff = np.abs(ref_f[valid_mask] - aln_f[valid_mask])
        rmse = float(np.sqrt(np.mean((ref_f[valid_mask] - aln_f[valid_mask]) ** 2)))
        p95_err = float(np.percentile(diff, 95))
    else:
        ref_eval, aln_eval = ref_f, aln_f
        rmse = float(np.sqrt(np.mean((ref_f - aln_f) ** 2)))
        p95_err = float(np.percentile(np.abs(ref_f - aln_f), 95))

    ssim_val = float(ssim(ref_eval, aln_eval, data_range=255.0))

    ref_mask = (ref_gray > mask_thresh) & valid_mask
    aln_mask = (aligned_gray > mask_thresh) & valid_mask
    union = np.logical_or(ref_mask, aln_mask).sum()
    iou = float(np.logical_and(ref_mask, aln_mask).sum() / union) if union > 0 else 0.0

    return {
        "ssim": ssim_val,
        "rmse": rmse,
        "iou": iou,
        "p95_abs_diff": p95_err,
    }
