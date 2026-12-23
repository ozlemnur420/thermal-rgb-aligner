import cv2
import numpy as np

from src.aligner import align_ecc, align_orb_ransac
from src.metrics import compute_metrics
from src.preprocess import to_clahe_gray


def _make_synthetic_pair():
    rng = np.random.default_rng(42)
    ref = np.zeros((256, 256), dtype=np.uint8)
    cv2.rectangle(ref, (40, 50), (190, 180), 200, 3)
    cv2.circle(ref, (128, 115), 35, 160, -1)
    cv2.line(ref, (20, 220), (235, 35), 220, 2)
    ref = np.clip(ref.astype(np.int16) + rng.normal(0, 6, ref.shape), 0, 255).astype(np.uint8)

    M = cv2.getRotationMatrix2D((128, 128), angle=3.0, scale=1.0)
    M[0, 2] += 6.0
    M[1, 2] -= 4.0
    mov = cv2.warpAffine(ref, M, (256, 256), flags=cv2.INTER_LINEAR)
    return ref, mov


def test_ecc_improves_ssim():
    ref, mov = _make_synthetic_pair()
    ref_p = to_clahe_gray(ref)
    mov_p = to_clahe_gray(mov)

    before = compute_metrics(ref_p, mov_p)
    aligned, _, ok = align_ecc(ref_p, mov_p, motion="affine", n_iter=150)
    assert ok
    after = compute_metrics(ref_p, aligned)

    assert after["ssim"] > before["ssim"]
    assert after["rmse"] < before["rmse"]


def test_orb_returns_valid_shape():
    ref, mov = _make_synthetic_pair()
    aligned, H, _ = align_orb_ransac(to_clahe_gray(ref), to_clahe_gray(mov))
    assert aligned.shape == ref.shape
    assert H is None or H.shape == (3, 3)
