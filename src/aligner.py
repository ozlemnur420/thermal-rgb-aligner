import cv2
import numpy as np


def _motion_flag(motion: str) -> int:
    return cv2.MOTION_HOMOGRAPHY if motion == "homography" else cv2.MOTION_AFFINE


def align_ecc(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    motion: str = "homography",
    n_iter: int = 200,
    eps: float = 1e-6,
    init_warp: np.ndarray | None = None,
):
    flag = _motion_flag(motion)
    if init_warp is not None:
        warp_matrix = init_warp.astype(np.float32).copy()
    else:
        warp_matrix = (
            np.eye(3, 3, dtype=np.float32)
            if flag == cv2.MOTION_HOMOGRAPHY
            else np.eye(2, 3, dtype=np.float32)
        )

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, n_iter, eps)
    ref_f = ref_gray.astype(np.float32) / 255.0
    mov_f = mov_gray.astype(np.float32) / 255.0

    try:
        _, warp_matrix = cv2.findTransformECC(ref_f, mov_f, warp_matrix, flag, criteria)
    except cv2.error:
        return mov_gray.copy(), warp_matrix, False

    h, w = ref_gray.shape[:2]
    if flag == cv2.MOTION_HOMOGRAPHY:
        aligned = cv2.warpPerspective(
            mov_gray, warp_matrix, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        )
    else:
        aligned = cv2.warpAffine(
            mov_gray, warp_matrix, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
        )

    return aligned, warp_matrix, True


def align_orb_ransac(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    nfeatures: int = 2000,
    min_matches: int = 12,
    ransac_thresh: float = 5.0,
):
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(mov_gray, None)

    if des1 is None or des2 is None:
        return mov_gray.copy(), None, 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
    if len(matches) < min_matches:
        return mov_gray.copy(), None, len(matches)

    pts_ref = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_mov = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_mov, pts_ref, cv2.RANSAC, ransac_thresh)
    if H is None:
        return mov_gray.copy(), None, 0

    h, w = ref_gray.shape[:2]
    aligned = cv2.warpPerspective(mov_gray, H, (w, h))
    inliers = int(mask.sum()) if mask is not None else 0
    return aligned, H, inliers


def _valid_homography_mask(H: np.ndarray | None, shape: tuple[int, int]) -> float:
    if H is None or H.shape != (3, 3) or abs(float(np.linalg.det(H))) < 1e-6:
        return 0.0
    h, w = shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, H)
    if not np.isfinite(projected).all() or not cv2.isContourConvex(projected.astype(np.float32)):
        return 0.0
    area = float(cv2.contourArea(projected.astype(np.float32)))
    return area / float(max(w * h, 1))


def align_orb_with_ecc_fallback(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    min_inliers: int = 8,
    min_area_ratio: float = 0.25,
    max_area_ratio: float = 2.50,
    ecc_motion: str = "homography",
    ecc_n_iter: int = 120,
    ecc_eps: float = 1e-5,
):
    orb_aligned, H, inliers = align_orb_ransac(ref_gray, mov_gray)
    area_ratio = _valid_homography_mask(H, ref_gray.shape[:2])

    orb_ok = (
        H is not None
        and inliers >= min_inliers
        and (min_area_ratio <= area_ratio <= max_area_ratio)
    )
    if orb_ok:
        return orb_aligned, H, "orb_ransac", inliers

    ecc_aligned, warp, ecc_ok = align_ecc(
        ref_gray,
        mov_gray,
        motion=ecc_motion,
        n_iter=ecc_n_iter,
        eps=ecc_eps,
    )
    if ecc_ok:
        ecc_mae = float(np.mean(np.abs(ref_gray.astype(np.float32) - ecc_aligned.astype(np.float32))))
        raw_mae = float(np.mean(np.abs(ref_gray.astype(np.float32) - mov_gray.astype(np.float32))))
        if ecc_mae <= raw_mae * 1.05:
            return ecc_aligned, warp, "ecc_fallback", inliers

    return mov_gray.copy(), None, "raw_fallback", inliers
