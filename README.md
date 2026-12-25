# thermal-rgb-aligner

Cross-modal thermal (IR) and visible (RGB) image registration pipeline built with OpenCV, evaluated on the **LLVIP** dataset.

## Why Not Raw Intensity / ORB?
A 25-pair audit of LLVIP revealed severe cross-modal differences:
- **Luminance gap:** IR mean `100.6` vs. RGB mean `62.5`
- **Gradient correlation:** `0.122`
- **Note:** LLVIP pairs are already pre-registered with small inherent shifts (`~3.93 px`), making raw intensity metrics (SSIM/MAE) unreliable for measuring alignment quality.

Because of this, standard ORB+RANSAC (8-DOF) and single-scale raw intensity ECC failed to converge reliably.

## Approach
`align_ecc_pyramid` in `src/aligner.py` supports multiple preprocessing modes, with **`distance_transform`** as the default:
1. **Preprocessing:** CLAHE + Gaussian blur + Canny edges + L2 Distance Transform (`exp(-dt / 5.0)`) to align geometry rather than raw intensity.
2. **Motion model:** Euclidean (`cv2.MOTION_EUCLIDEAN`).
3. **Optimization:** Coarse-to-fine Pyramid ECC (`scales=(0.25, 0.5, 1.0)`).

## Benchmark (Synthetic Ground-Truth Warp — 10 Pairs)
Each RGB image was warped with a known Euclidean transform (**1.5° rotation + `(10, -8)` px translation**) and aligned back to the original IR frame.

| Method | Mean Corner Error (px) | Success Rate | Under 5 px |
| :--- | :---: | :---: | :---: |
| `raw_ecc` (intensity) | 130.70 | 0/10 | 0% |
| `grad_pyr` (CLAHE + Sobel) | 5.43 | 10/10 | 30% |
| **`dt_ecc` (Canny + Distance Transform)** | **4.14** | **10/10** | **90%** |

- **31.6x lower error** (96.8% reduction) compared to raw intensity ECC.
- Error range across all 10 pairs (`dt_ecc`): **`2.88 px` – `6.08 px`** (best: `190007` at **2.88 px**).

## Visual Verification
Comparison panels generated in `outputs/visuals/`:
- **Real pairs:** `*_real_panel.jpg` (IR, Raw Overlay, Aligned `dt_ecc`, 64px Checkerboard)
- **Synthetic warp recovery:** `*_synthetic_panel.jpg` (Before / After)

![Synthetic Recovery](outputs/visuals/190001_synthetic_panel.jpg)
![Real Alignment](outputs/visuals/190001_real_panel.jpg)
