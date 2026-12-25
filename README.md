# thermal-rgb-aligner

Cross-modal thermal (IR) and visible (RGB) image registration pipeline built with OpenCV, evaluated on the **LLVIP** dataset (1,500 pairs).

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

## Benchmark (Synthetic Ground-Truth Warp)
Each RGB image was warped with a known Euclidean transform (**1.5° rotation + `(10, -8)` px translation**) and aligned back to the original IR frame.

### 1. Initial Ablation (10 Pairs)
| Method | Mean Corner Error (px) | Success Rate | Under 5 px |
| :--- | :---: | :---: | :---: |
| `raw_ecc` (intensity) | 130.70 | 0/10 | 0% |
| `grad_pyr` (CLAHE + Sobel) | 5.43 | 10/10 | 30% |
| **`dt_ecc` (Canny + Distance Transform)** | **4.14** | **10/10** | **90%** |

### 2. Full Dataset Validation (1,500 Pairs)
| Method | Mean (px) | Std (px) | Median (px) | `< 5 px` | `< 10 px` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `raw_ecc` (intensity) | 96.28 | 54.37 | 109.25 | 0.0% | 2.3% |
| `grad_pyr` (CLAHE + Sobel) | 4.23 | 10.04 | 4.54 | 61.2% | 98.2% |
| **`dt_ecc` (Canny + Distance Transform)** | **4.60** | **10.72** | **3.43** | **89.5%** | **95.5%** |

- **`dt_ecc` achieved 89.5% under 5 px (median `3.43 px`)**, reducing median error by **31.9x (96.9%)** compared to raw intensity ECC (`109.25 px`).
- **`grad_pyr`** achieved higher `< 10 px` stability (**98.2%**), highlighting a clear next-stage engineering insight: using `dt_ecc` as the primary aligner with `grad_pyr` fallback on edge-sparse outlier scenes.

## Visual Verification
Comparison panels generated in `outputs/visuals/`:
- **Real pairs:** `*_real_panel.jpg` (IR, Raw Overlay, Aligned `dt_ecc`, 64px Checkerboard)
- **Synthetic warp recovery:** `*_synthetic_panel.jpg` (Before / After)

![Synthetic Recovery](outputs/visuals/190001_synthetic_panel.jpg)
![Real Alignment](outputs/visuals/190001_real_panel.jpg)

## Dataset & Citation
The **LLVIP** dataset is not included in this repository due to its size (~3.7 GB). Download it from the official source and place the pairs under `data/`.

- **Official Repository:** [bupt-ai-cz/LLVIP](https://github.com/bupt-ai-cz/LLVIP)
- **Paper:** Jia, X., Zhu, C., Li, M., Tang, W., & Zhou, W. (2021). *LLVIP: A Visible-infrared Paired Dataset for Low-light Vision.* In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops.
