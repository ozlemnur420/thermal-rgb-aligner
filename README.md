# thermal-rgb-aligner

Cross-modal thermal (IR) and visible (RGB) image registration pipeline built with OpenCV, evaluated on a **1,500-pair subset of the LLVIP dataset**.

## Dataset Audit (25 Pairs)
An initial audit of 25 LLVIP pairs highlighted strong cross-modal differences:
- **Luminance gap:** IR mean `100.60` vs. RGB mean `62.50`
- **Gradient correlation:** `0.122`
- **Inherent shift:** LLVIP pairs are already pre-registered with minor inherent shifts (`~3.93 px`), making raw intensity metrics (SSIM/MAE) unreliable for evaluating registration accuracy.

## Approach
`align_ecc_pyramid` in `src/aligner.py` supports multiple preprocessing modes, with **`distance_transform`** as the default:
1. **Preprocessing:** CLAHE + Gaussian blur + Canny edges + L2 Distance Transform (`exp(-dt / 5.0)`) to align structural geometry rather than raw intensity.
2. **Motion model:** Euclidean (`cv2.MOTION_EUCLIDEAN`).
3. **Optimization:** Coarse-to-fine Pyramid ECC (`scales=(0.25, 0.5, 1.0)`).

## Benchmark (Synthetic Ground-Truth Warp)
Each visible (RGB) image was warped with a known Euclidean transform (**1.5° center rotation + `(10, -8)` px translation**) and aligned back to the original thermal (IR) frame. Alignment error is measured as the **mean Euclidean distance across the four image corners (px)** after applying the estimated inverse warp.

### 1. Initial Ablation (10 Pairs)
| Method | Mean Corner Error (px) | Success Rate | `< 5 px` |
| :--- | :---: | :---: | :---: |
| `raw_ecc` (intensity) | 130.70 | 0/10 | 0.0% |
| `grad_pyr` (CLAHE + Sobel) | 5.43 | 10/10 | 30.0% |
| **`dt_ecc` (Canny + Distance Transform)** | **4.14** | **10/10** | **90.0%** |

### 2. Scaled Validation (1,500 Pairs — `data/manifest.csv`)
| Method | Mean Corner Error (px) | Std (px) | Median (px) | `< 5 px` | `< 10 px` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `raw_ecc` (intensity) | 96.28 | 54.37 | 109.25 | 0.0% | 2.3% |
| `grad_pyr` (CLAHE + Sobel) | 4.23 | 10.04 | 4.54 | 61.2% | 98.2% |
| **`dt_ecc` (Canny + Distance Transform)** | **4.60** | **10.72** | **3.43** | **89.5%** | **95.5%** |

- **`dt_ecc`** achieved **89.5% under 5 px (median `3.43 px`)**, reducing median corner error by **31.9x (96.9%)** compared to raw intensity ECC (`109.25 px`).
- **Inherent-shift caveat:** The median error of `dt_ecc` (`3.43 px`) is on the same order as LLVIP's inherent pre-registration shift (`~3.93 px`); therefore, this synthetic benchmark is a controlled recovery test and does not by itself constitute a standalone quantitative proof on unwarped real pairs.
- **`grad_pyr`** achieved higher `< 10 px` stability (**98.2%**) across edge-sparse scenes.

## Visual Verification
Comparison panels generated in `outputs/visuals/`:
- **Real pairs:** `*_real_panel.jpg` (Thermal IR, Raw Overlay, Aligned `dt_ecc`, 64px Checkerboard). *Note: Because real LLVIP pairs lack ground-truth alignment labels, these panels provide **qualitative** visual evidence only.*
- **Synthetic warp recovery:** `*_synthetic_panel.jpg` (Before / After).

![Synthetic Recovery](outputs/visuals/190001_synthetic_panel.jpg)
![Real Alignment](outputs/visuals/190001_real_panel.jpg)

## Reproduce
### Dependencies
- Python 3.10+
- `opencv-python`
- `numpy`
- `matplotlib` *(optional, for `notebooks/demo.ipynb`)*

### Quick Start
1. Download the LLVIP dataset and place the image pairs along with `data/manifest.csv` (`pair_id,thermal_path,visible_path`) under `data/`.
2. Open and run `notebooks/demo.ipynb` for a step-by-step single-pair demo (`raw_ecc` vs. `grad_pyr` vs. `dt_ecc`), or import `align_ecc_pyramid` directly from `src/aligner.py`.
3. Generated comparison panels are saved under `outputs/visuals/`.

## Dataset & Citation
The **LLVIP** dataset is not included in this repository due to its size (~3.7 GB). Download it from the official source and place the pairs under `data/`.

- **Official Repository:** [bupt-ai-cz/LLVIP](https://github.com/bupt-ai-cz/LLVIP)
- **Paper:** Jia, X., Zhu, C., Li, M., Tang, W., & Zhou, W. (2021). *LLVIP: A Visible-infrared Paired Dataset for Low-light Vision.* In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops.

## License
MIT License.

## Future Work
- **Hybrid fallback strategy:** Use `dt_ecc` as the primary aligner with automatic fallback to `grad_pyr` on edge-sparse scenes where `grad_pyr` demonstrated higher `< 10 px` stability (`98.2%`).
- **Real-pair quantitative validation:** Evaluate alignment accuracy on manually annotated real thermal-visible pairs to measure performance beyond synthetic warp recovery and LLVIP's inherent pre-registration shift.
