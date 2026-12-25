## Benchmark Results (LLVIP Thermal-RGB)

### Dataset Audit (25 Pairs)
- **Resolution mismatch:** 0/25
- **Cross-modal intensity gap:** IR mean `100.6` vs. RGB mean `62.5`
- **Gradient correlation (`grad_corr`):** `0.122` (severe cross-modal appearance gap)
- **ORB feature spread:** `~0.714`
- **Note:** LLVIP pairs are already pre-registered with minor inherent shifts (`~3.93 px`), making raw intensity metrics (SSIM/MAE) unreliable for evaluating registration accuracy.

### Synthetic Ground-Truth Warp Evaluation (10 Pairs)
To obtain an objective, defensible metric in pixels, each visible (RGB) frame was warped with a known ground-truth Euclidean transform (**1.5° center rotation + `(10, -8)` px translation**). Both methods attempted to recover the alignment against the original thermal (IR) frame.

| Pair ID | `raw_ecc` Corner Error (px) | `grad_pyr` Corner Error (px) | Improvement |
| :--- | :---: | :---: | :---: |
| 190001 | 118.21 | 5.87 | 20.1x |
| 190002 | 64.78 | 6.37 | 10.2x |
| 190003 | 119.14 | 4.92 | 24.2x |
| 190004 | 123.63 | 5.86 | 21.1x |
| 190005 | 173.16 | 5.35 | 32.4x |
| 190006 | 144.83 | 4.57 | 31.7x |
| 190007 | 137.39 | 3.65 | 37.6x |
| 190008 | 189.86 | 5.14 | 36.9x |
| 190009 | 115.12 | 6.45 | 17.8x |
| 190010 | 140.89 | 6.17 | 22.8x |
| **Mean** | **130.70** | **5.43** | **24.1x (95.8% reduction)** |

- **Success Rate:** `grad_pyr` (CLAHE + Sobel gradient magnitude + coarse-to-fine Pyramid Euclidean ECC) converged cleanly on **10/10** pairs (**30% under 5 px**), whereas raw intensity ECC failed across all pairs due to cross-modal luminance inversion.

### Visual Verification
Generated comparison panels are saved under `outputs/visuals/`:
- `*_real_panel.jpg`: Thermal (IR), Raw Overlay, Aligned Overlay, and 64px Checkerboard on original LLVIP pairs.
- `*_synthetic_panel.jpg`: Before/After overlay recovering the synthetic 1.5° + `(10, -8)` px misalignment.
