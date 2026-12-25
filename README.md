# thermal-rgb-aligner

Termal (IR) ve gorunur isik (RGB) goruntu ciftlerini hizalamak, klasik hizalama hatlarini karsilastirmak ve sensor fuzyonu oncesi nicel dogrulama saglamak icin gelistirilmis Python benchmark araci.

## Mimari ve Moduller
- `configs/align.yaml`: On isleme, ozellik/homografi ve ECC parametreleri.
- `src/build_manifest.py`: LLVIP `visible` / `infrared` (`train` ve `test`) alt klasorlerini tarayip `data/manifest.csv` uretir.
- `src/preprocess.py`: Gri tonlama ve CLAHE yerel kontrast normalizasyonu.
- `src/aligner.py`: `ORB + RANSAC` homografi ve `ECC` yogunluk tabanli hizalama.
- `src/metrics.py`: `SSIM`, `RMSE`, `IoU` ve gecikme (`ms`) hesaplamalari.
- `src/cli.py`: Coklu yontem benchmark kosucusu (`data/outputs/benchmark.csv`).
- `scripts/error_analysis.py`: `benchmark.csv` icindeki en yuksek RMSE veren ciftleri listeler.
- `tests/test_pipeline.py`: Sentetik donusumlerle `pytest` dogrulamasi.

## Ilk Benchmark Sonuclari (LLVIP - 25 Cift)

| Yontem | SSIM | RMSE | IoU | Sure (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `raw` | 0.3688 | 76.15 | 0.6390 | 0.0 |
| `clahe_orb_ransac` | 0.3877 | 98.03 | 0.7537 | 179.9 |
| `clahe_ecc` | 0.4607 | 75.51 | 0.7594 | 6337.4 |
