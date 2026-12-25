# thermal-rgb-aligner

Termal (IR) ve görünür ışık (RGB) görüntü çiftlerini hizalamak, klasik hizalama hatlarını karşılaştırmak ve sensör füzyonu öncesi nicel doğrulama sağlamak için geliştirilmiş Python benchmark aracı.

## Mimari ve Modüller
- `configs/align.yaml`: Ön işleme, özellik/homografi ve ECC parametreleri.
- `src/build_manifest.py`: LLVIP `visible` / `infrared` (`train` ve `test`) alt klasörlerini tarayıp `data/manifest.csv` üretir.
- `src/preprocess.py`: Gri tonlama ve CLAHE yerel kontrast normalizasyonu.
- `src/aligner.py`: `ORB + RANSAC` homografi, `ECC` yoğunluk tabanlı hizalama ve `MAE` korumalı `align_orb_with_ecc_fallback`.
- `src/metrics.py`: `SSIM`, `RMSE`, `IoU` ve gecikme (`ms`) hesaplamaları.
- `src/cli.py`: Çoklu yöntem benchmark koşucusu (`data/outputs/benchmark.csv`).
- `scripts/error_analysis.py`: `benchmark.csv` içindeki en yüksek RMSE veren çiftleri listeler.
- `tests/test_pipeline.py`: Sentetik dönüşümlerle `pytest` doğrulaması.

## Benchmark Sonuçları (LLVIP — 25 Çift)

| Yöntem | SSIM | RMSE | IoU | Süre (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `raw` | 0.3670 | 76.04 | 0.6380 | 0.0 |
| `clahe_orb_ransac` | 0.5466 | 95.20 | 0.8168 | 143.7 |
| `clahe_ecc` | 0.5523 | 81.02 | 0.6880 | 7535.3 |
| `clahe_orb_ecc_fallback` | 0.3110 | 74.97 | 0.7743 | 8459.0 |

> Not: Son koşuda fallback modu `25/25 ecc_fallback` olarak çalıştı; `src/aligner.py` içine `MAE` koruma kontrolü eklendi. Bir sonraki adımda eşik/fallback etkisini yeniden ölçeceğim.
