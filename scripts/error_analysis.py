from pathlib import Path
import csv


def main(csv_path: str = "data/outputs/benchmark.csv", top_k: int = 10) -> None:
    path = Path(csv_path)
    if not path.exists():
        print(f"Bulunamadi: {path}")
        return

    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    orb_rows = [r for r in rows if r.get("method") == "clahe_orb_ransac"]
    if not orb_rows:
        print("clahe_orb_ransac satiri bulunamadi.")
        return

    ranked = sorted(orb_rows, key=lambda r: float(r.get("rmse", 0.0)), reverse=True)[:top_k]
    print(f"En yuksek RMSE ({top_k} cift - clahe_orb_ransac):")
    for r in ranked:
        print(
            f"  pair_id={r.get('pair_id')} | "
            f"RMSE={float(r.get('rmse', 0.0)):.2f} | "
            f"SSIM={float(r.get('ssim', 0.0)):.4f} | "
            f"IoU={float(r.get('iou', 0.0)):.4f}"
        )


if __name__ == "__main__":
    main()
