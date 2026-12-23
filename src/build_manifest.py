from pathlib import Path
import csv
import cv2


def build_manifest(root_dir: str, out_csv: str, limit: int | None = 1500) -> None:
    root = Path(root_dir)
    vis_files = sorted(
        list(root.rglob("*visible*/*.jpg")) + list(root.rglob("*visible*/*.png"))
    )
    pairs = []

    for v_path in vis_files:
        t_candidates = [
            Path(str(v_path).replace("visible", "infrared")),
            Path(str(v_path).replace("Visible", "Infrared")),
        ]
        t_path = next((p for p in t_candidates if p.exists()), None)
        if t_path is None:
            continue

        img_v = cv2.imread(str(v_path), cv2.IMREAD_GRAYSCALE)
        img_t = cv2.imread(str(t_path), cv2.IMREAD_GRAYSCALE)
        if img_v is None or img_t is None:
            continue

        pairs.append({
            "pair_id": v_path.stem,
            "visible_path": str(v_path),
            "thermal_path": str(t_path),
            "vis_h": img_v.shape[0],
            "vis_w": img_v.shape[1],
            "th_h": img_t.shape[0],
            "th_w": img_t.shape[1],
            "same_size": int(img_v.shape == img_t.shape),
        })
        if limit and len(pairs) >= limit:
            break

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id", "visible_path", "thermal_path",
                "vis_h", "vis_w", "th_h", "th_w", "same_size",
            ],
        )
        writer.writeheader()
        writer.writerows(pairs)

    print(f"Kaydedilen çift sayısı: {len(pairs)} -> {out_path}")


if __name__ == "__main__":
    build_manifest("data/raw", "data/manifest.csv", limit=1500)
