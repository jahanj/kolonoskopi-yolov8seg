"""
preprocess.py
Kvasir-SEG veri setini YOLOv8-Seg formatına dönüştürür.

Beklenen girdi dizini yapısı:
    data/Kvasir-SEG/
        images/   (1000 .jpg)
        masks/    (1000 .jpg ikili maske)

Üretilen çıktı yapısı:
    data/kvasir_yolo/
        images/{train,val,test}/*.jpg
        labels/{train,val,test}/*.txt   (YOLO segmentasyon formatı)
        dataset.yaml

Kullanım:
    python preprocess.py --src data/Kvasir-SEG --dst data/kvasir_yolo
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml


SEED = 42
MIN_CONTOUR_AREA = 50
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def mask_to_yolo_polygons(mask_path: Path, img_w: int, img_h: int) -> list[str]:
    """İkili maskeyi YOLO-seg formatında normalleştirilmiş çokgen koordinatlarına çevirir."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    yolo_lines = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue
        if len(contour) < 3:
            continue
        normalized = []
        for point in contour.reshape(-1, 2):
            x_norm = point[0] / img_w
            y_norm = point[1] / img_h
            normalized.extend([f"{x_norm:.6f}", f"{y_norm:.6f}"])
        if len(normalized) >= 6:  # at least 3 points
            yolo_lines.append("0 " + " ".join(normalized))
    return yolo_lines


def stratify_by_polyp_size(images_dir: Path, masks_dir: Path) -> dict[str, list[str]]:
    """Polip alanına göre üç stratuma ayır."""
    stems = sorted(p.stem for p in images_dir.glob("*.jpg"))
    buckets = {"small": [], "medium": [], "large": []}
    for stem in stems:
        mask_path = masks_dir / f"{stem}.jpg"
        if not mask_path.exists():
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        area = int((mask > 127).sum())
        if area < 1_000:
            buckets["small"].append(stem)
        elif area < 10_000:
            buckets["medium"].append(stem)
        else:
            buckets["large"].append(stem)
    return buckets


def split_stratified(buckets: dict[str, list[str]]) -> dict[str, list[str]]:
    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}
    for size_class, items in buckets.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val = int(n * SPLIT_RATIOS["val"])
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train:n_train + n_val])
        splits["test"].extend(items[n_train + n_val:])
    for split in splits.values():
        rng.shuffle(split)
    return splits


def write_split(split_name: str,
                stems: list[str],
                src_images: Path,
                src_masks: Path,
                dst_root: Path) -> int:
    images_out = dst_root / "images" / split_name
    labels_out = dst_root / "labels" / split_name
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    written = 0
    for stem in stems:
        img_src = src_images / f"{stem}.jpg"
        mask_src = src_masks / f"{stem}.jpg"
        if not img_src.exists() or not mask_src.exists():
            continue

        image = cv2.imread(str(img_src))
        if image is None:
            continue
        h, w = image.shape[:2]
        polygons = mask_to_yolo_polygons(mask_src, w, h)
        if not polygons:
            continue

        shutil.copy2(img_src, images_out / img_src.name)
        (labels_out / f"{stem}.txt").write_text("\n".join(polygons) + "\n")
        written += 1
    return written


def write_dataset_yaml(dst_root: Path) -> Path:
    yaml_path = dst_root / "dataset.yaml"
    config = {
        "path": str(dst_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "polyp"},
        "nc": 1,
    }
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Kvasir-SEG → YOLOv8-Seg dönüştürücü")
    parser.add_argument("--src", type=Path, default=Path("data/Kvasir-SEG"))
    parser.add_argument("--dst", type=Path, default=Path("data/kvasir_yolo"))
    args = parser.parse_args()

    src_images = args.src / "images"
    src_masks = args.src / "masks"
    if not (src_images.exists() and src_masks.exists()):
        raise SystemExit(
            f"Beklenen yapı bulunamadı: {src_images} ve {src_masks}. "
            "Kvasir-SEG veri setini indirip yerleştirdiğinizden emin olun."
        )

    print(f"[1/4] Polip alanına göre stratifikasyon: {src_images}")
    buckets = stratify_by_polyp_size(src_images, src_masks)
    print(f"   küçük={len(buckets['small'])} orta={len(buckets['medium'])} büyük={len(buckets['large'])}")

    print(f"[2/4] Stratifiye 80/10/10 bölünme (seed={SEED})")
    splits = split_stratified(buckets)
    for name, items in splits.items():
        print(f"   {name}: {len(items)}")

    print(f"[3/4] Görüntü+etiket yazımı → {args.dst}")
    counts = {}
    for name, stems in splits.items():
        counts[name] = write_split(name, stems, src_images, src_masks, args.dst)
        print(f"   {name}: {counts[name]} örnek yazıldı")

    print(f"[4/4] dataset.yaml yazımı")
    yaml_path = write_dataset_yaml(args.dst)
    print(f"   {yaml_path}")

    total = sum(counts.values())
    print(f"\nTamamlandı. Toplam: {total} örnek. Eğitim için: python train.py --data {yaml_path}")


if __name__ == "__main__":
    main()
