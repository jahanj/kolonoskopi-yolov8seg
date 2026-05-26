"""
train.py
Kvasir-SEG üzerinde YOLOv8n-Seg modelini eğitir.

Hiperparametreler makale Tablo 2 ile uyumludur. Tekrarlanabilirlik için seed=42 sabitlenmiştir.

Kullanım:
    python train.py --data data/kvasir_yolo/dataset.yaml --epochs 100 --batch 16
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


SEED = 42


def set_deterministic(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def main():
    parser = argparse.ArgumentParser(description="YOLOv8n-Seg eğitimi (Kvasir-SEG)")
    parser.add_argument("--data", type=Path, required=True, help="dataset.yaml yolu")
    parser.add_argument("--weights", type=str, default="yolov8n-seg.pt", help="Önceden eğitilmiş ağırlık")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0", help="0 / 0,1 / cpu")
    parser.add_argument("--project", type=str, default="results")
    parser.add_argument("--name", type=str, default="yolov8n_seg_kvasir")
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    set_deterministic(SEED)
    print(f"[Eğitim] seed={SEED}, device={args.device}, cuda={torch.cuda.is_available()}")

    model = YOLO(args.weights)

    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=SEED,
        deterministic=True,
        # Optimizer / schedule
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=5e-4,
        warmup_epochs=3.0,
        # Loss weights
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.1,
        fliplr=0.5,
        flipud=0.2,
        mosaic=1.0,
        close_mosaic=10,
        # Eval / early stop
        patience=args.patience,
        save=True,
        plots=True,
        val=True,
    )

    print(f"[Eğitim] Bitti. Sonuçlar: {results.save_dir}")
    print(f"[Eğitim] En iyi ağırlık: {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()
