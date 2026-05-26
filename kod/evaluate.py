"""
evaluate.py
Test bölmesi üzerinde segmentasyon metriklerini (mAP, mIoU, Dice, F1, Precision, Recall)
ve sistem performansını (FPS, latency, GPU bellek) hesaplar.
Çıktılar makale Tablo 4 ve Tablo 6'ya doldurulmak üzere CSV+JSON olarak yazılır.

Kullanım:
    python evaluate.py --weights results/yolov8n_seg_kvasir/weights/best.pt \\
                       --data    data/kvasir_yolo/dataset.yaml \\
                       --out     results/eval_report
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    p = pred > 0.5
    g = gt > 0.5
    inter = float(np.logical_and(p, g).sum())
    denom = float(p.sum() + g.sum())
    if denom <= 0:
        return 1.0 if inter == 0 else 0.0
    return 2.0 * inter / denom


def iou_score(pred: np.ndarray, gt: np.ndarray) -> float:
    p = pred > 0.5
    g = gt > 0.5
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    if union <= 0:
        return 1.0 if inter == 0 else 0.0
    return inter / union


def load_gt_mask(label_path: Path, w: int, h: int) -> np.ndarray:
    """YOLO çokgen etiketlerini ikili maskeye çevirir."""
    canvas = np.zeros((h, w), dtype=np.uint8)
    if not label_path.exists():
        return canvas
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        coords = np.array(parts[1:], dtype=float).reshape(-1, 2)
        coords[:, 0] *= w
        coords[:, 1] *= h
        cv2.fillPoly(canvas, [coords.astype(np.int32)], 1)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="dataset.yaml — split=test yolu üzerinden değerlendirme")
    parser.add_argument("--out", type=Path, default=Path("results/eval_report"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[Eval] Model: {args.weights}")
    model = YOLO(str(args.weights))

    # 1) Ultralytics yerleşik değerlendirme (mAP, Precision, Recall) — test bölmesi
    print(f"[Eval] Yerleşik val (split=test) çalıştırılıyor...")
    val_results = model.val(data=str(args.data), split="test",
                            imgsz=args.imgsz, device=args.device,
                            conf=args.conf, plots=True,
                            project=str(args.out), name="ultralytics_val")

    box = val_results.box
    seg = getattr(val_results, "seg", None)

    metrics_summary = {
        "mAP50_box": float(box.map50),
        "mAP50_95_box": float(box.map),
        "precision_box": float(box.mp),
        "recall_box": float(box.mr),
        "mAP50_seg": float(seg.map50) if seg is not None else None,
        "mAP50_95_seg": float(seg.map) if seg is not None else None,
        "precision_seg": float(seg.mp) if seg is not None else None,
        "recall_seg": float(seg.mr) if seg is not None else None,
    }

    # 2) Manuel piksel düzeyinde Dice/IoU + latency
    print("[Eval] Piksel düzeyinde Dice/IoU + latency ölçümü...")
    import yaml as _yaml
    cfg = _yaml.safe_load(args.data.read_text())
    images_dir = Path(cfg["path"]) / cfg["test"]
    labels_dir = images_dir.parent.parent / "labels" / "test"

    dices, ious, latencies_ms = [], [], []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for img_path in sorted(images_dir.glob("*.jpg")):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        gt = load_gt_mask(labels_dir / f"{img_path.stem}.txt", w, h)

        t0 = time.perf_counter()
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                            device=args.device, verbose=False)[0]
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

        if res.masks is not None and len(res.masks.data) > 0:
            pred = np.zeros((h, w), dtype=np.uint8)
            for m in res.masks.data.cpu().numpy():
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h))
                pred = np.maximum(pred, (m > 0.5).astype(np.uint8))
        else:
            pred = np.zeros((h, w), dtype=np.uint8)

        if gt.sum() > 0 or pred.sum() > 0:
            dices.append(dice_score(pred, gt))
            ious.append(iou_score(pred, gt))

    lat = np.array(latencies_ms)
    pixel_metrics = {
        "dice_mean": float(np.mean(dices)) if dices else 0.0,
        "dice_std": float(np.std(dices)) if dices else 0.0,
        "iou_mean": float(np.mean(ious)) if ious else 0.0,
        "iou_std": float(np.std(ious)) if ious else 0.0,
        "f1_mean": float(np.mean(dices)) if dices else 0.0,  # Dice == F1 ikili maskede
        "n_evaluated": len(dices),
    }
    system_metrics = {
        "latency_mean_ms": float(lat.mean()) if len(lat) else 0.0,
        "latency_p50_ms": float(np.median(lat)) if len(lat) else 0.0,
        "latency_p95_ms": float(np.percentile(lat, 95)) if len(lat) else 0.0,
        "fps_mean": float(1000.0 / lat.mean()) if len(lat) else 0.0,
        "gpu_peak_memory_mb": (
            float(torch.cuda.max_memory_allocated() / 1024 ** 2)
            if torch.cuda.is_available() else None
        ),
        "device": args.device,
        "cuda_available": torch.cuda.is_available(),
    }

    report = {
        "ultralytics_metrics": metrics_summary,
        "pixel_metrics": pixel_metrics,
        "system_metrics": system_metrics,
        "config": {
            "weights": str(args.weights),
            "data": str(args.data),
            "imgsz": args.imgsz,
            "conf": args.conf,
        },
    }

    (args.out / "eval_report.json").write_text(json.dumps(report, indent=2))

    # Tablo 4 / Tablo 6 için kolayca yapıştırılabilir CSV
    csv_path = args.out / "paper_tables.csv"
    with csv_path.open("w") as f:
        f.write("Metric,Value\n")
        f.write(f"mAP@0.5 (box),{metrics_summary['mAP50_box']:.4f}\n")
        f.write(f"mAP@0.5 (seg),{metrics_summary['mAP50_seg']}\n")
        f.write(f"mIoU,{pixel_metrics['iou_mean']:.4f} ± {pixel_metrics['iou_std']:.4f}\n")
        f.write(f"Dice,{pixel_metrics['dice_mean']:.4f} ± {pixel_metrics['dice_std']:.4f}\n")
        f.write(f"F1,{pixel_metrics['f1_mean']:.4f}\n")
        f.write(f"Precision,{metrics_summary['precision_seg']}\n")
        f.write(f"Recall,{metrics_summary['recall_seg']}\n")
        f.write(f"Latency (ms),{system_metrics['latency_mean_ms']:.2f}\n")
        f.write(f"FPS,{system_metrics['fps_mean']:.2f}\n")
        f.write(f"GPU Peak (MB),{system_metrics['gpu_peak_memory_mb']}\n")

    print(f"\n[Eval] Rapor: {args.out/'eval_report.json'}")
    print(f"[Eval] CSV : {csv_path}")


if __name__ == "__main__":
    main()
