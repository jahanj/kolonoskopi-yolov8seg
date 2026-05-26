"""
inference.py
Eğitilmiş YOLOv8n-Seg modelini bir videoya veya görüntü klasörüne uygular,
karar destek modülünü çağırır, çıktı videosu ve risk loglarını kaydeder.

Kullanım:
    python inference.py --weights results/yolov8n_seg_kvasir/weights/best.pt \\
                        --source data/sample.mp4 \\
                        --out    results/inference_demo

    python inference.py --weights ... --source data/kvasir_yolo/images/test --image-mode
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from decision_support import (
    RiskScorer,
    TemporalStabilityTracker,
    extract_features,
    render_risk_overlay,
)


def iter_video_frames(source: str):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Video açılamadı: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()
    # encode metadata for caller via attribute setting impossible on generator → use closure pattern
    iter_video_frames.fps = fps
    iter_video_frames.size = (w, h)


def iter_image_dir(source: str):
    paths = sorted(Path(source).glob("*.jpg"))
    for p in paths:
        frame = cv2.imread(str(p))
        if frame is not None:
            yield frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/inference_demo"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--image-mode", action="store_true",
                        help="Kaynak bir görüntü klasörü ise işaretleyin")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    log_csv = args.out / "risk_log.csv"

    print(f"[Inference] Model yükleniyor: {args.weights}")
    model = YOLO(str(args.weights))
    tracker = TemporalStabilityTracker()
    scorer = RiskScorer()

    writer = None
    out_fps = 30.0
    is_video = not args.image_mode

    frames = iter_video_frames(args.source) if is_video else iter_image_dir(args.source)

    latencies_ms: list[float] = []
    n_high, n_med, n_low = 0, 0, 0

    with log_csv.open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["frame", "n_det", "max_risk", "raw", "smoothed",
                      "area", "conf", "stability", "perimeter"])

        for i, frame in enumerate(frames):
            t0 = time.perf_counter()
            results = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                                    device=args.device, verbose=False)
            r = results[0]
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

            overlay = frame.copy()
            best_card = None
            if r.masks is not None and len(r.masks.data) > 0:
                masks_np = r.masks.data.cpu().numpy()
                boxes = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                h, w = frame.shape[:2]
                image_pixels = h * w

                for mask, box, conf in zip(masks_np, boxes, confs):
                    if mask.shape != (h, w):
                        mask = cv2.resize(mask, (w, h),
                                          interpolation=cv2.INTER_LINEAR)
                    fv = extract_features(mask, float(conf), image_pixels, tracker)
                    card = scorer.score(fv, tuple(box.tolist()))
                    overlay = render_risk_overlay(overlay, card)
                    if best_card is None or card.smoothed_score > best_card.smoothed_score:
                        best_card = card

            if best_card is not None:
                if best_card.level.value == "Yüksek":
                    n_high += 1
                elif best_card.level.value == "Orta":
                    n_med += 1
                else:
                    n_low += 1

            row = [i, 0 if r.masks is None else int(len(r.masks.data))]
            if best_card is not None:
                row += [best_card.level.value, best_card.raw_score, best_card.smoothed_score,
                        best_card.features.area, best_card.features.confidence,
                        best_card.features.stability, best_card.features.perimeter_ratio]
            else:
                row += ["-", 0, 0, 0, 0, 0, 0]
            log.writerow(row)

            if is_video:
                if writer is None:
                    out_fps = getattr(iter_video_frames, "fps", 30.0)
                    h, w = overlay.shape[:2]
                    writer = cv2.VideoWriter(
                        str(args.out / "annotated.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        out_fps, (w, h),
                    )
                writer.write(overlay)
            else:
                cv2.imwrite(str(args.out / f"frame_{i:04d}.jpg"), overlay)

    if writer is not None:
        writer.release()

    if latencies_ms:
        lat = np.array(latencies_ms)
        fps = 1000.0 / lat.mean()
        print(f"\n[Performans] Ortalama gecikme: {lat.mean():.2f} ms (medyan {np.median(lat):.2f})")
        print(f"[Performans] FPS: {fps:.2f}")
        print(f"[Risk dağılımı] Yüksek={n_high}  Orta={n_med}  Düşük={n_low}")
        (args.out / "perf_summary.txt").write_text(
            f"latency_mean_ms={lat.mean():.2f}\n"
            f"latency_p50_ms={np.median(lat):.2f}\n"
            f"latency_p95_ms={np.percentile(lat, 95):.2f}\n"
            f"fps={fps:.2f}\n"
            f"frames_total={len(lat)}\n"
            f"frames_high={n_high}\n"
            f"frames_medium={n_med}\n"
            f"frames_low={n_low}\n"
            f"cuda_available={torch.cuda.is_available()}\n"
        )


if __name__ == "__main__":
    main()
