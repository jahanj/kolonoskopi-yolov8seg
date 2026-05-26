"""
decision_support.py
Karar Destek Modülü — makale §3.4 ve §3.5'te tanımlanan
özellik çıkarımı + üç seviyeli risk skorlamasını uygular.

Girdi  : YOLOv8-Seg sonucu (kutu, maske, güven) — ultralytics.engine.results.Results
Çıktı  : Her tespit için RiskCard (seviye, ham skor, özellik vektörü)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

import cv2
import numpy as np


class RiskLevel(str, Enum):
    LOW = "Düşük"
    MEDIUM = "Orta"
    HIGH = "Yüksek"


# Makale §3.5 — Doğrulama seti üzerinde ızgara araması ile bulunan ağırlıklar
WEIGHTS = {"alpha_C": 0.45, "beta_A": 0.25, "gamma_K": 0.20, "delta_P": 0.10}

# Tablo 3 eşikleri
THRESHOLD_LOW = 0.40
THRESHOLD_HIGH = 0.70

# §3.5.1 EMA yumuşatma katsayısı
EMA_ALPHA = 0.6

# Konumsal kararlılık penceresi (kare)
STABILITY_WINDOW = 5


@dataclass
class FeatureVector:
    area: float          # A: normalleştirilmiş maske alanı [0, 1]
    confidence: float    # C: güven [0, 1]
    stability: float     # K: zamansal IoU ortalaması [0, 1]
    perimeter_ratio: float  # P: normalleştirilmiş sınır pürüzlülüğü [0, 1]


@dataclass
class RiskCard:
    raw_score: float
    level: RiskLevel
    features: FeatureVector
    bbox_xyxy: tuple[float, float, float, float]
    smoothed_score: float = 0.0


def _normalize_area(area: float, image_pixels: int) -> float:
    if image_pixels <= 0:
        return 0.0
    return float(np.clip(area / image_pixels, 0.0, 1.0))


def _perimeter_ratio(mask: np.ndarray) -> float:
    """P = Çevre / (2·sqrt(π·Alan)) — yuvarlak şekiller 1'e yakın, pürüzlü olanlar daha yüksek."""
    binary = (mask > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    main = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(main)
    perimeter = cv2.arcLength(main, True)
    if area <= 1e-6:
        return 0.0
    ratio = perimeter / (2.0 * np.sqrt(np.pi * area))
    # [1, ~2.5] → [0, 1] aralığına lineer eşle
    return float(np.clip((ratio - 1.0) / 1.5, 0.0, 1.0))


def _iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a > 0.5
    b = mask_b > 0.5
    intersection = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    if union <= 0:
        return 0.0
    return intersection / union


class TemporalStabilityTracker:
    """Son N karenin maskelerini saklar; mevcut maskeyle ortalama IoU hesaplar."""

    def __init__(self, window: int = STABILITY_WINDOW):
        self._buffer: deque[np.ndarray] = deque(maxlen=window)

    def update(self, mask: np.ndarray) -> float:
        if not self._buffer:
            stability = 0.5  # önyargısız varsayılan
        else:
            ious = [_iou(mask, prev) for prev in self._buffer]
            stability = float(np.mean(ious)) if ious else 0.0
        self._buffer.append(mask.copy())
        return stability


class RiskScorer:
    """Ham özellik vektöründen Tablo 3'teki seviyelere dönüşüm + EMA yumuşatma."""

    def __init__(self,
                 weights: dict[str, float] | None = None,
                 ema_alpha: float = EMA_ALPHA,
                 threshold_low: float = THRESHOLD_LOW,
                 threshold_high: float = THRESHOLD_HIGH):
        self.weights = weights or WEIGHTS
        self.ema_alpha = ema_alpha
        self.threshold_low = threshold_low
        self.threshold_high = threshold_high
        self._ema_score: float | None = None

    def _raw_score(self, fv: FeatureVector) -> float:
        score = (
            self.weights["alpha_C"] * fv.confidence
            + self.weights["beta_A"] * fv.area
            + self.weights["gamma_K"] * fv.stability
            + self.weights["delta_P"] * fv.perimeter_ratio
        )
        return float(np.clip(score, 0.0, 1.0))

    def _ema(self, raw: float) -> float:
        if self._ema_score is None:
            self._ema_score = raw
        else:
            self._ema_score = self.ema_alpha * raw + (1.0 - self.ema_alpha) * self._ema_score
        return self._ema_score

    def _bucket(self, score: float) -> RiskLevel:
        if score < self.threshold_low:
            return RiskLevel.LOW
        if score < self.threshold_high:
            return RiskLevel.MEDIUM
        return RiskLevel.HIGH

    def score(self, features: FeatureVector,
              bbox: tuple[float, float, float, float]) -> RiskCard:
        raw = self._raw_score(features)
        smoothed = self._ema(raw)
        return RiskCard(
            raw_score=raw,
            smoothed_score=smoothed,
            level=self._bucket(smoothed),
            features=features,
            bbox_xyxy=bbox,
        )


def extract_features(mask: np.ndarray,
                     confidence: float,
                     image_pixels: int,
                     tracker: TemporalStabilityTracker) -> FeatureVector:
    """Tek tespit için (A, C, K, P) özellik vektörü."""
    area_px = float((mask > 0.5).sum())
    return FeatureVector(
        area=_normalize_area(area_px, image_pixels),
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        stability=tracker.update(mask),
        perimeter_ratio=_perimeter_ratio(mask),
    )


def render_risk_overlay(frame: np.ndarray, card: RiskCard) -> np.ndarray:
    """Frame üzerine maske + kutu + risk etiketi çizer."""
    colors = {
        RiskLevel.LOW: (80, 200, 80),
        RiskLevel.MEDIUM: (0, 220, 220),
        RiskLevel.HIGH: (0, 0, 220),
    }
    color = colors[card.level]
    x1, y1, x2, y2 = map(int, card.bbox_xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"{card.level.value}  R={card.smoothed_score:.2f}"
    cv2.rectangle(frame, (x1, y1 - 22), (x1 + 220, y1), color, -1)
    cv2.putText(frame, label, (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame
