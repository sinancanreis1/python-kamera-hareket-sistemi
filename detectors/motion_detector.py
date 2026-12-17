"""OpenCV MOG2 tabanlı genel hareket algılama, bölge işaretleme ve yön analizi modülü."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class MotionDetectionResult:
    """Tek karelik genel hareket algılama sonucu."""

    motion_detected: bool = False
    intensity_pct: float = 0.0  # 0.0 - 100.0
    region_count: int = 0
    direction: str = "Sabit"
    sensitivity: int = 5
    warming_up: bool = False
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)


class MotionDetector:
    """Arka plan çıkarma (MOG2) ile sahnedeki tüm hareketli bölgeleri ve yönünü algılar."""

    def __init__(self, sensitivity: int = 5) -> None:
        self._sensitivity = max(1, min(10, sensitivity))
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._subtractor = self._build_subtractor()
        self._warmup_frames = 15
        self._prev_centroid: tuple[float, float] | None = None
        self._smoothed_intensity: float = 0.0

    @property
    def sensitivity(self) -> int:
        return self._sensitivity

    def set_sensitivity(self, value: int) -> int:
        """Hassasiyeti 1 (düşük) ile 10 (yüksek) arasında günceller."""
        clamped = max(1, min(10, value))
        if clamped != self._sensitivity:
            self._sensitivity = clamped
            self._subtractor.setVarThreshold(self._var_threshold())
        return self._sensitivity

    def reset_background(self) -> None:
        """Arka plan modelini sıfırlayıp yeniden kalibre eder."""
        self._subtractor = self._build_subtractor()
        self._warmup_frames = 15
        self._prev_centroid = None
        self._smoothed_intensity = 0.0

    def _var_threshold(self) -> float:
        # Hassasiyet 1 -> 62 (daha az duyarlı), 10 -> 17 (çok duyarlı)
        return float(67 - self._sensitivity * 5)

    def _min_area_ratio(self) -> float:
        # Hassasiyet arttıkça daha küçük hareketler de algılanır
        return max(0.0015, 0.011 - self._sensitivity * 0.00095)

    def _build_subtractor(self) -> cv2.BackgroundSubtractorMOG2:
        return cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=self._var_threshold(),
            detectShadows=True,
        )

    def process(
        self,
        frame_bgr: np.ndarray,
        draw: bool = True,
    ) -> MotionDetectionResult:
        """Karedeki hareket yoğunluğunu, hareketli kutuları ve hareket yönünü hesaplar."""
        h, w = frame_bgr.shape[:2]
        frame_area = float(h * w)

        # Gürültüyü azaltmak için hafif bulanıklaştırma
        blurred = cv2.GaussianBlur(frame_bgr, (9, 9), 0)
        fg_mask = self._subtractor.apply(blurred)

        if self._warmup_frames > 0:
            self._warmup_frames -= 1
            return MotionDetectionResult(
                sensitivity=self._sensitivity,
                warming_up=True,
                direction="Kalibre ediliyor...",
            )

        # Gölgeleri (gri = 127) ele, sadece kesin ön plan (255) bırak
        _, binary = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._kernel_open)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._kernel_close)
        binary = cv2.dilate(binary, None, iterations=2)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = frame_area * self._min_area_ratio()

        boxes: list[tuple[int, int, int, int]] = []
        total_moving_area = 0.0
        weighted_cx = 0.0
        weighted_cy = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            boxes.append((x, y, bw, bh))
            total_moving_area += area
            weighted_cx += (x + bw * 0.5) * area
            weighted_cy += (y + bh * 0.5) * area

        raw_intensity = min(100.0, (total_moving_area / frame_area) * 260.0)
        self._smoothed_intensity = 0.65 * self._smoothed_intensity + 0.35 * raw_intensity
        motion_detected = len(boxes) > 0

        direction = "Sabit"
        centroid: tuple[float, float] | None = None
        if motion_detected and total_moving_area > 0:
            centroid = (weighted_cx / total_moving_area, weighted_cy / total_moving_area)
            if self._prev_centroid is not None:
                dx = centroid[0] - self._prev_centroid[0]
                dy = centroid[1] - self._prev_centroid[1]
                dist = math.hypot(dx, dy)
                if dist > max(w, h) * 0.015:
                    if abs(dx) > abs(dy):
                        direction = "Sağa Hareket" if dx > 0 else "Sola Hareket"
                    else:
                        direction = "Aşağı Hareket" if dy > 0 else "Yukarı Hareket"
                else:
                    direction = "Yerinde Hareket"
            else:
                direction = "Hareket Algılandı"

            if draw:
                self._draw_overlay(frame_bgr, boxes, centroid, self._prev_centroid)
            self._prev_centroid = centroid
        else:
            self._prev_centroid = None

        return MotionDetectionResult(
            motion_detected=motion_detected,
            intensity_pct=round(self._smoothed_intensity, 1),
            region_count=len(boxes),
            direction=direction,
            sensitivity=self._sensitivity,
            warming_up=False,
            boxes=boxes,
        )

    @staticmethod
    def _draw_overlay(
        frame_bgr: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
        centroid: tuple[float, float],
        prev_centroid: tuple[float, float] | None,
    ) -> None:
        """Hareketli bölgeleri köşe çerçeveleri ve yön oku ile işaretler."""
        for x, y, bw, bh in boxes:
            # İnce ana çerçeve
            cv2.rectangle(frame_bgr, (x, y), (x + bw, y + bh), (40, 175, 255), 1, cv2.LINE_AA)
            # Belirgin köşe çizgileri
            corner = max(12, min(26, bw // 4, bh // 4))
            color = (0, 220, 255)
            t = 3
            # Sol üst
            cv2.line(frame_bgr, (x, y), (x + corner, y), color, t, cv2.LINE_AA)
            cv2.line(frame_bgr, (x, y), (x, y + corner), color, t, cv2.LINE_AA)
            # Sağ üst
            cv2.line(frame_bgr, (x + bw, y), (x + bw - corner, y), color, t, cv2.LINE_AA)
            cv2.line(frame_bgr, (x + bw, y), (x + bw, y + corner), color, t, cv2.LINE_AA)
            # Sol alt
            cv2.line(frame_bgr, (x, y + bh), (x + corner, y + bh), color, t, cv2.LINE_AA)
            cv2.line(frame_bgr, (x, y + bh), (x, y + bh - corner), color, t, cv2.LINE_AA)
            # Sağ alt
            cv2.line(frame_bgr, (x + bw, y + bh), (x + bw - corner, y + bh), color, t, cv2.LINE_AA)
            cv2.line(frame_bgr, (x + bw, y + bh), (x + bw, y + bh - corner), color, t, cv2.LINE_AA)

        # Hareket ağırlık merkezi ve yön oku
        cx, cy = int(centroid[0]), int(centroid[1])
        cv2.circle(frame_bgr, (cx, cy), 6, (0, 100, 255), -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (cx, cy), 11, (0, 220, 255), 2, cv2.LINE_AA)

        if prev_centroid is not None:
            dx = centroid[0] - prev_centroid[0]
            dy = centroid[1] - prev_centroid[1]
            if math.hypot(dx, dy) > 8:
                end_pt = (int(cx + dx * 2.2), int(cy + dy * 2.2))
                cv2.arrowedLine(
                    frame_bgr,
                    (cx, cy),
                    end_pt,
                    (0, 255, 180),
                    3,
                    cv2.LINE_AA,
                    tipLength=0.3,
                )
