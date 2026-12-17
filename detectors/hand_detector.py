"""MediaPipe GestureRecognizer tabanlı el takibi, parmak sayma ve jest algılama modülü."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from .model_manager import ensure_model_bytes

HAND_CONNECTIONS = list(vision.HandLandmarksConnections.HAND_CONNECTIONS)

# MediaPipe hazır jest isimlerinin Türkçe karşılıkları
GESTURE_LABELS_TR: dict[str, str] = {
    "Thumbs_Up": "Başparmak Yukarı",
    "Thumbs_Down": "Başparmak Aşağı",
    "Victory": "Zafer / Barış İşareti",
    "Open_Palm": "Açık El (Dur / Merhaba)",
    "Closed_Fist": "Yumruk",
    "Pointing_Up": "İşaret Parmağı Yukarı",
    "ILoveYou": "Seni Seviyorum",
}

# Parmak uçları ve pip eklemleri
THUMB_TIP, THUMB_IP, THUMB_MCP = 4, 3, 2
INDEX_TIP, INDEX_PIP, INDEX_MCP = 8, 6, 5
MIDDLE_TIP, MIDDLE_PIP = 12, 10
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP = 20, 18
WRIST = 0


@dataclass
class SingleHandInfo:
    """Tek bir el için algılanan detaylar."""

    side: str  # "Sağ El" veya "Sol El"
    gesture: str
    confidence: float
    fingers_up: int
    pinching: bool = False
    ok_sign: bool = False


@dataclass
class HandDetectionResult:
    """Tek karelik el ve jest algılama sonucu."""

    detected: bool = False
    hands: list[SingleHandInfo] = field(default_factory=list)
    total_fingers: int = 0
    dynamic_events: list[str] = field(default_factory=list)


class HandDetector:
    """Çift el destekli iskelet takibi, jest tanıma, parmak sayma ve el kaydırma algılayıcısı."""

    def __init__(
        self,
        num_hands: int = 2,
        min_detection_confidence: float = 0.55,
        min_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        options = vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_buffer=ensure_model_bytes("gesture")),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)
        self._last_ts_ms: int = 0

        # Her el tarafı için bilek yörünge geçmişi (kaydırma hareketi + iz çizimi)
        self._trails: dict[str, deque[tuple[float, float, float]]] = {
            "Sağ El": deque(maxlen=16),
            "Sol El": deque(maxlen=16),
        }
        self._last_swipe_ts: dict[str, float] = {"Sağ El": 0.0, "Sol El": 0.0}
        self._sticky_swipes: dict[str, float] = {}

    def reset_counters(self) -> None:
        for trail in self._trails.values():
            trail.clear()
        self._sticky_swipes.clear()

    def close(self) -> None:
        self._recognizer.close()

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int,
        mirror: bool = True,
        draw: bool = True,
    ) -> HandDetectionResult:
        """Karedeki elleri, jestleri, parmak sayılarını ve hızlı el kaydırmalarını algılar."""
        ts = max(timestamp_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts
        now_s = ts / 1000.0

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._recognizer.recognize_for_video(mp_image, ts)

        # Süresi dolmuş dinamik olayları temizle
        expired = [k for k, exp in self._sticky_swipes.items() if exp < now_s]
        for k in expired:
            del self._sticky_swipes[k]

        if not result.hand_landmarks:
            for trail in self._trails.values():
                if trail and now_s - trail[-1][0] > 0.35:
                    trail.clear()
            return HandDetectionResult(
                detected=False,
                dynamic_events=list(self._sticky_swipes.keys()),
            )

        hands_info: list[SingleHandInfo] = []
        seen_sides: set[str] = set()

        for idx, hand_lms in enumerate(result.hand_landmarks):
            raw_side = "Right"
            if idx < len(result.handedness) and result.handedness[idx]:
                raw_side = result.handedness[idx][0].category_name

            # MediaPipe selfie (aynalı) görüntüyü varsayar:
            # mirror=True iken "Right" gerçek Sağ El'dir; mirror=False iken tersidir.
            if mirror:
                side_tr = "Sağ El" if raw_side == "Right" else "Sol El"
            else:
                side_tr = "Sol El" if raw_side == "Right" else "Sağ El"
            seen_sides.add(side_tr)

            # Hazır ML jest etiketi
            gesture_tr = "Serbest El"
            confidence = 0.0
            if idx < len(result.gestures) and result.gestures[idx]:
                top_g = result.gestures[idx][0]
                if top_g.category_name in GESTURE_LABELS_TR and top_g.score >= 0.45:
                    gesture_tr = GESTURE_LABELS_TR[top_g.category_name]
                    confidence = float(top_g.score)

            # Eklem geometrisi ile parmak sayısı, çimdik ve OK işareti
            fingers_up, extended_flags = self._count_fingers(hand_lms)
            pinching, ok_sign = self._detect_pinch_or_ok(hand_lms, extended_flags)

            if ok_sign:
                gesture_tr = "Tamam (OK) İşareti"
                confidence = max(confidence, 0.90)
            elif pinching and gesture_tr == "Serbest El":
                gesture_tr = "Çimdik / Tutma"
                confidence = max(confidence, 0.85)
            elif gesture_tr == "Serbest El":
                gesture_tr = f"{fingers_up} Parmak"

            hands_info.append(
                SingleHandInfo(
                    side=side_tr,
                    gesture=gesture_tr,
                    confidence=confidence,
                    fingers_up=fingers_up,
                    pinching=pinching,
                    ok_sign=ok_sign,
                )
            )

            # Dinamik el kaydırma (swipe) algılama
            wrist = hand_lms[WRIST]
            trail = self._trails[side_tr]
            trail.append((now_s, wrist.x, wrist.y))
            swipe_event = self._detect_swipe(side_tr, trail, now_s)
            if swipe_event:
                self._sticky_swipes[swipe_event] = now_s + 0.85

            if draw:
                self._draw_hand(frame_bgr, hand_lms, side_tr, trail, pinching)

        # Görünmeyen ellerin eski izlerini temizle
        for side_name, trail in self._trails.items():
            if side_name not in seen_sides:
                trail.clear()

        total_fingers = sum(h.fingers_up for h in hands_info)
        return HandDetectionResult(
            detected=True,
            hands=hands_info,
            total_fingers=total_fingers,
            dynamic_events=list(self._sticky_swipes.keys()),
        )

    @staticmethod
    def _count_fingers(lms: list) -> tuple[int, list[bool]]:
        """Parmak eklemlerinin bileğe mesafesini karşılaştırarak açık parmakları sayar."""
        wrist = lms[WRIST]

        def dist(a, b) -> float:
            return math.hypot(a.x - b.x, a.y - b.y)

        # Başparmak: uç nokta, serçe parmak köküne IP ekleminden daha uzaksa açıktır
        pinky_mcp = lms[17]
        thumb_open = dist(lms[THUMB_TIP], pinky_mcp) > dist(lms[THUMB_IP], pinky_mcp) * 1.12

        # Diğer 4 parmak: parmak ucu bileğe PIP ekleminden belirgin şekilde uzaksa açıktır
        finger_pairs = [
            (INDEX_TIP, INDEX_PIP),
            (MIDDLE_TIP, MIDDLE_PIP),
            (RING_TIP, RING_PIP),
            (PINKY_TIP, PINKY_PIP),
        ]
        other_open = [dist(lms[tip], wrist) > dist(lms[pip], wrist) * 1.12 for tip, pip in finger_pairs]

        flags = [thumb_open, *other_open]
        return sum(1 for f in flags if f), flags

    @staticmethod
    def _detect_pinch_or_ok(lms: list, extended_flags: list[bool]) -> tuple[bool, bool]:
        """Başparmak ve işaret parmağı mesafesine göre Çimdik veya Tamam (OK) işaretini bulur."""
        palm_scale = max(
            1e-4,
            math.hypot(lms[WRIST].x - lms[INDEX_MCP].x, lms[WRIST].y - lms[INDEX_MCP].y),
        )
        pinch_dist = math.hypot(
            lms[THUMB_TIP].x - lms[INDEX_TIP].x,
            lms[THUMB_TIP].y - lms[INDEX_TIP].y,
        )
        is_pinching = (pinch_dist / palm_scale) < 0.34
        # OK işareti: çimdik + orta, yüzük, serçe parmaklar açık
        is_ok = is_pinching and extended_flags[2] and extended_flags[3] and extended_flags[4]
        return is_pinching, is_ok

    def _detect_swipe(
        self,
        side_tr: str,
        trail: deque[tuple[float, float, float]],
        now_s: float,
    ) -> str | None:
        """Bileğin kısa sürede belirgin doğrusal hareketini (kaydırma) tespit eder."""
        if len(trail) < 6 or (now_s - self._last_swipe_ts[side_tr]) < 0.65:
            return None

        t0, x0, y0 = trail[-6]
        dt = now_s - t0
        if dt <= 0.04 or dt > 0.45:
            return None

        dx = trail[-1][1] - x0
        dy = trail[-1][2] - y0

        if abs(dx) > 0.22 and abs(dx) > abs(dy) * 1.6:
            self._last_swipe_ts[side_tr] = now_s
            direction = "Sağa Kaydır" if dx > 0 else "Sola Kaydır"
            return f"{side_tr}: {direction}"

        if abs(dy) > 0.22 and abs(dy) > abs(dx) * 1.6:
            self._last_swipe_ts[side_tr] = now_s
            direction = "Aşağı Kaydır" if dy > 0 else "Yukarı Kaydır"
            return f"{side_tr}: {direction}"

        return None

    @staticmethod
    def _draw_hand(
        frame_bgr: np.ndarray,
        lms: list,
        side_tr: str,
        trail: deque[tuple[float, float, float]],
        pinching: bool,
    ) -> None:
        """El iskeletini, bilek izini ve çimdik vurgusunu çizer."""
        h, w = frame_bgr.shape[:2]
        line_color = (255, 175, 40) if side_tr == "Sağ El" else (210, 120, 255)

        # Bilek hareket izi (trail)
        if len(trail) >= 2:
            pts = [(int(x * w), int(y * h)) for _, x, y in trail]
            for i in range(1, len(pts)):
                thickness = max(1, int(4 * i / len(pts)))
                cv2.line(frame_bgr, pts[i - 1], pts[i], line_color, thickness, cv2.LINE_AA)

        # El bağlantıları
        for conn in HAND_CONNECTIONS:
            a = lms[conn.start]
            b = lms[conn.end]
            cv2.line(
                frame_bgr,
                (int(a.x * w), int(a.y * h)),
                (int(b.x * w), int(b.y * h)),
                line_color,
                2,
                cv2.LINE_AA,
            )

        # Eklem noktaları
        tips = {THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP}
        for idx, lm in enumerate(lms):
            cx, cy = int(lm.x * w), int(lm.y * h)
            r = 5 if idx in tips else 3
            dot_color = (0, 255, 160) if idx in tips else (245, 245, 245)
            cv2.circle(frame_bgr, (cx, cy), r + 1, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, (cx, cy), r, dot_color, -1, cv2.LINE_AA)

        # Çimdik halkası
        if pinching:
            mx = int(((lms[THUMB_TIP].x + lms[INDEX_TIP].x) * 0.5) * w)
            my = int(((lms[THUMB_TIP].y + lms[INDEX_TIP].y) * 0.5) * h)
            cv2.circle(frame_bgr, (mx, my), 14, (0, 255, 220), 2, cv2.LINE_AA)
