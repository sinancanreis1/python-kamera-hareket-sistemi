"""MediaPipe PoseLandmarker tabanlı vücut pozu ve hareket algılama modülü."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python import vision

from .model_manager import ensure_model_bytes

# BlazePose eklem indeksleri
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

UPPER_BODY_CONNECTIONS = list(vision.PoseLandmarksConnections.POSE_LANDMARKS)


@dataclass
class PoseDetectionResult:
    """Tek karelik vücut hareketi algılama sonucu."""

    detected: bool = False
    actions: list[str] = field(default_factory=list)
    squat_count: int = 0
    shoulder_tilt_deg: float = 0.0
    activity_level: float = 0.0  # 0.0 - 1.0


def _angle_deg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    """Üç 2B nokta arasındaki b merkezli açıyı derece cinsinden hesaplar."""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    mag_ba = math.hypot(*ba)
    mag_bc = math.hypot(*bc)
    if mag_ba < 1e-6 or mag_bc < 1e-6:
        return 180.0
    cos_val = max(-1.0, min(1.0, (ba[0] * bc[0] + ba[1] * bc[1]) / (mag_ba * mag_bc)))
    return math.degrees(math.acos(cos_val))


class PoseDetector:
    """33 noktalı vücut iskeleti takibi ve anlık hareket/egzersiz algılayıcısı."""

    def __init__(
        self,
        min_detection_confidence: float = 0.55,
        min_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=ensure_model_bytes("pose")),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts_ms: int = 0

        # Zaman bazlı hareket geçmişi (el sallama, zıplama, yanal hareket)
        self._user_left_wrist_x: deque[tuple[float, float]] = deque(maxlen=24)
        self._user_right_wrist_x: deque[tuple[float, float]] = deque(maxlen=24)
        self._torso_history: deque[tuple[float, float, float]] = deque(maxlen=15)

        # Squat / çömelme durum makinesi
        self._in_squat: bool = False
        self.squat_count: int = 0

        # Son algılanan anlık hareketin ekranda kısa süre görünmesi için tutma süresi
        self._sticky_events: dict[str, float] = {}

    def reset_counters(self) -> None:
        """Squat sayacını ve hareket geçmişini sıfırlar."""
        self.squat_count = 0
        self._in_squat = False
        self._user_left_wrist_x.clear()
        self._user_right_wrist_x.clear()
        self._torso_history.clear()
        self._sticky_events.clear()

    def close(self) -> None:
        self._landmarker.close()

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int,
        mirror: bool = True,
        draw: bool = True,
    ) -> PoseDetectionResult:
        """Kareyi işler, vücut hareketlerini tanır ve isteğe bağlı iskelet çizer."""
        ts = max(timestamp_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts
        now_s = ts / 1000.0

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, ts)

        if not result.pose_landmarks:
            return PoseDetectionResult(detected=False, squat_count=self.squat_count)

        landmarks = result.pose_landmarks[0]
        if draw:
            self._draw_skeleton(frame_bgr, landmarks)

        actions: list[str] = []

        # Ayna modunda kullanıcının gerçek sağ/sol kolu BlazePose tarafıyla yer değiştirir.
        if mirror:
            u_right_sh, u_right_el, u_right_wr = (
                landmarks[LEFT_SHOULDER],
                landmarks[LEFT_ELBOW],
                landmarks[LEFT_WRIST],
            )
            u_left_sh, u_left_el, u_left_wr = (
                landmarks[RIGHT_SHOULDER],
                landmarks[RIGHT_ELBOW],
                landmarks[RIGHT_WRIST],
            )
        else:
            u_right_sh, u_right_el, u_right_wr = (
                landmarks[RIGHT_SHOULDER],
                landmarks[RIGHT_ELBOW],
                landmarks[RIGHT_WRIST],
            )
            u_left_sh, u_left_el, u_left_wr = (
                landmarks[LEFT_SHOULDER],
                landmarks[LEFT_ELBOW],
                landmarks[LEFT_WRIST],
            )

        nose = landmarks[NOSE]
        shoulder_width = max(
            0.05,
            math.hypot(u_right_sh.x - u_left_sh.x, u_right_sh.y - u_left_sh.y),
        )

        # 1) Kol kaldırma ve T-pozu tespiti
        right_vis = u_right_wr.visibility > 0.45 and u_right_sh.visibility > 0.45
        left_vis = u_left_wr.visibility > 0.45 and u_left_sh.visibility > 0.45

        right_up = right_vis and (u_right_wr.y < u_right_sh.y - 0.12 * shoulder_width)
        left_up = left_vis and (u_left_wr.y < u_left_sh.y - 0.12 * shoulder_width)

        # T-Pozu: Her iki kol da omuz hizasında yana açık
        is_t_pose = False
        if right_vis and left_vis:
            wrists_span = abs(u_right_wr.x - u_left_wr.x)
            right_level = abs(u_right_wr.y - u_right_sh.y) < 0.45 * shoulder_width
            left_level = abs(u_left_wr.y - u_left_sh.y) < 0.45 * shoulder_width
            elbows_level = (
                abs(u_right_el.y - u_right_sh.y) < 0.40 * shoulder_width
                and abs(u_left_el.y - u_left_sh.y) < 0.40 * shoulder_width
            )
            if wrists_span > 2.35 * shoulder_width and right_level and left_level and elbows_level:
                is_t_pose = True

        if is_t_pose:
            actions.append("T-Pozu (Kollar Açık)")
        elif right_up and left_up:
            actions.append("İki Kol Yukarı")
        elif right_up:
            actions.append("Sağ Kol Yukarı")
        elif left_up:
            actions.append("Sol Kol Yukarı")

        # 2) El sallama tespiti (bilek omuz/dirsek hizasının üstünde yatay salınım yapıyorsa)
        if right_vis and u_right_wr.y < u_right_el.y + 0.08:
            self._user_right_wrist_x.append((now_s, u_right_wr.x))
            if self._detect_wave(self._user_right_wrist_x, now_s, min_amp=0.18 * shoulder_width):
                self._sticky_events["Sağ Elle El Sallama"] = now_s + 0.9
        else:
            self._user_right_wrist_x.clear()

        if left_vis and u_left_wr.y < u_left_el.y + 0.08:
            self._user_left_wrist_x.append((now_s, u_left_wr.x))
            if self._detect_wave(self._user_left_wrist_x, now_s, min_amp=0.18 * shoulder_width):
                self._sticky_events["Sol Elle El Sallama"] = now_s + 0.9
        else:
            self._user_left_wrist_x.clear()

        # 3) Omuz eğimi (sağa / sola eğilme)
        # Görüntü koordinatlarında sol taraftaki omuz ile sağ taraftaki omuz arasındaki açı
        img_left_sh = u_left_sh if u_left_sh.x < u_right_sh.x else u_right_sh
        img_right_sh = u_right_sh if u_left_sh.x < u_right_sh.x else u_left_sh
        tilt_deg = math.degrees(
            math.atan2(img_right_sh.y - img_left_sh.y, max(1e-4, img_right_sh.x - img_left_sh.x))
        )
        if tilt_deg > 16.0:
            actions.append("Sağa Eğilme" if mirror else "Sola Eğilme")
        elif tilt_deg < -16.0:
            actions.append("Sola Eğilme" if mirror else "Sağa Eğilme")

        # 4) Çömelme / Squat tespiti ve sayacı (kalça-diz-ayak bileği görünürse)
        squat_active = self._update_squat(landmarks)
        if squat_active:
            actions.append("Çömelme / Squat")

        # 5) Gövde merkezi hızı: Sağa/Sola hareket ve Zıplama
        torso_x = 0.5 * (u_left_sh.x + u_right_sh.x)
        torso_y = 0.5 * (u_left_sh.y + u_right_sh.y)
        self._torso_history.append((now_s, torso_x, torso_y))

        activity = 0.0
        if len(self._torso_history) >= 5:
            t0, x0, y0 = self._torso_history[-5]
            dt = max(0.05, now_s - t0)
            vx = (torso_x - x0) / dt
            vy = (torso_y - y0) / dt
            speed = math.hypot(vx, vy)
            activity = min(1.0, speed / 1.2)

            if vy < -0.65 and nose.visibility > 0.5:
                self._sticky_events["Zıplama / Yukarı Hareket"] = now_s + 0.7
            elif vx > 0.55:
                self._sticky_events["Sağa Hareket" if mirror else "Sola Hareket"] = now_s + 0.5
            elif vx < -0.55:
                self._sticky_events["Sola Hareket" if mirror else "Sağa Hareket"] = now_s + 0.5

        # Süresi dolmamış yapışkan olayları ekle
        expired = [k for k, exp in self._sticky_events.items() if exp < now_s]
        for k in expired:
            del self._sticky_events[k]
        for event_name in self._sticky_events:
            if event_name not in actions:
                actions.append(event_name)

        if not actions:
            actions.append("Duruş Sabit")

        return PoseDetectionResult(
            detected=True,
            actions=actions,
            squat_count=self.squat_count,
            shoulder_tilt_deg=tilt_deg,
            activity_level=activity,
        )

    def _detect_wave(
        self,
        history: deque[tuple[float, float]],
        now_s: float,
        min_amp: float,
    ) -> bool:
        """Son 1.0 saniye içinde bileğin en az 2 kez yön değiştirerek salınım yapmasını algılar."""
        recent = [x for t, x in history if now_s - t <= 1.0]
        if len(recent) < 8:
            return False
        if max(recent) - min(recent) < max(0.045, min_amp):
            return False

        direction = 0
        reversals = 0
        for i in range(1, len(recent)):
            diff = recent[i] - recent[i - 1]
            if abs(diff) < 0.008:
                continue
            cur_dir = 1 if diff > 0 else -1
            if direction != 0 and cur_dir != direction:
                reversals += 1
            direction = cur_dir
        return reversals >= 2

    def _update_squat(self, landmarks: list) -> bool:
        """Diz açısına göre squat / çömelme hareketini takip eder ve tekrar sayar."""
        angles: list[float] = []
        for hip_i, knee_i, ankle_i in (
            (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
            (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
        ):
            hip, knee, ankle = landmarks[hip_i], landmarks[knee_i], landmarks[ankle_i]
            if min(hip.visibility, knee.visibility, ankle.visibility) > 0.55:
                angles.append(_angle_deg((hip.x, hip.y), (knee.x, knee.y), (ankle.x, ankle.y)))

        if not angles:
            return False

        avg_knee_angle = sum(angles) / len(angles)
        if avg_knee_angle < 118.0:
            self._in_squat = True
        elif avg_knee_angle > 155.0 and self._in_squat:
            self._in_squat = False
            self.squat_count += 1

        return self._in_squat

    @staticmethod
    def _draw_skeleton(frame_bgr: np.ndarray, landmarks: list) -> None:
        """Vücut iskelet bağlantılarını ve eklem noktalarını kare üzerine çizer."""
        h, w = frame_bgr.shape[:2]

        for conn in UPPER_BODY_CONNECTIONS:
            lm_a = landmarks[conn.start]
            lm_b = landmarks[conn.end]
            if lm_a.visibility < 0.45 or lm_b.visibility < 0.45:
                continue
            pt_a = (int(lm_a.x * w), int(lm_a.y * h))
            pt_b = (int(lm_b.x * w), int(lm_b.y * h))
            cv2.line(frame_bgr, pt_a, pt_b, (0, 220, 180), 2, cv2.LINE_AA)

        for idx, lm in enumerate(landmarks):
            if lm.visibility < 0.45:
                continue
            cx, cy = int(lm.x * w), int(lm.y * h)
            # Önemli eklemleri biraz daha belirgin çiz
            radius = 5 if idx in (NOSE, LEFT_WRIST, RIGHT_WRIST, LEFT_SHOULDER, RIGHT_SHOULDER) else 3
            color = (60, 200, 255) if idx in (LEFT_WRIST, RIGHT_WRIST) else (255, 255, 255)
            cv2.circle(frame_bgr, (cx, cy), radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, (cx, cy), radius, color, -1, cv2.LINE_AA)
