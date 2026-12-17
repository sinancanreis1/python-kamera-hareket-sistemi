"""Pillow destekli modern Türkçe HUD (ekran üstü bilgi paneli) çizim modülü."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hand_detector import HandDetectionResult
from .motion_detector import MotionDetectionResult
from .pose_detector import PoseDetectionResult

MODE_TABS: list[tuple[str, str]] = [
    ("all", "1: Hepsi"),
    ("pose", "2: Vücut"),
    ("hand", "3: El Jestleri"),
    ("motion", "4: Genel Hareket"),
]

_FONT_CANDIDATES_BOLD = [
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]

_FONT_CANDIDATES_REGULAR = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str in candidates:
        if Path(path_str).exists():
            try:
                return ImageFont.truetype(path_str, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


class HudRenderer:
    """Kamera görüntüsü üzerine yarı saydam, Türkçe karakter destekli bilgi paneli çizer."""

    def __init__(self) -> None:
        self._font_title = _load_font(_FONT_CANDIDATES_BOLD, 18)
        self._font_badge = _load_font(_FONT_CANDIDATES_BOLD, 17)
        self._font_body = _load_font(_FONT_CANDIDATES_REGULAR, 15)
        self._font_small = _load_font(_FONT_CANDIDATES_REGULAR, 13)

        self._event_log: deque[tuple[str, str]] = deque(maxlen=5)
        self._last_logged_event: str = ""
        self._toast_text: str = ""
        self._toast_until: float = 0.0

    def push_event(self, timestamp_str: str, label: str) -> None:
        """Aynı olay peş peşe tekrarlanmıyorsa sağ alttaki son hareketler listesine ekler."""
        if not label or label in ("Duruş Sabit", "Sabit", "Kalibre ediliyor..."):
            return
        if label == self._last_logged_event:
            return
        self._last_logged_event = label
        self._event_log.appendleft((timestamp_str, label))

    def show_toast(self, message: str, now_s: float, duration_s: float = 2.0) -> None:
        """Kısa süreli bildirim mesajı gösterir (örn. ekran görüntüsü kaydedildi)."""
        self._toast_text = message
        self._toast_until = now_s + duration_s

    def clear_log(self) -> None:
        self._event_log.clear()
        self._last_logged_event = ""

    def render(
        self,
        frame_bgr: np.ndarray,
        *,
        mode: str,
        fps: float,
        mirror: bool,
        show_help: bool,
        now_s: float,
        pose_res: PoseDetectionResult | None = None,
        hand_res: HandDetectionResult | None = None,
        motion_res: MotionDetectionResult | None = None,
    ) -> np.ndarray:
        """HUD panellerini ve tüm Türkçe metinleri kareye uygular."""
        h, w = frame_bgr.shape[:2]

        # 1) OpenCV ile hızlı yarı saydam arka plan panelleri
        overlay = frame_bgr.copy()

        # Üst çubuk
        cv2.rectangle(overlay, (0, 0), (w, 54), (18, 22, 30), -1)

        # Sol durum kartı
        panel_w = min(350, max(270, w // 3))
        panel_h = self._estimate_left_panel_height(mode, pose_res, hand_res, motion_res)
        cv2.rectangle(overlay, (14, 66), (14 + panel_w, 66 + panel_h), (18, 22, 30), -1)

        # Sağ altta olay geçmişi kutusu
        log_w = min(300, max(230, w // 4))
        log_h = 34 + max(1, len(self._event_log)) * 22 + 10
        log_x1 = w - log_w - 14
        log_y1 = h - (44 if show_help else 14) - log_h
        cv2.rectangle(overlay, (log_x1, log_y1), (w - 14, log_y1 + log_h), (18, 22, 30), -1)

        # Alt kısayol çubuğu
        if show_help:
            cv2.rectangle(overlay, (0, h - 34), (w, h), (18, 22, 30), -1)

        # Blend
        cv2.addWeighted(overlay, 0.72, frame_bgr, 0.28, 0, frame_bgr)

        # İnce çerçeve çizgileri
        cv2.line(frame_bgr, (0, 54), (w, 54), (65, 85, 110), 1)
        cv2.rectangle(frame_bgr, (14, 66), (14 + panel_w, 66 + panel_h), (70, 95, 125), 1)
        cv2.rectangle(frame_bgr, (log_x1, log_y1), (w - 14, log_y1 + log_h), (70, 95, 125), 1)

        # 2) Pillow ile tek geçişte net Türkçe metin ve rozet çizimi
        pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # Üst mod sekmeleri
        tab_x = 14
        for mode_key, tab_label in MODE_TABS:
            active = mode_key == mode
            bbox = draw.textbbox((0, 0), tab_label, font=self._font_body)
            tw = bbox[2] - bbox[0]
            btn_w = tw + 22
            fill = (0, 170, 145) if active else (38, 46, 60)
            outline = (80, 240, 210) if active else (75, 90, 115)
            text_col = (12, 18, 24) if active else (225, 232, 242)
            draw.rounded_rectangle(
                (tab_x, 11, tab_x + btn_w, 43),
                radius=8,
                fill=fill,
                outline=outline,
                width=1,
            )
            draw.text((tab_x + 11, 18), tab_label, font=self._font_body, fill=text_col)
            tab_x += btn_w + 8

        # Sağ üst: FPS ve Ayna durumu
        status_right = f"FPS: {fps:4.1f}  |  Ayna: {'Açık' if mirror else 'Kapalı'}"
        sr_bbox = draw.textbbox((0, 0), status_right, font=self._font_body)
        sr_w = sr_bbox[2] - sr_bbox[0]
        draw.text((w - sr_w - 16, 18), status_right, font=self._font_body, fill=(180, 235, 225))

        # Sol durum paneli içeriği
        cy = 78
        cx = 26
        draw.text((cx, cy), "ALGILANAN HAREKETLER", font=self._font_title, fill=(100, 235, 210))
        cy += 30

        if pose_res is not None and mode in ("all", "pose"):
            draw.text((cx, cy), "Vücut Pozu:", font=self._font_small, fill=(155, 175, 200))
            cy += 20
            if pose_res.detected:
                primary = " • ".join(pose_res.actions[:2])
                draw.text((cx + 4, cy), primary, font=self._font_badge, fill=(255, 255, 255))
                cy += 24
                if len(pose_res.actions) > 2:
                    extra = " • ".join(pose_res.actions[2:4])
                    draw.text((cx + 4, cy), extra, font=self._font_body, fill=(180, 225, 255))
                    cy += 22
                draw.text(
                    (cx + 4, cy),
                    f"Squat Sayacı: {pose_res.squat_count}   |   Eğim: {pose_res.shoulder_tilt_deg:+.0f}°",
                    font=self._font_small,
                    fill=(170, 240, 195),
                )
                cy += 24
            else:
                draw.text((cx + 4, cy), "Kişi bekleniyor...", font=self._font_body, fill=(140, 150, 165))
                cy += 24

        if hand_res is not None and mode in ("all", "hand"):
            draw.text((cx, cy), "El & Parmak Jestleri:", font=self._font_small, fill=(155, 175, 200))
            cy += 20
            if hand_res.detected:
                for h_info in hand_res.hands:
                    conf_str = f" ({int(h_info.confidence * 100)}%)" if h_info.confidence > 0 else ""
                    line = f"{h_info.side}: {h_info.gesture}{conf_str}"
                    draw.text((cx + 4, cy), line, font=self._font_body, fill=(255, 220, 120))
                    cy += 22
                draw.text(
                    (cx + 4, cy),
                    f"Açık Parmak Toplamı: {hand_res.total_fingers}",
                    font=self._font_small,
                    fill=(180, 245, 210),
                )
                cy += 22
            else:
                draw.text((cx + 4, cy), "El görünmüyor", font=self._font_body, fill=(140, 150, 165))
                cy += 22

            if hand_res.dynamic_events:
                ev_line = "Kaydırma: " + ", ".join(hand_res.dynamic_events[:2])
                draw.text((cx + 4, cy), ev_line, font=self._font_body, fill=(120, 235, 255))
                cy += 22

        if motion_res is not None and mode in ("all", "motion"):
            draw.text((cx, cy), "Genel Hareket:", font=self._font_small, fill=(155, 175, 200))
            cy += 20
            state_color = (255, 120, 90) if motion_res.motion_detected else (150, 215, 170)
            status_txt = (
                motion_res.direction
                if motion_res.warming_up
                else f"{motion_res.direction}  (%{motion_res.intensity_pct:.0f})"
            )
            draw.text((cx + 4, cy), status_txt, font=self._font_body, fill=state_color)
            cy += 22

            # Hareket yoğunluğu çubuğu
            bar_x1, bar_x2 = cx + 4, 14 + panel_w - 18
            bar_w = max(40, bar_x2 - bar_x1)
            fill_w = int(bar_w * min(100.0, motion_res.intensity_pct) / 100.0)
            draw.rounded_rectangle((bar_x1, cy, bar_x2, cy + 12), radius=5, fill=(45, 55, 70))
            if fill_w > 4:
                bar_col = (0, 210, 150) if motion_res.intensity_pct < 35 else (255, 170, 40)
                if motion_res.intensity_pct >= 70:
                    bar_col = (255, 85, 85)
                draw.rounded_rectangle(
                    (bar_x1, cy, bar_x1 + fill_w, cy + 12),
                    radius=5,
                    fill=bar_col,
                )
            cy += 18
            if mode == "motion":
                draw.text(
                    (cx + 4, cy),
                    f"Bölge: {motion_res.region_count}   |   Hassasiyet: {motion_res.sensitivity}/10 (+/-)",
                    font=self._font_small,
                    fill=(175, 195, 220),
                )

        # Sağ alt: Son algılanan hareketler günlüğü
        draw.text((log_x1 + 12, log_y1 + 8), "SON HAREKETLER", font=self._font_small, fill=(100, 235, 210))
        ly = log_y1 + 30
        if self._event_log:
            for ts_str, ev_text in self._event_log:
                draw.text((log_x1 + 12, ly), f"[{ts_str}] {ev_text}", font=self._font_small, fill=(225, 232, 240))
                ly += 22
        else:
            draw.text((log_x1 + 12, ly), "Henüz hareket kaydedilmedi", font=self._font_small, fill=(140, 150, 165))

        # Toast bildirimi (üst orta)
        if self._toast_text and now_s < self._toast_until:
            tb = draw.textbbox((0, 0), self._toast_text, font=self._font_body)
            tw = tb[2] - tb[0]
            tx = (w - tw) // 2
            draw.rounded_rectangle(
                (tx - 16, 66, tx + tw + 16, 98),
                radius=10,
                fill=(15, 145, 125),
                outline=(120, 255, 225),
                width=1,
            )
            draw.text((tx, 73), self._toast_text, font=self._font_body, fill=(255, 255, 255))

        # Alt kısayol çubuğu
        if show_help:
            help_txt = (
                "[1-4 / Tab] Mod   |   [M] Ayna   |   [S] Ekran Görüntüsü   |   "
                "[C] Sayaç Sıfırla   |   [R] Arka Plan Kalibre   |   [+/-] Hassasiyet   |   [H] Yardım   |   [Q] Çıkış"
            )
            draw.text((14, h - 25), help_txt, font=self._font_small, fill=(200, 212, 226))

        return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _estimate_left_panel_height(
        mode: str,
        pose_res: PoseDetectionResult | None,
        hand_res: HandDetectionResult | None,
        motion_res: MotionDetectionResult | None,
    ) -> int:
        height = 50
        if mode in ("all", "pose") and pose_res is not None:
            height += 94 if pose_res.detected else 48
            if pose_res.detected and len(pose_res.actions) > 2:
                height += 22
        if mode in ("all", "hand") and hand_res is not None:
            if hand_res.detected:
                height += 46 + len(hand_res.hands) * 22
            else:
                height += 46
            if hand_res.dynamic_events:
                height += 22
        if mode in ("all", "motion") and motion_res is not None:
            height += 86 if mode == "motion" else 68
        return max(100, height)
