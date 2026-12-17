"""Kamera Tabanlı Hepsi Bir Arada Hareket & Jest Algılama Sistemi.

Modlar:
  1 - Hepsi (Vücut Pozu + El Jestleri + Hareket Yoğunluğu)
  2 - Vücut Pozu (33 noktalı iskelet, kol/el sallama, T-pozu, eğilme, squat sayacı)
  3 - El Jestleri (2 el, hazır jestler, parmak sayma, OK/çimdik, el kaydırma)
  4 - Genel Hareket (MOG2 hareket bölgeleri, yoğunluk yüzdesi, yön oku)
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from detectors import (
    HandDetector,
    HudRenderer,
    MotionDetector,
    PoseDetector,
)

WINDOW_NAME = "Hareket Algılama Sistemi (Canlı HUD)"
MODE_ORDER = ["all", "pose", "hand", "motion"]
MODE_TITLES = {
    "all": "Hepsi (Akıllı Mod)",
    "pose": "Vücut Pozu",
    "hand": "El Jestleri",
    "motion": "Genel Hareket",
}
CAPTURES_DIR = Path(__file__).resolve().parent / "captures"


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Windows uyumlu şekilde kamerayı açar ve çözünürlüğü ayarlar."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Kamera açılamadı (indeks={camera_index}). "
            "Kameranın başka bir uygulama tarafından kullanılmadığından emin olun "
            "veya '--camera 1' gibi farklı bir indeks deneyin."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def save_screenshot(frame_bgr: np.ndarray) -> Path:
    """Unicode Windows yollarında sorunsuz ekran görüntüsü kaydeder."""
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"hareket_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    target = CAPTURES_DIR / filename
    ok, encoded = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise RuntimeError("Görüntü PNG olarak kodlanamadı.")
    target.write_bytes(encoded.tobytes())
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kamera ile canlı vücut pozu, el jesti ve genel hareket algılama sistemi."
    )
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi (varsayılan: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Hedef kamera genişliği (varsayılan: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Hedef kamera yüksekliği (varsayılan: 720)")
    parser.add_argument(
        "--mode",
        choices=MODE_ORDER,
        default="all",
        help="Başlangıç modu: all, pose, hand, motion (varsayılan: all)",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Ayna görüntüsü (yatay çevirme) kapalı başlar",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mode = args.mode
    mirror = not args.no_mirror
    show_help = True

    print("Algılayıcılar başlatılıyor...")
    pose_detector = PoseDetector()
    hand_detector = HandDetector(num_hands=2)
    motion_detector = MotionDetector(sensitivity=5)
    hud = HudRenderer()

    print(f"Kamera açılıyor (indeks {args.camera})...")
    cap = open_camera(args.camera, args.width, args.height)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, min(1280, args.width), min(720, args.height))

    prev_frame_time = time.perf_counter()
    fps_smooth = 0.0
    print("Sistem hazır! Çıkmak için pencere aktifken 'Q' veya 'ESC' tuşuna basın.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Kameradan görüntü alınamadı, çıkılıyor...")
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = max(1e-4, now - prev_frame_time)
            prev_frame_time = now
            inst_fps = 1.0 / dt
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)
            ts_ms = int(now * 1000)
            clock_str = datetime.now().strftime("%H:%M:%S")

            pose_res = None
            hand_res = None
            motion_res = None

            if mode in ("all", "pose"):
                pose_res = pose_detector.process(frame, ts_ms, mirror=mirror, draw=True)
                if pose_res.detected:
                    for action in pose_res.actions:
                        if action != "Duruş Sabit":
                            hud.push_event(clock_str, f"Vücut: {action}")
                            break

            if mode in ("all", "hand"):
                hand_res = hand_detector.process(frame, ts_ms, mirror=mirror, draw=True)
                if hand_res.dynamic_events:
                    hud.push_event(clock_str, hand_res.dynamic_events[-1])
                elif hand_res.detected:
                    first = hand_res.hands[0]
                    if not first.gesture.endswith("Parmak"):
                        hud.push_event(clock_str, f"{first.side}: {first.gesture}")

            if mode in ("all", "motion"):
                # 'all' modunda ekranı boğmamak için kutuları sadece 'motion' modunda çizeriz
                motion_res = motion_detector.process(frame, draw=(mode == "motion"))
                if mode == "motion" and motion_res.motion_detected:
                    hud.push_event(clock_str, f"Hareket: {motion_res.direction}")

            rendered = hud.render(
                frame,
                mode=mode,
                fps=fps_smooth,
                mirror=mirror,
                show_help=show_help,
                now_s=now,
                pose_res=pose_res,
                hand_res=hand_res,
                motion_res=motion_res,
            )

            cv2.imshow(WINDOW_NAME, rendered)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q veya ESC
                break
            elif key == ord("1"):
                mode = "all"
                hud.show_toast(f"Mod: {MODE_TITLES[mode]}", now)
            elif key == ord("2"):
                mode = "pose"
                hud.show_toast(f"Mod: {MODE_TITLES[mode]}", now)
            elif key == ord("3"):
                mode = "hand"
                hud.show_toast(f"Mod: {MODE_TITLES[mode]}", now)
            elif key == ord("4"):
                mode = "motion"
                hud.show_toast(f"Mod: {MODE_TITLES[mode]}", now)
            elif key == 9:  # TAB
                mode = MODE_ORDER[(MODE_ORDER.index(mode) + 1) % len(MODE_ORDER)]
                hud.show_toast(f"Mod: {MODE_TITLES[mode]}", now)
            elif key in (ord("m"), ord("M")):
                mirror = not mirror
                motion_detector.reset_background()
                hud.show_toast(f"Ayna modu: {'Açık' if mirror else 'Kapalı'}", now)
            elif key in (ord("s"), ord("S")):
                saved = save_screenshot(rendered)
                hud.show_toast(f"Kaydedildi: {saved.name}", now)
                print(f"[Kayıt] Ekran görüntüsü kaydedildi: {saved}")
            elif key in (ord("c"), ord("C")):
                pose_detector.reset_counters()
                hand_detector.reset_counters()
                hud.clear_log()
                hud.show_toast("Sayaçlar ve geçmiş sıfırlandı", now)
            elif key in (ord("r"), ord("R")):
                motion_detector.reset_background()
                hud.show_toast("Arka plan yeniden kalibre ediliyor...", now)
            elif key in (ord("+"), ord("=")):
                lvl = motion_detector.set_sensitivity(motion_detector.sensitivity + 1)
                hud.show_toast(f"Hareket hassasiyeti: {lvl}/10", now)
            elif key in (ord("-"), ord("_")):
                lvl = motion_detector.set_sensitivity(motion_detector.sensitivity - 1)
                hud.show_toast(f"Hareket hassasiyeti: {lvl}/10", now)
            elif key in (ord("h"), ord("H")):
                show_help = not show_help

            # Pencere kapatma (X) butonuna basıldıysa temiz çıkış
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        pose_detector.close()
        hand_detector.close()
        cv2.destroyAllWindows()
        print("Kamera kapatıldı, görüşmek üzere!")


if __name__ == "__main__":
    main()
