"""MediaPipe .task model dosyalarını yöneten ve byte buffer olarak yükleyen modül.

Windows üzerinde Türkçe/Unicode karakter içeren dosya yollarında MediaPipe C++
katmanının dosya açamama sorununu önlemek için modeller Python ile okunup
`model_asset_buffer` olarak aktarılır.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "pose": {
        "filename": "pose_landmarker_lite.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/"
            "pose_landmarker/pose_landmarker_lite/float16/latest/"
            "pose_landmarker_lite.task"
        ),
    },
    "gesture": {
        "filename": "gesture_recognizer.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/"
            "gesture_recognizer/gesture_recognizer/float16/latest/"
            "gesture_recognizer.task"
        ),
    },
}


def ensure_model_path(model_key: str) -> Path:
    """İstenen model dosyasının yerelde mevcut olduğundan emin olur; yoksa indirir."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Bilinmeyen model anahtarı: {model_key}")

    info = MODEL_REGISTRY[model_key]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / info["filename"]

    if target.exists() and target.stat().st_size > 0:
        return target

    print(f"[Model] '{info['filename']}' indiriliyor...")
    tmp_path = target.with_suffix(".tmp")
    try:
        urllib.request.urlretrieve(info["url"], tmp_path)
        tmp_path.replace(target)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"'{info['filename']}' modeli indirilemedi. İnternet bağlantınızı kontrol edin: {exc}"
        ) from exc

    print(f"[Model] '{info['filename']}' hazır ({target.stat().st_size / 1_048_576:.1f} MB).")
    return target


def ensure_model_bytes(model_key: str) -> bytes:
    """Model dosyasını bayt dizisi olarak döndürür (Unicode yol güvenliği için)."""
    path = ensure_model_path(model_key)
    return path.read_bytes()
