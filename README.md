# Kamera Tabanlı Canlı Hareket ve Jest Algılama Sistemi

Python, OpenCV ve MediaPipe Tasks API (v1.0+) ile geliştirilmiş; canlı Türkçe HUD arayüzlü **Hepsi Bir Arada** vücut pozu, el jesti ve genel hareket algılama uygulaması.

## Özellikler

- **Mod 1 — Hepsi (Akıllı Mod):** Vücut pozu, el jestleri ve genel hareket yoğunluğunu aynı ekranda birleştirir.
- **Mod 2 — Vücut Pozu:** 33 noktalı iskelet takibi; kol kaldırma (sağ/sol/iki kol), T-pozu, el sallama, sağa/sola eğilme, zıplama ve otomatik **Squat (çömelme) sayacı**.
- **Mod 3 — El & Parmak Jestleri:** Çift el desteği; Başparmak Yukarı/Aşağı, Zafer (Barış), Açık El, Yumruk, İşaret Parmağı, Seni Seviyorum, Tamam (OK), Çimdik, anlık **parmak sayma (0–10)** ve el kaydırma (Sağa/Sola/Yukarı/Aşağı) algılama.
- **Mod 4 — Genel Hareket:** MOG2 arka plan çıkarma ile hareketli bölgeleri çerçeveleme, hareket yoğunluğu yüzdesi ve yön oku.

## Kurulum

```bash
git clone https://github.com/sinancanreis1/python-kamera-hareket-sistemi.git
cd python-kamera-hareket-sistemi
pip install -r requirements.txt
```

> **Not:** Gerekli MediaPipe `.task` modelleri ilk çalıştırmada `models/` klasörüne otomatik olarak indirilir.

## Çalıştırma

```bash
python main.py
```

İsteğe bağlı parametreler:

```bash
python main.py --camera 0 --width 1280 --height 720 --mode all
```

## Klavye Kısayolları

| Tuş | İşlev |
| --- | --- |
| `1` / `2` / `3` / `4` veya `Tab` | Mod değiştir (Hepsi / Vücut / El / Genel Hareket) |
| `M` | Ayna görüntüsünü aç/kapat |
| `S` | Anlık ekran görüntüsü kaydet (`captures/` klasörüne) |
| `C` | Squat sayacı ve hareket geçmişini sıfırla |
| `R` | Genel hareket arka planını yeniden kalibre et |
| `+` / `-` | Genel hareket hassasiyetini artır / azalt (1–10) |
| `H` | Alt kısayol çubuğunu gizle/göster |
| `Q` veya `ESC` | Çıkış |

## Proje Yapısı

```text
├── main.py                      # Masaüstü (Python) kamera uygulaması
├── requirements.txt             # Gerekli Python kütüphaneleri
├── detectors/
│   ├── pose_detector.py         # Vücut pozu, hareket ve squat sayacı
│   ├── hand_detector.py         # Çift el jesti, parmak sayma ve kaydırma algılama
│   ├── motion_detector.py       # MOG2 tabanlı genel hareket algılama
│   ├── hud.py                   # Pillow destekli canlı Türkçe HUD arayüzü
│   └── model_manager.py         # MediaPipe model indirici ve Unicode yol yöneticisi
└── web/                         # cPanel / statik sunucu için tarayıcı içi web sürümü
    ├── index.html
    ├── style.css
    ├── app.js
    └── .htaccess                # Otomatik HTTPS yönlendirme ve güvenlik başlıkları
```

## Web / cPanel Kurulumu

`web/` klasörü tamamen istemci tarafında (MediaPipe WebAssembly) çalışır; sunucuda Python kurulumu gerektirmez ve CPU tüketmez.

1. `web/` içindeki dosyaları (`index.html`, `style.css`, `app.js`, `.htaccess`) cPanel **Dosya Yöneticisi** üzerinden `public_html/` (veya `public_html/hareket/`) dizinine yükleyin.
2. Tarayıcıların kamera izni vermesi için alan adınızda **SSL (HTTPS)** aktif olmalıdır (`.htaccess` otomatik HTTPS yönlendirmesi yapar).
