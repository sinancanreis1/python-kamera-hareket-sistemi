# Kamera Tabanlı Canlı Hareket ve Jest Algılama Sistemi

Python (**OpenCV + MediaPipe Tasks**) ve modern **Tarayıcı İçi Web Stüdyosu** (**React + Vite + Tailwind + shadcn/ui + Framer Motion + Lenis 1.3.27 + Three.js + MediaPipe Web 1.4.0**) ile geliştirilmiş; gerçek zamanlı vücut duruşu, el jestleri, genel hareket, güvenlik bölgesi ve spor koçu uygulaması.

🌐 **Canlı Demo:** https://kamera-algilama.sinancanreisdg.info.tr/

---

## Öne Çıkan Özellikler

### 5 Algılama Modu
1. **Hepsi (Akıllı Mod):** Vücut & duruş, el jestleri ve genel hareket yoğunluğunu tek ekranda birleştirir.
2. **Vücut & Duruş:** 33 noktalı vücut iskeleti, dik/eğik duruş analizi, omuz eğimi açısı, kol kaldırma, el sallama ve canlı aktivite yüzdesi.
3. **El & Parmak Jestleri:** Çift el desteği; Başparmak Yukarı/Aşağı, Zafer, Açık El, Yumruk, İşaret Parmağı, Seni Seviyorum, Tamam (OK), Çimdik, **0–10 parmak sayma** ve el kaydırma algılama.
4. **Genel Hareket & Güvenlik Alanı (ROI):** Kamera üzerinde fare/dokunmatik ile özel izleme bölgesi çizme, hareket yoğunluğu yüzdesi, yön oku ve sesli hareket alarmı.
5. **Spor & Egzersiz Koçu:** Kol Bükme (Biceps), Omuz Presi, Kol Açma (Jumping Jack) ve Squat için canlı eklem açısı ölçümü, hedef tekrar takibi, form yönlendirmesi, süre ve tahmini kalori (`kcal`) hesabı.

### Akıllı Kamera & Eller Serbest Kontrol (Web Sürümü)
- **👌 Tamam (OK) İşareti (`1.1 sn` tut):** 3-2-1 geri sayımlı flaşlı fotoğraf çeker ve indirir.
- **✋ Açık El (`1.1 sn` tut):** Canlı iskelet çizimleriyle birlikte video kaydını başlatır / durdurur.
- **⇄ Sağa / Sola El Kaydır:** Modlar arasında eller serbest geçiş yapar.
- **Gelişmiş Kontroller:** Çoklu kamera & çözünürlük seçici (`480p / 720p / 1080p`), akıcı nokta yumuşatma profilleri (*Akıcı / Dengeli / Anlık*), dijital zoom (`1.0x–2.5x`), parlaklık ayarı, Türkçe sesli bildirim, ayna ve tam ekran modu.

### Gizlilik ve Güvenlik
- **%100 Yerel İşleme:** Tüm görüntü işleme ve yapay zeka çıkarımları doğrudan kullanıcının kendi cihazında/tarayıcısında çalışır; kamera görüntüsü hiçbir sunucuya gönderilmez.
- **Sertleştirilmiş Web Sunumu ([web/.htaccess](web/.htaccess)):** Zorunlu HTTPS yönlendirme, sıkı `Content-Security-Policy (CSP)`, `X-Frame-Options: DENY`, `HSTS` ve `Permissions-Policy: camera=(self), microphone=()`.

---

## Kurulum ve Çalıştırma

### 1. Masaüstü (Python) Sürümü

```bash
git clone https://github.com/sinancanreis1/python-kamera-hareket-sistemi.git
cd python-kamera-hareket-sistemi
pip install -r requirements.txt
python main.py
```

İsteğe bağlı parametreler:

```bash
python main.py --camera 0 --width 1280 --height 720 --mode all
```

> **Not:** Masaüstü sürümünde gerekli MediaPipe `.task` modelleri ilk çalıştırmada `models/` klasörüne otomatik indirilir.

### 2. Web Sürümü (Geliştirme & cPanel Derleme)

```bash
cd web-app
npm install
npm run dev      # Yerel geliştirme sunucusu
npm run build    # Üretim derlemesini ../web klasörüne çıkarır
```

**cPanel / Statik Sunucu Yayını:**
1. `web/` klasörü içeriğini (`index.html`, `assets/`, `.htaccess`, `models/`, `wasm/`) cPanel **Dosya Yöneticisi** ile `public_html/` (veya alt klasör) içine yükleyin.
2. Tarayıcıların kamera izni vermesi için alan adınızda **SSL (HTTPS)** aktif olmalıdır.

---

## Klavye Kısayolları (Web)

| Tuş | İşlev |
| --- | --- |
| `1` – `5` veya `Tab` | Mod değiştir (Hepsi / Vücut / El / Genel Hareket / Spor) |
| `V` | Video kaydını başlat / durdur |
| `S` | Anlık fotoğraf indir |
| `T` | 3 saniye geri sayımlı fotoğraf çek |
| `M` | Ayna görüntüsünü aç / kapat |
| `C` | Sayaçları ve olay geçmişini sıfırla |
| `R` | Genel hareket arka planını yeniden kalibre et |

---

## Proje Yapısı

```text
├── main.py                      # Masaüstü (Python) kamera uygulaması
├── requirements.txt             # Python bağımlılıkları
├── detectors/                   # Python OpenCV + MediaPipe algılayıcı modülleri
│   ├── pose_detector.py         # Vücut pozu ve hareket takibi
│   ├── hand_detector.py         # Çift el jesti, parmak sayma ve kaydırma
│   ├── motion_detector.py       # MOG2 tabanlı genel hareket algılama
│   ├── hud.py                   # Pillow destekli canlı Türkçe HUD
│   └── model_manager.py         # Otomatik model indirici ve Unicode yol güvenliği
├── web-app/                     # React + Vite + Tailwind + Three.js + Framer Motion + Lenis kaynak kodu
│   └── src/
│       ├── App.jsx              # Ana web stüdyosu, 5 mod ve Spor Koçu arayüzü
│       ├── lib/smoothing.js     # One-Euro adaptif nokta yumuşatma filtresi
│       ├── lib/visionEngine.js  # MediaPipe Web algılama, jest komutları ve spor motoru
│       ├── lib/audio.js         # Web Audio API efektleri ve Türkçe sesli bildirim
│       └── components/          # shadcn/ui bileşenleri ve Three.js arka planı
└── web/                         # cPanel için derlenmiş statik üretim çıktısı ve .htaccess
```
