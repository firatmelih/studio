# Studio

Konuşma kayıtlarını (podcast, röportaj, ders, sesli not) temizleyen ve ses yüksekliğini ayarlayan bir macOS uygulaması. Her şey bilgisayarınızda çalışır; dosyalar hiçbir sunucuya gönderilmez.

Tanıtım sayfası: https://firatmelih.github.io/studio/

## Ne yapar

Dosyayı pencereye bırakın, ayarları seçin, **Başlat**'a basın. Sonuçta önceki ve sonraki hali A/B olarak dinleyip karşılaştırabilirsiniz.

Üç motor var:

| Motor | Ne yapar | Ne kadar sürer |
|---|---|---|
| **Doğal** | Konuşanın kendi sesine dokunmaz; aralardaki nefes, ağız sesi ve gürültüyü kısar. İsterseniz boğuk kayıtların eksik tizlerini tamamlar ve robotikleşen kısa anları onarır. | Tizler kapalıyken saniyeler; açıkken 10 dk kayıt ≈ 6 dk |
| **Stüdyo** | Konuşmayı [Sidon](https://huggingface.co/sarulab-speech/sidon-v0.1) modeliyle 48 kHz olarak yeniden kurar. En temiz sonuç, ama sesin tınısı biraz değişebilir. | 10 dk kayıt ≈ 6 dk |
| **Hızlı** | DeepFilterNet3 (ya da ffmpeg filtreleri) ile gürültü temizleme, nefes kısma, EQ, de-esser, kompresör. | Hızlı |

Hepsinde ses yüksekliği hedefe getirilir (Podcast −16, YouTube −14, Yayın −23 LUFS ya da elle) ve tepe seviyesi sınırlanır. Video dosyalarında görüntü korunur, yalnız ses değişir.

Desteklenen girişler: WAV, MP3, M4A, FLAC, AAC, OGG, OPUS, AIFF, CAF, MP4, MOV, M4V, MKV, WEBM, AVI.
Çıkış: WAV, FLAC, MP3 ya da M4A.

## Gereksinimler

- macOS 13 veya üstü (Apple Silicon önerilir)
- Python 3
- ffmpeg: `brew install ffmpeg`
- Doğal ve Stüdyo motorları için [uv](https://docs.astral.sh/uv/): `brew install uv`
  İlk kullanımda yaklaşık 2 GB model ve paket bir kereye mahsus iner.
- Xcode Command Line Tools (uygulamayı derlemek için): `xcode-select --install`

## Kurulum

```bash
git clone https://github.com/firatmelih/studio.git
cd studio
./build_app.sh
cp -R Studio.app /Applications/
```

Uygulama yerelde ad-hoc imzalanır. İlk açılışta macOS uyarı verirse Finder'da Studio'ya sağ tıklayıp **Aç**'ı seçin.

Çıktılar `~/Music/Studio` klasörüne yazılır.

### Uygulamasız kullanım

Arayüz tarayıcıda da çalışır:

```bash
python3 studio_ui.py
```

Komut satırından tek dosya:

```bash
python3 studio.py kayit.m4a --motor dogal --lufs -16
```

## Dosyalar

| Dosya | Görevi |
|---|---|
| `app/main.swift` | Yerel pencere (AppKit + WKWebView), arka plan sunucusunu başlatır |
| `studio_ui.py` | Yerel HTTP sunucusu ve iş kuyruğu |
| `ui/index.html` | Arayüz |
| `studio.py` | İşleme zinciri ve komut satırı |
| `motor_studyo.py`, `motor_dogal.py` | Sidon tabanlı motorlar (uv ile çalışır) |
| `kapi.py`, `nefes.py`, `onarim.py` | Konuşma kapısı, nefes kısma, robotik an onarımı |
| `build_app.sh` | `Studio.app`'i derler |

## Kullanılan açık kaynak modeller

- [Sidon v0.1](https://huggingface.co/sarulab-speech/sidon-v0.1) (sarulab-speech, MIT)
- [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)
- [Silero VAD](https://github.com/snakers4/silero-vad) (MIT)
