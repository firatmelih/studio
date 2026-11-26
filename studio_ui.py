#!/usr/bin/env python3
"""studio_ui.py - studio.py için yerel web arayüzü.

Kullanım:  python3 studio_ui.py [--port 8765] [--no-open]
Yalnız 127.0.0.1'e bağlanır; yalnız standart kütüphane kullanır.
"""
import argparse
import atexit
import errno
import json
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
import studio  # noqa: E402

UI_DOSYA = KOK / "ui" / "index.html"
CIKTI = KOK / "cikti"
GECICI_KOK = Path(tempfile.mkdtemp(prefix="studio_ui_"))
atexit.register(lambda: shutil.rmtree(GECICI_KOK, ignore_errors=True))

BICIMLER = ("wav", "flac", "mp3", "m4a")
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
KABUL_EXT = studio.AUDIO_EXT | VIDEO_EXT
EN_FAZLA_ONIZLEME = 12
PARCA = 1 << 20

_kilit = threading.Lock()
_isler = {}            # id -> Is
_sira = queue.Queue()


def dfn_model_var():
    d = Path.home() / "Library" / "Caches" / "DeepFilterNet" / "DeepFilterNet3"
    return (d / "checkpoints").is_dir() or (d / "config.ini").is_file()


def studyo_model_var():
    """Stüdyo motorunun modelleri (Sidon + w2v-BERT) Hugging Face önbelleğinde mi (ilk kullanım notu; yalnız okur)."""
    kok = Path(os.environ.get("HF_HUB_CACHE") or (Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"))
    return all((kok / d).is_dir() for d in ("models--sarulab-speech--sidon-v0.1", "models--facebook--w2v-bert-2.0"))


def vad_hazir():
    """Silero VAD paketi uv önbelleğinde mi (ilk çalıştırma notu için; yalnız okur)."""
    kok = Path(os.environ.get("UV_CACHE_DIR") or (Path.home() / ".cache" / "uv")) / "archive-v0"
    try:
        return any((d / "silero_vad").is_dir() for d in kok.iterdir())
    except OSError:
        return False


def nefes_json(n):
    """Sonuçtaki nefes özetini arayüz için sadeleştirir (bölgeler: [[başlangıç, bitiş], ...], en çok 2000)."""
    if not n or n.get("mod") == "kapali":
        return dict(mod="kapali")
    bol = [[round(b[0], 2), round(b[1], 2)] for b in n.get("bolgeler", [])]
    while len(bol) > 2000:   # çok uzun kayıtlarda görüntü için yakın bölgeleri birleştir
        yeni = []
        for b in bol:
            if yeni and b[0] - yeni[-1][1] < 2.0:
                yeni[-1][1] = b[1]
            else:
                yeni.append(b)
        if len(yeni) == len(bol):
            break
        bol = yeni
    return dict(mod=n.get("mod"), yol=n.get("yol"), vad=n.get("vad"), sayi=n.get("sayi", 0), sure=n.get("sure", 0),
                derinlik=n.get("derinlik"), turler=n.get("turler", {}), onarilan_tikirti=n.get("onarilan_tikirti", 0),
                bolgeler=bol)


def ffmpeg_durum():
    try:
        ff, fp = studio.ffmpeg_bul()
        return ff, fp
    except studio.Hata:
        return None, None


def ad_temizle(ad):
    ad = Path(ad.replace("\\", "/")).name.strip()
    ad = re.sub(r"[^\w\-. ()\[\]]+", "_", ad, flags=re.UNICODE).strip(" .")
    if not ad:
        ad = "kayit"
    kok, ext = os.path.splitext(ad)
    return kok[:100] + ext[:10]


def benzersiz_cikis(kok, ext):
    CIKTI.mkdir(parents=True, exist_ok=True)
    aday = CIKTI / ("%s_studio%s" % (kok, ext))
    n = 2
    with _kilit:
        rezerve = {j.cikis_yolu for j in _isler.values() if j.cikis_yolu}
        while aday.exists() or str(aday) in rezerve:
            aday = CIKTI / ("%s_studio-%d%s" % (kok, n, ext))
            n += 1
    return aday


def hata_cevir(e):
    """İstisnayı arayüz için anlaşılır Türkçe mesaja çevirir."""
    m = str(e)
    ilk, _, kalan = m.partition("\n")
    if isinstance(e, studio.Hata):
        if "ffmpeg/ffprobe bulunamadı" in m:
            return dict(kod="ffmpeg", baslik="ffmpeg bulunamadı",
                        aciklama="Ses işlemek için ffmpeg gerekli. Terminal'de “brew install ffmpeg” "
                                 "komutuyla kurup arayüzü yeniden başlatın.", ayrinti="")
        if isinstance(e, studio.StudyoHata):
            kucuk = m.lower()
            ad = "Doğal motor" if isinstance(e, studio.DogalHata) else "Stüdyo motoru"
            if "uv bulunamadı" in kucuk:
                ac = ad + " uv aracını kullanır ve bulunamadı (Terminal'de “brew install uv”)."
            elif any(k in kucuk for k in ("connection", "network", "resolve", "offline", "download", "huggingface",
                                           "timed out", "ssl", "urlerror", "httperror", "no matching distribution")):
                ac = "Model ya da paketler indirilemedi. İlk kullanımda yaklaşık 2 GB iner; bağlantınızı kontrol edin."
            elif "memory" in kucuk or "killed" in kucuk or "kod -9" in kucuk:
                ac = ad + " bellek yetersizliğiyle durdu. Diğer uygulamaları kapatıp yeniden deneyin."
            else:
                ac = ad + " beklenmedik biçimde durdu."
            return dict(kod="studyo", baslik=ad + " çalışmadı",
                        aciklama=ac + " İsterseniz aynı dosyayı Hızlı motorla deneyebilirsiniz.",
                        ayrinti=kalan.strip() or m, hizli_dene=True)
        if m.startswith("Dosya okunamadı"):
            return dict(kod="bozuk", baslik="Dosya okunamadı",
                        aciklama="Dosya bozuk ya da desteklenmeyen bir biçimde olabilir. "
                                 "Başka bir dosyayla ya da dosyayı yeniden dışa aktararak deneyin.",
                        ayrinti=kalan.strip())
        if "ses akışı yok" in m:
            return dict(kod="ses_yok", baslik="Dosyada ses yok",
                        aciklama="Bu dosyada işlenecek bir ses kanalı bulunamadı.", ayrinti="")
        if "tamamen sessiz" in m:
            return dict(kod="sessiz", baslik="Kayıt sessiz",
                        aciklama="Kayıtta ölçülebilir bir ses yok; işlenecek bir şey bulunamadı.", ayrinti="")
        if "Desteklenmeyen çıktı" in m:
            return dict(kod="bicim", baslik="Desteklenmeyen çıktı biçimi", aciklama=ilk, ayrinti="")
        if m.startswith("Komut başarısız"):
            return dict(kod="ffmpeg_hata", baslik="İşleme sırasında hata oluştu",
                        aciklama="ffmpeg adımlardan birinde durdu. Dosya kısmen bozuk olabilir; "
                                 "teknik ayrıntılar aşağıda.", ayrinti=m)
        return dict(kod="hata", baslik="İşlem tamamlanamadı", aciklama=ilk, ayrinti=kalan.strip())
    if isinstance(e, OSError) and e.errno == errno.ENOSPC:
        return dict(kod="disk", baslik="Disk dolu", aciklama="Çıktı yazılamadı; diskte yer açıp yeniden deneyin.",
                    ayrinti=m)
    return dict(kod="beklenmeyen", baslik="Beklenmeyen bir hata oluştu",
                aciklama="İşlem yarıda kaldı. Ayrıntılar aşağıda.", ayrinti="%s: %s" % (type(e).__name__, m))


class Is:
    def __init__(self, ad, boyut, ayarlar):
        self.id = secrets.token_hex(6)
        self.ad = ad
        self.boyut = boyut
        self.ayarlar = ayarlar
        self.durum = "yukleniyor"   # yukleniyor | sirada | isleniyor | bitti | hata | iptal
        self.asama = None
        self.asama_no = 0
        self.mesaj = ""
        self.zamanlar = {}          # asama -> [başlangıç, bitiş]
        self.uyarilar = []
        self.sonuc = None
        self.hata = None
        self.iptal = threading.Event()
        self.pi = 0                 # stüdyo motoru: biten parça / toplam parça
        self.pn = 0
        self.p_t0 = None            # ilk parçanın başladığı an
        self.p_son = None           # son parçanın bittiği an
        self.dizin = GECICI_KOK / self.id
        self.dizin.mkdir()
        self.girdi = self.dizin / ad
        self.cikis_yolu = None
        self.olusturma = time.time()
        self.bitis = None

    def sidonlu(self):
        """Bu iş Sidon parça ilerlemesi üretir mi (stüdyo motoru ya da tizleri tamamlayan doğal motor)."""
        m = self.ayarlar.get("motor")
        return m == "studyo" or (m == "dogal" and self.ayarlar.get("hava", True))

    def ilerleme_hesapla(self, simdi):
        """Gerçek ilerleme (yalnız Sidon kullanan işler): (yüzde 0-100, kalan sn) ya da (None, None).
        Parça bitişleri arası zamana göre yumuşatılır; kalan süre ortalama parça süresinden kestirilir."""
        if not self.sidonlu() or self.durum != "isleniyor":
            return (100.0, 0) if self.durum == "bitti" and self.sidonlu() else (None, None)
        a = self.asama
        if a in (None, "coz"):
            return 1.0, None
        pn, pi = self.pn, self.pi
        ort = ((self.p_son - self.p_t0) / pi) if (pi and self.p_t0 and self.p_son) else None
        if a == "temizle":
            if not pn:
                return 2.0, None
            kesir = pi
            if ort and pi < pn:
                kesir += min(0.9, max(0.0, (simdi - self.p_son) / ort))
            yuzde = 3.0 + 87.0 * kesir / pn
            if not ort:
                return yuzde, None
            toplam = ort * pn
            return yuzde, max(0.0, ort * (pn - kesir) + 0.09 * toplam + 3)
        toplam = (ort * pn) if ort else 0.0
        t0 = (self.zamanlar.get(a) or [simdi])[0]
        gecen = simdi - t0
        if a == "nefes":
            return 92.0, max(1.0, 0.07 * toplam + 2 - gecen)
        if a == "master":
            return 96.0, max(1.0, 0.03 * toplam + 2 - gecen)
        return 99.0, 1.0

    def json(self):
        simdi = time.time()
        with _kilit:
            yuzde, kalan = self.ilerleme_hesapla(simdi)
            s = None
            if self.sonuc:
                s = {k: v for k, v in self.sonuc.items() if k not in ("girdi", "onizleme", "nefes")}
                s["nefes"] = nefes_json(self.sonuc.get("nefes"))
                s["cikis_ad"] = Path(self.sonuc["cikis"]).name
                s["onizleme"] = bool(self.sonuc.get("onizleme")) and (self.dizin / "onizleme").is_dir()
            return dict(id=self.id, ad=self.ad, boyut=self.boyut, ayarlar=self.ayarlar, durum=self.durum,
                        asama=self.asama, asama_no=self.asama_no, mesaj=self.mesaj, zamanlar=self.zamanlar,
                        uyarilar=list(self.uyarilar), sonuc=s, hata=self.hata, simdi=simdi,
                        olusturma=self.olusturma, bitis=self.bitis,
                        yuzde=None if yuzde is None else round(yuzde, 1),
                        kalan_sn=None if kalan is None else round(kalan),
                        parca=[self.pi, self.pn] if self.pn else None)

    def guncelle(self, **kw):
        with _kilit:
            for k, v in kw.items():
                setattr(self, k, v)

    def girdiyi_sil(self):
        try:
            self.girdi.unlink()
        except FileNotFoundError:
            pass

    def temizle(self):
        shutil.rmtree(self.dizin, ignore_errors=True)


def eski_onizlemeleri_sil():
    with _kilit:
        biten = sorted((j for j in _isler.values() if j.durum == "bitti" and (j.dizin / "onizleme").is_dir()),
                       key=lambda j: j.bitis or 0)
    for j in biten[:-EN_FAZLA_ONIZLEME] if len(biten) > EN_FAZLA_ONIZLEME else []:
        shutil.rmtree(j.dizin / "onizleme", ignore_errors=True)


def isci():
    while True:
        j = _sira.get()
        if j is None:
            return
        if j.iptal.is_set():
            j.guncelle(durum="iptal", bitis=time.time())
            j.girdiyi_sil()
            continue
        j.guncelle(durum="isleniyor", mesaj="Başlıyor…")
        try:
            calistir_is(j)
        except studio.Iptal:
            j.guncelle(durum="iptal", mesaj="İptal edildi.", bitis=time.time())
            if j.cikis_yolu and not j.sonuc:
                try:
                    Path(j.cikis_yolu).unlink()
                except FileNotFoundError:
                    pass
        except Exception as e:  # noqa: BLE001
            h = hata_cevir(e)
            h["ayrinti"] = h["ayrinti"].replace(str(j.dizin) + os.sep, "")
            j.guncelle(durum="hata", hata=h, bitis=time.time())
            sys.stderr.write("[hata] %s: %s\n" % (j.ad, e))
        finally:
            j.girdiyi_sil()
            if j.durum != "bitti":
                shutil.rmtree(j.dizin / "onizleme", ignore_errors=True)
            eski_onizlemeleri_sil()


def calistir_is(j):
    ff, fp = studio.ffmpeg_bul()
    a = j.ayarlar
    info = studio.probe(fp, j.girdi)
    kok = Path(j.ad).stem
    ext = j.girdi.suffix.lower() if info["has_video"] else "." + a["bicim"]
    cikis = benzersiz_cikis(kok, ext)
    j.guncelle(cikis_yolu=str(cikis))

    def ilerleme(asama, no, mesaj):
        simdi = time.time()
        with _kilit:
            if asama == "uyari":
                j.uyarilar.append(mesaj)
                return
            if j.asama and j.asama in j.zamanlar and j.zamanlar[j.asama][1] is None:
                j.zamanlar[j.asama][1] = simdi
            j.zamanlar[asama] = [simdi, None]
            j.asama, j.asama_no, j.mesaj = asama, no, mesaj

    def yuzde(biten, toplam):
        simdi = time.time()
        with _kilit:
            j.pi, j.pn = biten, toplam
            if biten == 0 or j.p_t0 is None:
                j.p_t0 = simdi
            j.p_son = simdi

    args = types.SimpleNamespace(motor=a["motor"], guc=a["guc"], lufs=a["lufs"], ai_yok=not a["ai"],
                                 stereo=a["stereo"], nefes=a["nefes"],
                                 hava=a.get("hava", True) if a["motor"] == "dogal" else None,
                                 onarim=a.get("onarim", True) if a["motor"] == "dogal" else None)
    sonuc = studio.isle(j.girdi, args, ff, fp, str(cikis), ilerleme=ilerleme, iptal=j.iptal,
                        onizleme_dizini=j.dizin / "onizleme", sessiz=True, yuzde=yuzde)
    with _kilit:
        if j.asama in j.zamanlar and j.zamanlar[j.asama][1] is None:
            j.zamanlar[j.asama][1] = time.time()
        j.uyarilar = [u["mesaj"] for u in sonuc.get("uyarilar", [])]
        j.sonuc = sonuc
        j.durum = "bitti"
        j.bitis = time.time()
        j.mesaj = "Tamamlandı."
    print("[bitti] %s -> %s  (%.1f -> %.1f LUFS)" % (j.ad, sonuc["cikis"], sonuc["once"]["lufs"],
                                                     sonuc["sonra"]["lufs"]), flush=True)


# ---------------------------------------------------------------- HTTP

class Isleyici(BaseHTTPRequestHandler):
    server_version = "StudioUI/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        pass

    # -- yardımcılar
    def _json(self, veri, kod=200):
        b = json.dumps(veri, ensure_ascii=False).encode("utf-8")
        self.send_response(kod)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _hata(self, kod, baslik, aciklama=""):
        self._json(dict(hata=dict(baslik=baslik, aciklama=aciklama, ayrinti="")), kod)

    def _dosya(self, yol, tur, ek_ad=None):
        try:
            boyut = os.path.getsize(yol)
            f = open(yol, "rb")
        except OSError:
            return self._hata(404, "Dosya bulunamadı")
        with f:
            self.send_response(200)
            self.send_header("Content-Type", tur)
            self.send_header("Content-Length", str(boyut))
            self.send_header("Cache-Control", "no-store")
            if ek_ad:
                ascii_ad = ek_ad.encode("ascii", "replace").decode().replace("?", "_").replace('"', "_")
                self.send_header("Content-Disposition", "attachment; filename=\"%s\"; filename*=UTF-8''%s" % (
                    ascii_ad, urllib.parse.quote(ek_ad)))
            self.end_headers()
            try:
                shutil.copyfileobj(f, self.wfile, PARCA)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _host_gecerli(self):
        host = (self.headers.get("Host") or "").lower()
        port = self.server.server_address[1]
        return host in ("127.0.0.1:%d" % port, "localhost:%d" % port)

    def _yazma_gecerli(self):
        # Özel başlık, başka sitelerin tarayıcı üzerinden istek atmasını (CSRF) engeller.
        return self._host_gecerli() and self.headers.get("X-Studio") == "1"

    def _is(self, iid):
        with _kilit:
            return _isler.get(iid)

    def _yol(self):
        u = urllib.parse.urlsplit(self.path)
        return u.path, urllib.parse.parse_qs(u.query)

    # -- GET
    def do_GET(self):
        if not self._host_gecerli():
            return self._hata(403, "Geçersiz istek")
        yol, _ = self._yol()
        if yol in ("/", "/index.html"):
            return self._dosya(UI_DOSYA, "text/html; charset=utf-8")
        if yol == "/api/durum":
            ff, _fp = ffmpeg_durum()
            uv = shutil.which("uv") or (os.path.exists("/opt/homebrew/bin/uv") and "/opt/homebrew/bin/uv")
            return self._json(dict(ffmpeg=bool(ff), uv=bool(uv), dfn_model=dfn_model_var(), vad_hazir=vad_hazir(),
                                   studyo_model=studyo_model_var(),
                                   cikti_dizini=str(CIKTI), bicimler=BICIMLER,
                                   kabul=sorted(KABUL_EXT)))
        if yol == "/api/isler":
            with _kilit:
                isler = sorted(_isler.values(), key=lambda j: j.olusturma)
            return self._json(dict(isler=[j.json() for j in isler]))
        m = re.fullmatch(r"/api/isler/([0-9a-f]{12})(?:/(onizleme/once|onizleme/sonra|indir))?", yol)
        if m:
            j = self._is(m.group(1))
            if not j:
                return self._hata(404, "İş bulunamadı")
            ne = m.group(2)
            if not ne:
                return self._json(j.json())
            if j.durum != "bitti" or not j.sonuc:
                return self._hata(409, "İş henüz bitmedi")
            if ne == "indir":
                c = Path(j.sonuc["cikis"])
                tur = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
                       ".mp4": "video/mp4", ".mov": "video/quicktime"}.get(c.suffix.lower(),
                                                                          "application/octet-stream")
                return self._dosya(c, tur, ek_ad=c.name)
            p = j.dizin / "onizleme" / (ne.split("/")[1] + ".wav")
            return self._dosya(p, "audio/wav")
        return self._hata(404, "Bulunamadı")

    # -- POST
    def do_POST(self):
        yol, q = self._yol()
        if not self._yazma_gecerli():
            self.close_connection = True
            return self._hata(403, "Geçersiz istek")
        if yol == "/api/isler":
            return self._yukle(q)
        m = re.fullmatch(r"/api/isler/([0-9a-f]{12})/(iptal|goster)", yol)
        if not m:
            return self._hata(404, "Bulunamadı")
        j = self._is(m.group(1))
        if not j:
            return self._hata(404, "İş bulunamadı")
        if m.group(2) == "iptal":
            j.iptal.set()
            if j.durum == "sirada":
                j.guncelle(durum="iptal", mesaj="İptal edildi.", bitis=time.time())
            return self._json(j.json())
        if not j.sonuc or not Path(j.sonuc["cikis"]).exists():
            return self._hata(404, "Çıktı dosyası bulunamadı", "Dosya taşınmış ya da silinmiş olabilir.")
        try:
            subprocess.run(["open", "-R", j.sonuc["cikis"]], check=False, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as e:
            return self._hata(500, "Finder açılamadı", str(e))
        return self._json(dict(tamam=True))

    def do_DELETE(self):
        yol, _ = self._yol()
        if not self._yazma_gecerli():
            return self._hata(403, "Geçersiz istek")
        m = re.fullmatch(r"/api/isler/([0-9a-f]{12})", yol)
        j = self._is(m.group(1)) if m else None
        if not j:
            return self._hata(404, "İş bulunamadı")
        j.iptal.set()
        with _kilit:
            _isler.pop(j.id, None)
        if j.durum in ("bitti", "hata", "iptal"):
            j.temizle()
        else:
            # İşçi bitirince dizini temizlesin diye kısa bir gecikmeyle sil.
            threading.Timer(15, j.temizle).start()
        return self._json(dict(tamam=True))

    def _yukle(self, q):
        def p(ad, vars_=""):
            return (q.get(ad) or [vars_])[0]

        uzunluk = self.headers.get("Content-Length")
        if uzunluk is None or not uzunluk.isdigit():
            self.close_connection = True
            return self._hata(411, "Dosya boyutu bildirilmedi")
        uzunluk = int(uzunluk)
        ad = ad_temizle(urllib.parse.unquote(self.headers.get("X-Dosya-Adi") or p("ad", "kayit")))
        motor = p("motor", "studyo")
        guc = p("guc", "orta")
        nefes = p("nefes", "azalt" if motor == "hizli" else "sil")
        bicim = p("bicim", "wav").lower()
        try:
            lufs = float(p("lufs", "-16").replace(",", "."))
        except ValueError:
            lufs = None
        sorun = None
        if motor not in studio.MOTORLAR:
            sorun = "Geçersiz motor."
        elif guc not in studio.PRESETS:
            sorun = "Geçersiz güç ayarı."
        elif nefes not in (studio.NEFES_MODLAR if motor == "hizli" else studio.STUDYO_NEFES):
            sorun = "Geçersiz nefes ayarı."
        elif bicim not in BICIMLER:
            sorun = "Geçersiz çıktı biçimi."
        elif p("hava", "1") not in ("0", "1"):
            sorun = "Geçersiz tiz tamamlama ayarı."
        elif p("onarim", "1") not in ("0", "1"):
            sorun = "Geçersiz onarım ayarı."
        elif lufs is None or not (-40 <= lufs <= -5):
            sorun = "Hedef ses yüksekliği −40 ile −5 LUFS arasında olmalı."
        elif Path(ad).suffix.lower() not in KABUL_EXT:
            sorun = "Bu dosya türü desteklenmiyor. Ses ya da video dosyası seçin."
        elif uzunluk == 0:
            sorun = "Dosya boş."
        if sorun:
            self.close_connection = True
            return self._hata(400, "Dosya kabul edilmedi", sorun)
        ayarlar = dict(motor=motor, guc=guc, lufs=lufs, bicim=bicim, ai=p("ai", "1") == "1", stereo=p("stereo", "0") == "1",
                       nefes=nefes)
        if motor == "dogal":
            ayarlar["hava"] = p("hava", "1") == "1"
            ayarlar["onarim"] = p("onarim", "1") == "1"
        j = Is(ad, uzunluk, ayarlar)
        with _kilit:
            _isler[j.id] = j
        kalan = uzunluk
        try:
            with open(j.girdi, "wb") as f:
                while kalan > 0:
                    parca = self.rfile.read(min(PARCA, kalan))
                    if not parca:
                        raise ConnectionError("bağlantı kesildi")
                    f.write(parca)
                    kalan -= len(parca)
        except (OSError, ConnectionError) as e:
            with _kilit:
                _isler.pop(j.id, None)
            j.temizle()
            self.close_connection = True
            if isinstance(e, OSError) and e.errno == errno.ENOSPC:
                return self._hata(507, "Disk dolu", "Yüklenen dosya geçici klasöre yazılamadı.")
            return
        j.guncelle(durum="sirada", mesaj="Sırada")
        _sira.put(j)
        self._json(j.json(), 201)


def sunucu_kur(port, kesin):
    son = None
    for deneme in range(1 if kesin else 20):
        try:
            return ThreadingHTTPServer(("127.0.0.1", port + deneme), Isleyici)
        except OSError as e:
            son = e
            if e.errno != errno.EADDRINUSE:
                break
    raise SystemExit("HATA: 127.0.0.1:%d kullanılamıyor (%s)." % (port, son))


def main():
    ap = argparse.ArgumentParser(prog="studio_ui.py", description="studio.py için yerel web arayüzü.")
    ap.add_argument("--port", type=int, help="port (varsayılan 8765 ya da PORT ortam değişkeni)")
    ap.add_argument("--no-open", action="store_true", help="tarayıcıyı otomatik açma")
    ap.add_argument("--cikti-dizini", help="çıktıların yazılacağı klasör (varsayılan: ./cikti)")
    ap.add_argument("--ebeveyn-pid", type=int, help="bu süreç kapanırsa sunucu da kapanır")
    args = ap.parse_args()
    global CIKTI
    if args.cikti_dizini:
        CIKTI = Path(args.cikti_dizini).expanduser().resolve()
        try:
            CIKTI.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise SystemExit("HATA: çıktı klasörü oluşturulamadı: %s (%s)" % (CIKTI, e))
    kesin = args.port is not None or bool(os.environ.get("PORT"))
    port = args.port or int(os.environ.get("PORT") or 8765)
    if not UI_DOSYA.is_file():
        raise SystemExit("HATA: arayüz dosyası yok: %s" % UI_DOSYA)
    srv = sunucu_kur(port, kesin)
    srv.daemon_threads = True

    def sonlandir(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, sonlandir)
    threading.Thread(target=isci, daemon=True).start()
    if args.ebeveyn_pid:
        def ebeveyn_izle(pid):
            while True:
                time.sleep(1)
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
                except PermissionError:
                    pass
        threading.Thread(target=ebeveyn_izle, args=(args.ebeveyn_pid,), daemon=True).start()
    url = "http://127.0.0.1:%d/" % srv.server_address[1]
    print("Stüdyo arayüzü: %s  (durdurmak için Ctrl+C)" % url, flush=True)
    if not ffmpeg_durum()[0]:
        print("UYARI: ffmpeg bulunamadı; arayüz açılır ama işlem yapılamaz (brew install ffmpeg).", flush=True)
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("\nKapatılıyor…", flush=True)
    finally:
        with _kilit:
            for j in _isler.values():
                j.iptal.set()
        # Çalışan alt süreçler (uv/deepFilter/ffmpeg) iptalle sonlandırılana kadar kısa süre bekle.
        son = time.time() + 8
        while time.time() < son:
            with _kilit:
                if not any(j.durum == "isleniyor" for j in _isler.values()):
                    break
            time.sleep(0.1)
        srv.server_close()
        shutil.rmtree(GECICI_KOK, ignore_errors=True)


if __name__ == "__main__":
    main()
