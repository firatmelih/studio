#!/usr/bin/env python3
"""studio.py - Konuşma kaydını "stüdyo kalitesine" getirir.

Üç motor (--motor):
  studyo (varsayılan): Sidon v0.1 ile konuşmayı yeniden kurar (48 kHz, CPU) -> konuşma kapısı (konuşma dışı
        her şey -45 dB; nefes ayarı: sil/azalt/kapali) -> -16 LUFS normalizasyon + tepe sınırlayıcı.
        motor_studyo.py uv alt süreci olarak çalışır; ilk kullanımda ~2 GB model ve paket iner.
  dogal: konuşanın kendi sesi (kaynağın kendi bandı) aynen kalır -> konuşma kapısı -> LUFS + sınırlayıcı.
        --hava (varsayılan) ile kaynağın boş üst bandı (bant sınırının üstü) Sidon çıktısından tamamlanır;
        --hava-yok ile Sidon hiç yüklenmez (saniyeler sürer). motor_dogal.py uv alt süreci olarak çalışır.
        --onarim (varsayılan) ile kaynakta robotikleşen kısa anlar (titreyen s/ş gibi) bulunup yalnız orada Sidon'la
        onarılır (hava kapalıyken Sidon yalnız o anların çevresinde çalışır); --onarim-yok ile kapalı.
  hizli: 48 kHz çözme -> gürültü temizleme (DeepFilterNet3, yedek: ffmpeg afftdn+anlmdn)
        -> nefes/ağız sesi bastırma (nefes.py: Silero VAD, yedek: enerji tabanlı; kompresörden önce)
        -> mastering (HP, expander, EQ, de-esser, kompresör, 2 geçişli loudnorm, limiter).

Yalnız standart kütüphane kullanır; ffmpeg/ffprobe ve (AI için) uv gerekir.
"""
import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# DeepFilterNet için sabitlenmiş (çalıştığı doğrulanan) sürüm kombinasyonu.
DFN_PY = "3.11"
DFN_WITH = ["deepfilternet", "torch==2.0.1", "torchaudio==2.0.2", "numpy<2"]

# Ön ayarlar: gürültü azaltma + kompresyon/EQ sertliği.
PRESETS = {
    "hafif": dict(atten=12, pf=False, nr=8, nlm=0, comp_ratio=2.0, comp_thr_db=-22, k=0.6, deess=0.2, gate_range=0.6),
    "orta": dict(atten=24, pf=False, nr=14, nlm=1, comp_ratio=3.0, comp_thr_db=-24, k=1.0, deess=0.4, gate_range=0.5),
    "guclu": dict(atten=100, pf=True, nr=22, nlm=1, comp_ratio=3.5, comp_thr_db=-26, k=1.4, deess=0.6, gate_range=0.4),
}

NEFES_MODLAR = ("kapali", "azalt", "guclu")
NEFES_AD = {"kapali": "Kapalı", "azalt": "Azalt", "guclu": "Güçlü"}

MOTORLAR = ("studyo", "hizli", "dogal")
# Stüdyo motoru: nefes ayarı -> konuşma kapısının taban kazancı (dB); None = kapı atlanır.
STUDYO_NEFES = {"sil": -45.0, "azalt": -25.0, "kapali": None}
STUDYO_NEFES_AD = {"sil": "Sil", "azalt": "Azalt", "kapali": "Kapalı"}
STUDYO_PARCA = 10.0       # Sidon parça uzunluğu (sn): bellek tepesi ~4 GB; büyütülmez
STUDYO_IS_PARCACIGI = 4   # torch iş parçacığı sayısı; büyütülmez
STUDYO_BETIK = "motor_studyo.py"
DOGAL_BETIK = "motor_dogal.py"   # doğal motor: nefes ayarları ve kapı tabanları stüdyo ile aynı (STUDYO_NEFES)

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".wma", ".aiff", ".aif", ".caf"}


class Hata(Exception):
    pass


class StudyoHata(Hata):
    """Stüdyo motoru çalışmadı (uv yok, model inemedi, süreç çöktü...). Hızlı motorla denenebilir."""
    pass


class DogalHata(StudyoHata):
    """Doğal motor çalışmadı. Hızlı motorla denenebilir."""
    pass


class Iptal(Hata):
    """İşlem dışarıdan (ör. arayüzdeki iptal düğmesi) durduruldu."""
    pass


# İş parçacığına özel bağlam: iptal bayrağı (threading.Event) ve sessiz mod.
# CLI bunları hiç ayarlamaz; davranışı eskisiyle aynıdır.
_yerel = threading.local()


def bilgi(msg):
    if not getattr(_yerel, "sessiz", False):
        print(msg, flush=True)


def iptal_kontrol():
    ev = getattr(_yerel, "iptal", None)
    if ev is not None and ev.is_set():
        raise Iptal("İşlem iptal edildi.")


def _durdur(p):
    """Alt süreci (ve kendi süreç grubunu: uv -> python) sonlandır."""
    for sig, bekle in ((signal.SIGTERM, 3), (signal.SIGKILL, 3)):
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            p.wait(timeout=bekle)
            return
        except subprocess.TimeoutExpired:
            continue


def calistir(cmd, check=True, capture=True, cwd=None):
    ev = getattr(_yerel, "iptal", None)
    if ev is None:
        p = subprocess.run(cmd, stdout=subprocess.PIPE if capture else None,
                           stderr=subprocess.PIPE if capture else None, text=True, errors="replace", cwd=cwd)
    else:
        iptal_kontrol()
        pr = subprocess.Popen(cmd, stdout=subprocess.PIPE if capture else None,
                              stderr=subprocess.PIPE if capture else None, text=True, errors="replace",
                              start_new_session=True, cwd=cwd)
        while True:
            try:
                out, err = pr.communicate(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                if ev.is_set():
                    _durdur(pr)
                    try:
                        pr.communicate(timeout=2)
                    except Exception:
                        pass
                    raise Iptal("İşlem iptal edildi.")
        p = subprocess.CompletedProcess(cmd, pr.returncode, out, err)
    if check and p.returncode != 0:
        tail = (p.stderr or "")[-1500:]
        raise Hata("Komut başarısız: %s\n%s" % (" ".join(map(str, cmd[:6])) + " ...", tail))
    return p


def calistir_akis(cmd, satir, env=None, cwd=None):
    """Alt süreci çalıştırır, stdout satırlarını satir(metin) ile anında iletir; (kod, stderr_son) döndürür.
    İptal olayı ayarlıysa (arayüz) süreç grubu öldürülür ve Iptal yükseltilir."""
    from collections import deque
    ev = getattr(_yerel, "iptal", None)
    iptal_kontrol()
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                          start_new_session=True, env=env, cwd=cwd, bufsize=1)
    hata_son = deque(maxlen=40)

    def oku_out():
        for ln in pr.stdout:
            try:
                satir(ln.rstrip("\n"))
            except Exception:  # noqa: BLE001 - ayrıştırma hatası işi düşürmesin
                pass

    def oku_err():
        for ln in pr.stderr:
            hata_son.append(ln.rstrip("\n"))

    ts = [threading.Thread(target=oku_out, daemon=True), threading.Thread(target=oku_err, daemon=True)]
    for t in ts:
        t.start()
    try:
        while pr.poll() is None:
            time.sleep(0.2)
            if ev is not None and ev.is_set():
                _durdur(pr)
                raise Iptal("İşlem iptal edildi.")
    except BaseException:
        if pr.poll() is None:
            _durdur(pr)
        raise
    for t in ts:
        t.join(timeout=5)
    return pr.returncode, "\n".join(hata_son)[-1500:]


def ffmpeg_bul():
    ff, fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    for yol in ("/opt/homebrew/bin", "/usr/local/bin"):
        ff = ff or (os.path.join(yol, "ffmpeg") if os.path.exists(os.path.join(yol, "ffmpeg")) else None)
        fp = fp or (os.path.join(yol, "ffprobe") if os.path.exists(os.path.join(yol, "ffprobe")) else None)
    if not ff or not fp:
        raise Hata("ffmpeg/ffprobe bulunamadı. Kurulum: brew install ffmpeg")
    return ff, fp


def probe(fp, yol):
    p = calistir([fp, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(yol)], check=False)
    if p.returncode != 0:
        raise Hata("Dosya okunamadı: %s\n%s" % (yol, p.stderr[-500:]))
    d = json.loads(p.stdout)
    audio = [s for s in d["streams"] if s.get("codec_type") == "audio"]
    video = [s for s in d["streams"] if s.get("codec_type") == "video"
             and not s.get("disposition", {}).get("attached_pic")]
    if not audio:
        raise Hata("Dosyada ses akışı yok: %s" % yol)
    return dict(channels=int(audio[0].get("channels", 1)), has_video=bool(video),
                duration=float(d["format"].get("duration") or 0))


def sure(fp, yol):
    p = calistir([fp, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(yol)])
    return float(p.stdout.strip())


def olc(ff, yol, i=-16.0, tp=-1.5, lra=11.0, ek_filtre=""):
    """loudnorm ilk geçiş ölçümü -> dict (input_i, input_tp, input_lra, input_thresh, target_offset)."""
    af = (ek_filtre + "," if ek_filtre else "") + "loudnorm=I=%s:TP=%s:LRA=%s:print_format=json" % (i, tp, lra)
    p = calistir([ff, "-hide_banner", "-nostats", "-i", str(yol), "-af", af, "-f", "null", "-"])
    m = re.findall(r"\{[^{}]*\}", p.stderr, re.S)
    if not m:
        raise Hata("Ses seviyesi ölçülemedi.")
    d = json.loads(m[-1])
    out = {k: float(v) for k, v in d.items() if k != "normalization_type"}
    if not math.isfinite(out["input_i"]):
        raise Hata("Ses tamamen sessiz görünüyor, işlenemez.")
    return out


# ---------------------------------------------------------------- AI gürültü temizleme

def uv_bul():
    uv = shutil.which("uv") or ("/opt/homebrew/bin/uv" if os.path.exists("/opt/homebrew/bin/uv") else None)
    if not uv:
        raise Hata("uv bulunamadı (brew install uv).")
    return uv


def dfn_calistir(dosyalar, cikis_dizini, p):
    uv = uv_bul()
    cmd = [uv, "run", "--quiet", "--python", DFN_PY]
    for w in DFN_WITH:
        cmd += ["--with", w]
    cmd += ["deepFilter", "--no-suffix", "-o", str(cikis_dizini), "--log-level", "error"]
    if p["atten"] < 100:
        cmd += ["-a", str(p["atten"])]
    if p["pf"]:
        cmd += ["--pf"]
    cmd += [str(d) for d in dosyalar]
    r = calistir(cmd, check=False)
    sonuc = [Path(cikis_dizini) / Path(d).name for d in dosyalar]
    if r.returncode != 0 or not all(s.exists() for s in sonuc):
        raise Hata("DeepFilterNet çalışmadı (kod %s):\n%s" % (r.returncode, (r.stderr or r.stdout)[-1200:]))
    return sonuc


def ai_temizle(ff, wav, tmp, stereo, p):
    """48 kHz WAV -> DeepFilterNet3 ile temizlenmiş WAV (aynı kanal sayısı)."""
    kanal = 2 if stereo else 1
    giris = Path(tmp) / "dfn_in"
    cikis = Path(tmp) / "dfn_out"
    giris.mkdir()
    cikis.mkdir()
    if kanal == 1:
        shutil.copy(wav, giris / "m.wav")
        out = dfn_calistir([giris / "m.wav"], cikis, p)
        return out[0]
    # stereo: kanalları ayır, ayrı ayrı temizle, birleştir
    for i, ad in enumerate(("l", "r")):
        calistir([ff, "-y", "-v", "error", "-i", str(wav), "-af", "pan=mono|c0=c%d" % i, str(giris / (ad + ".wav"))])
    out = dfn_calistir([giris / "l.wav", giris / "r.wav"], cikis, p)
    birles = Path(tmp) / "dfn_stereo.wav"
    calistir([ff, "-y", "-v", "error", "-i", str(out[0]), "-i", str(out[1]), "-filter_complex",
              "[0][1]amerge=inputs=2", "-ac", "2", str(birles)])
    return birles


def yedek_temizle(ff, wav, tmp, p):
    """ffmpeg yedeği: afftdn (gürültü tabanı takibi) + hafif anlmdn."""
    cikis = Path(tmp) / "yedek.wav"
    f = "afftdn=nr=%d:nf=-50:tn=1:tr=1" % p["nr"]
    if p["nlm"]:
        f += ",anlmdn=s=3:p=0.002:r=0.006"
    calistir([ff, "-y", "-v", "error", "-i", str(wav), "-af", f, "-c:a", "pcm_f32le", str(cikis)])
    return cikis


# ---------------------------------------------------------------- nefes / ağız sesi bastırma

_nefes_mod = None


def nefes_modulu():
    """nefes.py'yi (studio.py'nin yanından) içe aktarır; üst düzeyde yalnız stdlib kullanır."""
    global _nefes_mod
    if _nefes_mod is None:
        yol = Path(__file__).resolve().with_name("nefes.py")
        if not yol.is_file():
            raise Hata("nefes.py bulunamadı: %s" % yol)
        spec = importlib.util.spec_from_file_location("studio_nefes", str(yol))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _nefes_mod = mod
    return _nefes_mod


def nefes_ai(ff, kaynak, tmp, mod):
    """AI yolu: uv ortamında nefes.py (Silero VAD + tıkırtı onarımı). Dönüş: (wav, özet)."""
    nm = nefes_modulu()
    uv = uv_bul()
    vad16 = Path(tmp) / "nefes16.wav"
    cikis = Path(tmp) / "nefes_ai.wav"
    rapor = Path(tmp) / "nefes_ai.json"
    calistir([ff, "-y", "-v", "error", "-i", str(kaynak), "-ac", "1", "-ar", "16000", "-c:a", "pcm_f32le",
              str(vad16)])
    cmd = [uv, "run", "--quiet", "--no-project", "--python", nm.AI_PY]
    for w in nm.AI_WITH:
        cmd += ["--with", w]
    cmd += ["python", str(Path(nm.__file__).resolve()), "--girdi", str(kaynak), "--vad16", str(vad16),
            "--cikti", str(cikis), "--mod", mod, "--rapor", str(rapor)]
    r = calistir(cmd, check=False)
    if r.returncode != 0 or not cikis.exists() or not rapor.exists():
        raise Hata("Konuşma algılayıcı (Silero VAD) çalışmadı (kod %s):\n%s" % (
            r.returncode, (r.stderr or r.stdout)[-1200:]))
    with open(rapor) as f:
        return cikis, json.load(f)


def nefes_yedek(ff, kaynak, tmp, mod, kanal, hedef_sure):
    """Yedek yol: yalnız stdlib + ffmpeg (enerji/bant tabanlı algılama, tıkırtı onarımı yok)."""
    nm = nefes_modulu()
    cikis = Path(tmp) / "nefes_yedek.wav"
    ara = Path(tmp) / "nefes_yedek_tmp"
    ara.mkdir(exist_ok=True)
    oz = nm.yedek_isle(ff, kaynak, cikis, mod, ara, calistir, kanal=kanal, sure_sn=hedef_sure,
                       kontrol=iptal_kontrol)
    return cikis, oz


# ---------------------------------------------------------------- stüdyo motoru

def studyo_calistir(ff, wav, cikis, mod, lufs, bildir, yuzde, betik_ad=STUDYO_BETIK, ek=(), hata=StudyoHata,
                    motor_ad="Stüdyo motoru"):
    """motor_studyo.py'yi (ya da betik_ad ile motor_dogal.py'yi) uv alt süreci olarak çalıştırır. Dönüş: motor özeti.

    bildir(asama, mesaj): "nefes" (kapı) / "master" (seviye) aşamalarına geçişte; yuzde(biten, toplam): Sidon ilerlemesi.
    ek: betiğe eklenecek argümanlar (ör. ["--hava"]). Hata: hata sınıfı (sessizce eski motora düşülmez)."""
    betik = Path(__file__).resolve().with_name(betik_ad)
    if not betik.is_file():
        raise hata("%s dosyası bulunamadı: %s" % (motor_ad, betik))
    try:
        uv = uv_bul()
    except Hata as e:
        raise hata(str(e))
    cmd = [uv, "run", "--quiet", "--no-project", str(betik), str(wav), str(cikis),
           "--lufs", str(lufs), "--parca", str(STUDYO_PARCA)]
    taban = STUDYO_NEFES[mod]
    cmd += ["--kapi-yok"] if taban is None else ["--kapi", str(taban)]
    cmd += list(ek)
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([os.path.dirname(ff), "/opt/homebrew/bin", "/usr/local/bin", env.get("PATH", "")])
    env["ZINCIR_IS_PARCACIGI"] = str(STUDYO_IS_PARCACIGI)
    env["PYTHONUNBUFFERED"] = "1"
    ozet = {}

    def satir(ln):
        if ln.startswith("ILERLEME "):
            a, _, b = ln[9:].partition("/")
            yuzde(int(a), int(b))
        elif ln.startswith("ASAMA "):
            k = ln[6:].strip()
            if k == "kapi":
                bildir("nefes", None)
            elif k == "onarim":
                bildir("onarim", None)
            elif k == "son":
                bildir("master", None)
        elif ln.startswith("SONUC "):
            ozet.update(json.loads(ln[6:]))
        else:
            bilgi("   " + ln)

    kod, hata_son = calistir_akis(cmd, satir, env=env, cwd=tempfile.gettempdir())
    if kod != 0 or not Path(cikis).exists() or not ozet:
        raise hata("%s çalışmadı (kod %s):\n%s" % (motor_ad, kod, hata_son))
    return ozet


# ---------------------------------------------------------------- mastering

def zincir(p, gain_db, hedef_sure):
    k = p["k"]
    thr = 10 ** (p["comp_thr_db"] / 20.0)
    f = [
        "apad=whole_dur=%.6f" % hedef_sure, "atrim=duration=%.6f" % hedef_sure,
        "volume=%.2fdB" % gain_db,
        "highpass=f=80:poles=2",
        # çok hafif expander: nefes/oda tonu kesilmesin
        "agate=threshold=0.004:ratio=1.6:range=%.2f:attack=15:release=250:knee=4" % p["gate_range"],
        "equalizer=f=280:t=q:w=1.0:g=%.2f" % (-2.0 * k),
        "equalizer=f=4000:t=q:w=0.7:g=%.2f" % (2.0 * k),
        "highshelf=f=10000:g=%.2f" % (1.5 * k),
        "deesser=i=%.2f:m=0.5:f=0.5:s=o" % p["deess"],
        "acompressor=threshold=%.5f:ratio=%.1f:attack=10:release=150:knee=6:makeup=1" % (thr, p["comp_ratio"]),
    ]
    return ",".join(f)


def mastering(ff, kaynak, tmp, p, hedef_lufs, hedef_sure):
    TP, LRA = -1.5, 11.0
    on = olc(ff, kaynak, hedef_lufs, TP, LRA)
    gain = max(-20.0, min(30.0, -24.0 - on["input_i"]))  # zincire sabit seviyede girsin
    zin = zincir(p, gain, hedef_sure)
    ara = Path(tmp) / "zincir.wav"
    calistir([ff, "-y", "-v", "error", "-i", str(kaynak), "-af", zin, "-c:a", "pcm_f32le", str(ara)])
    m = olc(ff, ara, hedef_lufs, TP, LRA)
    # Doğrusal loudnorm, gereken kazanç tepeleri TP'nin üstüne taşıyorsa dinamik moda düşer (seviye dalgalanır).
    # Bunu önlemek için önce hedef seviyeye getirip yumuşak limiter'dan geçiriyoruz.
    for _ in range(3):
        gerek = hedef_lufs - m["input_i"]
        if m["input_tp"] + gerek <= TP - 0.1:
            break
        ara2 = Path(tmp) / ("zincir_lim%d.wav" % _)
        calistir([ff, "-y", "-v", "error", "-i", str(ara), "-af",
                  "volume=%.2fdB,alimiter=limit=0.78:attack=5:release=80:level=false" % gerek,
                  "-c:a", "pcm_f32le", str(ara2)])
        ara = ara2
        m = olc(ff, ara, hedef_lufs, TP, LRA)
    ln = ("loudnorm=I=%s:TP=%s:LRA=%s:measured_I=%s:measured_TP=%s:measured_LRA=%s:measured_thresh=%s:"
          "offset=%s:linear=true:print_format=summary" % (hedef_lufs, TP, LRA, m["input_i"], m["input_tp"],
                                                           m["input_lra"], m["input_thresh"], m["target_offset"]))
    master = Path(tmp) / "master.wav"
    calistir([ff, "-y", "-v", "error", "-i", str(ara), "-af", ln + ",aresample=48000,alimiter=limit=0.82:level=false",
              "-c:a", "pcm_s24le", "-ar", "48000", str(master)])
    return master


# ---------------------------------------------------------------- çıktı

def ses_kodek(ext):
    ext = ext.lower()
    tablo = {
        ".wav": ["-c:a", "pcm_s24le"],
        ".flac": ["-c:a", "flac", "-sample_fmt", "s32"],
        ".mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
        ".m4a": ["-c:a", "aac", "-b:a", "256k"],
        ".aac": ["-c:a", "aac", "-b:a", "256k"],
        ".ogg": ["-c:a", "libvorbis", "-q:a", "9"],
        ".opus": ["-c:a", "libopus", "-b:a", "192k"],
    }
    if ext not in tablo:
        raise Hata("Desteklenmeyen çıktı uzantısı: %s (wav, flac, mp3, m4a, aac, ogg, opus)" % ext)
    return tablo[ext]


ASAMALAR = ("coz", "temizle", "nefes", "master", "yaz")


def _onizleme_yaz(ff, kaynak, hedef, uzun):
    """A/B dinleme için 16 bit WAV önizleme (uzun kayıtlarda bellek için 24 kHz)."""
    calistir([ff, "-y", "-v", "error", "-i", str(kaynak), "-c:a", "pcm_s16le"] +
             (["-ar", "24000"] if uzun else []) + [str(hedef)])


def isle(girdi, args, ff, fp, cikis_arg, ilerleme=None, iptal=None, onizleme_dizini=None, sessiz=False, yuzde=None):
    """Tek dosyayı işler ve yapılandırılmış sonuç döndürür.

    ilerleme(asama, no, mesaj): aşama bildirimi; asama "coz" | "temizle" | "nefes" | "master" | "yaz" | "uyari"
      ("nefes" yalnız args.nefes kapalı değilse gelir).
    iptal: threading.Event; ayarlanırsa çalışan ffmpeg/DeepFilterNet durdurulur ve Iptal yükseltilir.
    onizleme_dizini: verilirse önce/sonra 16 bit WAV önizlemeleri (once.wav, sonra.wav) buraya yazılır.
    yuzde(biten, toplam): yalnız stüdyo motoru; Sidon parça ilerlemesi (gerçek ilerleme).
    args.motor: "studyo" (varsayılan) | "hizli" | "dogal". Stüdyo/doğal motorda guc/ai_yok yok sayılır;
      args.nefes: sil | azalt | kapali. Doğal motorda args.hava (None/True: üst bant Sidon ile tamamlanır; False: Sidon yok)
      ve args.onarim (None/True: kaynaktaki robotik kısa anlar onarılır; False: onarım yok).
    """
    eski = (getattr(_yerel, "iptal", None), getattr(_yerel, "sessiz", False))
    _yerel.iptal, _yerel.sessiz = iptal, sessiz
    try:
        return _isle(girdi, args, ff, fp, cikis_arg, ilerleme, onizleme_dizini, yuzde)
    finally:
        _yerel.iptal, _yerel.sessiz = eski


def _isle(girdi, args, ff, fp, cikis_arg, ilerleme, onizleme_dizini, yuzde=None):
    def bildir(asama, mesaj):
        bilgi(mesaj)
        if ilerleme:
            no = ASAMALAR.index(asama) + 1 if asama in ASAMALAR else 0
            ilerleme(asama, no, mesaj)

    girdi = Path(girdi).expanduser()
    if not girdi.is_file():
        raise Hata("Girdi bulunamadı: %s" % girdi)
    info = probe(fp, girdi)
    video = info["has_video"]
    if cikis_arg:
        cikis = Path(cikis_arg).expanduser()
        if cikis.is_dir() or str(cikis_arg).endswith("/"):
            cikis.mkdir(parents=True, exist_ok=True)
            cikis = cikis / (girdi.stem + "_studio" + (girdi.suffix if video else ".wav"))
    else:
        cikis = girdi.with_name(girdi.stem + "_studio" + (girdi.suffix if video else ".wav"))
    if cikis.resolve() == girdi.resolve():
        raise Hata("Çıktı yolu girdiyle aynı; girdinin üstüne yazılmaz: %s" % girdi)
    motor = getattr(args, "motor", None) or "studyo"
    if motor not in MOTORLAR:
        raise Hata("Geçersiz motor: %s (studyo, hizli, dogal)" % motor)
    if motor == "studyo":
        return _isle_studyo(girdi, args, ff, fp, cikis, info, ilerleme, onizleme_dizini, yuzde)
    if motor == "dogal":
        return _isle_dogal(girdi, args, ff, fp, cikis, info, ilerleme, onizleme_dizini, yuzde)
    p = PRESETS[args.guc]
    nefes_mod = getattr(args, "nefes", None) or "azalt"
    if nefes_mod not in NEFES_MODLAR:
        raise Hata("Geçersiz nefes ayarı: %s (kapali, azalt, guclu)" % nefes_mod)
    # Adım numaraları: nefes kapalıyken eskisiyle aynı ("1/4" ...)
    T = 4 if nefes_mod == "kapali" else 5
    no_master, no_yaz = (3, 4) if T == 4 else (4, 5)
    nefes_ozet = None
    stereo = args.stereo and info["channels"] >= 2
    uyarilar = []
    ai_kullanildi = False
    onizleme = None

    bilgi("\n== %s ==" % girdi.name + ("  [video: ses işlenip videoya geri konacak]" if video else ""))
    with tempfile.TemporaryDirectory(prefix="studio_") as tmp:
        wav = Path(tmp) / "girdi48.wav"
        bildir("coz", "1/%d Çözülüyor (48 kHz, %s)..." % (T, "stereo" if stereo else "mono"))
        calistir([ff, "-y", "-v", "error", "-i", str(girdi), "-vn", "-map", "0:a:0", "-ar", "48000",
                  "-ac", "2" if stereo else "1", "-c:a", "pcm_f32le", str(wav)])
        hedef_sure = sure(fp, wav)
        once = olc(ff, wav, args.lufs)
        iptal_kontrol()

        yontem = None
        temiz = None
        if not args.ai_yok:
            bildir("temizle", "2/%d Gürültü temizleniyor (DeepFilterNet3). Not: ilk çalıştırmada model/paket "
                              "indirmesi birkaç dakika sürebilir; sonraki çalıştırmalar hızlıdır." % T)
            try:
                temiz = ai_temizle(ff, wav, tmp, stereo, p)
                ai_kullanildi = True
                yontem = "DeepFilterNet3 (AI), %s%s" % (
                    "azaltma sınırı %d dB" % p["atten"] if p["atten"] < 100 else "sınırsız azaltma",
                    ", post-filter" if p["pf"] else "")
            except Iptal:
                raise
            except Hata as e:
                bilgi("   UYARI: DeepFilterNet kullanılamadı, ffmpeg yedeğine geçiliyor.\n   " +
                      str(e).replace("\n", "\n   "))
                uyarilar.append(dict(kod="dfn", mesaj="DeepFilterNet kullanılamadı, ffmpeg yedeğine geçildi.",
                                     ayrinti=str(e)))
                if ilerleme:
                    ilerleme("uyari", 2, "DeepFilterNet kullanılamadı, ffmpeg yedeğine geçiliyor.")
        else:
            bildir("temizle", "2/%d Gürültü temizleniyor (ffmpeg yedeği; --ai-yok)..." % T)
        if temiz is None:
            temiz = yedek_temizle(ff, wav, tmp, p)
            yontem = "ffmpeg yedeği (afftdn nr=%d + %s)" % (p["nr"], "anlmdn" if p["nlm"] else "anlmdn yok")
        iptal_kontrol()

        if nefes_mod != "kapali":
            # Kompresör ve loudnorm'dan ÖNCE: aksi halde kısılan nefesler geri yükseltilir.
            kanal = 2 if stereo else 1
            nefes_wav = None
            if not args.ai_yok:
                bildir("nefes", "3/5 Nefes ve ağız sesleri kısılıyor (%s; Silero VAD). Not: ilk çalıştırmada "
                                "konuşma algılayıcı paketleri indirilir." % NEFES_AD[nefes_mod])
                try:
                    nefes_wav, nefes_ozet = nefes_ai(ff, temiz, tmp, nefes_mod)
                except Iptal:
                    raise
                except Hata as e:
                    bilgi("   UYARI: Konuşma algılayıcı kullanılamadı, enerji tabanlı yedeğe geçiliyor.\n   " +
                          str(e).replace("\n", "\n   "))
                    uyarilar.append(dict(kod="nefes_ai", mesaj="Konuşma algılayıcı (Silero VAD) kullanılamadı, "
                                                              "nefes için enerji tabanlı yedeğe geçildi.",
                                         ayrinti=str(e)))
                    if ilerleme:
                        ilerleme("uyari", 3, "Konuşma algılayıcı kullanılamadı, enerji tabanlı yedeğe geçiliyor.")
            else:
                bildir("nefes", "3/5 Nefes ve ağız sesleri kısılıyor (%s; enerji tabanlı yedek; --ai-yok)..."
                       % NEFES_AD[nefes_mod])
            if nefes_wav is None:
                nefes_wav, nefes_ozet = nefes_yedek(ff, temiz, tmp, nefes_mod, kanal, hedef_sure)
            temiz = nefes_wav
            iptal_kontrol()

        bildir("master", "%d/%d Mastering (EQ, de-esser, kompresör, loudnorm %s LUFS)..." % (no_master, T, args.lufs))
        master = mastering(ff, temiz, tmp, p, args.lufs, hedef_sure)
        iptal_kontrol()

        bildir("yaz", "%d/%d Çıktı yazılıyor..." % (no_yaz, T))
        cikis.parent.mkdir(parents=True, exist_ok=True)
        gecici = cikis.with_name(".studio_tmp_" + cikis.name)
        try:
            if video:
                ext = cikis.suffix.lower()
                ak = ["-c:a", "libopus", "-b:a", "192k"] if ext == ".webm" else ["-c:a", "aac", "-b:a", "256k"]
                calistir([ff, "-y", "-v", "error", "-i", str(girdi), "-i", str(master), "-map", "0:v", "-map", "1:a",
                          "-c:v", "copy"] + ak + ["-ar", "48000", str(gecici)])
            else:
                calistir([ff, "-y", "-v", "error", "-i", str(master), "-ar", "48000"] + ses_kodek(cikis.suffix) +
                         [str(gecici)])
            os.replace(gecici, cikis)
        finally:
            if gecici.exists():
                gecici.unlink()
        sonra = olc(ff, cikis, args.lufs)
        d_son = sure(fp, cikis)
        if onizleme_dizini:
            od = Path(onizleme_dizini)
            od.mkdir(parents=True, exist_ok=True)
            uzun = hedef_sure > 20 * 60
            _onizleme_yaz(ff, wav, od / "once.wav", uzun)
            _onizleme_yaz(ff, master, od / "sonra.wav", uzun)
            onizleme = dict(once=str(od / "once.wav"), sonra=str(od / "sonra.wav"))

    bilgi("\nÖzet - %s" % girdi.name)
    bilgi("  Gürültü temizleme : %s" % yontem)
    if nefes_ozet is not None:
        yol_ad = ("%s (AI)" % nefes_ozet.get("vad") if nefes_ozet["yol"] == "ai"
                  else "enerji tabanlı yedek (VAD yok)")
        bilgi("  Nefes/ağız sesi   : %s, %s" % (NEFES_AD[nefes_mod], yol_ad))
        tr = nefes_ozet["turler"]
        bilgi("                      %d bölge kısıldı, toplam %.1f sn (en fazla %.0f dB): %d nefes, %d yutkunma, "
              "%d ağız sesi" % (nefes_ozet["sayi"], nefes_ozet["sure"], nefes_ozet["derinlik"], tr.get("nefes", 0),
                                tr.get("yutkunma", 0), tr.get("agiz", 0)))
        if nefes_ozet["yol"] == "ai":
            bilgi("                      konuşma içi %d tıkırtı onarıldı" % nefes_ozet["onarilan_tikirti"])
    bilgi("  Önce   : %6.1f LUFS   tepe (true peak) %6.1f dBTP" % (once["input_i"], once["input_tp"]))
    bilgi("  Sonra  : %6.1f LUFS   tepe (true peak) %6.1f dBTP   (hedef %s LUFS)" % (
        sonra["input_i"], sonra["input_tp"], args.lufs))
    bilgi("  Süre   : %.3f sn -> %.3f sn" % (hedef_sure, d_son))
    bilgi("  Çıktı  : %s" % cikis)
    return dict(
        girdi=str(girdi), cikis=str(cikis), video=video, kanal=2 if stereo else 1,
        motor="hizli", guc=args.guc, hedef_lufs=float(args.lufs), yontem=yontem, ai=ai_kullanildi,
        once=dict(lufs=once["input_i"], tp=once["input_tp"], lra=once["input_lra"]),
        sonra=dict(lufs=sonra["input_i"], tp=sonra["input_tp"], lra=sonra["input_lra"]),
        sure_once=hedef_sure, sure_sonra=d_son, uyarilar=uyarilar, onizleme=onizleme,
        nefes=(dict(nefes_ozet, mod=nefes_mod) if nefes_ozet is not None else dict(mod="kapali")),
    )


def _cikti_yaz(ff, girdi, master, cikis, video):
    """master (WAV) -> cikis; videoda görüntü kopyalanıp ses değiştirilir. Girdinin üstüne yazmaz."""
    cikis.parent.mkdir(parents=True, exist_ok=True)
    gecici = cikis.with_name(".studio_tmp_" + cikis.name)
    try:
        if video:
            ext = cikis.suffix.lower()
            ak = ["-c:a", "libopus", "-b:a", "192k"] if ext == ".webm" else ["-c:a", "aac", "-b:a", "256k"]
            calistir([ff, "-y", "-v", "error", "-i", str(girdi), "-i", str(master), "-map", "0:v", "-map", "1:a",
                      "-c:v", "copy"] + ak + ["-ar", "48000", str(gecici)])
        else:
            calistir([ff, "-y", "-v", "error", "-i", str(master), "-ar", "48000"] + ses_kodek(cikis.suffix) +
                     [str(gecici)])
        os.replace(gecici, cikis)
    finally:
        if gecici.exists():
            gecici.unlink()


def _isle_studyo(girdi, args, ff, fp, cikis, info, ilerleme, onizleme_dizini, yuzde):
    """Stüdyo motoru: Sidon -> konuşma kapısı -> LUFS + sınırlayıcı (motor_studyo.py, uv alt süreci)."""
    def bildir(asama, mesaj):
        if mesaj:
            bilgi(mesaj)
        if ilerleme:
            ilerleme(asama, ASAMALAR.index(asama) + 1, mesaj or "")

    video = info["has_video"]
    mod = getattr(args, "nefes", None) or "sil"
    if mod not in STUDYO_NEFES:
        raise Hata("Geçersiz nefes ayarı: %s (sil, azalt, kapali)" % mod)
    T = 4 if mod == "kapali" else 5
    no_yaz = T
    uyarilar = []
    if getattr(args, "stereo", False) and info["channels"] >= 2:
        m = "Stüdyo motoru yalnız mono üretir; çıktı tek kanallı (mono) olacak."
        bilgi("UYARI: " + m)
        uyarilar.append(dict(kod="stereo_mono", mesaj=m, ayrinti=""))
        if ilerleme:
            ilerleme("uyari", 1, m)
    onizleme = None

    bilgi("\n== %s ==" % girdi.name + ("  [video: ses işlenip videoya geri konacak]" if video else ""))
    with tempfile.TemporaryDirectory(prefix="studio_") as tmp:
        wav = Path(tmp) / "girdi48.wav"
        bildir("coz", "1/%d Çözülüyor (48 kHz, mono)..." % T)
        calistir([ff, "-y", "-v", "error", "-i", str(girdi), "-vn", "-map", "0:a:0", "-ar", "48000",
                  "-ac", "1", "-c:a", "pcm_f32le", str(wav)])
        hedef_sure = sure(fp, wav)
        once = olc(ff, wav, args.lufs)
        iptal_kontrol()

        bildir("temizle", "2/%d Ses Sidon ile yeniden kuruluyor. Not: ilk kullanımda yaklaşık 2 GB model ve paket "
                          "iner; kayıt uzunsa birkaç dakika sürer." % T)
        master = Path(tmp) / "master.wav"

        def yz(i, n):
            bilgi("   parça %d/%d (%%%d)" % (i, n, round(100.0 * i / max(1, n))))
            if yuzde:
                yuzde(i, n)

        def asama(a, mesaj):
            if a == "nefes":
                bildir("nefes", "3/5 Konuşma dışı sesler (nefes, yutkunma, ağız sesi) %s..." % (
                    "siliniyor" if mod == "sil" else "kısılıyor"))
            else:
                bildir("master", "%d/%d Ses yüksekliği ayarlanıyor (%s LUFS)..." % (T - 1, T, args.lufs))

        oz = studyo_calistir(ff, wav, master, mod, args.lufs, asama, yz)
        iptal_kontrol()

        bildir("yaz", "%d/%d Çıktı yazılıyor..." % (no_yaz, T))
        _cikti_yaz(ff, girdi, master, cikis, video)
        sonra = olc(ff, cikis, args.lufs)
        d_son = sure(fp, cikis)
        if onizleme_dizini:
            od = Path(onizleme_dizini)
            od.mkdir(parents=True, exist_ok=True)
            uzun = hedef_sure > 20 * 60
            _onizleme_yaz(ff, wav, od / "once.wav", uzun)
            _onizleme_yaz(ff, master, od / "sonra.wav", uzun)
            onizleme = dict(once=str(od / "once.wav"), sonra=str(od / "sonra.wav"))

    yontem = "Sidon v0.1 (üretken konuşma restorasyonu), konuşma kapısı"
    if mod == "kapali":
        nefes = dict(mod="kapali")
    else:
        bol = oz.get("bolgeler", [])
        ki = oz.get("kapi", {})
        nefes = dict(mod=mod, yol="kapi", vad="Silero VAD", sayi=len(bol), sure=round(sum(b - a for a, b in bol), 1),
                     derinlik=abs(STUDYO_NEFES[mod]), turler={}, onarilan_tikirti=0, bolgeler=bol,
                     konusma_sn=ki.get("konusma_sn"), cikarilan_sn=ki.get("cikarilan_sn"))
    bilgi("\nÖzet - %s" % girdi.name)
    bilgi("  Motor  : Stüdyo (Sidon v0.1 + konuşma kapısı)")
    bilgi("  Ara sesler: %s%s" % (STUDYO_NEFES_AD[mod], "" if mod == "kapali" else
                                 " (%.0f dB), %d bölge, toplam %.1f sn" % (STUDYO_NEFES[mod], nefes["sayi"], nefes["sure"])))
    bilgi("  Önce   : %6.1f LUFS   tepe (true peak) %6.1f dBTP" % (once["input_i"], once["input_tp"]))
    bilgi("  Sonra  : %6.1f LUFS   tepe (true peak) %6.1f dBTP   (hedef %s LUFS)" % (
        sonra["input_i"], sonra["input_tp"], args.lufs))
    bilgi("  Süre   : %.3f sn -> %.3f sn" % (hedef_sure, d_son))
    bilgi("  Çıktı  : %s" % cikis)
    return dict(
        girdi=str(girdi), cikis=str(cikis), video=video, kanal=1,
        motor="studyo", guc="", hedef_lufs=float(args.lufs), yontem=yontem, ai=True,
        once=dict(lufs=once["input_i"], tp=once["input_tp"], lra=once["input_lra"]),
        sonra=dict(lufs=sonra["input_i"], tp=sonra["input_tp"], lra=sonra["input_lra"]),
        sure_once=hedef_sure, sure_sonra=d_son, uyarilar=uyarilar, onizleme=onizleme, nefes=nefes,
        motor_ozet=dict(parca=oz.get("parca"), sidon_sn=oz.get("sidon_sn"), toplam_sn=oz.get("toplam_sn")),
    )


def _isle_dogal(girdi, args, ff, fp, cikis, info, ilerleme, onizleme_dizini, yuzde):
    """Doğal motor: kaynak sesi korunur -> (hava) üst bant Sidon'dan -> kapı -> LUFS (motor_dogal.py, uv alt süreci)."""
    def bildir(asama, mesaj):
        if mesaj:
            bilgi(mesaj)
        if ilerleme:
            ilerleme(asama, ASAMALAR.index(asama) + 1, mesaj or "")

    video = info["has_video"]
    mod = getattr(args, "nefes", None) or "sil"
    if mod not in STUDYO_NEFES:
        raise Hata("Geçersiz nefes ayarı: %s (sil, azalt, kapali)" % mod)
    hava = getattr(args, "hava", None) is not False
    onarim = getattr(args, "onarim", None) is not False
    T = 4 if mod == "kapali" else 5
    uyarilar = []
    if getattr(args, "stereo", False) and info["channels"] >= 2:
        m = "Doğal motor yalnız mono üretir; çıktı tek kanallı (mono) olacak."
        bilgi("UYARI: " + m)
        uyarilar.append(dict(kod="stereo_mono", mesaj=m, ayrinti=""))
        if ilerleme:
            ilerleme("uyari", 1, m)
    onizleme = None

    bilgi("\n== %s ==" % girdi.name + ("  [video: ses işlenip videoya geri konacak]" if video else ""))
    with tempfile.TemporaryDirectory(prefix="studio_") as tmp:
        wav = Path(tmp) / "girdi48.wav"
        bildir("coz", "1/%d Çözülüyor (48 kHz, mono)..." % T)
        calistir([ff, "-y", "-v", "error", "-i", str(girdi), "-vn", "-map", "0:a:0", "-ar", "48000",
                  "-ac", "1", "-c:a", "pcm_f32le", str(wav)])
        hedef_sure = sure(fp, wav)
        once = olc(ff, wav, args.lufs)
        iptal_kontrol()

        if hava:
            bildir("temizle", "2/%d Boş tizler Sidon ile tamamlanıyor; kendi sesin (kaynağın bandı) aynen kalır. Not: ilk "
                              "kullanımda yaklaşık 2 GB model ve paket iner." % T)
        else:
            bildir("temizle", "2/%d Kaynak hazırlanıyor (tizler tamamlanmıyor; Sidon kullanılmaz)..." % T)
        master = Path(tmp) / "master.wav"

        def yz(i, n):
            bilgi("   parça %d/%d (%%%d)" % (i, n, round(100.0 * i / max(1, n))))
            if yuzde:
                yuzde(i, n)

        def asama(a, mesaj):
            if a == "onarim":
                if hava:
                    bildir("temizle", "2/%d Boş tizler Sidon ile tamamlanıyor; robotikleşen kısa anlar da aranıp "
                                      "onarılıyor (kendi sesin aynen kalır)..." % T)
                else:
                    bildir("temizle", "2/%d Kaynakta robotikleşen kısa anlar aranıyor; bulunursa yalnız o anlar "
                                      "Sidon ile onarılır..." % T)
            elif a == "nefes":
                bildir("nefes", "3/5 Konuşma dışı sesler (nefes, yutkunma, ağız sesi) %s..." % (
                    "siliniyor" if mod == "sil" else "kısılıyor"))
            else:
                bildir("master", "%d/%d Ses yüksekliği ayarlanıyor (%s LUFS)..." % (T - 1, T, args.lufs))

        oz = studyo_calistir(ff, wav, master, mod, args.lufs, asama, yz, betik_ad=DOGAL_BETIK,
                             ek=(["--hava"] if hava else []) + (["--onarim"] if onarim else ["--onarim-yok"]),
                             hata=DogalHata, motor_ad="Doğal motor")
        iptal_kontrol()

        bildir("yaz", "%d/%d Çıktı yazılıyor..." % (T, T))
        _cikti_yaz(ff, girdi, master, cikis, video)
        sonra = olc(ff, cikis, args.lufs)
        d_son = sure(fp, cikis)
        if onizleme_dizini:
            od = Path(onizleme_dizini)
            od.mkdir(parents=True, exist_ok=True)
            uzun = hedef_sure > 20 * 60
            _onizleme_yaz(ff, wav, od / "once.wav", uzun)
            _onizleme_yaz(ff, master, od / "sonra.wav", uzun)
            onizleme = dict(once=str(od / "once.wav"), sonra=str(od / "sonra.wav"))

    eklendi = bool(oz.get("hava"))
    sinir = oz.get("bant_siniri_hz")
    on = oz.get("onarim") or {}
    onarilan = [list(b) for b in on.get("bolgeler", [])]
    if eklendi:
        g = oz.get("gecis_hz") or [0, 0]
        yontem = ("Kendi sesin korunur (Doğal), %d Hz üstü Sidon v0.1 ile tamamlandı (geçiş %d–%d Hz), konuşma kapısı"
                  % (g[1], g[0], g[1]))
    elif hava and sinir:
        yontem = "Kendi sesin korunur (Doğal), kaynak zaten tam bantlı (%d Hz); tiz eklenmedi, konuşma kapısı" % sinir
    else:
        yontem = "Kendi sesin korunur (Doğal), konuşma kapısı"
    if onarilan:
        yontem += ", %d robotik an Sidon ile onarıldı" % len(onarilan)
    if mod == "kapali":
        nefes = dict(mod="kapali")
    else:
        bol = oz.get("bolgeler", [])
        ki = oz.get("kapi", {})
        nefes = dict(mod=mod, yol="kapi", vad="Silero VAD", sayi=len(bol), sure=round(sum(b - a for a, b in bol), 1),
                     derinlik=abs(STUDYO_NEFES[mod]), turler={}, onarilan_tikirti=0, bolgeler=bol,
                     konusma_sn=ki.get("konusma_sn"), cikarilan_sn=ki.get("cikarilan_sn"))
    bilgi("\nÖzet - %s" % girdi.name)
    bilgi("  Motor  : Doğal (%s)" % ("tizler Sidon ile tamamlandı" if eklendi else
                                     "kaynak zaten tam bantlı, tiz eklenmedi" if hava else "Sidon yok"))
    if onarim:
        bilgi("  Onarım : %s" % ("%d robotik an onarıldı (%s)" % (len(onarilan), ", ".join(
            "%.2f-%.2f sn" % (a, b) for a, b in onarilan)) if onarilan else "robotik an bulunmadı"))
    else:
        bilgi("  Onarım : kapalı")
    bilgi("  Ara sesler: %s%s" % (STUDYO_NEFES_AD[mod], "" if mod == "kapali" else
                                 " (%.0f dB), %d bölge, toplam %.1f sn" % (STUDYO_NEFES[mod], nefes["sayi"], nefes["sure"])))
    bilgi("  Önce   : %6.1f LUFS   tepe (true peak) %6.1f dBTP" % (once["input_i"], once["input_tp"]))
    bilgi("  Sonra  : %6.1f LUFS   tepe (true peak) %6.1f dBTP   (hedef %s LUFS)" % (
        sonra["input_i"], sonra["input_tp"], args.lufs))
    bilgi("  Süre   : %.3f sn -> %.3f sn" % (hedef_sure, d_son))
    bilgi("  Çıktı  : %s" % cikis)
    return dict(
        girdi=str(girdi), cikis=str(cikis), video=video, kanal=1,
        motor="dogal", guc="", hedef_lufs=float(args.lufs), yontem=yontem, ai=True, hava=eklendi, hava_istendi=hava,
        onarim=dict(istendi=onarim, sayi=len(onarilan), bolgeler=onarilan),
        once=dict(lufs=once["input_i"], tp=once["input_tp"], lra=once["input_lra"]),
        sonra=dict(lufs=sonra["input_i"], tp=sonra["input_tp"], lra=sonra["input_lra"]),
        sure_once=hedef_sure, sure_sonra=d_son, uyarilar=uyarilar, onizleme=onizleme, nefes=nefes,
        motor_ozet=dict(parca=oz.get("parca"), sidon_sn=oz.get("sidon_sn"), toplam_sn=oz.get("toplam_sn"),
                        bant_siniri_hz=sinir, gecis_hz=oz.get("gecis_hz"), gecikme_ornek=oz.get("gecikme_ornek")),
    )


def main():
    ap = argparse.ArgumentParser(
        prog="studio.py",
        description="Konuşma kaydını (ses ya da videonun sesi) stüdyo kalitesine getirir: gürültü temizler, "
                    "sesi güçlendirir ve pürüzsüzleştirir.",
        epilog="Örnek: python3 studio.py kayit.mp3 --guc guclu --lufs -16")
    ap.add_argument("girdiler", nargs="+", metavar="girdi", help="ses ya da video dosyası (birden çok verilebilir)")
    ap.add_argument("-o", "--cikti", help="çıktı dosyası (wav/flac/mp3/m4a/...; tek girdi için) ya da dizin")
    ap.add_argument("--motor", choices=list(MOTORLAR), default="studyo",
                    help="studyo (varsayılan): Sidon ile yeniden kurma + konuşma kapısı, en temiz sonuç (10 dk kayıt "
                         "~6 dk; ilk kullanımda ~2 GB iner; tını değişebilir) | hizli: DeepFilterNet3 + mastering, hafif "
                         "temizlik | dogal: kendi sesin aynen kalır, aralar konuşma kapısıyla temizlenir")
    hv = ap.add_mutually_exclusive_group()
    hv.add_argument("--hava", dest="hava", action="store_true", default=None,
                    help="[dogal motor] kaynağın boş tizlerini (bant sınırının üstü) Sidon ile tamamla (varsayılan)")
    hv.add_argument("--hava-yok", dest="hava", action="store_false",
                    help="[dogal motor] tizleri tamamlama; Sidon yüklenmez, saniyeler sürer")
    on = ap.add_mutually_exclusive_group()
    on.add_argument("--onarim", dest="onarim", action="store_true", default=None,
                    help="[dogal motor] kaynakta robotikleşen kısa anları bul ve onar (varsayılan)")
    on.add_argument("--onarim-yok", dest="onarim", action="store_false",
                    help="[dogal motor] robotik an onarımı yapma")
    ap.add_argument("--guc", choices=list(PRESETS), default="orta",
                    help="[hizli motor] işleme gücü: hafif | orta (varsayılan) | guclu")
    ap.add_argument("--lufs", type=float, default=-16.0, help="hedef entegre ses yüksekliği (varsayılan -16)")
    ap.add_argument("--nefes", choices=sorted(set(NEFES_MODLAR) | set(STUDYO_NEFES)), default=None,
                    help="nefes, yutkunma ve ağız sesleri. studyo/dogal: sil (varsayılan, -45 dB) | azalt (-25 dB) | kapali. "
                         "hizli: kapali | azalt (varsayılan, ~12 dB) | guclu (~22 dB). Konuşmaya dokunulmaz.")
    ap.add_argument("--ai-yok", action="store_true",
                    help="[hizli motor] yapay zekâ kullanma: gürültüde ffmpeg yedeği, nefeste enerji tabanlı yedek")
    ap.add_argument("--stereo", action="store_true",
                    help="kanalları koru (varsayılan: mono'ya indir; stüdyo motoru her zaman mono üretir)")
    args = ap.parse_args()
    if args.motor in ("studyo", "dogal") and args.nefes in NEFES_MODLAR and args.nefes not in STUDYO_NEFES:
        ap.error("%s motorunda --nefes: sil | azalt | kapali (guclu yalnız hizli motorda)" % (
            "stüdyo" if args.motor == "studyo" else "doğal"))
    if args.hava is not None and args.motor != "dogal":
        ap.error("--hava / --hava-yok yalnız doğal motorda (--motor dogal) geçerli")
    if args.onarim is not None and args.motor != "dogal":
        ap.error("--onarim / --onarim-yok yalnız doğal motorda (--motor dogal) geçerli")
    if args.motor == "hizli" and args.nefes == "sil":
        ap.error("hizli motorda --nefes: kapali | azalt | guclu (sil yalnız stüdyo motorunda)")

    try:
        ff, fp = ffmpeg_bul()
    except Hata as e:
        print("HATA: %s" % e, file=sys.stderr)
        return 2
    if args.cikti and len(args.girdiler) > 1 and not (os.path.isdir(args.cikti) or args.cikti.endswith("/")):
        print("HATA: Birden çok girdi için -o bir dizin olmalı.", file=sys.stderr)
        return 2
    hata = 0
    for g in args.girdiler:
        try:
            isle(g, args, ff, fp, args.cikti)
        except Hata as e:
            print("HATA (%s): %s" % (g, e), file=sys.stderr)
            if isinstance(e, StudyoHata):
                print("İpucu: aynı dosyayı hızlı motorla deneyebilirsiniz: --motor hizli", file=sys.stderr)
            hata += 1
        except KeyboardInterrupt:
            print("\nİptal edildi.", file=sys.stderr)
            return 130
    return 1 if hata else 0


if __name__ == "__main__":
    sys.exit(main())
