# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "torch==2.8.0",
#   "torchaudio==2.8.0",
#   "transformers==4.57.1",
#   "huggingface-hub==0.36.2",
#   "silero-vad==6.2.3",
#   "onnxruntime==1.32.0",
#   "numpy==2.4.6",
#   "scipy==1.17.1",
#   "soundfile==0.14.0",
#   "librosa==0.11.0",
#   "pyloudnorm==0.2.0",
# ]
# ///
"""motor_dogal.py - "Doğal" motor: konuşanın kendi sesini (kaynağın kendi bandını) aynen korur.

    uv run motor_dogal.py "girdi.m4a" "cikti.wav" [--kapi -45 | --kapi-yok] [--lufs -16] [--hava] [--parca 10]
                          [--onarim | --onarim-yok]

Bağımlılık listesi motor_studyo.py ile birebir aynıdır (uv aynı ortamı yeniden kullanır); Sidon, parçalama,
birleştirme ve son seviye adımları motor_studyo.py'den alınır.
studio.py stdout'taki satırları izler:
    ASAMA onarim | sidon | kapi | son   aşama başladı (onarim yalnız --onarim ile, sidon yalnız --hava ile)
    ILERLEME <biten>/<toplam>     Sidon parça ilerlemesi (yalnız --hava)
    SONUC {json}                  bitişte özet

Zincir:
  1. ffmpeg ile 48 kHz mono çözme; tek kazançla tepe 0.9. Kaynağa başka işlem yok (gerçek kayıtlarda sabit
     gürültü tabanı zaten ~-78 dBFS; rahatsız eden aralardaki nefes/ağız sesleri ve onları kapı temizliyor).
  2. (--hava) Kaynağın bant sınırı uzun süreli spektrumdan bulunur (konuşma bandının 20 dB altına düştüğü yer).
     Sınır < 14 kHz ise Sidon çalışır ve YALNIZ sınırın üstü Sidon'dan alınır:
       - Sidon fazı kaynaktan bağımsızdır (dalga korelasyonu ~0.2), bu yüzden hizalama 1-4 kHz bant zarflarının
         çapraz korelasyonuyla yapılır; gecikme parça başına ölçülür, medyanı uygulanır (Sidon ~372 örnek geç verir).
       - Geçiş süzgeci: doğrusal fazlı, sıfır gecikmeli, GÜÇ-tümleyen (alçak^2 + yüksek^2 = 1) FIR çifti,
         geçiş bölgesi [sınır-650 Hz, sınır-150 Hz]. İki sinyal faz-uyumsuz toplandığı için güçler toplanır;
         genlik-tümleyen bir süzgeç (Linkwitz-Riley) geçişte ~3 dB çukur bırakırdı. Geçişin altında çıktı = kaynak.
       - Üst bant kazancı: Sidon'un 2-5 kHz konuşma enerjisi kaynağınkine eşitlenir, sonra UST_BANT_DB eklenir.
     Sınır >= 14 kHz ise (kaynak zaten tam bantlı) Sidon çalışmaz; çıktı --hava olmadan aynıdır.
  3. Konuşma kapısı (kapi.py) KAYNAK üzerinden karar verir, kazanç melez sinyale uygulanır (konuşanın gerçek
     ses kuyruklarını Sidon'un kırptığı yerlerde de korumak için). Kapanış KAPI_SALIM (30 ms; Stüdyo 60 ms).
  4. --lufs hedefi + -1.5 dBTP yumuşak tepe sınırlayıcı (motor_studyo.sonlandir).
  0. (--onarim, varsayılan) Kaynaktaki kısa robotik anlar (titreyen ötümsüz sürtünmeliler; onarim.py) aranır. Bulunursa
     yalnız o anların 1,2 kHz üstü Sidon'un aynı anıyla değişir (tını/seviye kaynağa eşit), sonra zincir aynen sürer.
     --hava ile Sidon zaten tüm kayıtta çalışır; yoksa yalnız olayların çevresindeki kısa pencerelerde (±2 sn) çalışır.
     Olay yoksa çıktı --onarim-yok ile birebir aynıdır.
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BURASI)
import motor_studyo as ms  # noqa: E402

SR = ms.SR
HAVA_ESIK_HZ = 14000.0     # bant sınırı bunun üstündeyse kaynak tam bantlı sayılır
GECIS_ALT, GECIS_UST = 650.0, 150.0   # geçiş bölgesi: [sınır - GECIS_ALT, sınır - GECIS_UST]
UST_BANT_DB = 0.0          # üst bant ek kazancı: 0 = Stüdyo ile aynı denge (ticari referansa 0.6 dB yakın)
VARSAYILAN_GECIKME = 372   # Sidon gecikmesi (örnek); ölçülemezse
KAPI_SALIM = 0.03          # kapı kapanış süresi (sn). Stüdyo'da 0.06; kaynakta nefesler Sidon'la zaten kısılmadığı için
                           # sözcük sonuna yapışık nefesler daha hızlı kapanış ister (Rec 13: duyulur olay 17 -> 14)


def bant_siniri(x):
    """Kaynağın üst bant sınırı (Hz): uzun süreli spektrumun, 3-6 kHz medyanının 20 dB altına inip
    (1 kHz boyunca, kutuların %90'ında) orada kaldığı ilk frekans (> 4 kHz). Yoksa Nyquist."""
    import scipy.signal as ss
    # yalnız sesli çerçeveler: en yüksek enerjili %50 (sessizlik/taban gürültüsü spektrumu bozmasın)
    h = 4096
    n = len(x) // h
    if n < 4:
        return SR / 2
    E = (x[: n * h].reshape(n, h) ** 2).mean(1)
    sec = np.where(E >= np.percentile(E, 50))[0]
    xs = x[: n * h].reshape(n, h)[sec].ravel()
    f, P = ss.welch(xs, SR, nperseg=4096)
    L = 10 * np.log10(P + 1e-20)
    ref = np.median(L[(f >= 3000) & (f <= 6000)])
    alt = L < ref - 20
    df = f[1] - f[0]
    k = int(1000 / df)
    for i in np.where(f > 4000)[0]:
        if i + k >= len(f):
            break
        if alt[i] and alt[i: i + k].mean() >= 0.9:
            return float(f[i])
    return SR / 2


def zarf_gecikme(a, b, bant=(1000, 4000), maks_ms=30, h=24):
    """b'nin a'ya göre gecikmesi (örnek, + = b geç) ve zarf korelasyonu."""
    import scipy.signal as ss
    sos = ss.butter(4, bant, "bandpass", fs=SR, output="sos")

    def zarf(v):
        y = ss.sosfiltfilt(sos, v)
        n = len(y) // h
        e = np.sqrt((y[: n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
        e = np.log(e + 1e-6)
        return e - e.mean()
    ea, eb = zarf(a), zarf(b)
    m = int(maks_ms * SR / 1000 / h)
    L = len(ea)
    c = np.array([np.dot(ea[max(0, -k): L - max(0, k)], eb[max(0, k): L - max(0, -k)]) for k in range(-m, m + 1)])
    i = int(np.argmax(c))
    d = 0.0
    if 0 < i < len(c) - 1:
        d = 0.5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1] + 1e-12)
    return (i - m + d) * h, float(c[i] / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-12))


def gecis_suzgecleri(f_lo, f_hi, ntap=1023):
    """Doğrusal fazlı güç-tümleyen alçak/yüksek geçiren FIR (tek uzunluk; 'same' evrişimle sıfır gecikme)."""
    import scipy.signal as ss
    nyq = SR / 2
    f = np.linspace(0, nyq, 2049)
    u = np.clip((f - f_lo) / (f_hi - f_lo), 0, 1)
    alc = np.cos(0.5 * np.pi * u)
    yuk = np.sin(0.5 * np.pi * u)
    w = ss.windows.kaiser(ntap, 8.0)
    hl = ss.firwin2(ntap, f / nyq, alc, window=None) * w
    hh = ss.firwin2(ntap, f / nyq, yuk, window=None, antisymmetric=False) * w
    return hl, hh


def bant_enerji(v, lo, hi, maske=None):
    """Bant enerjisi (Welch güç yoğunluğu toplamı; Butterworth eteğinden sızıntı olmasın)."""
    import scipy.signal as ss
    if maske is not None:
        v = v[: len(maske)][maske]
    f, P = ss.welch(v, SR, nperseg=4096)
    return float(P[(f >= lo) & (f < hi)].sum() + 1e-20)


def konusma_ornek_maskesi(x, esik_db=-30):
    """Kabaca konuşma örnekleri: 10 ms çerçeve enerjisi en yüksek %95'lik değerin esik_db altından büyük."""
    h = 480
    n = len(x) // h
    e = 10 * np.log10((x[: n * h].reshape(n, h) ** 2).mean(1) + 1e-14)
    m = e >= np.percentile(e, 95) + esik_db
    return np.repeat(m, h), n * h


def melez(x, y, sinir, kes=None, log=print):
    """x: ölçekli kaynak, y: aynı ölçekte Sidon çıktısı (aynı uzunluk). Dönüş: (melez, bilgi)."""
    import scipy.signal as ss
    # 1) gecikme: parça başına zarf korelasyonu, medyan
    sinirlar = list(zip(kes, kes[1:])) if kes else [(0, len(x) / SR)]
    gl = []
    for a, b in sinirlar:
        i0, i1 = int(a * SR), int(b * SR)
        if i1 - i0 < SR:
            continue
        g, k = zarf_gecikme(x[i0:i1], y[i0:i1])
        if k > 0.5:
            gl.append(g)
    gec = int(round(np.median(gl))) if gl else VARSAYILAN_GECIKME
    sap = float(np.std(gl)) if len(gl) > 1 else 0.0
    if gec > 0:
        y = np.concatenate([y[gec:], np.zeros(gec, y.dtype)])
    elif gec < 0:
        y = np.concatenate([np.zeros(-gec, y.dtype), y[:gec]])
    # 2) üst bant kazancı: 2-5 kHz konuşma enerjisi eşitlenir
    m, n = konusma_ornek_maskesi(x)
    g = np.sqrt(bant_enerji(x[:n], 2000, 5000, m) / bant_enerji(y[:n], 2000, 5000, m))
    g *= 10 ** (UST_BANT_DB / 20)
    # 3) güç-tümleyen geçiş
    f_lo, f_hi = sinir - GECIS_ALT, sinir - GECIS_UST
    hl, hh = gecis_suzgecleri(f_lo, f_hi)
    z = ss.oaconvolve(x, hl, mode="same") + g * ss.oaconvolve(y, hh, mode="same")
    bilgi = dict(gecikme_ornek=gec, gecikme_sapma=round(sap, 1), ust_bant_kazanc_db=round(20 * np.log10(g), 2),
                 gecis_hz=[round(f_lo), round(f_hi)])
    log("melez: gecikme %d örnek (parça sapması %.1f), üst bant kazancı %.1f dB, geçiş %d-%d Hz" % (
        gec, sap, 20 * np.log10(g), f_lo, f_hi))
    return z.astype(np.float32), bilgi


def sidon_gecir(x, parca, log=print):
    """motor_studyo ile aynı parçalama + Sidon; ILERLEME satırları yazar. Dönüş: (y, kes)."""
    import librosa
    x16 = librosa.resample(x, orig_sr=SR, target_sr=16000)
    kes = ms.kesim_noktalari(len(x) / SR, ms.vad_bolutleri(x16), parca)
    del x16
    log("parça sayısı %d (en uzun %.1f sn)" % (len(kes) - 1, max(np.diff(kes))))
    model = ms.Sidon()
    t1 = time.time()
    print("ILERLEME 0/%d" % (len(kes) - 1), flush=True)
    sinir = [(int(a * SR), int(b * SR)) for a, b in zip(kes, kes[1:])]
    L = int(0.02 * SR)
    ys = []
    for i, (a, b) in enumerate(sinir):
        a0, b0 = max(0, a - L), min(len(x), b + L)
        ys.append(model(x[a0:b0]))
        log("  parça %d/%d tamam (%.0f sn)" % (i + 1, len(sinir), time.time() - t1))
        print("ILERLEME %d/%d" % (i + 1, len(sinir)), flush=True)
    y = ms.birlestir(ys, sinir, len(x))
    del model, ys
    gc.collect()
    return y, kes


def hizali_parca(x, y, i0, i1, y0=0):
    """y (Sidon; y[0] = x[y0]) içinden x[i0:i1] ile hizalı parça. Gecikme olay çevresinde (±1 sn) zarfla ölçülür."""
    a, b = max(y0, i0 - SR), min(y0 + len(y), i1 + SR)
    g, k = zarf_gecikme(x[a:b], y[a - y0: b - y0])
    g = int(round(g)) if k > 0.5 else VARSAYILAN_GECIKME
    s = y[max(0, i0 + g - y0): max(0, i1 + g - y0)]
    return np.pad(s, (0, (i1 - i0) - len(s)))


def kisa_sidon(x, olaylar, log=print):
    """Sidon yalnız olayların çevresindeki kısa pencerelerde (onarim.BAGLAM). Dönüş: [(baş örnek, y)]."""
    import onarim
    model = ms.Sidon()
    out = []
    for a, b in onarim.pencereler(olaylar, len(x)):
        out.append((a, model(x[a:b])))
    log("onarım: Sidon %d kısa pencerede (toplam %.1f sn) çalıştı" % (len(out), sum(len(y) for _, y in out) / SR))
    del model
    gc.collect()
    return out


def isle(girdi, cikti, kapi_db=-45.0, lufs=-16.0, parca=10.0, kapi_kapali=False, hava=False, onarim_ac=True, log=print):
    import kapi
    import onarim
    t0 = time.time()
    x = ms.coz(girdi)
    sure = len(x) / SR
    x = (0.9 * x / (np.abs(x).max() + 1e-9)).astype(np.float32)
    ozet = dict(sure=sure, hava_istendi=bool(hava), hava=False, bant_siniri_hz=None, parca=0, sidon_sn=0.0,
                onarim=dict(istendi=bool(onarim_ac), bolgeler=[], sidon_sn=0.0))
    olaylar = []
    if onarim_ac:
        print("ASAMA onarim", flush=True)
        olaylar = onarim.olaylari_bul(x, log=log)
        ozet["onarim"]["bolgeler"] = [[o["bas"], o["bit"]] for o in olaylar]
        log("onarım: %d robotik an bulundu%s" % (len(olaylar), "".join(" %.2f-%.2f" % (o["bas"], o["bit"]) for o in olaylar)))
    z = x
    xo = x                      # onarılmış kaynak (olay yoksa x'in kendisi: çıktı bugünküyle aynı)
    y = None
    if hava:
        sinir = bant_siniri(x)
        ozet["bant_siniri_hz"] = round(sinir)
        if sinir < HAVA_ESIK_HZ:
            print("ASAMA sidon", flush=True)
            t1 = time.time()
            y, kes = sidon_gecir(x, parca, log)
            ozet["sidon_sn"] = time.time() - t1
            ozet["parca"] = len(kes) - 1
            if olaylar:
                xo = onarim.onar(x, olaylar, lambda i0, i1: hizali_parca(x, y, i0, i1), sinir)
            z, b = melez(xo, y, sinir, kes, log)
            del y
            gc.collect()
            ozet.update(b, hava=True)
        else:
            log("kaynak zaten tam bantlı (sınır %.0f Hz); üst bant eklenmedi" % sinir)
    if olaylar and xo is x and not ozet["hava"]:
        t1 = time.time()
        parcalar = kisa_sidon(x, olaylar, log)

        def sp(i0, i1):
            for a, yy in parcalar:
                if a <= i0 and i1 <= a + len(yy):
                    return hizali_parca(x, yy, i0, i1, a)
            raise RuntimeError("onarım penceresi bulunamadı")
        xo = onarim.onar(x, olaylar, sp, ozet["bant_siniri_hz"] or bant_siniri(x))
        z = xo
        del parcalar
        ozet["onarim"]["sidon_sn"] = round(time.time() - t1, 1)
    bilgi = {}
    bolgeler = []
    if not kapi_kapali:
        print("ASAMA kapi", flush=True)
        maske, bilgi = kapi.maske_hesapla(x)          # karar kaynaktan
        g = kapi.kazanc(maske, len(z), kapi_db, salim=KAPI_SALIM)
        z = (z * g).astype(np.float32)
        bolgeler = ms.sustur_bolgeleri(maske)
    print("ASAMA son", flush=True)
    z = ms.sonlandir(z, lufs)
    sf.write(cikti, z, SR, subtype="PCM_24")
    ozet.update(kapi=bilgi, kapi_db=None if kapi_kapali else kapi_db, bolgeler=bolgeler, toplam_sn=time.time() - t0)
    log("bitti: %.1f sn ses, toplam %.0f sn" % (sure, time.time() - t0))
    print("SONUC " + json.dumps(ozet), flush=True)
    return ozet


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi")
    ap.add_argument("cikti")
    ap.add_argument("--kapi", type=float, default=-45.0, help="konuşma dışı kazanç (dB)")
    ap.add_argument("--kapi-yok", action="store_true")
    ap.add_argument("--lufs", type=float, default=-16.0)
    ap.add_argument("--hava", action="store_true", help="kaynağın boş üst bandını Sidon'dan tamamla")
    ap.add_argument("--parca", type=float, default=10.0, help="Sidon parça üst sınırı (sn)")
    on = ap.add_mutually_exclusive_group()
    on.add_argument("--onarim", dest="onarim", action="store_true", default=True,
                    help="kaynaktaki kısa robotik anları onar (varsayılan)")
    on.add_argument("--onarim-yok", dest="onarim", action="store_false", help="onarım yapma")
    a = ap.parse_args()
    ms.ana_surec_izle()
    isle(a.girdi, a.cikti, a.kapi, a.lufs, a.parca, a.kapi_yok, a.hava, a.onarim)
