"""onarim.py - kaynaktaki kısa "robotik" anların (titreyen ötümsüz sürtünmeliler) algılanması ve onarımı.

Doğal motor (motor_dogal.py) kullanır. Yalnız numpy/scipy; Sidon çağıran taraftan verilir.

İmza (Rec 13, 1,47-1,59 sn, "düşünün"deki /ş/; iPad ses ayırma işleminin izi olduğu düşünülüyor):
  ötümsüz sürtünmelinin 3-7,4 kHz gürültü zarfı 20-80 Hz'de çırpınıyor ve kısa kopmalar içeriyor ("titrek"),
  gürültü tayfı tepeli ("metalik"), altında aperiyodik alçak frekans artığı kalıyor.
Algılama (olay = >= 80 ms ardışık sürtünmeli çerçeve; ölçüler olayın uçlardan 20 ms kırpılmış ortasında):
  zstd  : 0,5 ms çözünürlüklü zarfın 20 ms yerel ortalamadan sapması (dB, std). Rec 13 ötümsüz sürtünmeli medyanı 3,3;
          işaretli an 4,74; ikinci en yüksek 4,04.
  cukur : zarfın yerel medyanın 8 dB altına indiği ayrık çukur sayısı / 100 ms (işaretli an 8,8; ötekiler <= 6,6).
  per   : 80-700 Hz periyodikliği (ötümlü z/v/j'de zarf F0 ile doğal olarak titrer; bunlar dışarıda kalır).
  Eşikler temkinli: yanlış alarm temiz /s/'yi değiştirir.
Onarım: olay içinde 1,2 kHz üstü, Sidon'un aynı anı (olayın kendi tayfına geniş bantlarda eşitlenmiş: seviye ve kaba tını
  kaynağın; dar tepeler taşınmaz)
  ile değişir; 700 Hz altı ESIK_ALT_DB kısılır; uçlarda RAMPA'lık geçiş sürtünmelinin içinde kalır (gürültü-gürültü,
  dalga biçimi ilişkisizliği duyulmaz). Ünlülere ve geri kalan her şeye dokunulmaz.
"""
import numpy as np
import scipy.signal as ss

SR = 48000
EN_KISA = 0.08        # sn
ESIK_ZSTD = 4.4       # dB
ESIK_CUKUR = 7.0      # / 100 ms
ESIK_PER = 0.7
ALT_DB = -8.0
RAMPA = 0.010         # sn
BAGLAM = 2.0          # Sidon kısa pencere bağlamı (sn, olayın iki yanında)


def _cerceveler(x):
    """10 ms çerçevelerde (1024 nokta) 80-7400 ve 4000-7400 Hz enerjileri."""
    H, N = 480, 1024
    n = len(x) // H
    xp = np.pad(x.astype(np.float32), (N // 2, N // 2))
    fr = np.fft.rfftfreq(N, 1 / SR)
    w = np.hanning(N).astype(np.float32)
    sel_t = (fr >= 80) & (fr < 7400)
    sel_h = (fr >= 4000) & (fr < 7400)
    tot = np.zeros(n)
    hi = np.zeros(n)
    for i in range(0, n, 4000):
        j = min(n, i + 4000)
        idx = np.arange(i, j)[:, None] * H + np.arange(N)[None, :]
        P = np.abs(np.fft.rfft(xp[idx] * w, axis=1)) ** 2
        tot[i:j] = P[:, sel_t].sum(1)
        hi[i:j] = P[:, sel_h].sum(1)
    return tot + 1e-14, hi + 1e-14


def _surtunmeli_olaylar(tot, hi):
    lvl = 10 * np.log10(tot)
    m = (hi / tot >= 0.35) & (lvl > np.percentile(lvl, 95) - 45)
    m2 = m.copy()
    m2[1:-1] |= m[:-2] & m[2:]
    out, i, n = [], 0, len(m2)
    while i < n:
        if m2[i]:
            j = i
            while j < n and m2[j]:
                j += 1
            if (j - i) * 0.01 >= EN_KISA - 1e-9:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _periyodiklik(x, i, j):
    """olay çerçevelerinde 80-700 Hz NCCF (60-400 Hz gecikme) ortalaması."""
    H, W = 480, 960
    a, b = i * H, j * H + 2000
    y = ss.sosfiltfilt(ss.butter(6, (80, 700), "bandpass", fs=SR, output="sos"), x[max(0, a - 4800): b + 4800])
    y = y[a - max(0, a - 4800):]
    v = []
    for t in range(j - i):
        s = y[t * H: t * H + W]
        if len(s) < W:
            break
        ns = np.linalg.norm(s) + 1e-12
        best = 0.0
        for T in range(120, 800, 2):
            u = y[t * H + T: t * H + T + W]
            if len(u) < W:
                break
            best = max(best, float(np.dot(s, u) / (ns * (np.linalg.norm(u) + 1e-12))))
        v.append(best)
    return float(np.mean(v)) if v else 1.0


def _titreme(x, i, j):
    """(zstd, cukur/100ms): olayın 20 ms kırpılmış ortasında 3-7,4 kHz zarfı."""
    from scipy.ndimage import median_filter
    a, b = i * 480 - 4800, j * 480 + 4800
    a0 = max(0, a)
    y = ss.sosfiltfilt(ss.butter(6, (3000, 7400), "bandpass", fs=SR, output="sos"), x[a0: b])
    e = np.sqrt(np.convolve(y ** 2, np.hanning(48) / 24, "same"))[::24]
    d0 = 20 * np.log10(e + 1e-9)
    o = (i * 480 - a0) // 24
    p, q = o + 40, o + (j - i) * 20 - 40      # ±20 ms kırp (0,5 ms adım)
    if q - p < 60 or p - 40 < 0 or q + 40 > len(d0):
        return 0.0, 0.0
    d = d0[p - 40: q + 40]
    r = d - np.convolve(d, np.ones(41) / 41, "same")
    z = float(np.std(r[40:-40]))
    c = (d < median_filter(d, 41) - 8)[40:-40]
    n = int(np.sum(c[1:] & ~c[:-1]) + c[0])
    return z, n / ((q - p) / 2000) * 0.1


def olaylari_bul(x, log=None):
    """x: 48 kHz mono. Dönüş: [dict(bas, bit, zstd, cukur, per)] (sn) - eşikleri geçen olaylar."""
    tot, hi = _cerceveler(x)
    sonuc = []
    for i, j in _surtunmeli_olaylar(tot, hi):
        z, c = _titreme(x, i, j)
        if z < ESIK_ZSTD or c < ESIK_CUKUR:
            continue
        p = _periyodiklik(x, i, j)
        if log:
            log("  aday olay %.2f-%.2f sn: titreme %.2f dB, çukur %.1f/100 ms, alt bant periyodikliği %.2f%s" % (
                i * 0.01, j * 0.01, z, c, p, "" if p < ESIK_PER else " (ötümlü, atlandı)"))
        if p >= ESIK_PER:
            continue
        sonuc.append(dict(bas=round(i * 0.01, 2), bit=round(j * 0.01, 2), zstd=round(z, 2), cukur=round(c, 1), per=round(p, 2)))
    return sonuc


def _genis_bant_eq(Px, Py, f, ust):
    """Kaynak/Sidon enerji oranı geniş bantlarda (1,2 kHz - ust); bant merkezleri arasında log-frekansta doğrusal,
    dar tepeler taşınmaz (kaynağın tepeli "metalik" tayfı geri gelmesin). ust üstü kapanır (hava zaten ayrı eklenir)."""
    kenar = [1200, 2500, 4000, 5500, ust]
    mer, kaz = [], []
    for lo, hi in zip(kenar, kenar[1:]):
        if hi <= lo:
            continue
        s = (f >= lo) & (f < hi)
        mer.append(np.sqrt(lo * hi))
        kaz.append(np.clip(10 * np.log10(Px[s].sum() / (Py[s].sum() + 1e-20) + 1e-20), -15, 15))
    r = np.interp(np.log(np.maximum(f, 1)), np.log(mer), kaz)
    ust_kes = np.clip((ust - f) / 300, 0, 1)
    return 10 ** (r / 20) * ust_kes


def onar(x, olaylar, sidon_parca, ust=7400.0):
    """x: 48 kHz mono (değiştirilmez). sidon_parca(i0, i1) -> x[i0:i1] ile hizalı Sidon örnekleri.
    ust: kaynağın bant sınırı (Hz). Dönüş: onarılmış kopya (olay yoksa x'in kendisi)."""
    if not olaylar:
        return x
    ust = float(min(ust, 20000.0))
    out = x.copy()
    pay = 0.04
    for o in olaylar:
        a, b = o["bas"], o["bit"]
        i0, i1 = max(0, int((a - pay) * SR)), min(len(x), int((b + pay) * SR))
        seg = x[i0:i1].astype(np.float64)
        sy = np.asarray(sidon_parca(i0, i1), dtype=np.float64)
        j0, j1 = int(a * SR) - i0, int(b * SR) - i0
        f, Px = ss.welch(seg[j0:j1], SR, nperseg=1024)
        _, Py = ss.welch(sy[j0:j1], SR, nperseg=1024)
        hp = np.clip((f - 1000) / 400, 0, 1)
        eq = ss.firwin2(511, f / (SR / 2), _genis_bant_eq(Px, Py, f, ust) * hp, window=("kaiser", 8.0))
        lp = ss.firwin2(511, f / (SR / 2), np.sqrt(np.clip(1 - hp ** 2, 0, 1)), window=("kaiser", 8.0))
        yh = ss.oaconvolve(sy, eq, mode="same")
        xl = ss.oaconvolve(seg, lp, mode="same")
        t = (np.arange(i0, i1)) / SR
        w = np.clip(np.minimum((t - a) / RAMPA + 0.5, (b - t) / RAMPA + 0.5), 0, 1)
        w = 0.5 - 0.5 * np.cos(np.pi * w)
        out[i0:i1] = ((1 - w) * seg + w * (10 ** (ALT_DB / 20) * xl + yh)).astype(out.dtype)
    return out


def pencereler(olaylar, n):
    """Sidon'un çalışacağı kısa pencereler (örnek): olay ± BAGLAM sn; çakışanlar birleşir."""
    p = []
    for o in olaylar:
        a, b = max(0, int((o["bas"] - BAGLAM) * SR)), min(n, int((o["bit"] + BAGLAM) * SR))
        if p and a <= p[-1][1]:
            p[-1][1] = max(p[-1][1], b)
        else:
            p.append([a, b])
    return p
