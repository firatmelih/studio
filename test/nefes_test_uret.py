#!/usr/bin/env python3
"""Nefes/ağız sesi bastırma testi için sentetik kayıt üretir.

Çalıştırma:  uv run --python 3.11 --with numpy==1.26.4 --with scipy==1.13.1 python test/nefes_test_uret.py <cikis_dizini>
Çıktılar: karisim.wav (test girdisi), konusma.wav (yalnız TTS), referans.json (olayların zaman damgaları).

Sınır: TTS (say -v Yelda) nefes almaz; nefes, yutkunma ve tıkırtılar şekillendirilmiş gürültü/darbe
olarak sentetik eklenir. Gerçek nefes konuşmaya daha çok benzer (VAD'ı daha sık kandırır).
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile

SR = 48000
rng = np.random.default_rng(20261121)

CUMLELER = [
    "Bu kayıt sessiz bir odada alındı.",
    "sessiz",
    "Rüzgâr çok hafif esiyordu.",
    "hafif",
    "O şahıs kitap okuyordu.",
    "şahıs",
    "kitap",
    "Saçını taradı ve sustu.",
    "saç",
    "Fısıltıyla konuşan çocuk, sesini hiç yükseltmedi.",
    "Hafta sonu sahilde kitap okuduk.",
]


def tts(metin, tmp):
    aiff = os.path.join(tmp, "t.aiff")
    raw = os.path.join(tmp, "t.f32")
    subprocess.run(["say", "-v", "Yelda", "-o", aiff, metin], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", aiff, "-ar", str(SR), "-ac", "1", "-f", "f32le", raw],
                   check=True)
    x = np.fromfile(raw, dtype=np.float32).astype(np.float64)
    # baştaki/sondaki sessizliği kırp (doğal sönümü koru: tepe -65 dB eşiği, 15 ms pay)
    env = np.abs(x)
    esik = env.max() * 10 ** (-65 / 20)
    idx = np.where(env > esik)[0]
    a = max(0, idx[0] - int(0.015 * SR))
    b = min(len(x), idx[-1] + int(0.015 * SR))
    return x[a:b]


def aktif_bolgeler(x, esik_db=-50, bosluk=0.06):
    """Temiz TTS'te etkin (kelime) bölgeleri: 5 ms çerçeve, utterance tepesine göre eşik."""
    h = int(0.005 * SR)
    n = len(x) // h
    e = np.sqrt(np.mean(x[:n * h].reshape(n, h) ** 2, axis=1) + 1e-20)
    db = 20 * np.log10(e)
    on = db > (db.max() + esik_db)
    bol = []
    i = 0
    while i < n:
        if on[i]:
            j = i
            while j < n and on[j]:
                j += 1
            bol.append([i * h, j * h])
            i = j
        else:
            i += 1
    # kısa boşlukları birleştir
    out = []
    for b in bol:
        if out and b[0] - out[-1][1] < bosluk * SR:
            out[-1][1] = b[1]
        else:
            out.append(b)
    return out


def sekillendir(w, H):
    X = np.fft.rfft(w)
    return np.fft.irfft(X * H, n=len(w))


def nefes(sure_s, tur="iceri"):
    n = int(sure_s * SR)
    w = rng.standard_normal(n)
    f = np.fft.rfftfreq(n, 1 / SR)
    H = (f / 350) ** 2 / (1 + (f / 350) ** 2)                 # alçak frekansı kes
    H = H / np.sqrt(1 + (f / 2800) ** 4)                       # 2.8 kHz üstü düşüş
    H = H * (1 + 1.6 * np.exp(-((f - 1150) / 380) ** 2) + 0.9 * np.exp(-((f - 2400) / 650) ** 2))
    if tur == "disari":
        H = H * (1 + 0.8 * np.exp(-((f - 700) / 300) ** 2))
    y = sekillendir(w, H)
    t = np.linspace(0, 1, n)
    tepe = 0.38 if tur == "iceri" else 0.25
    env = np.where(t < tepe, np.sin(np.pi / 2 * t / tepe) ** 2, np.cos(np.pi / 2 * (t - tepe) / (1 - tepe)) ** 1.6)
    # türbülans: yavaş genlik dalgalanması
    mod = 1 + 0.25 * np.interp(np.arange(n), np.linspace(0, n, 12), rng.standard_normal(12))
    return y * env * np.clip(mod, 0.4, 1.6)


def yutkunma(sure_s):
    n = int(sure_s * SR)
    w = rng.standard_normal(n)
    f = np.fft.rfftfreq(n, 1 / SR)
    H = 1 / np.sqrt(1 + (f / 650) ** 4) * (f / 80) / np.sqrt(1 + (f / 80) ** 2)
    y = sekillendir(w, H)
    t = np.arange(n) / SR
    env = np.sin(np.pi * np.arange(n) / n) ** 1.5
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * env * 0.6
    for t0, fr in ((0.2 * sure_s, 190.0), (0.6 * sure_s, 260.0)):   # "gulk" tonları
        tt = t - t0
        y += np.where(tt >= 0, np.sin(2 * np.pi * fr * tt) * np.exp(-np.maximum(tt, 0) / 0.025), 0) * 1.2
    # dil/yutak tıkırtısı (başta, 2 ms)
    k = int(0.002 * SR)
    y[:k] += rng.standard_normal(k) * np.exp(-np.arange(k) / (k / 4)) * 1.5
    return y


def tikirti(ms):
    k = max(8, int(ms / 1000 * SR))
    w = rng.standard_normal(k + 1)
    d = np.diff(w)                                              # yüksek frekansa yatık
    env = np.exp(-np.arange(k) / (k / 3.0))
    env[:3] *= np.array([0.4, 0.8, 1.0])
    y = d * env
    return y / np.max(np.abs(y))


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-20)


def main():
    cikis = sys.argv[1]
    os.makedirs(cikis, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sesler = [tts(c, tmp) for c in CUMLELER]
    # ortak ölçek: etkin konuşma RMS -> -20 dBFS
    akt = np.concatenate([np.concatenate([s[a:b] for a, b in aktif_bolgeler(s)]) for s in sesler])
    olcek = 10 ** ((-20 - rms_db(akt)) / 20)
    sesler = [s * olcek for s in sesler]
    konusma_rms = -20.0
    tepe_konusma = max(np.max(np.abs(s)) for s in sesler)

    bosluklar = [1.30, 1.25, 1.40, 1.50, 1.30, 1.35, 1.55, 1.45, 1.40, 1.30]
    bas, son = 1.0, 1.0
    toplam = bas + sum(len(s) / SR for s in sesler) + sum(bosluklar) + son
    N = int(toplam * SR) + SR
    konusma = np.zeros(N)
    olaylar_iz = np.zeros(N)
    utt = []
    t = int(bas * SR)
    for i, s in enumerate(sesler):
        konusma[t:t + len(s)] += s
        kel = [[(t + a) / SR, (t + b) / SR] for a, b in aktif_bolgeler(s)]
        utt.append(dict(metin=CUMLELER[i], bas=t / SR, son=(t + len(s)) / SR, etkin=kel,
                        ilk=kel[0][0], sonuncu=kel[-1][1]))
        t += len(s)
        if i < len(bosluklar):
            t += int(bosluklar[i] * SR)
    N = t + int(son * SR)
    konusma = konusma[:N]
    olaylar_iz = olaylar_iz[:N]

    olaylar = []

    def ekle(tur, sinyal, bas_s, seviye_db, bitisik=None, tepe=None):
        a = int(round(bas_s * SR))
        if tepe is not None:
            y = sinyal / np.max(np.abs(sinyal)) * tepe
        else:
            # olayın etkin kısmının RMS'i (tepeye göre -20 dB üstü örnekler) hedef seviyeye
            env = np.abs(sinyal)
            m = env > env.max() * 0.1
            y = sinyal * 10 ** ((seviye_db - rms_db(sinyal[m])) / 20)
        olaylar_iz[a:a + len(y)] += y
        olaylar.append(dict(tur=tur, bas=a / SR, son=(a + len(y)) / SR, seviye_db=seviye_db,
                            bitisik=bitisik, tepe=float(np.max(np.abs(y)))))

    def bosluk(i):  # i. utterance'tan sonraki boşluk: (önceki kelime sonu, sonraki kelime başı)
        return utt[i]["sonuncu"], utt[i + 1]["ilk"]

    R = konusma_rms
    # g0: tek başına iç çekiş, -18 dB
    a, b = bosluk(0); ekle("nefes", nefes(0.45), (a + b) / 2 - 0.225, R - 18)
    # g1: sonraki kelimeye bitişik iç çekiş (10 ms önce biter), -20 dB
    a, b = bosluk(1); ekle("nefes", nefes(0.35), b - 0.010 - 0.35, R - 20, bitisik="sonraki")
    # g2: yutkunma + 3 ms tıkırtı
    a, b = bosluk(2); ekle("yutkunma", yutkunma(0.18), a + 0.35, R - 24)
    ekle("tikirti", tikirti(3), a + 0.85, None, tepe=0.12 * tepe_konusma)
    # g3: yüksek nefes -15 dB
    a, b = bosluk(3); ekle("nefes", nefes(0.55), (a + b) / 2 - 0.275, R - 15)
    # g4: kelimeden hemen sonra dışarı nefes (30 ms sonra başlar) + 2 tıkırtı
    a, b = bosluk(4); ekle("nefes", nefes(0.30, "disari"), a + 0.030, R - 22, bitisik="onceki")
    ekle("tikirti", tikirti(1.5), a + 0.60, None, tepe=0.08 * tepe_konusma)
    ekle("tikirti", tikirti(4), a + 0.90, None, tepe=0.15 * tepe_konusma)
    # g5: bitişik iç çekiş (40 ms önce biter)
    a, b = bosluk(5); ekle("nefes", nefes(0.40), b - 0.040 - 0.40, R - 18, bitisik="sonraki")
    # g6: yutkunma + ardından nefes
    a, b = bosluk(6); ekle("yutkunma", yutkunma(0.15), a + 0.25, R - 22)
    ekle("nefes", nefes(0.38), a + 0.62, R - 20)
    # g7: sessiz nefes -25 dB
    a, b = bosluk(7); ekle("nefes", nefes(0.60), (a + b) / 2 - 0.30, R - 25)
    # g8: dudak şapırtısı (2 tıkırtı) + bitişik nefes (20 ms önce biter)
    a, b = bosluk(8); ekle("tikirti", tikirti(1), a + 0.30, None, tepe=0.10 * tepe_konusma)
    ekle("tikirti", tikirti(2), a + 0.33, None, tepe=0.07 * tepe_konusma)
    ekle("nefes", nefes(0.30), b - 0.020 - 0.30, R - 19, bitisik="sonraki")
    # g9: yutkunma -24 dB
    a, b = bosluk(9); ekle("yutkunma", yutkunma(0.20), (a + b) / 2 - 0.10, R - 24)

    # konuşma içi tıkırtılar (cümlelerin etkin bölgelerinde, ilk/son 100 ms dışında)
    ic = []
    for ui in (0, 2, 4, 7, 9, 9, 10):
        u = utt[ui]
        bol = [w for w in u["etkin"] if w[1] - w[0] > 0.3]
        w = bol[rng.integers(len(bol))]
        pos = rng.uniform(w[0] + 0.1, w[1] - 0.1)
        ms = float(rng.choice([1, 2, 3, 5]))
        y = tikirti(ms) * rng.uniform(0.12, 0.30) * tepe_konusma
        p = int(pos * SR)
        olaylar_iz[p:p + len(y)] += y
        ic.append(dict(tur="tikirti_ic", bas=p / SR, son=(p + len(y)) / SR, ms=ms, tepe=float(np.max(np.abs(y)))))

    # oda gürültüsü: pembe gürültü -58 dBFS
    w = rng.standard_normal(N)
    f = np.fft.rfftfreq(N, 1 / SR)
    H = 1 / np.sqrt(np.maximum(f, 20))
    oda = np.fft.irfft(np.fft.rfft(w) * H, n=N)
    oda *= 10 ** ((-58 - rms_db(oda)) / 20)

    karisim = konusma + olaylar_iz + oda
    tp = np.max(np.abs(karisim))
    print("süre %.2f sn, tepe %.3f, konuşma RMS %.1f dBFS" % (N / SR, tp, konusma_rms))
    wavfile.write(os.path.join(cikis, "karisim.wav"), SR, karisim.astype(np.float32))
    wavfile.write(os.path.join(cikis, "konusma.wav"), SR, konusma.astype(np.float32))
    wavfile.write(os.path.join(cikis, "olaylar.wav"), SR, olaylar_iz.astype(np.float32))
    ref = dict(sr=SR, sure=N / SR, konusma_rms=konusma_rms, utterance=utt, olaylar=olaylar, ic_tikirti=ic)
    with open(os.path.join(cikis, "referans.json"), "w") as fh:
        json.dump(ref, fh, ensure_ascii=False, indent=1)
    for o in olaylar:
        print("  %-9s %6.3f-%6.3f  %s %s" % (o["tur"], o["bas"], o["son"],
                                            "%5.1f dB" % o["seviye_db"] if o["seviye_db"] else "tepe %.3f" % o["tepe"],
                                            o["bitisik"] or ""))
    for o in ic:
        print("  ic-tik   %6.3f  %.0f ms tepe %.3f" % (o["bas"], o["ms"], o["tepe"]))


if __name__ == "__main__":
    main()
