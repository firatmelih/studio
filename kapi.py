"""kapi.py - konuşma dışı her şeyi (nefes, yutkunma, ağız sesi, kalıntı gürültü) sessizliğe indiren kapı.

Mantık (10 ms çerçeve):
  1. Silero VAD olasılığı + seslilik (NCCF) + bant enerjileri.
  2. Konuşma maskesi = VAD >= esik bölütleri; her bölütün başındaki ve sonundaki SESSİZ (sessiz harf değil,
     ses telleri titreşmeyen) kısım nefes gibi davranıyorsa (uzun, tize yatık değil) maskeden çıkarılır.
     Kelime başı/sonu ünsüzleri korumak için ilk/son sesli çerçevenin önünde ON_PAY, arkasında ARKA_PAY
     ve tize yatık (s, ş, z, ç) çerçeveler maske içinde kalır.
  3. Maske dışı: kazanç TABAN_DB'ye (varsayılan -45 dB) iner; açılış ATAK, kapanış SALIM ms rampalarla.
"""
import numpy as np

HOP = 480          # 10 ms @ 48 kHz
SR = 48000


def ozellik(x, blok=2000):
    """10 ms çerçeve özellikleri; bellek için BLOK çerçevelik parçalar hâlinde (sonuç parçasız ile aynı)."""
    import librosa
    x = np.asarray(x, dtype=np.float64)
    n = len(x) // HOP
    w = 960
    pad = np.pad(x, (w // 2, w))
    f = np.fft.rfftfreq(w, 1 / SR)
    han = np.hanning(w)
    bantlar = [(60, 20000), (80, 900), (900, 3500), (3500, 12000)]
    maskeler = [(f >= lo) & (f < hi) for lo, hi in bantlar]
    out = np.zeros((4, n))
    x16 = librosa.resample(x, orig_sr=SR, target_sr=16000)
    h, ww = 160, 640
    lmin, lmax = 40, 229
    p16 = np.pad(x16, (ww // 2, ww))
    p16 = np.concatenate([p16[:1], p16[1:] - 0.97 * p16[:-1]])     # ön vurgu
    lags = np.arange(lmin, lmax + 1)
    voi = np.zeros(n)
    for s in range(0, n, blok):
        e = min(n, s + blok)
        k = e - s
        idx = np.arange(s, e)[:, None] * HOP + np.arange(w)[None, :]
        P = np.abs(np.fft.rfft(pad[idx] * han, axis=1)) ** 2
        for i, mk in enumerate(maskeler):
            out[i, s:e] = 10 * np.log10(P[:, mk].sum(1) + 1e-12)
        # seslilik: 16 kHz, 40 ms NCCF, 70-400 Hz
        idx = np.arange(s, e)[:, None] * h + np.arange(ww)[None, :]
        G = p16[idx]
        G = G - G.mean(1, keepdims=True)
        X = np.fft.rfft(G, n=2048, axis=1)
        r = np.fft.irfft(np.abs(X) ** 2, n=2048, axis=1)[:, :lmax + 1]
        c = np.cumsum(G ** 2, axis=1)
        tot = c[:, -1:]
        e1 = c[:, ww - 1 - lags]
        e2 = tot - np.concatenate([np.zeros((k, 1)), c], axis=1)[:, lags]
        v = (r[:, lmin:lmax + 1] / np.sqrt(e1 * e2 + 1e-12)).max(1)
        v[tot[:, 0] < 1e-9] = 0
        voi[s:e] = v
    from scipy.ndimage import median_filter
    voi = median_filter(voi, 5)            # 5 çerçevelik medyan
    E, Elo, Emid, Ehi = out
    return E, Elo, Emid, Ehi, voi, x16


def vad_olasilik(x16, n):
    import torch
    from silero_vad import load_silero_vad
    m = load_silero_vad()
    m.reset_states()
    k = len(x16) // 512
    p = np.zeros(max(1, k))
    with torch.no_grad():
        for i in range(k):
            p[i] = float(m(torch.from_numpy(x16[i * 512:(i + 1) * 512].astype(np.float32)), 16000))
    t = (np.arange(n) * 0.01 + 0.005) / 0.032
    return p[np.clip(t.astype(int), 0, len(p) - 1)]


def bolut(m):
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


TIZ_MAKS = 35   # çerçeve (350 ms)
NEFES_ON_PAY = 3   # çerçeve (30 ms): nefese bitişik kelime başında bırakılan pay


def maske_hesapla(x, esik=0.5, on_pay=0.10, arka_pay=0.12, nefes_min=0.15):
    E, Elo, Emid, Ehi, voi, x16 = ozellik(x)
    n = len(E)
    vad = vad_olasilik(x16, n)
    vad = vad[:n]
    Ls = np.percentile(E[vad >= esik], 60) if (vad >= esik).sum() > 50 else np.percentile(E, 90)
    sesli = ((voi >= 0.6) & (E >= Ls - 30)) | ((vad >= esik) & (E >= Ls - 10))
    # tek çerçevelik boşlukları kapat
    sesli = np.convolve(sesli.astype(float), np.ones(3), "same") >= 2 if n > 3 else sesli
    tiz = (Ehi - Emid >= 0) & (E >= Ls - 35)                  # s ş z ç benzeri
    maske = np.zeros(n, bool)
    cikarilan = 0.0
    on, arka = int(on_pay * 100), int(arka_pay * 100)
    for a, b in bolut(vad >= esik):
        a = max(0, a - 3)
        b = min(n, b + 3)
        sv = np.where(sesli[a:b])[0]
        if len(sv) == 0:
            # hiç sesli çerçeve yok: yalnız güçlü tiz içerik varsa (tek başına "s" vb.) koru
            if tiz[a:b].sum() >= 5 and E[a:b].max() >= Ls - 15:
                maske[a:b] = True
            else:
                cikarilan += (b - a) * 0.01
            continue
        i0, i1 = a + sv[0], a + sv[-1] + 1
        # ön/arka pay VAD sınırına bağlı değil (VAD kelime sonu ünsüzlerini erken bırakabiliyor)
        bas = max(0, i0 - on)
        # nefes koşusu: konuşma başlangıcından geriye, sesli olmayan + tize yatık olmayan + duyulur çerçeveler.
        # 150 ms'den uzunsa bu bir nefestir (patlamalı ünsüz/h bundan kısadır): ön pay NEFES_ON_PAY'e iner.
        j = i0 - 1
        while j >= 0 and not sesli[j] and not tiz[j] and vad[j] < esik and E[j] >= Ls - 50:
            j -= 1
        if (i0 - 1 - j) >= 15:
            bas = max(bas, i0 - NEFES_ON_PAY)
        son = min(n, i1 + arka)
        # tize yatık (s ş z ç) çerçeveler kesintisiz sürüyorsa en çok TIZ_MAKS kadar uzat (1 çerçevelik boşluğa izin)
        j, bosluk = bas - 1, 0
        while j >= 0 and bas - j <= TIZ_MAKS:
            if tiz[j]:
                bas, bosluk = j, 0
            else:
                bosluk += 1
                if bosluk > 1:
                    break
            j -= 1
        j, bosluk = son, 0
        while j < n and j - son <= TIZ_MAKS:
            if tiz[j]:
                son, bosluk = j + 1, 0
            else:
                bosluk += 1
                if bosluk > 1:
                    break
            j += 1
        a, b = min(a, bas), max(b, son)
        # nefes_min'den kısa kırpıntıları bırakma (gereksiz kesme olmasın)
        if (bas - a) * 0.01 < nefes_min:
            bas = a
        if (b - son) * 0.01 < nefes_min:
            son = b
        cikarilan += ((bas - a) + (b - son)) * 0.01
        maske[bas:son] = True
    # çok kısa konuşma araları (kelime arası < 120 ms) doldur
    for (a1, b1), (a2, b2) in zip(bolut(maske), bolut(maske)[1:]):
        if a2 - b1 < 12:
            maske[b1:a2] = True
    return maske, dict(Ls=float(Ls), vad_sn=float((vad >= esik).sum() * 0.01), cikarilan_sn=round(cikarilan, 2),
                       konusma_sn=float(maske.sum() * 0.01))


def kazanc(maske, n_ornek, taban_db=-45.0, atak=0.015, salim=0.06):
    """Çerçeve maskesinden örnek düzeyinde yumuşak kazanç."""
    g_fr = np.where(maske, 0.0, taban_db)
    # açılış konuşmadan ÖNCE başlasın: maskeyi atak kadar öne genişlet (rampa konuşmanın içine girmesin)
    t = np.arange(n_ornek) / SR
    fr_t = np.arange(len(maske)) * 0.01
    g = np.interp(t, fr_t, g_fr)
    lin = 10 ** (g / 20)
    # tek kutuplu asimetrik yumuşatma (ileri + geri): açılış hızlı, kapanış yavaş
    from scipy.signal import lfilter
    a_at = np.exp(-1 / (atak * SR))
    a_sa = np.exp(-1 / (salim * SR))
    # geri yönde hızlı açılış (konuşma başlamadan önce açılsın), ileri yönde yavaş kapanış
    ileri = lfilter([1 - a_sa], [1, -a_sa], lin)
    geri = lfilter([1 - a_at], [1, -a_at], lin[::-1])[::-1]
    return np.maximum(np.maximum(ileri, geri), lin * 0 + 10 ** (taban_db / 20))


def uygula(x, taban_db=-45.0, **kw):
    maske, bilgi = maske_hesapla(x, **kw)
    g = kazanc(maske, len(x), taban_db)
    return (x * g).astype(np.float32), maske, bilgi


if __name__ == "__main__":
    import sys, soundfile as sf, os, json
    taban = float(os.environ.get("TABAN", "-45"))
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for f in sys.argv[2:]:
        x, sr = sf.read(f)
        assert sr == SR
        y, m, b = uygula(x, taban)
        sf.write(os.path.join(out, os.path.basename(f)), y, SR, subtype="FLOAT")
        print(os.path.basename(f), json.dumps(b))
