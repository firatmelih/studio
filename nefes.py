#!/usr/bin/env python3
"""nefes.py - nefes, yutkunma ve ağız sesi bastırma (silmez, kısar).

İki yol vardır; karar mantığı (konuşmayı koruma, olay bulma, kazanç zarfı) ikisinde ortaktır ve
yalnız standart kütüphane kullanır:

* AI yolu: uv ortamında numpy + Silero VAD. studio.py alt süreç olarak çağırır:
      uv run ... python nefes.py --girdi temiz.wav --vad16 vad16.wav --cikti cikis.wav --mod azalt --rapor r.json
  Ek olarak konuşma içindeki kısa tıkırtıları temkinli biçimde onarır (LPC artığı + LSAR aradeğerleme).
* Yedek yol: yalnız standart kütüphane + ffmpeg. studio.py modül olarak içe aktarır: yedek_isle(...).
  Konuşma algılama enerji/bant oranıyla yapılır; korumalar daha geniştir; tıkırtı onarımı yapılmaz.

Neden bu tasarım: Asıl risk konuşmayı (kelime başı/sonu, s ş f h ç t k) kırpmaktır. Bu yüzden
"konuşma olmayanı bul" değil "konuşmayı geniş koru, kalan aralarda oda tonunun üstüne çıkan olayları
kıs" yaklaşımı kullanılır: konuşma çekirdeği (VAD + seslilik) ön/arka bekleme payıyla genişletilir,
sürekli ünsüz benzeri çerçevelerle uzatılır ve kısa aralar doldurulur. Kalan aralardaki olaylara
olay başına sabit bir kazanç uygulanır; kazanç hiçbir zaman olayı oda tonunun altına itmez (aralar
"delik" gibi duyulmaz) ve geçişler yükseltilmiş kosinüs rampalarıyla yumuşaktır.
"""
import json
import math
import os
import struct
import sys
from array import array

HOP = 0.010            # çerçeve adımı (sn)
SR = 48000

MODLAR = {
    # derinlik: olay başına en fazla kısma (dB); rampa: geçiş süresi (sn)
    # tik_*: konuşma içi tıkırtı onarımı (yalnız AI yolu)
    "azalt": dict(derinlik=12.0, rampa=0.040, tik_esik=9.0, tik_maks_ms=5.0, tik_yalitim_db=11.0, tik_tepe=2.5),
    "guclu": dict(derinlik=22.0, rampa=0.035, tik_esik=8.0, tik_maks_ms=6.0, tik_yalitim_db=10.0, tik_tepe=2.3),
}

# Konuşma koruması (sn). uzatma: çekirdeğin ünsüz benzeri çerçevelerle en fazla uzayabileceği süre;
# on/arka: uzatılmış çekirdeğin önüne/arkasına eklenen dokunulmaz pay; bosluk: bundan kısa konuşma
# araları hiç işlenmez (kelime arası duraklar, patlamalı ünsüz kapanmaları); yakin: VAD'ın konuşma
# demesi için en yakın sesli çerçevenin uzaklığı.
KORUMA = {
    "ai": dict(on=0.12, arka=0.12, uzatma=0.35, bosluk=0.22, yakin=0.15),
    "yedek": dict(on=0.15, arka=0.25, uzatma=0.35, bosluk=0.25),
}

ADLAR = {"nefes": "nefes", "yutkunma": "yutkunma", "agiz": "ağız sesi"}

VAD_ADI = "Silero VAD 5.1.2"
# Sabitlenmiş uv ortamı (DeepFilterNet ile aynı torch sürümü; tekerlekler uv önbelleğinden paylaşılır).
AI_PY = "3.11"
AI_WITH = ["torch==2.0.1", "torchaudio==2.0.2", "numpy==1.26.4", "silero-vad==5.1.2", "onnxruntime==1.32.0"]


# ============================================================ ortak karar mantığı (yalnız stdlib)

def _yuzdelik(degerler, q):
    s = sorted(degerler)
    if not s:
        return -120.0
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def taban_hesapla(E, blok=2000, adim=500, q=0.05):
    """Oda tonu (gürültü tabanı) tahmini: 20 sn'lik kayan pencerelerde %5'lik dilim, aradeğerli."""
    n = len(E)
    if n == 0:
        return []
    merk, deg = [], []
    s = 0
    while True:
        a, b = max(0, s - blok // 2), min(n, s + blok // 2)
        merk.append(s)
        deg.append(max(-110.0, _yuzdelik(E[a:b], q)))
        if s >= n - 1:
            break
        s = min(n - 1, s + adim)
    out = [0.0] * n
    j = 0
    for i in range(n):
        while j + 1 < len(merk) and merk[j + 1] <= i:
            j += 1
        if j + 1 < len(merk):
            m0, m1 = merk[j], merk[j + 1]
            t = (i - m0) / float(m1 - m0)
            out[i] = deg[j] * (1 - t) + deg[j + 1] * t
        else:
            out[i] = deg[j]
    return out


def _genislet(maske, on, arka):
    """maske[j] doğruysa [j-on, j+arka] aralığını doğru yap."""
    n = len(maske)
    out = [False] * n
    son = -10 ** 9
    for i in range(n):            # arka bekleme (kelime sonundan sonra)
        if maske[i]:
            son = i
        if i - son <= arka:
            out[i] = True
    sonraki = 10 ** 9
    for i in range(n - 1, -1, -1):  # ön bekleme (kelime başından önce)
        if maske[i]:
            sonraki = i
        if sonraki - i <= on:
            out[i] = True
    return out


def _bolutler(maske):
    """Doğru olan ardışık çerçeve aralıkları: [(a, b), ...] (b hariç)."""
    out, i, n = [], 0, len(maske)
    while i < n:
        if maske[i]:
            j = i
            while j < n and maske[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _medyan5(v):
    n = len(v)
    out = [0.0] * n
    for i in range(n):
        w = sorted(v[max(0, i - 2):i + 3])
        out[i] = w[len(w) // 2]
    return out


def karar(oz, mod, yol):
    """Çerçeve özelliklerinden bastırılacak bölgeleri bulur.

    oz: dict(E, Elo, Emid, Ehi: dB listeleri (10 ms), vad, voi: 0..1 listeleri ya da None)
    Dönüş: dict(bolgeler=[dict(t0, t1, t2, t3, kazanc_db, tur, bas, son)], istatistik=..., koruma=...)
      t0..t3: rampa başı, tam kısma başı, tam kısma sonu, rampa sonu (sn).
    """
    m = MODLAR[mod]
    k = KORUMA[yol]
    E, Elo, Emid, Ehi = oz["E"], oz["Elo"], oz["Emid"], oz["Ehi"]
    vad, voi = oz.get("vad"), oz.get("voi")
    n = len(E)
    ist = dict(cerceve=n, atlanan=dict(uzun=0, yuksek=0, sesli=0, zayif=0))
    if n < 10:
        return dict(bolgeler=[], istatistik=ist, koruma=[])
    N = taban_hesapla(E)
    if voi is not None:
        voi = _medyan5(voi)       # tek çerçevelik gürültü tepelerini bastır

    # 1) konuşma çekirdeği
    if yol == "ai":
        vad_cer = [vad[i] >= 0.5 for i in range(n)]
        ses0 = [E[i] for i in range(n) if vad_cer[i]]
        Ls0 = _yuzdelik(ses0, 0.5) if len(ses0) >= 20 else _yuzdelik(E, 0.9)
        sesli = [voi[i] >= 0.6 and E[i] >= N[i] + 15 for i in range(n)]
        # VAD konuşma dediği yerde, yakında (±yakin) sesli bir çerçeve ya da ünsüz benzeri spektrum ister.
        # Böylece VAD'ın kelimeye yapışık nefesi "konuşma" sayması sınırlanır; fısıltı korunmaz (sınırlama).
        yakin = int(round(k["yakin"] / HOP))
        yakin_sesli = _genislet(sesli, yakin, yakin)
        cekirdek = [(vad_cer[i] and (yakin_sesli[i] or Ehi[i] - Emid[i] >= 0)) or
                    (sesli[i] and E[i] >= Ls0 - 20) for i in range(n)]
        # VAD histerezisi: çekirdeğe bitişik vad >= 0.3 çerçeveleri de (yine sesliye yakınsa) ekle
        for a, b in _bolutler(cekirdek):
            i = a - 1
            while i >= 0 and not cekirdek[i] and vad[i] >= 0.3 and yakin_sesli[i]:
                cekirdek[i] = True
                i -= 1
            i = b
            while i < n and not cekirdek[i] and vad[i] >= 0.3 and yakin_sesli[i]:
                cekirdek[i] = True
                i += 1
    else:
        ust = _yuzdelik(E, 0.95)
        # VAD yok: yalnız belirgin sesli çerçeveler (alçak bant orta banttan güçlü; nefeste bu oran negatif).
        # Ünsüzler aşağıdaki uzatma, bekleme payları ve ara doldurma ile korunur.
        cekirdek = [(Elo[i] >= N[i] + 12) and (E[i] >= ust - 25) and (Elo[i] - Emid[i] >= 3) for i in range(n)]
    ses = [E[i] for i in range(n) if cekirdek[i]]
    if len(ses) < 20:
        ist["not"] = "konuşma bulunamadı; işlem yapılmadı"
        return dict(bolgeler=[], istatistik=ist, koruma=[])
    Ls = _yuzdelik(ses, 0.5)
    ist["konusma_db"] = round(Ls, 1)
    ist["taban_db"] = round(_yuzdelik(N, 0.5), 1)

    # 2) ünsüz benzeri çerçevelerle uzatma (kelime başı/sonundaki s ş f ç h t k): VAD bunları geç
    #    yakalayabilir (testte sibilant başlangıçlarında 120-140 ms gecikme ölçüldü). Enerji tabanın
    #    belirgin üstünde ve spektrum nefese göre tize yatık (nefeste 3.5 kHz üstü belirgin düşer).
    def unsuz(i):
        return E[i] >= N[i] + 8 and Ehi[i] - Emid[i] >= -4
    uz = int(round(k["uzatma"] / HOP))
    for a, b in _bolutler(cekirdek):
        i = b
        while i < n and i - b < uz and not cekirdek[i] and unsuz(i):
            cekirdek[i] = True
            i += 1
        i = a - 1
        while i >= 0 and a - 1 - i < uz and not cekirdek[i] and unsuz(i):
            cekirdek[i] = True
            i -= 1

    # 3) koruma: ön/arka bekleme (uzatılmış çekirdeğin dışına güvenlik payı)
    on, arka = int(round(k["on"] / HOP)), int(round(k["arka"] / HOP))
    koru = _genislet(cekirdek, on, arka)

    # 4) kısa konuşma aralarını doldur
    bos = int(round(k["bosluk"] / HOP))
    bol = _bolutler(koru)
    for (a1, b1), (a2, b2) in zip(bol, bol[1:]):
        if a2 - b1 < bos:
            for i in range(b1, a2):
                koru[i] = True

    # 5) aralardaki olaylar: oda tonunun belirgin üstüne çıkan çerçeveler (histerezisli). Konuşmanın
    #    55 dB altındaki her şey zaten duyulmaz; oda tonunun kendi dalgalanmalarına (+8 dB altı) dokunulmaz.
    bas_esik = [max(N[i] + 8, Ls - 55) for i in range(n)]
    dev_esik = [max(N[i] + 3, Ls - 60) for i in range(n)]
    olay = [False] * n
    icinde = False
    for i in range(n):
        if koru[i]:
            icinde = False
            continue
        if not icinde and E[i] >= bas_esik[i]:
            icinde = True
        elif icinde and E[i] < dev_esik[i]:
            icinde = False
        olay[i] = icinde
    olaylar = _bolutler(olay)
    # yakın olayları birleştir (aradaki çerçeveler korumasızsa)
    birles = []
    for a, b in olaylar:
        if birles and a - birles[-1][1] <= 8 and not any(koru[birles[-1][1]:a]):
            birles[-1] = (birles[-1][0], b)
        else:
            birles.append((a, b))

    R = max(1, int(round(m["rampa"] / HOP)))
    bolgeler = []
    for a, b in birles:
        dur = (b - a) * HOP
        seg = E[a:b]
        p90 = _yuzdelik(seg, 0.9)
        taban = sum(N[a:b]) / (b - a)
        if dur > 2.5:
            ist["atlanan"]["uzun"] += 1
            continue
        if p90 > Ls - 6:
            ist["atlanan"]["yuksek"] += 1
            continue
        # belirginlik: oda tonunun (temizleyicinin bıraktığı kalıntı dalgalanmaları dahil) açıkça üstünde
        # olmayan olaylara dokunma; kısa olaylarda (tıkırtı benzeri) eşik daha yüksek.
        if p90 < max(taban + (12.0 if dur < 0.06 else 10.0), Ls - 52):
            ist["atlanan"]["zayif"] += 1
            continue
        if voi is not None and dur >= 0.15:
            oran = sum(1 for i in range(a, b) if voi[i] >= 0.6) / float(b - a)
            if oran > 0.5:
                ist["atlanan"]["sesli"] += 1
                continue
        # olay başına sabit kazanç; olayın yüksek kısmını oda tonunun altına itmez (delik olmasın)
        g = max(-m["derinlik"], min(0.0, (taban + 1.0) - p90))
        if g > -1.0:
            ist["atlanan"]["zayif"] += 1
            continue
        # tür (yalnız rapor için)
        lo = sum(Elo[a:b]) / (b - a)
        md = sum(Emid[a:b]) / (b - a)
        if dur < 0.06:
            tur = "agiz"
        elif lo - md > 6:
            tur = "yutkunma"
        else:
            tur = "nefes"
        # rampalar: korunan bölgeye taşmadan, mümkünse olayın dışında
        sol = a
        while sol > 0 and a - sol < R and not koru[sol - 1]:
            sol -= 1
        sag = b
        while sag < n and sag - b < R and not koru[sag]:
            sag += 1
        aralik = sag - sol
        if aralik < 2:
            ist["atlanan"]["zayif"] += 1
            continue
        r = min(R, aralik // 2)
        if aralik < 2 * R:
            g = g * aralik / (2.0 * R)
            if g > -1.0:
                ist["atlanan"]["zayif"] += 1
                continue
        # rampa olayın önünde yer bulamazsa (korunan bölgeye dayanmışsa) olayın içine kayar
        t0, t3 = sol * HOP, sag * HOP
        t1, t2 = t0 + r * HOP, t3 - r * HOP
        if t2 < t1:
            t1 = t2 = (t0 + t3) / 2
        bolgeler.append(dict(t0=round(t0, 4), t1=round(t1, 4), t2=round(t2, 4), t3=round(t3, 4),
                             kazanc_db=round(g, 2), tur=tur, bas=round(a * HOP, 3), son=round(b * HOP, 3)))
    koruma = [(round(a * HOP, 3), round(b * HOP, 3)) for a, b in _bolutler(koru)]
    return dict(bolgeler=bolgeler, istatistik=ist, koruma=koruma)


def kazanc_db_noktada(bolgeler_sirali, t):
    """Tek bir t anındaki kazanç (dB); yalnız test/yedek için (yavaş)."""
    g = 0.0
    for b in bolgeler_sirali:
        if b["t0"] <= t <= b["t3"]:
            g = min(g, _sekil(b, t))
    return g


def _sekil(b, t):
    g = b["kazanc_db"]
    if t <= b["t0"] or t >= b["t3"]:
        return 0.0
    if t < b["t1"]:
        return g * 0.5 * (1 - math.cos(math.pi * (t - b["t0"]) / max(1e-9, b["t1"] - b["t0"])))
    if t <= b["t2"]:
        return g
    return g * 0.5 * (1 + math.cos(math.pi * (t - b["t2"]) / max(1e-9, b["t3"] - b["t2"])))


def ozet(bolgeler, ist, yol, mod, onarilan=0, vad=None):
    turler = {"nefes": 0, "yutkunma": 0, "agiz": 0}
    for b in bolgeler:
        turler[b["tur"]] = turler.get(b["tur"], 0) + 1
    return dict(
        yol=yol, mod=mod, derinlik=MODLAR[mod]["derinlik"], vad=vad,
        sayi=len(bolgeler), sure=round(sum(b["son"] - b["bas"] for b in bolgeler), 3),
        turler=turler, onarilan_tikirti=onarilan,
        bolgeler=[[b["t0"], b["t3"], b["kazanc_db"], b["tur"]] for b in bolgeler],
        istatistik=ist,
    )


# ============================================================ WAV yardımcıları (stdlib)

def wav_bilgi(yol):
    """float32/int16 PCM WAV: (kanal, örnekleme, örnek_turu, veri_ofseti, kare_sayisi)."""
    with open(yol, "rb") as f:
        bas = f.read(12)
        if bas[:4] not in (b"RIFF", b"RF64") or bas[8:12] != b"WAVE":
            raise ValueError("WAV değil: %s" % yol)
        boyut = os.path.getsize(yol)
        fmt = None
        ds64 = None
        while True:
            h = f.read(8)
            if len(h) < 8:
                raise ValueError("data bölümü yok: %s" % yol)
            cid, clen = h[:4], struct.unpack("<I", h[4:])[0]
            if cid == b"ds64":
                d = f.read(clen)
                ds64 = struct.unpack("<Q", d[8:16])[0]
                continue
            if cid == b"fmt ":
                d = f.read(clen)
                tag, ch, sr = struct.unpack("<HHI", d[:8])
                bits = struct.unpack("<H", d[14:16])[0]
                if tag == 0xFFFE and len(d) >= 26:
                    tag = struct.unpack("<H", d[24:26])[0]
                fmt = (tag, ch, sr, bits)
                if clen % 2:
                    f.read(1)
                continue
            if cid == b"data":
                ofs = f.tell()
                if ds64 is not None and clen == 0xFFFFFFFF:
                    clen = ds64
                clen = min(clen, boyut - ofs) if clen != 0xFFFFFFFF else boyut - ofs
                tag, ch, sr, bits = fmt
                if tag == 3 and bits == 32:
                    tur = "f4"
                elif tag == 1 and bits == 16:
                    tur = "i2"
                else:
                    raise ValueError("Desteklenmeyen WAV biçimi (tag %d, %d bit)" % (tag, bits))
                return ch, sr, tur, ofs, clen // (ch * bits // 8)
            f.seek(clen + (clen % 2), 1)


def wav_baslik_f32(f, kanal, sr, kare):
    veri = kare * kanal * 4
    f.write(b"RIFF" + struct.pack("<I", min(0xFFFFFFFF, 36 + veri)) + b"WAVE")
    f.write(b"fmt " + struct.pack("<IHHIIHH", 16, 3, kanal, sr, sr * kanal * 4, kanal * 4, 32))
    f.write(b"data" + struct.pack("<I", min(0xFFFFFFFF, veri)))
    return 44


# ============================================================ yedek yol (stdlib + ffmpeg)

def _astats_oku(yol):
    vals = []
    with open(yol, "r", errors="replace") as f:
        for satir in f:
            if satir.startswith("lavfi.astats.Overall.RMS_level="):
                v = satir.split("=", 1)[1].strip()
                try:
                    x = float(v)
                except ValueError:
                    x = -120.0
                vals.append(x if math.isfinite(x) else -120.0)
    return vals


def yedek_ozellik(ff, girdi, tmp, calistir):
    """ffmpeg ile 10 ms çerçevelik bant enerjileri (tam, 80-900, 900-3500, 3500+ Hz)."""
    bantlar = [("E", "highpass=f=60"), ("Elo", "highpass=f=80,lowpass=f=900"),
               ("Emid", "highpass=f=900,lowpass=f=3500"), ("Ehi", "highpass=f=3500")]
    st = "asetnsamples=n=480:p=0,astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level"
    parca = ["[0:a]aformat=sample_fmts=fltp:channel_layouts=mono,asplit=4" + "".join("[s%d]" % i for i in range(4))]
    for i, (ad, f) in enumerate(bantlar):
        # ffmpeg çıkışsız filtre grafiğine izin vermez: sonuncusu null çıkışa bağlanır
        son = "[o]" if i == len(bantlar) - 1 else ",anullsink"
        parca.append("[s%d]%s,%s,ametadata=mode=print:key=lavfi.astats.Overall.RMS_level:file=%s.txt%s"
                     % (i, f, st, ad, son))
    calistir([ff, "-y", "-v", "error", "-i", str(girdi), "-filter_complex", ";".join(parca), "-map", "[o]",
              "-f", "null", "-"], cwd=str(tmp))
    oz = {ad: _astats_oku(os.path.join(str(tmp), ad + ".txt")) for ad, _ in bantlar}
    n = min(len(v) for v in oz.values())
    for ad in oz:
        oz[ad] = oz[ad][:n]
    oz["vad"] = None
    oz["voi"] = None
    return oz


def zarf_yaz_1khz(bolgeler, sure_sn, yol, kanal=1):
    """Kazanç zarfını 1 kHz float32 WAV olarak yazar (ffmpeg amultiply için)."""
    sr = 1000
    n = int(math.ceil(sure_sn * sr)) + 2
    g = array("f", [1.0]) * n
    for b in bolgeler:
        i0, i1 = max(0, int(b["t0"] * sr)), min(n, int(math.ceil(b["t3"] * sr)) + 1)
        for i in range(i0, i1):
            d = _sekil(b, i / float(sr))
            v = 10 ** (d / 20.0)
            if v < g[i]:
                g[i] = v
    if kanal == 2:
        g2 = array("f", [0.0]) * (2 * n)
        g2[0::2] = g
        g2[1::2] = g
        g = g2
    if sys.byteorder != "little":
        g.byteswap()
    with open(yol, "wb") as f:
        wav_baslik_f32(f, kanal, sr, n)
        g.tofile(f)


def yedek_isle(ff, girdi, cikti, mod, tmp, calistir, kanal=1, sure_sn=None, kontrol=None):
    """Yalnız stdlib + ffmpeg: enerji/bant tabanlı algılama, aynı koruma ve zarf mantığı."""
    tmp = str(tmp)
    oz = yedek_ozellik(ff, girdi, tmp, calistir)
    if kontrol:
        kontrol()
    k = karar(oz, mod, "yedek")
    if kontrol:
        kontrol()
    bolgeler = k["bolgeler"]
    if not bolgeler:
        import shutil
        shutil.copy(str(girdi), str(cikti))
    else:
        zarf = os.path.join(tmp, "nefes_zarf.wav")
        zarf_yaz_1khz(bolgeler, sure_sn or len(oz["E"]) * HOP, zarf, kanal)
        calistir([ff, "-y", "-v", "error", "-i", str(girdi), "-i", zarf, "-filter_complex",
                  "[1:a]aresample=%d[g];[0:a][g]amultiply" % SR,
                  "-c:a", "pcm_f32le", str(cikti)])
    return ozet(bolgeler, k["istatistik"], "yedek", mod)


# ============================================================ AI yolu (numpy + Silero VAD)

def _np():
    import numpy as np
    return np


class Dizi:
    """WAV verisine parça parça erişim (pread/pwrite). memmap yerine kullanılır: uzun kayıtlarda dosya
    sayfaları süreç belleğinde birikmez (1 saatlik kayıtta tepe bellek ~3 GB'tan birkaç yüz MB'a iner).

    kanal: dosyadaki kanal sayısı; c: okunacak/yazılacak kanal (None: kanalların ortalaması, salt okunur).
    Dilimleme float64 dizi döndürür; atama (yalnız float32 dosyada) ilgili kanalı yerinde yazar.
    """

    def __init__(self, yol, ofs, tur, kanal, kare, c=None, yaz=False):
        np = _np()
        self.fd = os.open(yol, os.O_RDWR if yaz else os.O_RDONLY)
        self.dt = np.dtype("<" + tur)
        self.olcek = 1.0 / 32768.0 if tur == "i2" else 1.0
        self.ofs, self.kanal, self.kare, self.c = ofs, kanal, kare, c
        self.isz = self.dt.itemsize * kanal

    def kanal_gorunumu(self, c):
        d = Dizi.__new__(Dizi)
        d.__dict__.update(self.__dict__)
        d.c = c
        return d

    def kapat(self):
        try:
            os.close(self.fd)
        except OSError:
            pass

    def __len__(self):
        return self.kare

    def oku(self, a, b):
        np = _np()
        a, b = max(0, a), min(self.kare, b)
        if b <= a:
            return np.zeros((0, self.kanal))
        n = (b - a) * self.isz
        buf = bytearray()
        while len(buf) < n:
            parca = os.pread(self.fd, n - len(buf), self.ofs + a * self.isz + len(buf))
            if not parca:
                break
            buf += parca
        v = np.frombuffer(bytes(buf[:len(buf) - len(buf) % self.isz]), self.dt).reshape(-1, self.kanal)
        return v.astype(np.float64) * self.olcek

    def yaz(self, a, v):
        np = _np()
        b = np.ascontiguousarray(v, dtype=self.dt).tobytes()
        k = 0
        while k < len(b):
            k += os.pwrite(self.fd, b[k:], self.ofs + a * self.isz + k)

    def __getitem__(self, sl):
        a, b, _ = sl.indices(self.kare)
        v = self.oku(a, b)
        if self.kanal == 1:
            return v[:, 0]
        return v.mean(axis=1) if self.c is None else v[:, self.c]

    def __setitem__(self, sl, deger):
        a, b, _ = sl.indices(self.kare)
        v = self.oku(a, b)
        v[:, 0 if self.kanal == 1 else self.c] = deger
        self.yaz(a, v)


def ai_ozellik(x48_mono, x16):
    """48 kHz mono (memmap olabilir) ve 16 kHz mono diziden çerçeve özellikleri."""
    np = _np()
    h48, w48 = 480, 960
    nfr = int(len(x48_mono) // h48)
    pen = np.hanning(w48 + 2)[1:-1]
    sw2 = float(np.sum(pen ** 2))
    fr = np.fft.rfftfreq(w48, 1.0 / SR)
    bant = {"E": (fr >= 60), "Elo": (fr >= 80) & (fr < 900), "Emid": (fr >= 900) & (fr < 3500),
            "Ehi": (fr >= 3500) & (fr < 12000)}
    out = {ad: np.empty(nfr) for ad in bant}
    blok = 1500                   # 15 sn; tepe bellek ~120 MB
    for s in range(0, nfr, blok):
        e = min(nfr, s + blok)
        a = s * h48 - (w48 - h48) // 2
        b = (e - 1) * h48 - (w48 - h48) // 2 + w48
        seg = np.zeros(b - a)
        aa, bb = max(0, a), min(len(x48_mono), b)
        seg[aa - a:bb - a] = x48_mono[aa:bb]
        idx = np.arange(e - s)[:, None] * h48 + np.arange(w48)[None, :]
        X = np.fft.rfft(seg[idx] * pen, axis=1)
        P = (np.abs(X) ** 2) * 2.0 / (w48 * sw2)
        for ad, mk in bant.items():
            out[ad][s:e] = 10 * np.log10(P[:, mk].sum(axis=1) + 1e-12)
    # seslilik: 16 kHz, 40 ms pencere, normalize özilinti tepe (70-400 Hz)
    h16, w16 = 160, 640
    lmin, lmax = 40, 229
    voi = np.zeros(nfr)
    n16 = len(x16)
    for s in range(0, nfr, blok):
        e = min(nfr, s + blok)
        a = s * h16 - (w16 - h16) // 2
        b = (e - 1) * h16 - (w16 - h16) // 2 + w16
        seg = np.zeros(b - a)
        aa, bb = max(0, a), min(n16, b)
        if bb > aa:
            seg[aa - a:bb - a] = x16[aa:bb]
        idx = np.arange(e - s)[:, None] * h16 + np.arange(w16)[None, :]
        # ön vurgu: oda gürültüsünün alçak frekans ağırlığı kısa gecikmelerde sahte özilinti üretmesin
        seg = np.concatenate([seg[:1], seg[1:] - 0.97 * seg[:-1]])
        F = seg[idx]
        F = F - F.mean(axis=1, keepdims=True)
        X = np.fft.rfft(F, n=2048, axis=1)
        r = np.fft.irfft(np.abs(X) ** 2, n=2048, axis=1)[:, :lmax + 1]
        c = np.cumsum(F ** 2, axis=1)
        tot = c[:, -1:]
        lags = np.arange(lmin, lmax + 1)
        e1 = c[:, w16 - 1 - lags]                       # sum x[0:N-τ]^2
        e2 = tot - np.concatenate([np.zeros((e - s, 1)), c], axis=1)[:, lags]   # sum x[τ:N]^2
        ncc = r[:, lmin:lmax + 1] / np.sqrt(e1 * e2 + 1e-12)
        v = ncc.max(axis=1)
        v[tot[:, 0] < 1e-9] = 0.0
        voi[s:e] = v
    return out, voi


def ai_vad(x16, nfr):
    """Silero VAD olasılığı (32 ms parça) -> 10 ms çerçevelere."""
    np = _np()
    import torch
    torch.set_num_threads(1)
    from silero_vad import load_silero_vad
    model = load_silero_vad()
    model.reset_states()
    n = len(x16) // 512
    p = np.zeros(max(1, n))
    PB = 2000                       # 2000 parça (~64 sn) birden okunur
    with torch.no_grad():
        for s in range(0, n, PB):
            e = min(n, s + PB)
            blok = np.asarray(x16[s * 512:e * 512], dtype=np.float32).reshape(-1, 512)
            for i in range(e - s):
                p[s + i] = float(model(torch.from_numpy(blok[i].copy()), 16000))
    t = (np.arange(nfr) * HOP + HOP / 2) / 0.032
    j = np.clip(t.astype(int), 0, len(p) - 1)
    return p[j]


def _lpc_toplu(F, p):
    """Pencere matrisinden (B, W) LPC katsayıları (B, p) — özilinti + toplu çözüm."""
    np = _np()
    B, W = F.shape
    X = np.fft.rfft(F, n=2 * W, axis=1)
    r = np.fft.irfft(np.abs(X) ** 2, n=2 * W, axis=1)[:, :p + 1]
    r[:, 0] = r[:, 0] * (1 + 1e-4) + 1e-12
    i = np.arange(p)
    T = r[:, np.abs(i[:, None] - i[None, :])]
    return np.linalg.solve(T, r[:, 1:p + 1, None])[:, :, 0]


def _lsar(x, g0, g1, p=32, ctx=1024):
    """x[g0:g1] örneklerini çevresinden AR modeliyle en küçük kareler aradeğerlemesiyle yeniden kurar."""
    np = _np()
    a0, b1 = max(0, g0 - ctx), min(len(x), g1 + ctx)
    sol, sag = x[a0:g0], x[g1:b1]
    if len(sol) < 2 * p or len(sag) < 2 * p:
        return None
    pen_s, pen_r = np.hanning(len(sol)), np.hanning(len(sag))
    a = _lpc_toplu(np.vstack([np.pad(sol * pen_s, (0, max(0, len(sag) - len(sol)))),
                              np.pad(sag * pen_r, (0, max(0, len(sol) - len(sag))))]), p).mean(axis=0)
    bfilt = np.concatenate([[1.0], -a])
    m = g1 - g0
    L = m + 2 * p                       # x[g0-p : g1+p]
    rows = m + p                        # hata e[n], n in [g0, g1+p)
    A = np.zeros((rows, L))
    for rr in range(rows):
        A[rr, rr:rr + p + 1] = bfilt[::-1]
    seg = x[g0 - p:g1 + p].copy()
    bil = np.ones(L, bool)
    bil[p:p + m] = False
    Au, Ak = A[:, ~bil], A[:, bil]
    xu, *_ = np.linalg.lstsq(Au, -Ak @ seg[bil], rcond=None)
    return xu


def tikirti_onar(y, mod, kayit=None):
    """Konuşma içi kısa tıkırtılar: LPC artığında yalıtılmış kısa sıçramaları bul, LSAR ile onar.

    Temkin: süre <= tik_maks_ms, artık tepe > tik_esik x yerel sağlam sapma ve çevresindeki 10 ms'ye
    göre yalıtılmış (patlamalı ünsüzün ardından gelen aspirasyon / sibilant gürültüsü bunu engeller).
    y: 1-B dizi (yerinde değiştirilir). Dönüş: onarılan tıkırtı sayısı.
    """
    np = _np()
    m = MODLAR[mod]
    p, W, H = 24, 1024, 512
    n = len(y)
    maks = int(m["tik_maks_ms"] * SR / 1000)
    birlesim = int(0.0005 * SR)
    pay = int(0.0005 * SR)
    yal = 10 ** (m["tik_yalitim_db"] / 10.0)
    cevre = int(0.010 * SR)
    sayac = 0
    BLOK = 8 * SR                 # küçük parçalar: tepe bellek ~100 MB
    s = 0
    while s < n:
        e = min(n, s + BLOK)
        M = 4096
        a, b = max(0, s - M), min(n, e + M)
        x = np.asarray(y[a:b], dtype=np.float64)
        L = len(x)
        if L < W + 2 * H:
            break
        nw = (L - W) // H + 1
        bas = np.arange(nw) * H
        pen = np.hanning(W)
        F = x[bas[:, None] + np.arange(W)[None, :]]
        A = _lpc_toplu(F * pen, p)
        # artık: her pencerenin merkezi H örneğine kendi öngörücüsü
        c0 = bas + (W - H) // 2
        Sg = x[(c0[:, None] - p) + np.arange(H + p)[None, :]]
        filt = np.concatenate([np.ones((nw, 1)), -A], axis=1)
        nf = 1024
        res = np.fft.irfft(np.fft.rfft(Sg, n=nf, axis=1) * np.fft.rfft(filt, n=nf, axis=1), n=nf, axis=1)
        res = res[:, p:p + H]
        artik = np.zeros(L)
        artik[c0[0]:c0[-1] + H] = res.reshape(-1)
        # yerel sağlam sapma: 3 komşu segmentin medyanı
        ab = np.abs(res)
        pad = np.vstack([ab[:1], ab, ab[-1:]])
        uc = np.concatenate([pad[:-2], pad[1:-1], pad[2:]], axis=1)
        sig = 1.4826 * np.median(uc, axis=1) + 1e-9
        sig_s = np.full(L, np.inf)
        sig_s[c0[0]:c0[-1] + H] = np.repeat(sig, H)
        aday = np.where(np.abs(artik) > m["tik_esik"] * sig_s)[0]
        if len(aday):
            kume = np.split(aday, np.where(np.diff(aday) > birlesim)[0] + 1)
            for kk in kume:
                k0, k1 = int(kk[0]), int(kk[-1]) + 1
                g0 = a + k0
                if not (s <= g0 < e):
                    continue
                if k1 - k0 > maks:
                    continue
                if np.max(np.abs(x[k0:k1])) < 5e-4:      # -66 dBFS altı duyulmaz; dokunma
                    continue
                if k0 - cevre - pay < 0 or k1 + cevre + pay > L:
                    continue
                # yalıtım: hem enerji yoğunluğu hem tepe, çevredeki 10 ms'nin en yükseğine göre.
                # Tepe koşulu, ses tellerinin her kapanışında artıkta oluşan periyodik darbeleri
                # (gırtlak darbeleri) ve patlamalı ünsüz + aspirasyonu eler.
                kes = artik[k0:k1]
                on_ = artik[k0 - pay - cevre:k0 - pay]
                ar_ = artik[k1 + pay:k1 + pay + cevre]
                if np.mean(kes ** 2) < yal * max(np.mean(on_ ** 2), np.mean(ar_ ** 2)):
                    continue
                if np.max(np.abs(kes)) < m["tik_tepe"] * max(np.max(np.abs(on_)), np.max(np.abs(ar_))):
                    continue
                G0, G1 = a + k0 - pay, a + k1 + pay
                yerel0 = max(0, G0 - 1200)
                yerel = np.asarray(y[yerel0:min(n, G1 + 1200)], dtype=np.float64)
                xu = _lsar(yerel, G0 - yerel0, G1 - yerel0)
                if xu is None:
                    continue
                y[G0:G1] = xu
                sayac += 1
                if kayit is not None:
                    kayit.append(round(G0 / SR, 4))
        s = e
    return sayac


def zarf_uygula(y, bolgeler, kanal):
    """y: Dizi (tüm kanallar); bölgelerin kazancını yerinde uygular."""
    np = _np()
    for b in bolgeler:
        i0 = max(0, int(b["t0"] * SR))
        i1 = min(len(y), int(math.ceil(b["t3"] * SR)) + 1)
        if i1 <= i0:
            continue
        t = np.arange(i0, i1) / SR
        g = b["kazanc_db"]
        d = np.zeros(len(t))
        t0, t1, t2, t3 = b["t0"], b["t1"], b["t2"], b["t3"]
        m1 = (t > t0) & (t < t1)
        d[m1] = g * 0.5 * (1 - np.cos(np.pi * (t[m1] - t0) / max(1e-9, t1 - t0)))
        m2 = (t >= t1) & (t <= t2)
        d[m2] = g
        m3 = (t > t2) & (t < t3)
        d[m3] = g * 0.5 * (1 + np.cos(np.pi * (t[m3] - t2) / max(1e-9, t3 - t2)))
        lin = 10 ** (d / 20.0)
        v = y.oku(i0, i1)
        y.yaz(i0, v * lin[:, None])


def ai_isle(girdi, vad16, cikti, mod, rapor=None, dok=None):
    np = _np()
    import time
    t_bas = time.time()
    ch, sr, tur, ofs, kare = wav_bilgi(girdi)
    if sr != SR:
        raise ValueError("girdi 48 kHz WAV olmalı")
    ch16, sr16, tur16, ofs16, kare16 = wav_bilgi(vad16)
    if sr16 != 16000 or ch16 != 1:
        raise ValueError("vad16 16 kHz mono olmalı")
    x16 = Dizi(vad16, ofs16, tur16, 1, kare16)
    giris = Dizi(girdi, ofs, tur, ch, kare)
    # çıktı: önce girdinin float32 kopyası (parça parça)
    with open(cikti, "wb") as f:
        hl = wav_baslik_f32(f, ch, SR, kare)
        f.truncate(hl + kare * ch * 4)
    y = Dizi(cikti, hl, "f4", ch, kare, yaz=True)
    try:
        for s in range(0, kare, 10 * SR):
            y.yaz(s, giris.oku(s, s + 10 * SR))
        giris.kapat()
        # 1) konuşma içi tıkırtı onarımı (kanal başına, yerinde)
        onarilan = 0
        tik_kayit = []
        for c in range(ch):
            onarilan += tikirti_onar(y.kanal_gorunumu(c), mod, tik_kayit)
        # 2) özellikler (onarılmış sinyalin mono karışımı) ve VAD
        oz, voi = ai_ozellik(y.kanal_gorunumu(None), x16)
        nfr = len(voi)
        vad = ai_vad(x16, nfr)
        ozl = {k_: v.tolist() for k_, v in oz.items()}
        ozl["voi"] = voi.tolist()
        ozl["vad"] = vad.tolist()
        if dok:
            np.savez_compressed(dok, voi=voi, vad=vad, **oz)
        # 3) karar + zarf
        k = karar(ozl, mod, "ai")
        zarf_uygula(y, k["bolgeler"], ch)
    finally:
        y.kapat()
        x16.kapat()
    o = ozet(k["bolgeler"], k["istatistik"], "ai", mod, onarilan, VAD_ADI)
    o["tikirti_konum"] = tik_kayit[:500]
    o["koruma"] = k["koruma"] if dok else None
    o["islem_sn"] = round(time.time() - t_bas, 2)
    if rapor:
        with open(rapor, "w") as f:
            json.dump(o, f, ensure_ascii=False)
    return o


def main():
    # Küçük toplu çözümler çok iş parçacığından fayda görmez; OpenBLAS'ın bekleyen iş parçacıkları başka
    # süreçlerle (ör. aynı anda çalışan DeepFilterNet) yarışınca işlemi onlarca kat yavaşlatıyordu.
    # Yalnız alt süreç olarak çalışırken ayarlanır (studio.py'nin kendi ortamını etkilemez).
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    import argparse
    ap = argparse.ArgumentParser(prog="nefes.py", description="Nefes, yutkunma ve ağız sesi bastırma (AI yolu).")
    ap.add_argument("--girdi", required=True, help="48 kHz float32 WAV (temizlenmiş)")
    ap.add_argument("--vad16", required=True, help="16 kHz mono WAV (VAD ve seslilik için)")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--mod", choices=list(MODLAR), default="azalt")
    ap.add_argument("--rapor", help="JSON özet dosyası")
    ap.add_argument("--dok", help="(hata ayıklama) çerçeve özelliklerini .npz olarak kaydet")
    a = ap.parse_args()
    o = ai_isle(a.girdi, a.vad16, a.cikti, a.mod, a.rapor, a.dok)
    print("nefes: %d bölge, %.2f sn, %d tıkırtı onarıldı (%.1f sn)" % (o["sayi"], o["sure"], o["onarilan_tikirti"],
                                                                     o["islem_sn"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
