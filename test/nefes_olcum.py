#!/usr/bin/env python3
"""Nefes/ağız sesi bastırma ölçümü (nefes_test_uret.py çıktısı üzerinde).

Çalıştırma:
  uv run --python 3.11 --with numpy==1.26.4 --with scipy==1.13.1 python test/nefes_olcum.py <test_dizini> [--yol ai|yedek|hepsi]
studio.isle() ile kapali/azalt/guclu çıktıları üretir, sonra referans zaman damgalarıyla ölçer:
 (a) nefes/yutkunma bölgelerinde kapalıya göre azalma
 (b) konuşma bölgelerinde RMS farkı ve kelime başı/sonu (ilk/son 60 ms) enerji kaybı
 (c) bastırma sınırlarında tıklama taraması
 (d) süre, LUFS, true peak
 (e) kaçırılan / yanlış bastırılan olaylar
"""
import argparse
import json
import os
import sys
import types

import numpy as np
from scipy.io import wavfile

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
import studio  # noqa: E402

SR = 48000
ESIK = {"azalt": 8.0, "guclu": 15.0}


def oku(yol):
    sr, x = wavfile.read(yol)
    assert sr == SR, (yol, sr)
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    x = x.astype(np.float64)
    return x if x.ndim == 1 else x.mean(axis=1)


def isle(girdi, cikis, yol, nefes):
    ff, fp = studio.ffmpeg_bul()
    args = types.SimpleNamespace(guc="orta", lufs=-16.0, ai_yok=(yol == "yedek"), stereo=False, nefes=nefes)
    return studio.isle(girdi, args, ff, fp, cikis, sessiz=True)


def gecikme(ref, y, maks=0.05):
    n = min(len(ref), len(y), 15 * SR)
    a, b = ref[:n], y[:n]
    N = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(b, N) * np.conj(np.fft.rfft(a, N)), N)
    m = int(maks * SR)
    lag = np.concatenate([c[:m + 1], c[-m:]])
    k = int(np.argmax(lag))
    return k if k <= m else k - len(lag)


def en(x):
    return float(np.mean(x ** 2)) + 1e-20


def db(v):
    return 10 * np.log10(v)


def olc(test, yol, sonuclar, cikislar):
    ref = json.load(open(os.path.join(test, "referans.json")))
    karisim = oku(os.path.join(test, "karisim.wav"))
    konusma = oku(os.path.join(test, "konusma.wav"))
    off = oku(cikislar["kapali"])
    d = gecikme(karisim, off)
    rapor = {"gecikme_ornek": d}

    def kes(x, t0, t1):
        a, b = int(round(t0 * SR)) + d, int(round(t1 * SR)) + d
        return x[max(0, a):max(0, b)]

    # konuşma etkinliği (temiz TTS, 5 ms, global tepeye göre -60 dB) -> yanlış bastırma kontrolü için
    h = int(0.005 * SR)
    nn = len(konusma) // h
    ek = 20 * np.log10(np.sqrt(np.mean(konusma[:nn * h].reshape(nn, h) ** 2, axis=1)) + 1e-12)
    etkin60 = ek > ek.max() - 60
    ic_tik = [(o["bas"], o["son"]) for o in ref["ic_tikirti"]]

    def tik_yakin(t0, t1, pay=0.006):
        return any(not (b + pay < t0 or a - pay > t1) for a, b in ic_tik)

    # konuşma seviyesi (kapalı çıktı, etkin bölgeler) -> olayların "duyulurluk" seviyesi buna göre
    smask = np.zeros(len(off), bool)
    for u in ref["utterance"]:
        for a, b in u["etkin"]:
            smask[int(a * SR) + d:int(b * SR) + d] = True
    konusma_db = db(en(off[smask]))
    DUYULUR = -50.0   # konuşmanın 50 dB altından sessiz olaylar zaten duyulmaz (temizleyici silmiş)

    for mod in ("azalt", "guclu"):
        on = oku(cikislar[mod])
        s = sonuclar[mod]
        nf = s.get("nefes") or {}
        R = {}
        # (a) olay azalması
        olaylar = []
        for o in ref["olaylar"]:
            if o["tur"] == "tikirti":
                a_ = kes(off, o["bas"] - 0.002, o["son"] + 0.002)
                b_ = kes(on, o["bas"] - 0.002, o["son"] + 0.002)
                red = 20 * np.log10((np.max(np.abs(a_)) + 1e-12) / (np.max(np.abs(b_)) + 1e-12))
            else:
                red = db(en(kes(off, o["bas"], o["son"]))) - db(en(kes(on, o["bas"], o["son"])))
            sev = db(en(kes(off, o["bas"], o["son"]))) - konusma_db
            olaylar.append(dict(tur=o["tur"], bas=o["bas"], son=o["son"], bitisik=o["bitisik"], azalma_db=round(red, 1),
                                kapali_seviye_db=round(sev, 1), duyulur=sev >= DUYULUR))
        R["olaylar"] = olaylar
        yal = [o["azalma_db"] for o in olaylar if o["tur"] in ("nefes", "yutkunma") and not o["bitisik"]
               and o["duyulur"]]
        sessiz_olay = [(o["tur"], o["bas"], o["kapali_seviye_db"]) for o in olaylar if not o["duyulur"]]
        bit = [o["azalma_db"] for o in olaylar if o["tur"] in ("nefes", "yutkunma") and o["bitisik"]]
        tk = [o["azalma_db"] for o in olaylar if o["tur"] == "tikirti"]
        R["a"] = dict(yalitik_min=min(yal), yalitik_ort=round(float(np.mean(yal)), 1), yalitik_n=len(yal),
                      bitisik=bit, ara_tikirti_min=min(tk), ara_tikirti_ort=round(float(np.mean(tk)), 1),
                      esik=ESIK[mod], gecti=min(yal) >= ESIK[mod], zaten_duyulmaz=sessiz_olay)
        # (b) konuşma: tüm etkin bölgeler (iç tıkırtıların ±6 ms'i hariç)
        mask = np.zeros(len(off), bool)
        for u in ref["utterance"]:
            for a, b in u["etkin"]:
                mask[int(a * SR) + d:int(b * SR) + d] = True
        for a, b in ic_tik:
            mask[int((a - 0.006) * SR) + d:int((b + 0.006) * SR) + d] = False
        rms_fark = db(en(on[mask])) - db(en(off[mask]))
        kenar = []
        for u in ref["utterance"]:
            for wi, (a, b) in enumerate(u["etkin"]):
                for ad, t0, t1 in (("bas", a, a + 0.06), ("son", b - 0.06, b)):
                    if tik_yakin(t0, t1):
                        continue
                    kayip = db(en(kes(off, t0, t1))) - db(en(kes(on, t0, t1)))
                    kenar.append(dict(metin=u["metin"], parca=wi, kenar=ad, t=round(t0, 3), kayip_db=round(kayip, 2)))
        tek = [k for k in kenar if " " not in k["metin"] and "." not in k["metin"]]
        R["b"] = dict(rms_fark_db=round(rms_fark, 3), kenar_n=len(kenar),
                      kenar_maks_kayip=max(k["kayip_db"] for k in kenar),
                      kenar_en_kotu=sorted(kenar, key=lambda k: -k["kayip_db"])[:3],
                      tek_kelimeler=tek,
                      gecti=abs(rms_fark) <= 0.5 and max(k["kayip_db"] for k in kenar) <= 1.0)
        # (c) sınırlarda tıklama: her bölge sınırı çevresinde (±10 ms) en büyük örnek sıçraması ve
        #     6 kHz üstü enerji, kapalıya göre
        bolg = nf.get("bolgeler") or []
        oranlar, sicrama = [], []
        for t0, t3, g, tur in bolg:
            for t in (t0, t3):
                a_ = kes(off, t - 0.01, t + 0.01)
                b_ = kes(on, t - 0.01, t + 0.01)
                if len(a_) < 10:
                    continue
                hf_a = en(np.diff(a_, 2))
                hf_b = en(np.diff(b_, 2))
                oranlar.append(db(hf_b) - db(hf_a))
                sicrama.append(20 * np.log10((np.max(np.abs(np.diff(b_))) + 1e-12) / (np.max(np.abs(np.diff(a_))) + 1e-12)))
        R["c"] = dict(sinir_n=len(oranlar), hf_maks_db=round(max(oranlar), 2) if oranlar else None,
                      sicrama_maks_db=round(max(sicrama), 2) if sicrama else None,
                      gecti=(not oranlar) or (max(oranlar) <= 0.5 and max(sicrama) <= 0.5))
        # (d)
        R["d"] = dict(sure_kapali=len(off) / SR, sure_acik=len(on) / SR, ayni=len(off) == len(on),
                      lufs=s["sonra"]["lufs"], tp=s["sonra"]["tp"],
                      gecti=len(off) == len(on) and abs(s["sonra"]["lufs"] + 16) <= 1 and s["sonra"]["tp"] <= -1)
        # (e) kaçırılan / yanlış
        kacan = [o for o in olaylar if o["tur"] in ("nefes", "yutkunma") and o["azalma_db"] < 3 and o["duyulur"]]
        kacan_tik = [o for o in olaylar if o["tur"] == "tikirti" and o["azalma_db"] < 3 and o["duyulur"]]
        yanlis = []
        disari = []
        for t0, t3, g, tur in bolg:
            a, b = int(t0 / 0.005), int(np.ceil(t3 / 0.005))
            if etkin60[a:b].any():
                yanlis.append([t0, t3, g, tur])
            eslesen = any(not (o["son"] < t0 or o["bas"] > t3) for o in ref["olaylar"])
            if not eslesen:
                disari.append([t0, t3, g, tur])
        tik_konum = nf.get("tikirti_konum") or []
        tum_tik = [(o["bas"], o["son"]) for o in ref["ic_tikirti"]] + \
                  [(o["bas"], o["son"]) for o in ref["olaylar"] if o["tur"] in ("tikirti", "yutkunma")]
        tik_yanlis = [t for t in tik_konum if not any(a - 0.005 <= t <= b + 0.005 for a, b in tum_tik)]
        ic_bulunan = [o for o in ref["ic_tikirti"] if any(o["bas"] - 0.005 <= t <= o["son"] + 0.005 for t in tik_konum)]
        ic_red = []
        for o in ref["ic_tikirti"]:
            a_ = kes(off, o["bas"] - 0.001, o["son"] + 0.001)
            b_ = kes(on, o["bas"] - 0.001, o["son"] + 0.001)
            ic_red.append(round(20 * np.log10((np.max(np.abs(np.diff(a_))) + 1e-12) / (np.max(np.abs(np.diff(b_))) + 1e-12)), 1))
        R["e"] = dict(kacan_nefes_yutkunma=[(o["tur"], o["bas"], o["bitisik"], o["azalma_db"]) for o in kacan],
                      kacan_ara_tikirti=[(o["bas"], o["azalma_db"]) for o in kacan_tik],
                      konusmaya_degen_bolge=yanlis, referans_disi_bolge=disari,
                      ic_tikirti_bulunan=len(ic_bulunan), ic_tikirti_toplam=len(ref["ic_tikirti"]),
                      ic_tikirti_tepe_azalma_db=ic_red, yanlis_tikirti_onarimi=tik_yanlis)
        R["ozet"] = dict(sayi=nf.get("sayi"), sure=nf.get("sure"), yol=nf.get("yol"), onarilan=nf.get("onarilan_tikirti"),
                         turler=nf.get("turler"))
        rapor[mod] = R
    return rapor


def yazdir(yol, r):
    print("\n========== %s yolu (gecikme %d örnek) ==========" % (yol.upper(), r["gecikme_ornek"]))
    for mod in ("azalt", "guclu"):
        R = r[mod]
        o = R["ozet"]
        print("\n--- %s: %s bölge, %s sn, tıkırtı onarımı %s, türler %s" % (mod, o["sayi"], o["sure"], o["onarilan"], o["turler"]))
        a = R["a"]
        print("(a) yalıtık nefes/yutkunma azalması: min %.1f dB, ort %.1f dB (n=%d, eşik %.0f) -> %s" % (
            a["yalitik_min"], a["yalitik_ort"], a["yalitik_n"], a["esik"], "GEÇTİ" if a["gecti"] else "KALDI"))
        print("    kapalı çıktıda zaten konuşmanın 50 dB altında olan (ölçüme alınmayan) olaylar: %s" % a["zaten_duyulmaz"])
        print("    kelimeye bitişik nefesler: %s dB;  aralardaki tıkırtılar (tepe): min %.1f, ort %.1f dB" % (
            a["bitisik"], a["ara_tikirti_min"], a["ara_tikirti_ort"]))
        for x in R["olaylar"]:
            print("      %-9s %6.3f-%6.3f %-8s azalma %5.1f dB  (kapalıda konuşmaya göre %6.1f dB)" % (
                x["tur"], x["bas"], x["son"], x["bitisik"] or "", x["azalma_db"], x["kapali_seviye_db"]))
        b = R["b"]
        print("(b) konuşma RMS farkı %+.3f dB; kelime kenarı (%d pencere) en büyük kayıp %.2f dB -> %s" % (
            b["rms_fark_db"], b["kenar_n"], b["kenar_maks_kayip"], "GEÇTİ" if b["gecti"] else "KALDI"))
        print("    en kötü 3: %s" % ["%s/%s %+.2f" % (k["metin"][:18], k["kenar"], k["kayip_db"]) for k in b["kenar_en_kotu"]])
        print("    tek kelimeler: " + ", ".join("%s-%s %+.2f" % (k["metin"], k["kenar"], k["kayip_db"]) for k in b["tek_kelimeler"]))
        c = R["c"]
        print("(c) %d sınır: 6 kHz+ enerji farkı en fazla %s dB, en büyük örnek sıçraması farkı %s dB -> %s" % (
            c["sinir_n"], c["hf_maks_db"], c["sicrama_maks_db"], "GEÇTİ" if c["gecti"] else "KALDI"))
        d = R["d"]
        print("(d) süre %.3f/%.3f sn (aynı: %s), %.1f LUFS, %.1f dBTP -> %s" % (
            d["sure_kapali"], d["sure_acik"], d["ayni"], d["lufs"], d["tp"], "GEÇTİ" if d["gecti"] else "KALDI"))
        e = R["e"]
        print("(e) kaçan nefes/yutkunma (<3 dB): %s" % e["kacan_nefes_yutkunma"])
        print("    kaçan ara tıkırtı: %s" % e["kacan_ara_tikirti"])
        print("    konuşmaya değen bölge: %d %s;  referans dışı bölge: %d %s" % (
            len(e["konusmaya_degen_bolge"]), e["konusmaya_degen_bolge"], len(e["referans_disi_bolge"]), e["referans_disi_bolge"]))
        print("    konuşma içi tıkırtı: %d/%d onarıldı, tepe azalması %s dB; yanlış onarım: %s" % (
            e["ic_tikirti_bulunan"], e["ic_tikirti_toplam"], e["ic_tikirti_tepe_azalma_db"], e["yanlis_tikirti_onarimi"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("--yol", default="hepsi", choices=["ai", "yedek", "hepsi"])
    ap.add_argument("--cikis", help="çıktıların yazılacağı dizin (varsayılan: <test>/cikti)")
    a = ap.parse_args()
    cik = a.cikis or os.path.join(a.test, "cikti")
    os.makedirs(cik, exist_ok=True)
    tum = {}
    for yol in (["ai", "yedek"] if a.yol == "hepsi" else [a.yol]):
        sonuclar, cikislar = {}, {}
        for nefes in ("kapali", "azalt", "guclu"):
            c = os.path.join(cik, "%s_%s.wav" % (yol, nefes))
            sonuclar[nefes] = isle(os.path.join(a.test, "karisim.wav"), c, yol, nefes)
            cikislar[nefes] = c
        r = olc(a.test, yol, sonuclar, cikislar)
        yazdir(yol, r)
        tum[yol] = r
    with open(os.path.join(cik, "olcum.json"), "w") as f:
        json.dump(tum, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
