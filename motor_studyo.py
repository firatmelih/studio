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
"""motor_studyo.py - konuşma kaydını "stüdyo" kalitesine getiren motor (deney/zincir.py'nin uygulama sürümü).

    uv run motor_studyo.py "girdi.m4a" "cikti.wav" [--kapi -45 | --kapi-yok] [--lufs -16] [--parca 10]

studio.py bu betiği uv alt süreci olarak çalıştırır ve stdout'taki makinece okunur satırları izler:
    ASAMA sidon | kapi | son      aşama başladı
    ILERLEME <biten>/<toplam>     Sidon parça ilerlemesi
    SONUC {json}                  bitişte özet (kapı bilgisi, bastırılan bölgeler)
Algoritma ve sabitler deney/zincir.py ile aynıdır; yalnız bu satırlar ve ana süreç izleme eklendi.

Zincir:
  1. ffmpeg ile 48 kHz mono çözme; tüm dosya tek bir kazançla tepe 0.9'a ölçeklenir
     (parça başına ölçekleme parçalar arasında seviye sıçraması yaratır).
  2. Sidon v0.1 (sarulab-speech, MIT): w2v-BERT 2.0 özniteliklerini temizleyip 48 kHz HiFi-GAN ile
     yeniden sentezler -> gürültü, oda, bant sınırı (kaynakta 7.3 kHz) ve kodek izleri birlikte gider.
     Uzun kayıt, Silero VAD ile bulunan DURAKLARIN ORTASINDAN en çok --parca sn'lik (varsayılan 10; Sidon belleği parça boyuyla büyür) parçalara bölünür;
     parçalar sessizlikte 20 ms çapraz geçişle birleştirilir (ek yeri konuşmanın üstüne düşmez).
  3. Konuşma kapısı (kapi.py mantığı): Silero VAD + seslilik + tiz ünsüz koruması; konuşma dışı her şey
     (nefes, yutkunma, ağız sesi, kalıntı) --kapi dB'e (varsayılan -45 dB) indirilir.
  4. Doğrusal kazançla --lufs hedefi, ardından -1.5 dBTP yumuşak tepe sınırlayıcı (ffmpeg alimiter).
     EQ / kompresör yok: Sidon çıktısı zaten dengeli; eski araçtaki 2-7 kHz yükseltmesi nefes ve
     ağız seslerini öne çıkarıyordu.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

SR = 48000
BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BURASI)


def coz(girdi):
    with tempfile.TemporaryDirectory() as t:
        w = os.path.join(t, "g.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", girdi, "-vn", "-ac", "1", "-ar", str(SR),
                        "-c:a", "pcm_f32le", w], check=True)
        x, _ = sf.read(w)
    return x.astype(np.float32)


def vad_bolutleri(x16):
    import torch
    from silero_vad import load_silero_vad, get_speech_timestamps
    m = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(x16.astype(np.float32)), m, sampling_rate=16000,
                               threshold=0.5, min_silence_duration_ms=150, speech_pad_ms=0)
    return [(t["start"] / 16000, t["end"] / 16000) for t in ts]


def kesim_noktalari(sure, konusma, parca=10.0, en_az=4.0):
    """Duraklamaların ortasından kesim noktaları (sn). Her parça <= parca sn."""
    duraklar = []
    onceki = 0.0
    for a, b in konusma + [(sure, sure)]:
        if a - onceki >= 0.2:
            duraklar.append(((onceki + a) / 2, a - onceki))
        onceki = max(onceki, b)
    kes = [0.0]
    while sure - kes[-1] > parca:
        aday = [(m, u) for m, u in duraklar if kes[-1] + en_az <= m <= kes[-1] + parca]
        if aday:
            # en uzun durak; eşitse geç olan (parça sayısı az olsun)
            m = max(aday, key=lambda z: (round(z[1], 1), z[0]))[0]
        else:
            m = kes[-1] + parca            # durak yoksa zorunlu kesim (nadir)
        kes.append(m)
    kes.append(sure)
    return kes


class Sidon:
    def __init__(self):
        import torch
        import transformers
        from huggingface_hub import hf_hub_download
        torch.set_num_threads(int(os.environ.get("ZINCIR_IS_PARCACIGI", "4")))   # bellek/ısı için 4 iş parçacığı
        fe = hf_hub_download("sarulab-speech/sidon-v0.1", "feature_extractor_cpu.pt")
        de = hf_hub_download("sarulab-speech/sidon-v0.1", "decoder_cpu.pt")
        self.pre = transformers.SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        self.fe = torch.jit.load(fe, map_location="cpu").eval()
        self.de = torch.jit.load(de, map_location="cpu").eval()

    def __call__(self, x48):
        """x48: 48 kHz numpy (önceden ölçeklenmiş). Dönüş: aynı uzunlukta 48 kHz numpy."""
        import torch
        import torchaudio
        with torch.inference_mode():
            w = torch.tensor(x48, dtype=torch.float32).view(1, -1)
            w = torchaudio.functional.highpass_biquad(w, SR, 50)
            w16 = torchaudio.functional.resample(w, SR, 16000)
            w16 = torch.nn.functional.pad(w16, (0, 24000)).view(-1)
            inp = self.pre(torch.nn.functional.pad(w16, (160, 160)), sampling_rate=16000, return_tensors="pt")
            f = self.fe(inp["input_features"])["last_hidden_state"]
            y = self.de(f.transpose(1, 2)).view(-1)[:-960].numpy().astype(np.float32)
            del f, inp, w, w16
        n = len(x48)
        return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def birlestir(parcalar, sinirlar, n, xf=0.02):
    """Parçaları sınırlarda (sessizlik) kısa çapraz geçişle birleştirir."""
    out = np.zeros(n, np.float32)
    w = np.zeros(n, np.float32)
    L = int(xf * SR)
    for y, (a, b) in zip(parcalar, sinirlar):
        a0, b0 = max(0, a - L), min(n, b + L)
        seg = y[: b0 - a0]
        g = np.ones(len(seg))
        if a0 > 0:
            g[: 2 * L] = np.linspace(0, 1, 2 * L)
        if b0 < n:
            g[-2 * L:] = np.minimum(g[-2 * L:], np.linspace(1, 0, 2 * L))
        out[a0: a0 + len(seg)] += seg * g
        w[a0: a0 + len(seg)] += g
    return out / np.maximum(w, 1e-6)


def sonlandir(x, lufs=-16.0, tp=-1.5):
    import pyloudnorm as pl
    m = pl.Meter(SR)
    y = x
    for _ in range(3):      # sınırlayıcı seviyeyi biraz düşürür: hedefe oturana dek kazancı yeniden uygula
        y = y * 10 ** ((lufs - m.integrated_loudness(y)) / 20)
        with tempfile.TemporaryDirectory() as t:
            a, b = os.path.join(t, "a.wav"), os.path.join(t, "b.wav")
            sf.write(a, y / 4, SR, subtype="FLOAT")
            lim = 10 ** (tp / 20)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a, "-af",
                            "volume=4,alimiter=limit=%.4f:attack=3:release=80:level=false:latency=1" % (lim * 0.97),
                            "-c:a", "pcm_f32le", b], check=True)
            y, _ = sf.read(b)
        y = y[: len(x)]
        if abs(m.integrated_loudness(y) - lufs) < 0.1:
            break
    return y


def ana_surec_izle():
    """Ana süreç (studio.py) ölürse bu süreç de çıksın; öksüz model süreci kalmasın."""
    import threading
    ana = os.getppid()

    def bekle():
        while True:
            time.sleep(1.0)
            if os.getppid() != ana:
                os._exit(3)
    threading.Thread(target=bekle, daemon=True).start()


def sustur_bolgeleri(maske, en_az=0.15):
    """Kapının sessizliğe indirdiği (maske dışı) bölgeler: [[başlangıç sn, bitiş sn], ...]."""
    import kapi
    m = ~np.asarray(maske, bool)
    return [[round(a * 0.01, 2), round(b * 0.01, 2)] for a, b in kapi.bolut(m) if (b - a) * 0.01 >= en_az]


def isle(girdi, cikti, kapi_db=-45.0, lufs=-16.0, parca=10.0, kapi_kapali=False, log=print):
    import librosa
    import kapi
    t0 = time.time()
    print("ASAMA sidon", flush=True)
    x = coz(girdi)
    sure = len(x) / SR
    x = 0.9 * x / (np.abs(x).max() + 1e-9)
    x16 = librosa.resample(x, orig_sr=SR, target_sr=16000)
    kes = kesim_noktalari(sure, vad_bolutleri(x16), parca)
    log("parça sayısı %d (en uzun %.1f sn)" % (len(kes) - 1, max(np.diff(kes))))
    model = Sidon()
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
    y = birlestir(ys, sinir, len(x))
    del model, ys, x16          # kapıdan önce modeli bellekten at
    import gc
    gc.collect()
    t2 = time.time()
    bilgi = {}
    bolgeler = []
    if not kapi_kapali:
        print("ASAMA kapi", flush=True)
        y, maske, bilgi = kapi.uygula(y, kapi_db)
        bolgeler = sustur_bolgeleri(maske)
    print("ASAMA son", flush=True)
    y = sonlandir(y, lufs)
    sf.write(cikti, y, SR, subtype="PCM_24")
    log("bitti: %.1f sn ses, toplam %.0f sn (Sidon %.0f sn, kapı+son %.0f sn) %s" % (
        sure, time.time() - t0, t2 - t1, time.time() - t2, bilgi))
    import json
    print("SONUC " + json.dumps(dict(sure=sure, parca=len(sinir), kapi=bilgi, kapi_db=None if kapi_kapali else kapi_db,
                                     bolgeler=bolgeler, sidon_sn=t2 - t1, toplam_sn=time.time() - t0)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi")
    ap.add_argument("cikti")
    ap.add_argument("--kapi", type=float, default=-45.0, help="konuşma dışı kazanç (dB)")
    ap.add_argument("--kapi-yok", action="store_true")
    ap.add_argument("--lufs", type=float, default=-16.0)
    ap.add_argument("--parca", type=float, default=10.0, help="Sidon parça üst sınırı (sn); bellek parça boyuyla büyür (10 sn ~4.5 GB, 20 sn ~5.5 GB)")
    a = ap.parse_args()
    ana_surec_izle()
    isle(a.girdi, a.cikti, a.kapi, a.lufs, a.parca, a.kapi_yok)
