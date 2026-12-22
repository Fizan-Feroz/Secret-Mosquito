"""Round 18: waveform filters (applied at the common 8 kHz rate, before the 32 kHz resampling) and embedding extraction.
Every clip is first brought to 8 kHz exactly as in embed_variants.load32, so nothing exists above 4,000 Hz. Therefore
  "band-stop 200-4000 Hz" = keep only 0-200 Hz, and "band-pass 200-4000 Hz" = high-pass at 200 Hz.
Filters are zero-phase FFT masks with 40 Hz raised-cosine edges (the passband edge is at the named frequency; the transition is outside the kept
band), on the clip padded by reflection. The output is rescaled to the RMS of the unfiltered clip.
  stop4000 : remove 200-4000 Hz        pass4000 : keep 200-4000 Hz
  stop2500 : remove 200-2500 Hz        pass2500 : keep 200-2500 Hz   (leaves 0-200 and 2500-4000 Hz as background)
  floor    : Gaussian noise with the clip's floor spectrum (time-median magnitude, then a 400 Hz running 25th percentile over frequency):
             background colour and level only, no tone, no timing
  bp       : same as pass4000 (the part 2 candidate)
  nr       : bp, then noise-floor subtraction: floor as above; gain = sqrt(max(1 - (1.5 floor/|Z|)^2, 0.1^2)) per STFT bin (never above 1)"""
from concurrent.futures import ThreadPoolExecutor
import hashlib, time
import numpy as np
import soundfile as sf
import soxr
from scipy.ndimage import percentile_filter
from scipy.signal import istft, stft
from embed_perch import AUDIO, SR, WINDOW
from embed_aug import tiled, whiten

FS = 8000


def load8(cid):
    a, sr = sf.read(AUDIO / f"{cid}.wav", dtype="float32", always_2d=True)
    a = a.mean(1)
    return a if sr == FS else soxr.resample(a, sr, FS)


def rms(a):
    return float(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-12)


def ramp(f, lo, hi):
    """0 below lo, 1 above hi, raised cosine between."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip((f - lo) / (hi - lo), 0, 1))


def fftmask(a, fn):
    p = min(len(a) - 1, 1600)
    b = np.pad(a, p, mode="reflect") if p > 0 else a
    f = np.fft.rfftfreq(len(b), 1 / FS)
    out = np.fft.irfft(np.fft.rfft(b) * fn(f), len(b))
    return out[p:p + len(a)]


KEEP = {"stop4000": lambda f: 1 - ramp(f, 200, 240), "pass4000": lambda f: ramp(f, 160, 200),
        "stop2500": lambda f: (1 - ramp(f, 200, 240)) + ramp(f, 2460, 2500), "pass2500": lambda f: ramp(f, 160, 200) * (1 - ramp(f, 2500, 2540))}


def nper_of(a):
    return int(min(512, max(32, 2 ** int(np.floor(np.log2(max(len(a), 32)))))))


def floor_spec(Z, n):
    m = np.median(np.abs(Z), axis=1)
    k = max(3, int(round(400 / (FS / n))) | 1)
    return percentile_filter(m, 25, size=k, mode="reflect")


def view8(a, view, cid=""):
    if view == "orig" or len(a) < 64:
        return a
    if view in KEEP:
        y = fftmask(a, KEEP[view])
    elif view == "floor":
        n = nper_of(a)
        fl = floor_spec(stft(a, FS, nperseg=n, noverlap=n * 3 // 4)[2], n)
        rng = np.random.default_rng(int(hashlib.md5(cid.encode()).hexdigest()[:8], 16))
        f = np.fft.rfftfreq(len(a), 1 / FS)
        y = np.fft.irfft(np.fft.rfft(rng.standard_normal(len(a))) * np.interp(f, np.linspace(0, FS / 2, len(fl)), fl), len(a))
    elif view in ("bp", "nr"):
        y = fftmask(a, KEEP["pass4000"])
        if view == "nr":
            n = nper_of(a)
            _, _, Z = stft(y, FS, nperseg=n, noverlap=n * 3 // 4)
            # floor from the band only: bins below 200 Hz are empty after the band-pass, so extend the first in-band value downwards
            lo = int(np.ceil(200 / (FS / n)))
            fl = np.empty(Z.shape[0])
            fl[lo:] = floor_spec(Z[lo:], n)
            fl[:lo] = fl[lo]
            g = np.sqrt(np.maximum(1 - (1.5 * fl[:, None] / (np.abs(Z) + 1e-12)) ** 2, 0.01))
            y = istft(Z * g, FS, nperseg=n, noverlap=n * 3 // 4)[1][:len(a)]
            y = np.pad(y, (0, len(a) - len(y)))
    else:
        raise ValueError(view)
    return (y * (rms(a) / rms(y))).astype(np.float32)


def wins(cid, view, wh=False):
    x = soxr.resample(view8(load8(cid), view, cid).astype(np.float32), FS, SR)
    return tiled(whiten(x) if wh else x)


def perch(session, ids, view, wh=False, batch=32, tag=""):
    """Perch max-pool embedding (max over the 16x4 grid, then over windows), as pool_max."""
    out = np.full((len(ids), 1536), -np.inf, np.float32)
    t0, nw = time.time(), 0
    with ThreadPoolExecutor(8) as pool:
        for g in range(0, len(ids), 256):
            ws = list(pool.map(lambda c: wins(c, view, wh), ids[g:g + 256]))
            own = np.concatenate([np.full(len(w), g + j) for j, w in enumerate(ws)])
            W = np.concatenate(ws)
            for b in range(0, len(W), batch):
                x = W[b:b + batch]
                m = len(x)
                if m < batch:
                    x = np.concatenate([x, np.zeros((batch - m, WINDOW), np.float32)])
                s = session.run(["spatial_embedding"], {"inputs": x})[0][:m]
                np.maximum.at(out, own[b:b + m], s.reshape(m, -1, s.shape[-1]).max(1))
            nw += len(W)
            if (g // 256) % 8 == 7:
                print(f"[{tag}{view}{' wh' if wh else ''}] {g + len(ws)}/{len(ids)} {nw / (time.time() - t0):.0f} windows/s", flush=True)
    return out


def birdmae(model, ids, view):
    from embed_birdmae import embed_windows
    out = np.zeros((len(ids), 1024), np.float32)
    with ThreadPoolExecutor(8) as pool:
        for g in range(0, len(ids), 128):
            ws = list(pool.map(lambda c: wins(c, view), ids[g:g + 128]))
            e = embed_windows(model, np.concatenate(ws), pool)
            k = 0
            for j, w in enumerate(ws):
                out[g + j] = e[k:k + len(w)].mean(0)
                k += len(w)
    return out
