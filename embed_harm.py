"""Round 9 step 2: 102-d foreground-harmonic feature (liftered cepstrum 93 + f0 harmonics 9), written from the public
description of the winning system's extractor (read only, not run): 16 kHz mono, 1 s (zero-pad / truncate), peak-normalise,
STFT n_fft 512 hop 128, mean log-spectrum over the loudest 50% of frames, cepstrum liftered to quefrencies 13..105,
YIN f0 (150-1200 Hz) median / std / voiced fraction, harmonic amplitudes 1..6 of the whitened log spectrum at k*f0.
Output data/harm/{train,test,val}.npz (ids, harm float32 [n,102]); resumable per split."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import librosa
from scipy.signal import resample_poly

SR, NS, NFFT, HOP, FGQ = 16000, 16000, 512, 128, 0.5
QLO, QHI = int(SR / 1200), int(SR / 150)


def feat(cid):
    from embed_variants import load32
    try:
        y = resample_poly(load32(cid), 1, 2).astype(np.float32)
        y = y[:NS] if len(y) >= NS else np.pad(y, (0, NS - len(y)))
        y = y / (np.abs(y).max() + 1e-9)
        S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP)) + 1e-8
        logS = np.log(S)
        T = S.shape[1]
        fg = np.argsort(S.sum(0))[::-1][:max(3, int(FGQ * T))]
        meanlog = logS[:, fg].mean(1)
        cep = np.fft.irfft(meanlog, n=NFFT)
        lift = cep[QLO:QHI]
        f0 = librosa.yin(y, fmin=150, fmax=1200, sr=SR, frame_length=NFFT)
        f0med, f0std, voiced = float(np.median(f0)), float(np.std(f0)), len(f0) / (len(y) // HOP)
        env = np.fft.rfft(np.pad(cep[:QLO], (0, NFFT - QLO)), n=NFFT).real
        white = meanlog - env
        hr = np.zeros(6)
        for k in range(1, 7):
            b = int(round(k * f0med / (SR / NFFT)))
            if 0 <= b < len(white):
                hr[k - 1] = white[b]
        hr = hr / (np.abs(hr).max() + 1e-6)
        return np.concatenate([lift, hr, [f0med / 600, f0std / 200, voiced]]).astype(np.float32)
    except Exception:
        return np.zeros(102, np.float32)


if __name__ == "__main__":
    from embed_aug import subset_ids
    from embed_perch import load_ids
    out = Path("data/harm"); out.mkdir(parents=True, exist_ok=True)
    plan = {"train": subset_ids(), "test": load_ids("Test"), "val": load_ids("Validation")}
    with ProcessPoolExecutor(8) as ex:
        for s, ids in plan.items():
            if (out / f"{s}.npz").exists():
                continue
            h = np.stack(list(ex.map(feat, ids, chunksize=200)))
            np.savez(out / f"{s}.tmp.npz", ids=np.array(ids), harm=h)
            (out / f"{s}.tmp.npz").replace(out / f"{s}.npz")
            print(s, h.shape, "zero rows", int((np.abs(h).sum(1) == 0).sum()), flush=True)
