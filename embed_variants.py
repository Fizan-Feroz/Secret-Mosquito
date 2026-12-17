"""Extra Perch views from the same forward pass (exploratory round 3).

Per clip (same windowing as embed_perch.py, 32 kHz, 5 s windows):
  - pool_max:   max over the 16x4 spatial grid, max over windows     -> 1536-d
  - pool_fmax:  mean over time (16), max over freq (4), mean windows -> 1536-d
  - zp:         D5 clips only (<=0.6 s): zero-padded to 5 s, single window -> 1536-d
                (replaces the tiled window used in embed_perch.py)
Output: data/perch_variants/{split}_{pool_max,pool_fmax,zp}.npy (float16), zp rows NaN for non-D5.
Training and Test only (validation is not used by the probe's test mode).
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch  # noqa: F401
from embed_perch import AUDIO, MODEL, OUT, SR, WINDOW, load_ids, make_session  # noqa: F401

VAR = Path(__file__).resolve().parent / "data/perch_variants"
BATCH = 32
WITH_ZP = False  # zero-pad pass doubles GPU work (60 clips/s); off for the time budget


def load32(file_id: str) -> np.ndarray:
    audio, sr = sf.read(AUDIO / f"{file_id}.wav", dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 8000:
        audio = soxr.resample(audio, sr, 8000)
    return soxr.resample(audio, 8000, SR)


def tiled(audio: np.ndarray) -> np.ndarray:
    count = max(1, int(np.ceil(len(audio) / WINDOW)))
    return np.resize(audio, count * WINDOW).astype(np.float32).reshape(count, WINDOW)


def zero_pad(audio: np.ndarray) -> np.ndarray:
    out = np.zeros(WINDOW, np.float32)
    n = min(len(audio), WINDOW)
    out[:n] = audio[:n]
    return out


def run_split(session, name: str):
    ids = load_ids(name.capitalize())
    n = len(ids)
    is_d5 = np.array([i.split("_")[3] == "5" for i in ids])
    pmax = np.full((n, 1536), -np.inf, np.float32)
    pfmax = np.zeros((n, 1536), np.float32)
    cnt = np.zeros(n, np.int64)
    zp = np.full((n, 1536), np.nan, np.float32)
    start = time.time()
    CH = 256
    with ThreadPoolExecutor(4) as pool:
        for c0 in range(0, n, CH):
            idx = list(range(c0, min(c0 + CH, n)))
            audios = list(pool.map(load32, [ids[i] for i in idx]))
            wins, owners, zw, zidx = [], [], [], []
            for i, a in zip(idx, audios):
                w = tiled(a)
                wins.append(w)
                owners.extend([i] * len(w))
                if WITH_ZP and is_d5[i]:
                    zw.append(zero_pad(a))
                    zidx.append(i)
            wins = np.concatenate(wins)
            for b in range(0, len(wins), BATCH):
                x = wins[b:b + BATCH]
                m = len(x)
                if m < BATCH:
                    x = np.concatenate([x, np.zeros((BATCH - m, WINDOW), np.float32)])
                emb, sp = session.run(["embedding", "spatial_embedding"], {"inputs": x})
                emb, sp = emb[:m], sp[:m]
                own = np.array(owners[b:b + m])
                pm = sp.reshape(m, -1, sp.shape[-1]).max(axis=1)
                pf = sp.mean(axis=1).max(axis=1)
                np.maximum.at(pmax, own, pm)
                np.add.at(pfmax, own, pf)
                np.add.at(cnt, own, 1)
            if zw:
                zz = np.stack(zw)
                for b in range(0, len(zz), BATCH):
                    x = zz[b:b + BATCH]
                    m = len(x)
                    if m < BATCH:
                        x = np.concatenate([x, np.zeros((BATCH - m, WINDOW), np.float32)])
                    emb = session.run(["embedding"], {"inputs": x})[0][:m]
                    zp[zidx[b:b + m]] = emb
            done = min(c0 + CH, n)
            print(f"[{name}] {done}/{n} | {done / (time.time() - start):.0f} clips/s", flush=True)
    pfmax = pfmax / cnt[:, None]
    VAR.mkdir(parents=True, exist_ok=True)
    key = name.lower()
    np.save(VAR / f"{key}_pool_max.npy", pmax.astype(np.float16))
    np.save(VAR / f"{key}_pool_fmax.npy", pfmax.astype(np.float16))
    np.save(VAR / f"{key}_zp.npy", zp.astype(np.float16))
    print(f"[{name}] saved, zp rows {int(is_d5.sum())}", flush=True)


def main():
    session = make_session()
    for name in ["Training", "Test"]:
        run_split(session, name)


if __name__ == "__main__":
    main()
