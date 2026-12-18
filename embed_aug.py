"""Round 8: device-response augmentation before Perch, resumable extraction.

Views per clip (computed on the 32 kHz waveform before tiling/windowing, same windowing as embed_perch.py):
  clean  - the original waveform; saves the FULL spatial map (16 x 4 x 1536, float16) element-max over windows
  eq1/eq2 - two random EQ copies (6-10 random bands, +-6 to 12 dB, PCHIP-smoothed over log frequency,
            plus optional random low/high shelf); training split only, never test. Level kept at the clip RMS.
  wh     - spectral background whitening: divide the STFT by a median-filtered (about 1.5 kHz wide) version of the
           clip's RMS spectrum, which removes broadband spectral colour but keeps narrow wingbeat harmonics.
Each view's max-pool vector is the max over the 16x4 grid, then max over windows (same as pool_max).
Microphone impulse responses are not used (no public IR set was fetched); random EQ and shelves stand in.

Work is split into shards of CHUNK clips written atomically to data/perch_aug/<split>/<chunk>.{npz,spatial.npy};
existing shards are skipped, so the script resumes cleanly after a shutdown.

Usage: python embed_aug.py [--splits train test val] [--limit-chunks N]
"""
import argparse
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch  # noqa: F401
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.signal import istft, stft

from embed_perch import SR, WINDOW, load_ids, make_session
from embed_variants import load32

ROOT = Path(__file__).resolve().parent
AUG = ROOT / "data/perch_aug"
CHUNK = 1000
BATCH = 32
SUBSET_D5 = 30000
GROUP = 250


def rng_for(cid: str, copy: int):
    return np.random.default_rng(int(hashlib.md5(f"{cid}_{copy}".encode()).hexdigest()[:8], 16))


def rms(a):
    return float(np.sqrt(np.mean(a * a)) + 1e-9)


def random_eq(audio: np.ndarray, rng) -> np.ndarray:
    n = len(audio)
    f = np.fft.rfftfreq(n, 1 / SR)
    nb = int(rng.integers(6, 11))
    centers = np.geomspace(60, 4000, nb)
    mag = rng.uniform(6, 12, nb)
    gains = mag * rng.choice([-1.0, 1.0], nb)
    logf = np.log(np.maximum(f, 20.0))
    g = PchipInterpolator(np.log(centers), gains, extrapolate=True)(logf)
    g = np.where(f < centers[0], gains[0], np.where(f > centers[-1], gains[-1], g))
    if rng.random() < 0.5:  # low shelf
        corner = rng.uniform(100, 600)
        g = g + rng.uniform(-12, 12) / (1 + np.exp((logf - np.log(corner)) * 4))
    if rng.random() < 0.5:  # high shelf
        corner = rng.uniform(800, 3000)
        g = g + rng.uniform(-12, 12) / (1 + np.exp(-(logf - np.log(corner)) * 4))
    g = np.clip(g, -18, 18)
    out = np.fft.irfft(np.fft.rfft(audio) * 10 ** (g / 20), n).astype(np.float32)
    return out * (rms(audio) / rms(out))


def whiten(audio: np.ndarray) -> np.ndarray:
    nper = int(min(1024, max(64, 2 ** int(np.floor(np.log2(max(len(audio), 64)))))))
    _, _, z = stft(audio, fs=SR, nperseg=nper, noverlap=nper * 3 // 4)
    spec = np.sqrt(np.mean(np.abs(z) ** 2, axis=1))  # RMS spectrum over time
    k = max(3, int(round(1500 / (SR / nper))) | 1)
    bg = median_filter(spec, size=k, mode="reflect")
    bg = np.maximum(bg, 1e-3 * bg.max() + 1e-12)
    _, out = istft(z / bg[:, None], fs=SR, nperseg=nper, noverlap=nper * 3 // 4)
    out = out[: len(audio)]
    if len(out) < len(audio):
        out = np.pad(out, (0, len(audio) - len(out)))
    out = out.astype(np.float32)
    return out * (rms(audio) / rms(out))


def tiled(audio: np.ndarray) -> np.ndarray:
    count = max(1, int(np.ceil(len(audio) / WINDOW)))
    return np.resize(audio, count * WINDOW).astype(np.float32).reshape(count, WINDOW)


def make_views(item):
    cid, views = item
    audio = load32(cid)
    out = {"clean": tiled(audio)}
    if "eq1" in views:
        out["eq1"] = tiled(random_eq(audio, rng_for(cid, 1)))
    if "eq2" in views:
        out["eq2"] = tiled(random_eq(audio, rng_for(cid, 2)))
    if "wh" in views:
        out["wh"] = tiled(whiten(audio))
    return out


def subset_ids():
    f = AUG / "train_subset_ids.txt"
    if f.exists():
        return f.read_text().split()
    ids = load_ids("Training")
    sp = np.array([int(i.split("_")[1]) for i in ids])
    dom = np.array([int(i.split("_")[3]) for i in ids])
    rng = np.random.default_rng(0)
    pick = list(np.flatnonzero(dom != 5))  # all non-D5 training clips
    d5 = np.flatnonzero(dom == 5)
    cap = SUBSET_D5 // 9  # species-balanced D5 sample
    chosen = []
    for s in range(1, 10):
        pool = d5[sp[d5] == s]
        chosen.extend(rng.choice(pool, min(cap, len(pool)), replace=False))
    rest = SUBSET_D5 - len(chosen)
    if rest > 0:
        left = np.setdiff1d(d5, np.array(chosen))
        chosen.extend(rng.choice(left, rest, replace=False))
    pick = sorted(set(pick) | set(int(i) for i in chosen))
    AUG.mkdir(parents=True, exist_ok=True)
    out = [ids[i] for i in pick]
    f.write_text("\n".join(out))
    return out


def run_split(session, name, ids, views):
    d = AUG / name
    d.mkdir(parents=True, exist_ok=True)
    start, done = time.time(), 0
    with ThreadPoolExecutor(6) as pool:
        for c0 in range(0, len(ids), CHUNK):
            tag = f"{c0 // CHUNK:04d}"
            if (d / f"{tag}.npz").exists():
                continue
            cids = ids[c0:c0 + CHUNK]
            maxes = {v: np.full((len(cids), 1536), -np.inf, np.float32) for v in views if v != "clean"}
            spatial = np.full((len(cids), 16, 4, 1536), -np.inf, np.float32)
            for g0 in range(0, len(cids), GROUP):
                vds = list(pool.map(make_views, [(c, views) for c in cids[g0:g0 + GROUP]]))
                wins, owner = [], []
                for j, vd in enumerate(vds):
                    for v, w in vd.items():
                        wins.append(w)
                        owner.extend([(g0 + j, v)] * len(w))
                allw = np.concatenate(wins)
                for b in range(0, len(allw), BATCH):  # batches run across clips and views, so no padding waste
                    x = allw[b:b + BATCH]
                    m = len(x)
                    if m < BATCH:
                        x = np.concatenate([x, np.zeros((BATCH - m, WINDOW), np.float32)])
                    sp = session.run(["spatial_embedding"], {"inputs": x})[0][:m]
                    for k in range(m):
                        j, v = owner[b + k]
                        if v == "clean":
                            spatial[j] = np.maximum(spatial[j], sp[k])
                        else:
                            maxes[v][j] = np.maximum(maxes[v][j], sp[k].max(axis=(0, 1)))
            clean_max = spatial.max(axis=(1, 2))
            np.save(d / f"{tag}.spatial.tmp.npy", spatial.astype(np.float16))
            os.replace(d / f"{tag}.spatial.tmp.npy", d / f"{tag}.spatial.npy")
            np.savez(d / f"{tag}.tmp.npz", ids=np.array(cids), clean_max=clean_max.astype(np.float16),
                     **{f"{v}_max": a.astype(np.float16) for v, a in maxes.items()})
            os.replace(d / f"{tag}.tmp.npz", d / f"{tag}.npz")
            done += len(cids)
            print(f"[{name}] chunk {tag} done | {done / (time.time() - start):.1f} clips/s this run | "
                  f"clips in this run {done}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "test", "val"])
    a = ap.parse_args()
    session = make_session()
    plan = {"train": ("train", subset_ids(), ["clean", "eq1", "eq2", "wh"]),
            "test": ("test", load_ids("Test"), ["clean", "wh"]),
            "val": ("val", load_ids("Validation"), ["clean", "wh"])}
    for s in a.splits:
        name, ids, views = plan[s]
        print(f"[{name}] {len(ids)} clips, views {views}", flush=True)
        run_split(session, name, ids, views)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
