"""Round 6: zero-padded windowing for very short clips, max-pooled Perch features (exploratory).

Rule (by length only, no domain label, same for train and test): a clip of at most 1 s
(all D5 clips are <= 0.6 s) is zero-padded to one 5 s window instead of tiled.
Two features from the same forward pass:
  zpmax  - max over the whole 16x4 spatial grid
  zpmask - max over only the time frames that hold signal
Longer clips keep their existing tiled pool_max row.
Output: data/perch_variants/{training,test}_{zpmax,zpmask}.npy
"""
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch  # noqa: F401  (loads the CUDA DLLs)

from embed_perch import SR, WINDOW, load_ids, make_session
from embed_variants import VAR, load32, zero_pad

LIMIT = SR  # 1 s
BATCH = 32
CHUNK = 512


def run_split(session, name: str):
    ids = load_ids(name)
    key = name.lower()
    n = len(ids)
    base = np.load(VAR / f"{key}_pool_max.npy")
    assert len(base) == n
    out_full, out_mask = base.copy(), base.copy()
    done_pad = 0
    start = time.time()
    with ThreadPoolExecutor(8) as pool:
        for c0 in range(0, n, CHUNK):
            audios = list(pool.map(load32, ids[c0:c0 + CHUNK]))
            short = [(c0 + j, a) for j, a in enumerate(audios) if len(a) <= LIMIT]
            for b in range(0, len(short), BATCH):
                part = short[b:b + BATCH]
                m = len(part)
                x = np.zeros((BATCH, WINDOW), np.float32)
                for k, (_, a) in enumerate(part):
                    x[k] = zero_pad(a)
                sp = session.run(["spatial_embedding"], {"inputs": x})[0][:m]  # (m,16,4,1536)
                for k, (i, a) in enumerate(part):
                    frames = max(1, math.ceil(len(a) / WINDOW * sp.shape[1]))
                    out_full[i] = sp[k].max(axis=(0, 1))
                    out_mask[i] = sp[k, :frames].max(axis=(0, 1))
            done_pad += len(short)
            done = min(c0 + CHUNK, n)
            print(f"[{name}] {done}/{n} | padded {done_pad} | {done / (time.time() - start):.0f} clips/s", flush=True)
    for tag, arr in (("zpmax", out_full), ("zpmask", out_mask)):
        assert np.isfinite(arr.astype(np.float32)).all()
        np.save(VAR / f"{key}_{tag}.npy", arr)
    print(f"[{name}] saved, padded {done_pad}", flush=True)


def main():
    session = make_session()
    for name in ["Test", "Training"]:
        run_split(session, name)


if __name__ == "__main__":
    main()
