"""Embed mosquito clips with Perch 2.0 (ONNX) on the GPU.

Windowing (same for every domain):
  - resample to 32 kHz
  - clips shorter than 5 s are repeated (tiled) to fill the window, not zero-padded
  - longer clips are cut into 5 s windows; a short last window is filled from the clip start
  - window embeddings are averaged per clip

Usage:
  python embed_perch.py --smoke          # 1000 random training clips, speed and sanity checks
  python embed_perch.py                  # all splits, saved to data/perch_embeddings/
"""
import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch  # noqa: F401  (loads the CUDA DLLs that onnxruntime needs)
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
AUDIO = ROOT / "CD-MSC/Development_data/raw_audio"
META = ROOT / "CD-MSC/Development_data/metadata"
MODEL = ROOT / "models/perch/perch_v2_no_dft.onnx"
OUT = ROOT / "data/perch_embeddings"
SR = 32000
WINDOW = 160000


def windows(file_id: str) -> np.ndarray:
    audio, sr = sf.read(AUDIO / f"{file_id}.wav", dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    # Most clips are 8 kHz, a few 44.1/48 kHz. Cut all to 8 kHz first so that
    # bandwidth does not reveal the recording domain.
    if sr != 8000:
        audio = soxr.resample(audio, sr, 8000)
    audio = soxr.resample(audio, 8000, SR)
    count = max(1, int(np.ceil(len(audio) / WINDOW)))
    return np.resize(audio, count * WINDOW).astype(np.float32).reshape(count, WINDOW)


def make_session(provider: str = "CUDAExecutionProvider") -> ort.InferenceSession:
    session = ort.InferenceSession(str(MODEL), providers=[provider])
    assert session.get_providers()[0] == provider, session.get_providers()
    return session


def embed(session, file_ids, batch: int, tag: str) -> np.ndarray:
    out = np.zeros((len(file_ids), 1536), dtype=np.float32)
    counts = np.zeros(len(file_ids), dtype=np.int64)
    buffer, owners = [], []

    def flush(n):
        x = np.stack(buffer[:n])
        if n < batch:  # keep one input shape so GPU memory is not re-planned
            x = np.concatenate([x, np.zeros((batch - n, WINDOW), np.float32)])
        emb = session.run(["embedding"], {"inputs": x})[0][:n]
        np.add.at(out, owners[:n], emb)
        np.add.at(counts, owners[:n], 1)
        del buffer[:n], owners[:n]

    start = time.time()
    with ThreadPoolExecutor(4) as pool:
        for chunk in range(0, len(file_ids), 512):
            for i, w in enumerate(pool.map(windows, file_ids[chunk:chunk + 512]), start=chunk):
                buffer.extend(w)
                owners.extend([i] * len(w))
                while len(buffer) >= batch:
                    flush(batch)
            done = min(chunk + 512, len(file_ids))
            rate = done / (time.time() - start)
            print(f"[{tag}] {done}/{len(file_ids)} | {rate:.0f} clips/s", flush=True)
    if buffer:
        flush(len(buffer))
    assert (counts > 0).all()
    return out / counts[:, None]


def load_ids(name: str):
    return [x.strip().removesuffix(".wav") for x in (META / f"{name}_ids.txt").read_text().splitlines() if x.strip()]


def smoke(batch: int):
    ids = random.Random(42).sample(load_ids("Training"), 1000)
    session = make_session()
    emb = embed(session, ids, batch, "smoke")
    norms = np.linalg.norm(emb, axis=1)
    unit = emb / norms[:, None]
    species = np.array([i.split("_")[1] for i in ids])
    sim = unit @ unit.T
    same = species[:, None] == species[None, :]
    np.fill_diagonal(same, False)
    other = species[:, None] != species[None, :]
    print(f"norm min/mean/max {norms.min():.3f}/{norms.mean():.3f}/{norms.max():.3f}")
    print(f"cosine same species {sim[same].mean():.3f} | different species {sim[other].mean():.3f}")
    x = np.concatenate([windows(i)[:1] for i in ids[:8]])
    gpu = session.run(["embedding"], {"inputs": x})[0]
    cpu = make_session("CPUExecutionProvider").run(["embedding"], {"inputs": x})[0]
    print(f"GPU vs CPU max abs diff {np.abs(gpu - cpu).max():.2e} (value scale {np.abs(cpu).max():.2f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.smoke:
        smoke(args.batch)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    session = make_session()
    for name in ["Training", "Validation", "Test"]:
        path = OUT / f"{name.lower()}.npy"
        if path.exists():
            print(f"{path.name} exists, skipping")
            continue
        ids = load_ids(name)
        emb = embed(session, ids, args.batch, name.lower())
        (OUT / f"{name.lower()}_ids.txt").write_text("\n".join(ids))
        np.save(path, emb.astype(np.float16))


if __name__ == "__main__":
    main()
