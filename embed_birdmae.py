"""Round 9: Bird-MAE-Large pooled embeddings (own ViT-L loader, weights only; no repo code is executed).

Pipeline per 5 s window (clips are tiled to 5 s exactly as in the Perch extraction):
  waveform at 32 kHz -> subtract DC -> Kaldi fbank (128 mel, hanning, 10 ms shift, htk_compat) -> 498 frames
  -> pad to 512 frames with the clip minimum -> (x - mean) / (2 * std) with mean -7.2, std 4.43
  -> ViT-L/16 (24 blocks, dim 1024, 16 heads, pre-LN, sincos pos-embed stored in the weights)
  -> embedding = fc_norm(mean over the 256 patch tokens)         (config global_pool = "mean")
Clips with several windows: embedding = mean over windows. Output fp16 [n, 1024].

Layout mirrors embed_aug.py: shards of CHUNK clips in data/birdmae/<split>/<tag>.npz, written atomically and skipped
when present, so the script resumes after a shutdown.

Usage: python embed_birdmae.py [--splits train test val] [--check]
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torchaudio.compliance.kaldi import fbank

from embed_aug import AUG, subset_ids, tiled
from embed_perch import SR, load_ids
from embed_variants import load32

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models/birdmae/model.safetensors"
OUT = ROOT / "data/birdmae"
CHUNK = 1000
BATCH = 48  # windows per forward pass
MEAN, STD, TARGET = -7.2, 4.43, 512


class Block(nn.Module):
    def __init__(self, dim=1024, heads=16, ratio=4, eps=1e-6):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, dim * 3)
        self.attn.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(dim, dim * ratio)
        self.mlp.fc2 = nn.Linear(dim * ratio, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.attn.proj(a)
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class BirdMAE(nn.Module):
    def __init__(self, dim=1024, depth=24):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(1, dim, 16, 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 257, dim), requires_grad=False)
        self.blocks = nn.ModuleList([Block(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)  # unused with mean pooling, kept so every weight loads strictly
        self.fc_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):  # x [B, 1, 512, 128]
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)  # [B, 256, dim], 32 time x 8 mel patches
        x = x + self.pos_embed[:, 1:]
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(len(x), -1, -1)
        x = torch.cat([cls, x], 1)
        for blk in self.blocks:
            x = blk(x)
        return self.fc_norm(x[:, 1:].mean(1))


def load_model(device="cuda"):
    m = BirdMAE()
    m.load_state_dict(load_file(str(WEIGHTS)), strict=True)
    return m.to(device).eval()


def features(wins: np.ndarray) -> torch.Tensor:
    """[n, 160000] float32 -> [n, 1, 512, 128] normalised log-mel input."""
    out = []
    for w in wins:
        t = torch.from_numpy(w)[None]
        t = t - t.mean()
        f = fbank(t, htk_compat=True, sample_frequency=SR, use_energy=False, window_type="hanning",
                  num_mel_bins=128, dither=0.0, frame_shift=10)
        if f.shape[0] < TARGET:
            f = F.pad(f, (0, 0, 0, TARGET - f.shape[0]), value=f.min().item())
        out.append((f[:TARGET] - MEAN) / (STD * 2))
    return torch.stack(out).unsqueeze(1)


@torch.inference_mode()
def embed_windows(model, wins: np.ndarray, pool: ThreadPoolExecutor, device="cuda") -> np.ndarray:
    parts = [wins[i:i + 8] for i in range(0, len(wins), 8)]  # fbank on CPU threads
    x = torch.cat(list(pool.map(features, parts)))
    outs = []
    for b in range(0, len(x), BATCH):
        with torch.autocast("cuda", dtype=torch.float16):
            outs.append(model(x[b:b + BATCH].to(device, non_blocking=True)).float().cpu())
    return torch.cat(outs).numpy()


def run_split(model, name, ids):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    start, done = time.time(), 0
    with ThreadPoolExecutor(6) as pool:
        for c0 in range(0, len(ids), CHUNK):
            tag = f"{c0 // CHUNK:04d}"
            if (d / f"{tag}.npz").exists():
                continue
            cids = ids[c0:c0 + CHUNK]
            emb = np.zeros((len(cids), 1024), np.float32)
            for g0 in range(0, len(cids), 100):
                grp = cids[g0:g0 + 100]
                tl = list(pool.map(lambda c: tiled(load32(c)), grp))
                allw = np.concatenate(tl)
                e = embed_windows(model, allw, pool)
                k = 0
                for j, t in enumerate(tl):
                    emb[g0 + j] = e[k:k + len(t)].mean(0)
                    k += len(t)
            np.savez(d / f"{tag}.tmp.npz", ids=np.array(cids), emb=emb.astype(np.float16))
            os.replace(d / f"{tag}.tmp.npz", d / f"{tag}.npz")
            done += len(cids)
            print(f"[{name}] chunk {tag} done | {done / (time.time() - start):.1f} clips/s this run | "
                  f"clips in this run {done}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "test", "val"])
    a = ap.parse_args()
    model = load_model()
    sub = set(subset_ids())
    plan = {"train": subset_ids(), "test": load_ids("Test"), "val": load_ids("Validation"),
            "train_rest": [i for i in load_ids("Training") if i not in sub]}  # rest of the training set (round 9 step 4)
    for s in a.splits:
        print(f"[{s}] {len(plan[s])} clips", flush=True)
        run_split(model, s, plan[s])
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
