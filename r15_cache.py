"""Round 15: cache Bird-MAE input spectrograms (first 5 s window of each clip, tiled if shorter) as fp16 memmaps so that fine-tuning does not
recompute the Kaldi fbank. Same audio path as embed_birdmae.py (8 kHz, then 32 kHz, tiling, DC removal, Kaldi fbank 128 mel, pad to 512 frames,
(x + 7.2) / 8.86).  Splits: train = the 31,308-clip subset (embed_aug.subset_ids), test = all test clips, val = 6,000 random validation clips
(numpy default_rng(0)).  Output: data/bm_fbank/{train,test,val}.f16 (N x 512 x 128) and {split}_ids.txt."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from embed_aug import subset_ids, tiled
from embed_perch import load_ids
from embed_variants import load32
from embed_birdmae import features

OUT = Path("data/bm_fbank")
OUT.mkdir(parents=True, exist_ok=True)
val_all = [i.removesuffix(".wav") for i in load_ids("Validation")]
rng = np.random.default_rng(0)
val_ids = [val_all[i] for i in sorted(rng.choice(len(val_all), 6000, replace=False))]
plans = {"train": [i.removesuffix(".wav") for i in subset_ids()], "val": val_ids, "test": [i.removesuffix(".wav") for i in load_ids("Test")]}


def one(cid):
    w = tiled(load32(cid))[:1]
    return features(w)[0, 0].numpy().astype(np.float16)


for split in sys.argv[1:] or ["train", "val", "test"]:
    ids = plans[split]
    (OUT / f"{split}_ids.txt").write_text("\n".join(ids))
    mm = np.lib.format.open_memmap(OUT / f"{split}.npy", mode="w+", dtype=np.float16, shape=(len(ids), 512, 128))
    with ThreadPoolExecutor(8) as pool:
        for c0 in range(0, len(ids), 800):
            mm[c0:c0 + 800] = np.stack(list(pool.map(one, ids[c0:c0 + 800])))
            if (c0 // 800) % 5 == 0:
                print(split, c0, len(ids), flush=True)
    mm.flush()
    del mm
    (OUT / f"{split}.done").write_text("ok")
    print(split, "done", flush=True)
