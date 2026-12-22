"""Round 17: extend the Bird-MAE spectrogram cache (r15_cache.py, identical audio path) with
  train_rest : the 182,339 training clips outside the 31,308-clip subset (training_ids.txt order)
  valnd      : every validation clip outside D5 (182 clips; some are also in the 6,000-clip val cache)
Resumable: progress is stored after every 4,000 clips. Output: data/bm_fbank/{train_rest,valnd}.npy and *_ids.txt."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
from embed_aug import tiled
from embed_perch import load_ids
from embed_variants import load32
from embed_birdmae import features

OUT = Path("data/bm_fbank")


def one(cid):
    return features(tiled(load32(cid))[:1])[0, 0].numpy().astype(np.float16)


sub = set((OUT / "train_ids.txt").read_text().split("\n"))
plans = {"valnd": [i for i in load_ids("Validation") if i.split("_")[3] != "5"],
         "train_rest": [i for i in load_ids("Training") if i not in sub]}
for split, ids in plans.items():
    f, prog = OUT / f"{split}.npy", OUT / f"{split}.progress"
    (OUT / f"{split}_ids.txt").write_text("\n".join(ids))
    start = int(prog.read_text()) if prog.exists() and f.exists() else 0
    mm = np.load(f, mmap_mode="r+") if start else np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(len(ids), 512, 128))
    t0 = time.time()
    with ThreadPoolExecutor(10) as pool:
        for c0 in range(start, len(ids), 800):
            mm[c0:c0 + 800] = np.stack(list(pool.map(one, ids[c0:c0 + 800])))
            if (c0 // 800) % 5 == 4:
                mm.flush()
                prog.write_text(str(c0 + 800))
                print(split, c0 + 800, len(ids), f"{(c0 + 800 - start) / (time.time() - t0):.0f} clips/s", flush=True)
    mm.flush()
    del mm
    (OUT / f"{split}.done").write_text("ok")
    print(split, "done", len(ids), flush=True)
