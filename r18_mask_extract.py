"""Round 18 part 1: embeddings of masked clips. No test clip is read.
Validation: up to 400 D5 clips of each species present in D5 (seed 0) plus all 182 D1-D4 validation clips -> Perch, Perch of the whitened view, Bird-MAE.
Training (for the retrained read-out): 500 D5 clips per species from the 31k subset (seed 0) -> Perch only."""
from pathlib import Path
import numpy as np
from embed_perch import load_ids, make_session
from embed_aug import subset_ids
from embed_birdmae import load_model
import r18_lib as L

O = Path("data/r18"); O.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def pick(ids, n):
    out = []
    for s in (1, 2, 3, 4, 5, 7):
        p = [i for i in ids if i.split("_")[1] == str(s) and i.split("_")[3] == "5"]
        out += [p[k] for k in sorted(rng.choice(len(p), min(n, len(p)), replace=False))]
    return out


val = load_ids("Validation")
V = pick(val, 400) + [i for i in val if i.split("_")[3] != "5"]
T = pick(subset_ids(), 500)
(O / "mask_val_ids.txt").write_text("\n".join(V)); (O / "mask_train_ids.txt").write_text("\n".join(T))
S = make_session()
M = load_model()
for v in ("orig", "stop4000", "pass4000", "stop2500", "pass2500", "floor"):
    if (O / f"mask_{v}.npz").exists():
        continue
    d = dict(perch=L.perch(S, V, v), perch_wh=L.perch(S, V, v, wh=True), bm=L.birdmae(M, V, v), tr=L.perch(S, T, v, tag="train "))
    np.savez(O / f"mask_{v}.npz", **d)
    print("saved", v, flush=True)
print("MASK DONE", flush=True)
