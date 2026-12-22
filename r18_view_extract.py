"""Round 18 part 2: Perch embeddings of the filtered views ("bp", "nr") for the 31k training subset and the validation clips used for selection
(the 6,000-clip validation subset of round 15 plus all D1-D4 validation clips). Test clips only with --test (after a pass).  python r18_view_extract.py bp nr"""
import sys
from pathlib import Path
import numpy as np
from embed_aug import subset_ids
from embed_perch import load_ids, make_session
import r18_lib as L
O = Path("data/r18"); S = make_session(); views = [a for a in sys.argv[1:] if not a.startswith("--")]
sub = Path("data/bm_fbank/val_ids.txt").read_text().split("\n")
val = sub + [i for i in load_ids("Validation") if i.split("_")[3] != "5" and i not in set(sub)]
(O / "sel_val_ids.txt").write_text("\n".join(val))
for v in views:
    for name, ids in ([("test", load_ids("Test"))] if "--test" in sys.argv else [("val", val), ("train", subset_ids())]):
        f = O / f"{v}_{name}.npy"
        if not f.exists():
            np.save(f, L.perch(S, ids, v, tag=name + " ")); print("saved", f, flush=True)
print("VIEWS DONE", flush=True)
