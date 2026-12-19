"""Round 14: score the frozen site-balanced REF (3 members x 3 seeds, domain-balanced weights, cap 20) once on the test set, plus the
validation-set guard (balanced accuracy on seen-domain validation clips, which the test set is not used for).
Usage: python r14_test.py "<setting1>" "<setting2>" ...   settings: none | glob|tau | unif|cap|tau (frozen BEFORE this run)
Outputs a table; block-bootstrap CI (K=100 blocks of consecutive clip indices) for the unseen BA."""
import sys, json
import numpy as np
import probe
import r13_grouped as G
from r9_combine import load_probs

OUT = "outputs_r7/"
UNSEEN = {1: 3, 2: 2, 3: 1, 4: 1, 5: 1, 6: 4, 7: 3, 8: 2, 9: 4}
settings = sys.argv[1:] or ["none"]
members = ["dom20_coral", "dom20_ep60", "dom20_w1024"]
pt = np.mean([np.load(f"{OUT}{m}_seedprobs.npy").mean(0) for m in members], 0)
pv = np.mean([np.load(f"{OUT}{m}_valprobs.npy").mean(0) for m in members], 0)
np.save(OUT + "DOM20_testprobs.npy", pt.astype(np.float32))
probe.FEAT = "pool_max"
_, spv, dmv = probe.load("validation")
unv = np.array([UNSEEN[int(s)] == int(d) for s, d in zip(spv, dmv)])
REF = load_probs("REF")
bases = {"dom20 REF": pt, "dom20 gate[BM,CAT,WH]": G.gate(pt, [load_probs("BMens"), load_probs("CATFens"), load_probs("REFwh")]),
         "old REF": REF, "old gate[BM,CAT,WH]": G.bases["gate[BM,CAT,WH]"]}
rows = []
for bn, b in bases.items():
    for st in settings:
        p = G.apply(b, st)
        pr = p.argmax(1) + 1
        u = G.ba(pr[G.unseen], G.spt[G.unseen])
        s = G.ba(pr[~G.unseen], G.spt[~G.unseen])
        lo, hi = G.block_boot(pr, G.unseen, G.blocks(100))
        r = {c: float((pr[G.unseen & (G.spt == c)] == c).mean()) for c in (1, 4, 5)}
        row = {"base": bn, "setting": st, "unseen": u, "ci": [lo, hi], "seen": s, "gamb": r[4], "arab": r[5], "aeg": r[1]}
        if bn.startswith("dom20 REF") and st == "none":
            pvr = pv.argmax(1) + 1
            row["val_seen_BA"] = G.ba(pvr[~unv], spv[~unv])
            row["val_unseen_BA"] = G.ba(pvr[unv], spv[unv])
        rows.append(row)
        print(f"{bn:24} {st:14} unseen {u:.4f} CI [{lo:.4f},{hi:.4f}] seen {s:.4f} gamb {r[4]:.3f} arab {r[5]:.3f} aeg {r[1]:.3f}", row.get("val_seen_BA", ""), flush=True)
json.dump(rows, open("results_r14_test.json", "w"), indent=1)
