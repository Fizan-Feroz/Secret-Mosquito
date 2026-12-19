"""Round 15: score the frozen fine-tuned Bird-MAE (K=2, lr_bb 1e-5, 2 epochs; chosen on mimic cells + validation seen BA) once on the test set.
Frozen before scoring: (1) fine-tuned head alone, (2) as an extra voter in the gate [BMens, CATFens, REFwh, FT] on the REF base, each plain and with the
round-12 uniform-target correction (cap 3, tau 0.15)."""
import json
import numpy as np
import r13_grouped as G
from r9_combine import load_probs

FT = np.load("outputs_r7/ft_final_K2_testprobs.npy").astype(np.float64)
BM, CAT, WH, REF = load_probs("BMens"), load_probs("CATFens"), load_probs("REFwh"), load_probs("REF")
systems = {"FT head alone": FT, "REF (reference)": REF, "gate[BM,CAT,WH] (reference)": G.gate(REF, [BM, CAT, WH]),
           "gate[BM,CAT,WH,FT]": G.gate(REF, [BM, CAT, WH, FT]), "gate[FT,WH]": G.gate(REF, [FT, WH]), "REF + FT avg 0.5": 0.5 * REF + 0.5 * FT}
rows = []
for name, p in systems.items():
    for st in ("none", "unif|3.0|0.15"):
        pp = G.apply(p, st)
        pr = pp.argmax(1) + 1
        u = G.ba(pr[G.unseen], G.spt[G.unseen])
        s = G.ba(pr[~G.unseen], G.spt[~G.unseen])
        lo, hi = G.block_boot(pr, G.unseen, G.blocks(100))
        r = {c: float((pr[G.unseen & (G.spt == c)] == c).mean()) for c in (1, 4, 5)}
        print(f"{name:30} {st:14} unseen {u:.4f} CI [{lo:.4f},{hi:.4f}] seen {s:.4f} gamb {r[4]:.3f} arab {r[5]:.3f} aeg {r[1]:.3f}", flush=True)
        rows.append({"system": name, "setting": st, "unseen": u, "ci": [lo, hi], "seen": s, "gamb": r[4], "arab": r[5], "aeg": r[1]})
json.dump(rows, open("results_r15_test.json", "w"), indent=1)
