"""Round 16: score the candidate frozen by r16_select.py once on the test set, with and without the round-12 correction (uniform cap 3, tau 0.15).
Also prints the references (REF base, fine-tuned head, probes) for context; only the frozen candidate is the result."""
import json
import numpy as np
import r13_grouped as G
from r16_select import combine

Z = np.load("outputs_r7/r16_final.npz")
S = json.load(open("results_r16_select.json"))
fr = S["frozen"]
cand = (fr[0], fr[1] if isinstance(fr[1], str) else tuple(fr[1]), fr[2])
P = {"base": Z["base_T"].astype(np.float64), "head": Z["head_T"].astype(np.float64), "ftprobe": Z["ftprobe_T"].astype(np.float64), "catprobe": Z["catprobe_T"].astype(np.float64)}
rows = []
systems = [("FROZEN " + str(cand), combine(cand, P, [3, 4]))] + [(f"ref {k}", P[k]) for k in P]
print("final tags", list(Z["tags"]))
for name, p in systems:
    for st in ("none", "unif|3.0|0.15"):
        pp = G.apply(p, st)
        pr = pp.argmax(1) + 1
        u = G.ba(pr[G.unseen], G.spt[G.unseen])
        s = G.ba(pr[~G.unseen], G.spt[~G.unseen])
        lo, hi = G.block_boot(pr, G.unseen, G.blocks(100))
        r = {c: float((pr[G.unseen & (G.spt == c)] == c).mean()) for c in (1, 4, 5)}
        print(f"{name:60} {st:14} unseen {u:.4f} CI [{lo:.4f},{hi:.4f}] seen {s:.4f} gamb {r[4]:.3f} arab {r[5]:.3f} aeg {r[1]:.3f}", flush=True)
        rows.append({"system": name, "setting": st, "unseen": u, "ci": [lo, hi], "seen": s, "gamb": r[4], "arab": r[5], "aeg": r[1]})
json.dump(rows, open("results_r16_test.json", "w"), indent=1)
