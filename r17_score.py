"""Round 17: score the pre-declared system once on the test set (METHOD.md 16.2) with block-bootstrap CI (K=100) and a paired block bootstrap
of its difference to the headline. Components are printed for reference only. Usage: python r17_score.py full2"""
import json, os, sys
import numpy as np
import r13_grouped as G

tag = sys.argv[1]
t = json.load(open("results_r17_threshold.json"))["threshold"]
assert t is not None, "rule gives no threshold: the system equals the headline"
CORR = "unif|3.0|0.15"
B = G.apply(G.bases["gate[BM,CAT,WH]"], CORR)
raw = np.load(f"outputs_r7/ft_{tag}_testprobs.npy").astype(np.float64)
F = G.apply(raw, CORR)
fire = np.isin(F.argmax(1), [3, 4]) & (F.max(1) > t)
S = B.copy()
S[fire] = F[fire]
systems = {"RULE (override)": S, "headline": B, "ref FT head": raw, "ref FT head corrected": F}
f = f"outputs_r7/r17_{tag}_probe_testprobs.npy"
if os.path.exists(f):
    p = np.load(f).astype(np.float64)
    systems.update({"ref FT probe": p, "ref FT probe corrected": G.apply(p, CORR)})
rows = []
for n, p in systems.items():
    pr = p.argmax(1) + 1
    rec = {int(c): float((pr[G.unseen & (G.spt == c)] == c).mean()) for c in range(1, 10)}
    row = {"system": n, "unseen": float(G.ba(pr[G.unseen], G.spt[G.unseen])), "ci": G.block_boot(pr, G.unseen, G.blocks(100)),
           "seen": float(G.ba(pr[~G.unseen], G.spt[~G.unseen])), "unseen_recall": rec}
    rows.append(row)
    print(f"{n:24} unseen {row['unseen']:.4f} CI [{row['ci'][0]:.3f},{row['ci'][1]:.3f}] seen {row['seen']:.4f} | " + " ".join(f"s{c}:{v:.3f}" for c, v in rec.items()))
ps, pb, grp = S.argmax(1) + 1, B.argmax(1) + 1, G.blocks(100)
rng = np.random.default_rng(0)
per = []
for c in range(1, 10):
    m = G.unseen & (G.spt == c)
    _, inv = np.unique(grp[m], return_inverse=True)
    per.append((np.bincount(inv), np.bincount(inv, weights=(ps[m] == c).astype(float) - (pb[m] == c))))
d = []
for _ in range(2000):
    v = []
    for n, h in per:
        k = rng.integers(len(n), size=len(n))
        v.append(h[k].sum() / n[k].sum())
    d.append(np.mean(v))
diff = [float(np.mean([h.sum() / n.sum() for n, h in per]))] + [float(z) for z in np.percentile(d, [2.5, 97.5])]
print("threshold", t, "| override fires on", int(fire.sum()), "test clips,", int((fire & G.unseen).sum()), "unseen")
print("RULE minus headline, paired block bootstrap: %.4f [%.4f, %.4f]" % tuple(diff), "| blocks per species", [len(n) for n, _ in per])
json.dump({"threshold": t, "rows": rows, "diff": diff, "fired": int(fire.sum())}, open(f"results_r17_test_{tag}.json", "w"), indent=1)
