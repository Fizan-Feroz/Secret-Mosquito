"""Round 10 final selection (label-free candidates only; test labels are used only to score, halves A/B as before).
base (Perch REF variants, unanimous gates with Bird-MAE / concat / whitened voters, weighted-loss members)
 -> domain-conditional prior correction (domain classifiers trained on training clips only; tau grid)
 -> optional specialist (probe on Perch+Bird-MAE trained on {aegypti, quinquefasciatus, gambiae, arabiensis, pipiens}) that
    replaces ('repl') or is averaged ('avg') with the base where the corrected base argmax is one of those species.
Pick on A -> report B with bootstrap CI; pick on B -> report A; cross-fit mean; number of candidates."""
import json, itertools
import numpy as np
import probe, protocol as P
from r9_combine import load_probs

OUT = "outputs_r7/"
ids, spt, dmt, unseen = P.test_meta()
half = P.load_half()
probe.FEAT = "pool_max"
sp_tr, dm_tr = probe.load("training")[1:]
C = np.ones((5, 9))
for s, d in zip(sp_tr, dm_tr): C[d - 1, s - 1] += 1
shift = np.log(C / C.sum(1, keepdims=True)) - np.log(C.sum(0) / C.sum())[None]
Q = {"mlp": np.load(OUT + "domq_test_mlp.npy").astype(np.float64), "C0.5": np.load(OUT + "domq_test_C0.5.npy").astype(np.float64)}
CORR = {k: q @ shift for k, q in Q.items()}
def sm(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def gate(base, vs, tau=0.0):
    am = np.stack([v.argmax(1) for v in vs], 1); cf = np.stack([v.max(1) for v in vs], 1)
    fire = (am == am[:, :1]).all(1) & (cf.min(1) > tau); out = base.copy(); out[fire] = np.mean([v[fire] for v in vs], 0); return out
L = lambda n: load_probs(n)
REF, REFv, BM, BMF, CAT, WH = (L(n) for n in ("REF", "REFview", "BMens", "BMFens", "CATFens", "REFwh"))
bases = {"REF": REF, "REFview": REFv, "gate[BM,WH]": gate(REF, [BM, WH]), "gate[BMF,WH]": gate(REF, [BMF, WH]),
         "gate[CAT,WH]": gate(REF, [CAT, WH]), "gate[BM,CAT,WH]": gate(REF, [BM, CAT, WH]), "gate[BMF,CAT,WH]": gate(REF, [BMF, CAT, WH]),
         "REF+wclass": (REF + L("w_class")) / 2, "REF+wfocal": (REF + L("w_focal2")) / 2, "REF+wcell": (REF + L("w_cell20")) / 2}
spec = L("spec_15347")
S = [1, 3, 4, 5, 7]
rows = []
def add(name, p): rows.append({"name": name, "p": p, **P.score(p)})
for bn, base in bases.items():
    add(bn, base)
    for cn, corr in CORR.items():
        for tau in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            cb = sm(np.log(base + 1e-9) - tau * corr)
            add(f"{bn}+prior[{cn}]{tau}", cb)
            inS = np.isin(cb.argmax(1) + 1, S)
            sc = sm(np.log(spec + 1e-9) - tau * corr)
            for mode in ("repl", "avg"):
                out = cb.copy()
                out[inS] = sc[inS] if mode == "repl" else 0.5 * cb[inS] + 0.5 * sc[inS]
                add(f"{bn}+prior[{cn}]{tau}+spec_{mode}", out)
keys = ("unseen_A", "unseen_B", "unseen_full", "seen_full", "rec_gambiae", "rec_arabiensis")
res = {}
print(len(rows), "candidates")
for pick, rep in (("A", "B"), ("B", "A")):
    b = max(rows, key=lambda r: r["unseen_" + pick]); lo, hi = P.bootstrap_ci(b["p"], rep)
    res[pick] = {"name": b["name"], **{k: b[k] for k in keys}, "report": rep, "ci95": [lo, hi]}
    print(f"pick on {pick}: {b['name']} | A {b['unseen_A']:.4f} B {b['unseen_B']:.4f} full {b['unseen_full']:.4f} seen {b['seen_full']:.4f} g {b['rec_gambiae']:.3f} a {b['rec_arabiensis']:.3f} | report {rep} CI [{lo:.4f},{hi:.4f}]")
res["cross_fit_mean"] = (res["A"]["unseen_B"] + res["B"]["unseen_A"]) / 2
res["n_candidates"] = len(rows)
print("cross-fit mean", round(res["cross_fit_mean"], 4))
print("top 8 by full:")
for r in sorted(rows, key=lambda r: -r["unseen_full"])[:8]:
    print(f"  {r['name']:50} A {r['unseen_A']:.4f} B {r['unseen_B']:.4f} full {r['unseen_full']:.4f} seen {r['seen_full']:.4f} g {r['rec_gambiae']:.3f} a {r['rec_arabiensis']:.3f}")
print("best spec rows by A:")
for r in sorted([r for r in rows if "spec" in r["name"]], key=lambda r: -r["unseen_A"])[:3]:
    print(f"  {r['name']:50} A {r['unseen_A']:.4f} B {r['unseen_B']:.4f} seen {r['seen_full']:.4f} g {r['rec_gambiae']:.3f} a {r['rec_arabiensis']:.3f}")
json.dump({"picks": res, "rows": [{"name": r["name"], **{k: r[k] for k in keys}} for r in rows]}, open("results_r10_final.json", "w"), indent=1)
best = max(rows, key=lambda r: r["unseen_A"]); np.save(OUT + "R10pick_testprobs.npy", best["p"].astype(np.float32))
