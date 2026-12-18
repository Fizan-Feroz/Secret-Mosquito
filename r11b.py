"""Round 11b: prior correction with a UNIFORM target species prior (instead of the global training prior), shift capped at +-cap.
adj = log p + tau * q(d|x) . clip(log(1/9) - log pi(s|d), -cap, cap); pi from training counts only; q from the training-only MLP domain
classifier. Assumption stated: the test clips of an unseen site have no known species mix, so uniform is the neutral choice."""
import json, itertools
import numpy as np
import probe, protocol as P
from r9_combine import load_probs
OUT = "outputs_r7/"
ids, spt, dmt, unseen = P.test_meta()
probe.FEAT = "pool_max"
sp_tr, dm_tr = probe.load("training")[1:]
C = np.ones((5, 9))
for s, d in zip(sp_tr, dm_tr): C[d - 1, s - 1] += 1
logpi_d = np.log(C / C.sum(1, keepdims=True))
q = np.load(OUT + "domq_test_mlp.npy").astype(np.float64)
def sm(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
R1 = load_probs("R10pick") if False else None
def gate(base, vs, tau=0.0):
    am = np.stack([v.argmax(1) for v in vs], 1); cf = np.stack([v.max(1) for v in vs], 1)
    fire = (am == am[:, :1]).all(1) & (cf.min(1) > tau); out = base.copy(); out[fire] = np.mean([v[fire] for v in vs], 0); return out
bases = {"REF": load_probs("REF"), "REFview": load_probs("REFview"),
         "gate[BM,CAT,WH]": gate(load_probs("REF"), [load_probs("BMens"), load_probs("CATFens"), load_probs("REFwh")]),
         "REF+wclass": (load_probs("REF") + load_probs("w_class")) / 2}
rows = []
def add(name, p): rows.append({"name": name, "p": p, **P.score(p)})
for bn, b in bases.items():
    add(bn, b)
    for cap, tau in itertools.product((2.0, 3.0, 5.0, 8.0), (0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)):
        shift = np.clip(np.log(1 / 9) - logpi_d, -cap, cap)
        add(f"{bn}+unif[cap{cap}]{tau}", sm(np.log(b + 1e-9) + tau * (q @ shift)))
keys = ("unseen_A", "unseen_B", "unseen_full", "seen_full", "rec_gambiae", "rec_arabiensis")
aeg = lambda p: float((p.argmax(1)[unseen & (spt == 1)] == 0).mean())
res = {}
print(len(rows), "candidates")
for fam, ok in (("any", lambda r: True), ("seen>=0.80", lambda r: r["seen_full"] >= 0.80)):
  print("--", fam, "(", sum(1 for r in rows if ok(r)), "candidates )")
  for pick, rep in (("A", "B"), ("B", "A")):
    b = max([r for r in rows if ok(r)], key=lambda r: r["unseen_" + pick]); lo, hi = P.bootstrap_ci(b["p"], rep)
    res[fam + "|" + pick] = {"name": b["name"], **{k: b[k] for k in keys}, "aeg_D3": aeg(b["p"]), "report": rep, "ci95": [lo, hi]}
    print(f"[{fam}] pick on {pick}: {b['name']} | A {b['unseen_A']:.4f} B {b['unseen_B']:.4f} full {b['unseen_full']:.4f} seen {b['seen_full']:.4f} g {b['rec_gambiae']:.3f} a {b['rec_arabiensis']:.3f} aegD3 {aeg(b['p']):.3f} | report {rep} CI [{lo:.4f},{hi:.4f}]")
  res[fam + "|cross_fit_mean"] = (res[fam + "|A"]["unseen_B"] + res[fam + "|B"]["unseen_A"]) / 2
  print(f"[{fam}] cross-fit mean", round(res[fam + "|cross_fit_mean"], 4))
res["n_candidates"] = len(rows)
for r in sorted(rows, key=lambda r: -r["unseen_full"])[:6]:
    print(f"  {r['name']:28} A {r['unseen_A']:.4f} B {r['unseen_B']:.4f} full {r['unseen_full']:.4f} seen {r['seen_full']:.4f} g {r['rec_gambiae']:.3f} a {r['rec_arabiensis']:.3f} aegD3 {aeg(r['p']):.3f}")
json.dump({"picks": res, "rows": [{"name": r["name"], **{k: r[k] for k in keys}} for r in rows]}, open("results_r11b.json", "w"), indent=1)
