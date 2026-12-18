"""Round 12 item 2: split luck. Rerun the A-pick / B-report cross-fit over 20 random A/B splits (stratified by species x seen/unseen),
for the round 10 rule family and the round 11 rule family (= round 10 family + uniform-target corrections), and the fixed REF baseline.
Cross-fit per split = mean of (pick on A, score B) and (pick on B, score A)."""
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
logpi_d = np.log(C / C.sum(1, keepdims=True)); logpi = np.log(C.sum(0) / C.sum()); shift = logpi_d - logpi[None]
Q = {"mlp": np.load(OUT + "domq_test_mlp.npy").astype(np.float64), "C0.5": np.load(OUT + "domq_test_C0.5.npy").astype(np.float64)}
def sm(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def gate(base, vs, tau=0.0):
    am = np.stack([v.argmax(1) for v in vs], 1); cf = np.stack([v.max(1) for v in vs], 1)
    fire = (am == am[:, :1]).all(1) & (cf.min(1) > tau); out = base.copy(); out[fire] = np.mean([v[fire] for v in vs], 0); return out
L = load_probs
REF, REFv, BM, BMF, CAT, WH = L("REF"), L("REFview"), L("BMens"), L("BMFens"), L("CATFens"), L("REFwh")
bases = {"REF": REF, "REFview": REFv, "g[BM,WH]": gate(REF, [BM, WH]), "g[BMF,WH]": gate(REF, [BMF, WH]), "g[CAT,WH]": gate(REF, [CAT, WH]),
         "g[BM,CAT,WH]": gate(REF, [BM, CAT, WH]), "g[BMF,CAT,WH]": gate(REF, [BMF, CAT, WH]), "REF+wclass": (REF + L("w_class")) / 2,
         "REF+wfocal": (REF + L("w_focal2")) / 2, "REF+wcell": (REF + L("w_cell20")) / 2}
r10, r11 = {}, {}
for bn, b in bases.items():
    r10[bn] = b
    for cn, q in Q.items():
        for tau in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            r10[f"{bn}+prior[{cn}]{tau}"] = sm(np.log(b + 1e-9) - tau * (q @ shift))
for bn in ("REF", "REFview", "g[BM,CAT,WH]", "REF+wclass"):
    b = bases[bn]
    for cap, tau in itertools.product((2.0, 3.0, 5.0, 8.0), (0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)):
        r11[f"{bn}+unif[cap{cap}]{tau}"] = sm(np.log(b + 1e-9) + tau * (Q["mlp"] @ np.clip(np.log(1 / 9) - logpi_d, -cap, cap)))
fam10 = dict(r10); fam11 = {**r10, **r11}
names11 = list(fam11); PRED = np.stack([fam11[n].argmax(1) + 1 for n in names11]).astype(np.int8)
idx10 = np.array([i for i, n in enumerate(names11) if n in r10])
# seen BA of each candidate (global, test seen clips) for the 'seen >= 0.80' filter
def ba(pred, true): return np.mean([(pred[true == c] == c).mean() for c in np.unique(true)])
seen_ba = np.array([ba(PRED[i][~unseen], spt[~unseen]) for i in range(len(names11))])
ok80 = seen_ba >= 0.80
def split(seed):
    rng = np.random.default_rng(seed); half = np.zeros(len(ids), bool)
    for s in np.unique(spt):
        for u in (True, False):
            ix = np.flatnonzero((spt == s) & (unseen == u)); rng.shuffle(ix); half[ix[: (len(ix) + 1) // 2]] = True
    return half
def unseen_ba(pred, mask): return ba(pred[unseen & mask], spt[unseen & mask])
rows = []
for seed in range(20):
    h = split(100 + seed)
    sA = np.array([unseen_ba(PRED[i], h) for i in range(len(names11))]); sB = np.array([unseen_ba(PRED[i], ~h) for i in range(len(names11))])
    def cross(sel):
        sel = np.asarray(sel); a = sel[np.argmax(sA[sel])]; b = sel[np.argmax(sB[sel])]
        return (sB[a] + sA[b]) / 2, sB[a], sA[b]
    iref = names11.index("REF")
    rows.append({"seed": 100 + seed, "REF": float((sA[iref] + sB[iref]) / 2), "r10": cross(idx10)[0], "r11": cross(range(len(names11)))[0],
                 "r11_seen80": cross(np.flatnonzero(ok80))[0], "r10_B": cross(idx10)[1], "r11_B": cross(range(len(names11)))[1], "r11_seen80_B": cross(np.flatnonzero(ok80))[1]})
import statistics as st
print(len(fam11), "candidates in the round 11 family,", len(idx10), "in the round 10 family;", int(ok80.sum()), "satisfy seen >= 0.80")
for k in ("REF", "r10", "r11", "r11_seen80"):
    v = [r[k] for r in rows]; print(f"{k:11} cross-fit mean over 20 splits {st.mean(v):.4f}  sd {st.stdev(v):.4f}  min {min(v):.4f}  max {max(v):.4f}")
d = [r["r11"] - r["r10"] for r in rows]; print("round 11 minus round 10 per split: mean", round(st.mean(d), 4), "sd", round(st.stdev(d), 4), "| splits where r11 > r10:", sum(x > 0 for x in d), "/ 20")
d = [r["r10"] - r["REF"] for r in rows]; print("round 10 minus REF per split: mean", round(st.mean(d), 4), "sd", round(st.stdev(d), 4), "| splits r10 > REF:", sum(x > 0 for x in d), "/ 20")
json.dump({"rows": rows, "n_cand_r11": len(fam11), "n_cand_r10": len(idx10)}, open("results_r12_splits.json", "w"), indent=1)
