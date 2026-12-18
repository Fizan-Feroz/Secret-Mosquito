"""Leakage-audit fix 4: regroup A/B halves and the bootstrap by recording proxy.
File names are S_<species>_D_<domain>_<clipIndex>; no recording id exists. Adjacent clip indices are far more similar than distant ones
(embedding cosine 0.45 for index gap 1-2, 0.29 at gap ~100, 0.19 beyond 1000), so a 'block' = (species, domain, clipIndex // K) is used as a
recording proxy (K = 100 main, 300 sensitivity). Whole blocks go to A or B (stratified by species x seen/unseen), and the bootstrap
resamples blocks, not clips.
Reports: (1) the frozen setting(s) from the held-out-domain check, scored on the full test set with block-bootstrap CI;
(2) the round 10 / round 11 families' cross-fit under 20 block-grouped splits versus the old clip-level splits (leak effect)."""
import sys, json, itertools
import numpy as np
import probe, protocol as P
from r9_combine import load_probs
OUT = "outputs_r7/"
ids, spt, dmt, unseen = P.test_meta()
cidx = np.array([int(i.split("_")[4]) for i in ids])
def blocks(K): return np.array([f"{s}_{d}_{c // K}" for s, d, c in zip(spt, dmt, cidx)])
probe.FEAT = "pool_max"
sp_tr, dm_tr = probe.load("training")[1:]
C = np.ones((5, 9))
for s, d in zip(sp_tr, dm_tr): C[d - 1, s - 1] += 1
logpi_d = np.log(C / C.sum(1, keepdims=True)); logpi = np.log(C.sum(0) / C.sum())
q = np.load(OUT + "domq_test_mlp.npy").astype(np.float64)
def sm(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def gate(base, vs, tau=0.0):
    am = np.stack([v.argmax(1) for v in vs], 1); cf = np.stack([v.max(1) for v in vs], 1)
    fire = (am == am[:, :1]).all(1) & (cf.min(1) > tau); out = base.copy(); out[fire] = np.mean([v[fire] for v in vs], 0); return out
def apply(p, setting):
    if setting == "none": return p
    parts = setting.split("|"); lp = np.log(p + 1e-9)
    if parts[0] == "glob": return sm(lp - float(parts[1]) * (q @ (logpi_d - logpi[None])))
    return sm(lp + float(parts[2]) * (q @ np.clip(np.log(1 / 9) - logpi_d, -float(parts[1]), float(parts[1]))))
L = load_probs
REF, REFv, BM, BMF, CAT, WH = L("REF"), L("REFview"), L("BMens"), L("BMFens"), L("CATFens"), L("REFwh")
bases = {"REF": REF, "gate[BM,CAT,WH]": gate(REF, [BM, CAT, WH])}
def ba(pred, true): return np.mean([(pred[true == c] == c).mean() for c in np.unique(true)])
def block_boot(pred, mask, grp, n=1000, seed=0):
    rng = np.random.default_rng(seed); per = []
    for c in np.unique(spt[mask]):
        m = mask & (spt == c); g = grp[m]; ok = (pred[m] == c).astype(float)
        ub, inv = np.unique(g, return_inverse=True); cnt = np.bincount(inv); hit = np.bincount(inv, weights=ok)
        per.append((cnt, hit))
    vals = []
    for _ in range(n):
        rec = []
        for cnt, hit in per:
            pick = rng.integers(len(cnt), size=len(cnt)); rec.append(hit[pick].sum() / cnt[pick].sum())
        vals.append(np.mean(rec))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
def grouped_half(seed, K):
    g = blocks(K); rng = np.random.default_rng(seed); half = np.zeros(len(ids), bool)
    for s in np.unique(spt):
        for u in (True, False):
            m = (spt == s) & (unseen == u); ub = np.unique(g[m]); rng.shuffle(ub)
            A = set(ub[: (len(ub) + 1) // 2]); half |= m & np.isin(g, list(A))
    return half
if __name__ == "__main__":
    frozen = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print("blocks (K=100):", len(np.unique(blocks(100))), "| K=300:", len(np.unique(blocks(300))), "| unseen clips per block median:", int(np.median(np.unique(blocks(100)[unseen], return_counts=True)[1])))
    # (1) frozen settings
    for name, setting in frozen.items():
        for bn, b in bases.items():
            p = apply(b, setting); pr = p.argmax(1) + 1
            u = ba(pr[unseen], spt[unseen]); s = ba(pr[~unseen], spt[~unseen])
            r = {c: float((pr[unseen & (spt == c)] == c).mean()) for c in (1, 4, 5)}
            lo, hi = block_boot(pr, unseen, blocks(100)); lo3, hi3 = block_boot(pr, unseen, blocks(300))
            print(f"FROZEN {name:10} {setting:14} {bn:16} unseen {u:.4f} block-CI(K100) [{lo:.4f},{hi:.4f}] (K300) [{lo3:.4f},{hi3:.4f}] seen {s:.4f} gamb {r[4]:.3f} arab {r[5]:.3f} aeg {r[1]:.3f}")
    # (2) families under clip-level vs block-grouped splits
    sys.argv = [sys.argv[0]]
    import r12_splits as S   # builds the candidate families (130 / 242 candidates) and the clip-level result
    import statistics as st
    PRED, names11, idx10, ok80 = S.PRED, S.names11, S.idx10, S.ok80
    for K in (100, 300):
        rows = []
        for seed in range(20):
            h = grouped_half(200 + seed, K)
            sA = np.array([ba(PRED[i][unseen & h], spt[unseen & h]) for i in range(len(names11))])
            sB = np.array([ba(PRED[i][unseen & ~h], spt[unseen & ~h]) for i in range(len(names11))])
            def cross(sel):
                sel = np.asarray(sel); a = sel[np.argmax(sA[sel])]; b = sel[np.argmax(sB[sel])]; return (sB[a] + sA[b]) / 2
            iref = names11.index("REF")
            rows.append({"REF": (sA[iref] + sB[iref]) / 2, "r10": cross(idx10), "r11": cross(range(len(names11))), "r11_seen80": cross(np.flatnonzero(ok80))})
        print(f"block-grouped splits K={K}: " + " | ".join(f"{k} {st.mean(r[k] for r in rows):.4f} (sd {st.stdev(r[k] for r in rows):.4f})" for k in ("REF", "r10", "r11", "r11_seen80")))
        json.dump(rows, open(f"results_r13_grouped_K{K}.json", "w"), indent=1)
