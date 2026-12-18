"""Round 11: label-free attacks on gambiae / arabiensis, on top of the round 10 corrected bases.
Group G = test clips the (training-only) MLP domain classifier calls D1-like. Test features and probabilities are used (transductive:
no test labels, no test domain ids). Test labels only score.
 em:  Saerens-style EM on class priors inside G (source prior = global training prior, which the round 10 correction restores for
      D1-like clips), shift capped at |log ratio| <= cap, applied softly by q(D1|x); iters in {3, 10}.
 ot:  per-group z-scored Perch max-pool features; training species centroids from z-scored training domains; Sinkhorn between
      the G clips and the 9 centroids (cost 1 - cosine) with a class marginal blended from the base's mean posterior and uniform;
      row-normalised plan multiplied into the base posterior with weight w.
Pick on A, report B (+CI), pick on B report A, cross-fit mean, candidate count."""
import json, itertools
import numpy as np
import probe, protocol as P
from r9_combine import load_probs

OUT = "outputs_r7/"
ids, spt, dmt, unseen = P.test_meta()
probe.FEAT = "pool_max"
xtr, sp_tr, dm_tr = probe.load("training"); xt = probe.load("test")[0].astype(np.float32); xtr = xtr.astype(np.float32)
q = np.load(OUT + "domq_test_mlp.npy").astype(np.float64); q1 = q[:, 0]
C = np.ones((5, 9))
for s, d in zip(sp_tr, dm_tr): C[d - 1, s - 1] += 1
pi_glob = C.sum(0) / C.sum()
shift = np.log(C / C.sum(1, keepdims=True)) - np.log(pi_glob)[None]
corr = q @ shift
def sm(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def gate(base, vs, tau=0.0):
    am = np.stack([v.argmax(1) for v in vs], 1); cf = np.stack([v.max(1) for v in vs], 1)
    fire = (am == am[:, :1]).all(1) & (cf.min(1) > tau); out = base.copy(); out[fire] = np.mean([v[fire] for v in vs], 0); return out
L = load_probs
REF, REFv, BM, CAT, WH = L("REF"), L("REFview"), L("BMens"), L("CATFens"), L("REFwh")
bases = {"REFview+prior.3": sm(np.log(REFv + 1e-9) - 0.3 * corr), "REF+prior.25": sm(np.log(REF + 1e-9) - 0.25 * corr),
         "gate[BM,CAT,WH]+prior.25": sm(np.log(gate(REF, [BM, CAT, WH]) + 1e-9) - 0.25 * corr),
         "REF+wclass+prior.3": sm(np.log((REF + L("w_class")) / 2 + 1e-9) - 0.3 * corr)}
G = q1 >= 0.5
print("group G (D1-like by the domain classifier):", int(G.sum()), "clips; true domain D1 share in G:", round(float((dmt[G] == 1).mean()), 3))

def em(p, cap, iters):
    pg = p[G]; pit = pi_glob.copy()
    for _ in range(iters):
        w = pg * (pit / pi_glob)[None]; w /= w.sum(1, keepdims=True)
        pit = w.mean(0)
    b = np.clip(np.log(pit + 1e-9) - np.log(pi_glob), -cap, cap)
    return sm(np.log(p + 1e-9) + q1[:, None] * b[None])

# --- OT features
mu_g, sd_g = xt[G].mean(0), xt[G].std(0) + 1e-6
Zg = (xt[G] - mu_g) / sd_g; Zg /= np.linalg.norm(Zg, axis=1, keepdims=True)
cent = np.zeros((9, xt.shape[1]))
for s in range(1, 10):
    parts = []
    for d in np.unique(dm_tr[sp_tr == s]):
        m = (dm_tr == d)
        mu_d, sd_d = xtr[m].mean(0), xtr[m].std(0) + 1e-6
        mm = m & (sp_tr == s)
        parts.append(((xtr[mm] - mu_d) / sd_d).mean(0) * mm.sum())
    cent[s - 1] = np.sum(parts, 0) / (sp_tr == s).sum()
cent /= np.linalg.norm(cent, axis=1, keepdims=True)
cost = 1 - Zg @ cent.T
def sinkhorn(cost, r, eps, n_it=60):
    K = np.exp(-(cost - cost.min()) / eps); u = np.ones(len(cost)) / len(cost); v = np.ones(cost.shape[1]) / cost.shape[1]
    a = np.ones(len(cost)) / len(cost)
    for _ in range(n_it):
        u = a / (K @ v + 1e-300); v = r / (K.T @ u + 1e-300)
    T = u[:, None] * K * v[None]; return T / T.sum(1, keepdims=True)
def ot(p, lam, eps, w):
    r = (1 - lam) * p[G].mean(0) + lam / 9; r /= r.sum()
    T = sinkhorn(cost, r, eps)
    out = p.copy(); out[G] = sm(np.log(p[G] + 1e-9) + w * np.log(T + 1e-9)); return out

rows = []
def add(name, p): rows.append({"name": name, "p": p, **P.score(p)})
extra = lambda p: {"aeg_D3": float((p.argmax(1)[unseen & (spt == 1)] == 0).mean())}
for bn, p in bases.items():
    add(bn, p)
    for cap, it in itertools.product((0.5, 1.0, 1.5, 2.0), (3, 10)):
        add(f"{bn}+em[cap{cap},it{it}]", em(p, cap, it))
    if bn in ("REFview+prior.3", "REF+prior.25"):
        for lam, eps, w in itertools.product((0.5, 1.0), (0.05, 0.1), (0.25, 0.5, 1.0)):
            add(f"{bn}+ot[lam{lam},eps{eps},w{w}]", ot(p, lam, eps, w))
keys = ("unseen_A", "unseen_B", "unseen_full", "seen_full", "rec_gambiae", "rec_arabiensis")
res = {}
print(len(rows), "candidates")
for pick, rep in (("A", "B"), ("B", "A")):
    b = max(rows, key=lambda r: r["unseen_" + pick]); lo, hi = P.bootstrap_ci(b["p"], rep)
    res[pick] = {"name": b["name"], **{k: b[k] for k in keys}, **extra(b["p"]), "report": rep, "ci95": [lo, hi]}
    print(f"pick on {pick}: {b['name']} | A {b['unseen_A']:.4f} B {b['unseen_B']:.4f} full {b['unseen_full']:.4f} seen {b['seen_full']:.4f} g {b['rec_gambiae']:.3f} a {b['rec_arabiensis']:.3f} aegD3 {extra(b['p'])['aeg_D3']:.3f} | report {rep} CI [{lo:.4f},{hi:.4f}]")
res["cross_fit_mean"] = (res["A"]["unseen_B"] + res["B"]["unseen_A"]) / 2; res["n_candidates"] = len(rows)
print("cross-fit mean", round(res["cross_fit_mean"], 4))
for fam in ("em", "ot"):
    print(f"best {fam} rows by full:")
    for r in sorted([r for r in rows if f"+{fam}[" in r["name"]], key=lambda r: -r["unseen_full"])[:4]:
        print(f"  {r['name']:48} A {r['unseen_A']:.4f} B {r['unseen_B']:.4f} full {r['unseen_full']:.4f} seen {r['seen_full']:.4f} g {r['rec_gambiae']:.3f} a {r['rec_arabiensis']:.3f} aegD3 {extra(r['p'])['aeg_D3']:.3f}")
json.dump({"picks": res, "rows": [{"name": r["name"], **{k: r[k] for k in keys}, **extra(r["p"])} for r in rows]}, open("results_r11.json", "w"), indent=1)
np.save(OUT + "R11pick_testprobs.npy", max(rows, key=lambda r: r["unseen_A"])["p"].astype(np.float32))
