"""Round 10 (2a): post-hoc corrections aimed at gambiae / arabiensis (unseen domain D1).
 prior: domain-conditional prior correction. A domain classifier (logistic regression on Perch max-pool, trained on TRAINING clips
        only, no test labels) gives q(d|x); logit_s -= tau * sum_d q(d|x) * [log pi(s|d) - log pi(s)] where pi are training
        species frequencies (add-1 smoothed). Removes the 'D1-like audio => the species that appear in training D1' shortcut.
 bias:  9 per-class log-biases fit by coordinate search on half A's unseen clips (maximising unseen BA), applied everywhere.
Pick on A / report on B, plus cross-fit (pick on B / report on A) and the number of candidates."""
import json, itertools
import numpy as np
from sklearn.linear_model import LogisticRegression
import probe, protocol as P
from r9_combine import load_probs

OUT = "outputs_r7/"
probe.FEAT = "pool_max"
xtr, sp, dm = probe.load("training"); xt, _, _ = probe.load("test")
xtr = xtr.astype(np.float32); xt = xt.astype(np.float32)
rng = np.random.default_rng(0)
idx = np.concatenate([np.flatnonzero(dm != 5), rng.choice(np.flatnonzero(dm == 5), 30000, replace=False)])
mu, sd = xtr[idx].mean(0), xtr[idx].std(0) + 1e-6
ids, spt, dmt, unseen = P.test_meta()
QS = {}
for Cc in (0.05, 0.5):
    clf = LogisticRegression(C=Cc, max_iter=300, class_weight="balanced").fit((xtr[idx] - mu) / sd, dm[idx])
    q = np.zeros((len(xt), 5)); q[:, clf.classes_ - 1] = clf.predict_proba((xt - mu) / sd)
    QS[Cc] = q
    print(f"domain classifier C={Cc} (test domain used only to REPORT):", round(float((q.argmax(1) + 1 == dmt).mean()), 4),
          "| D1 recall", round(float((q[dmt == 1].argmax(1) == 0).mean()), 3), "| D1 precision", round(float((dmt[q.argmax(1) == 0] == 1).mean()), 3))
    np.save(OUT + f"domq_test_C{Cc}.npy", q.astype(np.float32))
QS["mlp"] = np.load(OUT + "domq_test_mlp.npy").astype(np.float64)   # domain classifiers fit on training clips only
QS["knn"] = np.load(OUT + "domq_test_knn.npy").astype(np.float64)
C = np.ones((5, 9))
for s, d in zip(sp, dm): C[d - 1, s - 1] += 1
pi_d = C / C.sum(1, keepdims=True); pi = C.sum(0) / C.sum()
shift = np.log(pi_d) - np.log(pi)[None]          # [5,9]
CORR = {Cc: q @ shift for Cc, q in QS.items()}    # [N,9] each
half = P.load_half()

def sm(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
BASES = {n: load_probs(n) for n in ("REF", "REFview", "BMens", "BMFens", "CATFens")}
BASES["GATEpick"] = None
def gate(base, vs, tau=0.0):
    am = np.stack([v.argmax(1) for v in vs], 1); cf = np.stack([v.max(1) for v in vs], 1)
    fire = (am == am[:, :1]).all(1) & (cf.min(1) > tau); out = base.copy(); out[fire] = np.mean([v[fire] for v in vs], 0); return out
BASES["GATEpick"] = gate(BASES["REF"], [BASES["BMens"], load_probs("REFwh")])

def fit_bias(p, mask, grid=np.arange(-3, 3.01, 0.5), passes=2):
    b = np.zeros(9); lp = np.log(p + 1e-9)
    for _ in range(passes):
        for c in range(9):
            best, bv = -1, 0
            for v in grid:
                bb = b.copy(); bb[c] = v
                pr = (lp + bb).argmax(1) + 1
                s = P.ba(pr[mask], spt[mask])
                if s > best + 1e-9: best, bv = s, v
            b[c] = bv
    return b

rows = []
def add(name, probs, fit_half=None):
    s = P.score(probs); rows.append({"name": name, "p": probs, **s})
for bn, base in BASES.items():
    lp = np.log(base + 1e-9)
    add(f"{bn}", base)
    for Cc, corr in CORR.items():
        for tau in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0):
            add(f"{bn}+prior[C{Cc}]{tau}", sm(lp - tau * corr))
for bn in ("REF", "GATEpick", "BMFens", "CATFens"):
    base = BASES[bn]; lp = np.log(base + 1e-9)
    for fh, tag in ((half, "fitA"), (~half, "fitB")):
        b = fit_bias(base, unseen & fh)
        add(f"{bn}+bias_{tag}", sm(lp + b))
        for tau in (0.25, 0.5, 1.0):
            lp2 = lp - tau * CORR['mlp']
            b2 = fit_bias(sm(lp2), unseen & fh)
            add(f"{bn}+prior[Cmlp]{tau}+bias_{tag}", sm(lp2 + b2))
keys = ("unseen_A", "unseen_B", "unseen_full", "seen_full", "rec_gambiae", "rec_arabiensis")
print(len(rows), "candidates")
# bias rows fit on one half are legitimate only for reporting on the other half; exclude them from the other half's pick.
def ok(r, pick):  # pick 'A' => exclude fitB rows; pick 'B' => exclude fitA rows
    return not (("fitB" in r["name"] and pick == "A") or ("fitA" in r["name"] and pick == "B"))
res = {}
for fam, famf in (("label-free", lambda r: "bias" not in r["name"]), ("bias-fit-on-labelled-half", lambda r: True)):
    for pick, rep in (("A", "B"), ("B", "A")):
        cand = [r for r in rows if ok(r, pick) and famf(r)]
        b = max(cand, key=lambda r: r["unseen_" + pick]); lo, hi = P.bootstrap_ci(b["p"], rep)
        res[f"{fam}|pick_{pick}"] = {"name": b["name"], **{k: b[k] for k in keys}, "report": rep, "ci95": [lo, hi], "n_cand": len(cand)}
        print(f"[{fam}] pick on {pick} of {len(cand)}: {b['name']} | A {b['unseen_A']:.4f} B {b['unseen_B']:.4f} full {b['unseen_full']:.4f} seen {b['seen_full']:.4f} g {b['rec_gambiae']:.3f} a {b['rec_arabiensis']:.3f} | report {rep} CI [{lo:.4f},{hi:.4f}]")
    print(f"[{fam}] cross-fit mean:", round((res[f"{fam}|pick_A"]["unseen_B"] + res[f"{fam}|pick_B"]["unseen_A"]) / 2, 4))
print("\ntop by full among label-free:")
for r in sorted([r for r in rows if "bias" not in r["name"]], key=lambda r: -r["unseen_full"])[:8]:
    print(f"  {r['name']:30} A {r['unseen_A']:.4f} B {r['unseen_B']:.4f} full {r['unseen_full']:.4f} seen {r['seen_full']:.4f} g {r['rec_gambiae']:.3f} a {r['rec_arabiensis']:.3f}")
json.dump({"picks": res, "rows": [{"name": r["name"], **{k: r[k] for k in keys}} for r in rows]}, open("results_r10_prior.json", "w"), indent=1)
