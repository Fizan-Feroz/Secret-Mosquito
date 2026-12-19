"""Round 14: per-predicted-site standardisation, frozen setting "pz, no correction" (the held-out-domain check gave 0.3776 uncorrected and
0.358 with the round-12 correction, so no correction is frozen). One REF CORAL member (width 512, 30 epochs, 3 seeds, no weights) is trained on
features z-scored within the group given by the domain classifier's argmax (training clips: classifier fit on training subset, argmax on all
training clips); test clips are assigned by the same classifier (domq_test_mlp.npy) and z-scored with the statistics of their own predicted group
in the test set (transductive: uses the test features' group mean/std, no labels). Compared with the plain ref_coral member."""
import argparse, json
import numpy as np, torch
from sklearn.neural_network import MLPClassifier
import probe, r7_train as R
from probe import predict_proba
import r13_grouped as G
from r9_combine import load_probs

probe.FEAT = "pool_max"
probe.BW = (0.5, 1.0, 2.0)
x, sp, dm = probe.load("training")
x = x.astype(np.float32)
xt = probe.load("test")[0].astype(np.float32)
rng = np.random.default_rng(0)
idx = np.concatenate([np.flatnonzero(dm != 5), rng.choice(np.flatnonzero(dm == 5), 30000, replace=False)])
mu, sd = x[idx].mean(0), x[idx].std(0) + 1e-6
clf = MLPClassifier((256,), alpha=1e-2, max_iter=60, random_state=0).fit((x[idx] - mu) / sd, dm[idx])
gtr = clf.classes_[clf.predict_proba((x - mu) / sd).argmax(1)]
gte = G.q.argmax(1) + 1  # stored test-set assignment, identical to a fresh prediction (domain_clf.py reproduces it)


def pz(f, g):
    o = np.empty_like(f)
    for k in np.unique(g):
        m = g == k
        o[m] = (f[m] - f[m].mean(0)) / (f[m].std(0) + 1e-6) if m.sum() >= 30 else f[m]
    return o


print("train group sizes", np.bincount(gtr, minlength=6)[1:], "test group sizes", np.bincount(gte, minlength=6)[1:], flush=True)
xz, xtz = pz(x, gtr), pz(xt, gte)
args = argparse.Namespace(arch="mlp", width=512, drop=0.1, lr=1e-3, wd=1e-4, batch=512, epochs=30, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, coral=0.5,
                          tmmd=0.0, bw="0.5,1,2", selftrain=0, testcl=0, testsrc="emb", aug="", aug_ce_only=False, aug_d5only=False, testview="clean",
                          feat="pool_max", std="none", step="14", reweight="none", wcap=20.0, focal=0.0, seed=0, ensemble=3, dshift=0.0, grl=0.0, la=0.0)
dev = torch.device("cuda")
ps = []
for k in range(3):
    m = R.train2(xz, sp, dm, args, k, dev)
    ps.append(predict_proba(m, xtz, dev))
    print("seed", k, "done", flush=True)
p = np.mean(ps, 0)
np.save("outputs_r7/pz_coral_testprobs.npy", p.astype(np.float32))
rows = []
for name, pp in (("ref_coral (plain)", load_probs("ref_coral")), ("pz ref_coral", p), ("pz + unif cap3 tau0.15", G.apply(p, "unif|3.0|0.15"))):
    pr = pp.argmax(1) + 1
    u = G.ba(pr[G.unseen], G.spt[G.unseen])
    s = G.ba(pr[~G.unseen], G.spt[~G.unseen])
    lo, hi = G.block_boot(pr, G.unseen, G.blocks(100))
    r = {c: float((pr[G.unseen & (G.spt == c)] == c).mean()) for c in (1, 4, 5)}
    print(f"{name:26} unseen {u:.4f} CI [{lo:.4f},{hi:.4f}] seen {s:.4f} gamb {r[4]:.3f} arab {r[5]:.3f} aeg {r[1]:.3f}", flush=True)
    rows.append({"name": name, "unseen": u, "ci": [lo, hi], "seen": s, "gamb": r[4], "arab": r[5], "aeg": r[1]})
json.dump(rows, open("results_r14_pz_test.json", "w"), indent=1)
