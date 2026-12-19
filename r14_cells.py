"""Round 14 (held-out species x domain CELLS version of r14_lodo.py): held-out-training-domain check of site-balanced training, site-adversarial loss and per-predicted-site standardisation.
Usage: python r14_lodo.py <name> [--rw none|cell|domain] [--wcap 20] [--grl 0.3] [--pz]
Same protocol as r12_lodo_domain.py: each of D1..D4 is removed from training in turn; a REF CORAL member (2 seeds, width 512, MMD 1.0,
CORAL 0.5, 30 epochs) is retrained without it; the MLP domain classifier and the species-per-domain counts are refit without it; the held-out
domain is scored (mean per-species recall), plain and with the round 10/11 corrections (grid as before).
--pz: per-PREDICTED-domain standardisation. Every training clip gets the argmax of the domain classifier (fit without the held-out domain),
features are z-scored with the mean/std of their predicted-domain group; held-out clips are assigned by the same classifier and z-scored with the
statistics of their own predicted group in the held-out set (no labels, no true domain ids)."""
import json, argparse, sys
import numpy as np, torch
from sklearn.neural_network import MLPClassifier
import probe, r7_train as R
from probe import predict_proba

name = sys.argv[1]
ap = argparse.ArgumentParser()
ap.add_argument("--rw", default="none")
ap.add_argument("--wcap", type=float, default=20.0)
ap.add_argument("--grl", type=float, default=0.0)
ap.add_argument("--pz", action="store_true")
a = ap.parse_args(sys.argv[2:])
probe.FEAT = "pool_max"
probe.BW = (0.5, 1.0, 2.0)
x, sp, dm = probe.load("training")
x = x.astype(np.float32)
args = argparse.Namespace(arch="mlp", width=512, drop=0.1, lr=1e-3, wd=1e-4, batch=512, epochs=30, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, coral=0.5,
                          tmmd=0.0, bw="0.5,1,2", selftrain=0, testcl=0, testsrc="emb", aug="", aug_ce_only=False, aug_d5only=False, testview="clean",
                          feat="pool_max", std="none", step="14", reweight=a.rw, wcap=a.wcap, focal=0.0, seed=0, ensemble=2, dshift=0.0, grl=a.grl, la=0.0)
dev = torch.device("cuda")
TAUS = (0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
CAPS = (2.0, 3.0, 5.0, 8.0)


def ba(pred, true):
    return float(np.mean([(pred[true == c] == c).mean() for c in np.unique(true)]))


def pzscore(f, grp):
    o = np.empty_like(f)
    for g in np.unique(grp):
        m = grp == g
        o[m] = (f[m] - f[m].mean(0)) / (f[m].std(0) + 1e-6) if m.sum() >= 30 else f[m]
    return o


out = {}
FOLDS = {"F1": [(9, 1), (8, 3), (7, 2), (1, 1)], "F2": [(8, 1), (9, 3), (7, 1)], "F3": [(9, 2), (6, 1), (2, 1)],
         "F4": [(1, 1), (7, 1)], "F5": [(2, 1), (7, 2), (1, 4)], "F6": [(1, 1), (2, 1), (7, 1), (7, 2)]}
for fold, cells in FOLDS.items():
    hold = np.zeros(len(sp), bool)
    for s_, d_ in cells:
        hold |= (sp == s_) & (dm == d_)
    tr = ~hold
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(tr)
    idx = np.concatenate([idx[dm[idx] != 5], rng.choice(idx[dm[idx] == 5], 30000, replace=False)])
    mu, sd = x[idx].mean(0), x[idx].std(0) + 1e-6
    clf = MLPClassifier((256,), alpha=1e-2, max_iter=60, random_state=0).fit((x[idx] - mu) / sd, dm[idx])

    def qpred(f):
        q_ = np.zeros((len(f), 5))
        q_[:, clf.classes_ - 1] = clf.predict_proba((f - mu) / sd)
        return q_

    q = qpred(x[hold])
    xtr, xho = x[tr], x[hold]
    if a.pz:
        gtr = qpred(xtr).argmax(1)
        gho = q.argmax(1)
        xtr, xho = pzscore(xtr, gtr), pzscore(xho, gho)
    w = R.make_weights(sp[tr], dm[tr], a.rw, a.wcap)
    ps = []
    for k in range(2):
        m = R.train2(xtr, sp[tr], dm[tr], args, k, dev, weight=w)
        ps.append(predict_proba(m, xho, dev))
    p = np.mean(ps, 0)
    C = np.ones((5, 9))
    for s_, d_ in zip(sp[tr], dm[tr]):
        C[d_ - 1, s_ - 1] += 1
    logpi_d = np.log(C / C.sum(1, keepdims=True))
    logpi = np.log(C.sum(0) / C.sum())
    y = sp[hold]
    lp = np.log(p + 1e-9)
    res = {"none": ba(p.argmax(1) + 1, y), "rec": {int(c): float((p.argmax(1)[y == c] + 1 == c).mean()) for c in np.unique(y)}}
    for tau in TAUS:
        res[f"glob|{tau}"] = ba((lp - tau * (q @ (logpi_d - logpi[None]))).argmax(1) + 1, y)
        for cap in CAPS:
            res[f"unif|{cap}|{tau}"] = ba((lp + tau * (q @ np.clip(np.log(1 / 9) - logpi_d, -cap, cap))).argmax(1) + 1, y)
    out[fold] = res
    print(name, fold, "BA", round(res["none"], 4), "| unif|3|0.15", round(res["unif|3.0|0.15"], 4), flush=True)
    json.dump(out, open(f"results_r14c_{name}.json", "w"), indent=1)
keys = [k for k in out["F1"] if "|" in k]
mean = {k: float(np.mean([out[f][k] for f in out])) for k in keys}
none = float(np.mean([out[f]["none"] for f in out]))
best = max(mean, key=mean.get)
print(name, "MEAN none", round(none, 4), "| unif|3.0|0.15", round(mean["unif|3.0|0.15"], 4), "| best", best, round(mean[best], 4), flush=True)
json.dump({"folds": out, "mean": mean, "mean_none": none, "best": best}, open(f"results_r14c_{name}.json", "w"), indent=1)
