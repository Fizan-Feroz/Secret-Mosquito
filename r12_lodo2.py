"""Round 12 item 1: choose the prior-correction setting WITHOUT the test set, by leaving species x domain cells out of training.
The benchmark's unseen clips are (species, domain) cells whose domain is known through other species. We emulate it: in each fold we
remove 3-4 such cells from the TRAINING data (minimum 50 clips each, outside D5), retrain the REF CORAL member (2 seeds), refit the
domain classifier (MLP on Perch max-pool) and the species-per-domain counts on what remains, and score the correction on the held-out
cells (mean per-species recall, then mean over folds). Settings: global-target prior correction (tau) and uniform-target correction
(cap x tau). No test clip and no test label is used."""
import json, argparse, itertools
import numpy as np, torch
from sklearn.neural_network import MLPClassifier
import probe, r7_train as R
from probe import predict_proba

probe.FEAT = "pool_max"
x, sp, dm = probe.load("training"); x = x.astype(np.float32)
FOLDS = {"F1": [(9, 1), (8, 3), (7, 2), (1, 1)], "F2": [(8, 1), (9, 3), (7, 1)], "F3": [(9, 2), (6, 1), (2, 1)],
         "F4": [(1, 1), (7, 1)], "F5": [(2, 1), (7, 2), (1, 4)], "F6": [(1, 1), (2, 1), (7, 1), (7, 2)]}
args = argparse.Namespace(arch="mlp", width=512, drop=0.1, lr=1e-3, wd=1e-4, batch=512, epochs=30, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, coral=0.5,
                          tmmd=0.0, bw="0.5,1,2", selftrain=0, testcl=0, testsrc="emb", aug="", aug_ce_only=False, aug_d5only=False, testview="clean",
                          feat="pool_max", std="none", step="12", reweight="none", wcap=20.0, focal=0.0, seed=0, ensemble=2, dshift=0.0)
probe.BW = (0.5, 1.0, 2.0)
dev = torch.device("cuda")
def sm(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
TAUS = (0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0); CAPS = (2.0, 3.0, 5.0, 8.0)
def ba(pred, true):
    return float(np.mean([(pred[true == c] == c).mean() for c in np.unique(true)]))
def rec(pred, true):
    return {int(c): float((pred[true == c] == c).mean()) for c in np.unique(true)}
out = {}
for fold, cells in FOLDS.items():
    hold = np.zeros(len(sp), bool)
    for s, d in cells: hold |= (sp == s) & (dm == d)
    print(fold, "held-out cells", cells, "clips", int(hold.sum()), flush=True)
    tr = ~hold
    ps = []
    for k in range(2):
        m = R.train2(x[tr], sp[tr], dm[tr], args, k, dev); ps.append(predict_proba(m, x[hold], dev))
    p = np.mean(ps, 0)
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(tr)
    idx = np.concatenate([idx[dm[idx] != 5], rng.choice(idx[dm[idx] == 5], 30000, replace=False)])
    mu, sd = x[idx].mean(0), x[idx].std(0) + 1e-6
    clf = MLPClassifier((256,), alpha=1e-2, max_iter=60, random_state=0).fit((x[idx] - mu) / sd, dm[idx])
    q = np.zeros((hold.sum(), 5)); q[:, clf.classes_ - 1] = clf.predict_proba((x[hold] - mu) / sd)
    C = np.ones((5, 9))
    for s_, d_ in zip(sp[tr], dm[tr]): C[d_ - 1, s_ - 1] += 1
    logpi_d = np.log(C / C.sum(1, keepdims=True)); logpi = np.log(C.sum(0) / C.sum())
    y = sp[hold]; lp = np.log(p + 1e-9)
    res = {"none": ba(p.argmax(1) + 1, y), "q_D1_on_heldout_D1": float(q[dm[hold] == 1, 0].mean()) if (dm[hold] == 1).any() else None}
    for tau in TAUS:
        res[f"glob|{tau}"] = ba((lp - tau * (q @ (logpi_d - logpi[None]))).argmax(1) + 1, y)
        for cap in CAPS:
            res[f"unif|{cap}|{tau}"] = ba((lp + tau * (q @ np.clip(np.log(1 / 9) - logpi_d, -cap, cap))).argmax(1) + 1, y)
    out[fold] = res
    out[fold + "_rec"] = {"none": rec(p.argmax(1) + 1, y)}
    for tau in TAUS:
        out[fold + "_rec"][f"glob|{tau}"] = rec((lp - tau * (q @ (logpi_d - logpi[None]))).argmax(1) + 1, y)
        for cap in CAPS:
            out[fold + "_rec"][f"unif|{cap}|{tau}"] = rec((lp + tau * (q @ np.clip(np.log(1 / 9) - logpi_d, -cap, cap))).argmax(1) + 1, y)
    print(fold, "uncorrected BA", round(res["none"], 4), "| best glob", max((v, k) for k, v in res.items() if k.startswith("glob")), "| best unif", max((v, k) for k, v in res.items() if k.startswith("unif")), flush=True)
    json.dump(out, open("results_r12_lodo2.json", "w"), indent=1)
FN = [f for f in out if not f.endswith("_rec")]
keys = [k for k in out["F1"] if "|" in k and not k.startswith("q_")]
mean = {k: float(np.mean([out[f][k] for f in FN])) for k in keys}
base = float(np.mean([out[f]["none"] for f in FN]))
print("mean uncorrected BA", round(base, 4))
for k, v in sorted(mean.items(), key=lambda kv: -kv[1])[:10]: print(f"  {k:18} {v:.4f}   per fold", [round(out[f][k], 3) for f in FN])
json.dump({"folds": out, "mean": mean, "mean_uncorrected": base, "best": max(mean, key=mean.get)}, open("results_r12_lodo2.json", "w"), indent=1)
