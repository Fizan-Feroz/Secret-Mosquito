"""Round 18 part 1: score the masking test. Validation clips only. Needs r18_fit.py (models/r18) and r18_mask_extract.py (data/r18)."""
import json, warnings
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import probe
from probe import predict_proba
warnings.filterwarnings("ignore")
dev = torch.device("cuda"); O = Path("data/r18"); M = Path("models/r18")
V = (O / "mask_val_ids.txt").read_text().split("\n"); T = (O / "mask_train_ids.txt").read_text().split("\n")
par = lambda ids: (np.array([int(i.split("_")[1]) for i in ids]), np.array([int(i.split("_")[3]) for i in ids]))
vs, vd = par(V); ts, _ = par(T); d5 = vd == 5; SP = [1, 2, 3, 4, 5, 7]
VIEWS = ["orig", "pass4000", "stop4000", "pass2500", "stop2500", "floor"]


def ens(tags, x):
    out = []
    for t in tags:
        ps = []
        for k in range(3):
            c = torch.load(M / f"{t}_s{k}.pt", map_location=dev)
            m = probe.Probe("mlp", dim=c["dim"], width=c["width"], drop=0.1).to(dev); m.load_state_dict(c["sd"])
            ps.append(predict_proba(m, x, dev))
        out.append(np.mean(ps, 0))
    return np.mean(out, 0).astype(np.float64)


# domain classifier: domain_clf.py "mlp" recipe, training clips only; uniform-target correction as in r13_grouped.py
probe.FEAT = "pool_max"
x, sp, dm = probe.load("training"); rng = np.random.default_rng(0)
idx = np.concatenate([np.flatnonzero(dm != 5), rng.choice(np.flatnonzero(dm == 5), 30000, replace=False)])
xx = x[idx].astype(np.float32); mu, sd = xx.mean(0), xx.std(0) + 1e-6
dc = MLPClassifier((256,), alpha=1e-2, max_iter=60, random_state=0).fit((xx - mu) / sd, dm[idx])
C = np.ones((5, 9)); np.add.at(C, (dm - 1, sp - 1), 1)
shift = np.clip(np.log(1 / 9) - np.log(C / C.sum(1, keepdims=True)), -3, 3)
del x, xx
cs = np.load(M / "cat_std.npz"); REFT = ["v_coral", "v_ep60", "v_w1024"]
res = {}
for v in VIEWS:
    z = np.load(O / f"mask_{v}.npz"); P, W, B = z["perch"], z["perch_wh"], z["bm"]
    q = dc.predict_proba((P - mu) / sd)
    s = {"REF (Perch probe)": ens(REFT, P), "Bird-MAE probe": ens(["bm_coral_ep100", "bm_mmd_ep100", "bm_coral_w1024_ep100"], B)}
    wh = ens(REFT, W); cat = ens(["catF_coral", "catF_coral_w1024"], (np.concatenate([P, B], 1) - cs["mu"]) / cs["sd"])
    vs3 = [s["Bird-MAE probe"], cat, wh]; am = np.stack([a.argmax(1) for a in vs3], 1); fire = (am == am[:, :1]).all(1)
    g = s["REF (Perch probe)"].copy(); g[fire] = np.mean([a[fire] for a in vs3], 0)
    s["headline"] = np.log(g + 1e-9) + 0.15 * (q @ shift)
    tr = z["tr"]; m0, s0 = tr.mean(0), tr.std(0) + 1e-6
    lr = LogisticRegression(C=0.01, max_iter=500).fit((tr - m0) / s0, ts)
    o = np.full((len(V), 9), -np.inf); o[:, lr.classes_ - 1] = lr.predict_proba((P - m0) / s0); s["read-out trained on this view"] = o
    dp = dc.classes_[q.argmax(1)]
    res[v] = {"domain_recall": {int(d): float((dp[vd == d] == d).mean()) for d in np.unique(vd)}}
    print(f"\n== {v}: domain classifier recall " + " ".join(f"D{d}:{r:.2f}" for d, r in res[v]["domain_recall"].items()))
    for n, p in s.items():
        pr = p.argmax(1) + 1
        rec = {c: float((pr[d5 & (vs == c)] == c).mean()) for c in SP}
        fa = {c: float((pr[d5 & (vs != c)] == c).mean()) for c in SP}
        res[v][n] = {"BA6": float(np.mean(list(rec.values()))), "recall": rec, "false_call": fa}
        print(f"{n:30} BA6 {res[v][n]['BA6']:.3f} | recall/false-call " + " ".join(f"s{c}:{rec[c]:.2f}/{fa[c]:.2f}" for c in SP))
json.dump(res, open("results_r18_mask.json", "w"), indent=1)
