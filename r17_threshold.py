"""Round 17: set the override threshold by the rule in METHOD.md 16.3. Reads no test data.
Usage: python r17_threshold.py full2  -> results_r17_threshold.json"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier
import probe

tag = sys.argv[1]
probe.FEAT = "pool_max"
FB = Path("data/bm_fbank")
x, sp, dm = probe.load("training")
x = x.astype(np.float32)
xv = probe.load("validation")[0].astype(np.float32)
strip = lambda f: [l.strip().removesuffix(".wav") for l in open(f) if l.strip()]
parse = lambda ids: (np.array([int(i.split("_")[1]) for i in ids]), np.array([int(i.split("_")[3]) for i in ids]))
posv = {k: i for i, k in enumerate(strip("data/perch_embeddings/validation_ids.txt"))}
post = {k: i for i, k in enumerate(strip("data/perch_embeddings/training_ids.txt"))}


def domain_and_prior(keep):
    """Domain classifier (domain_clf.py recipe) and capped uniform-target shift from the training rows in `keep`."""
    rng = np.random.default_rng(0)
    r = np.flatnonzero(keep)
    idx = np.concatenate([r[dm[r] != 5], rng.choice(r[dm[r] == 5], 30000, replace=False)])
    mu, sd = x[idx].mean(0), x[idx].std(0) + 1e-6
    clf = MLPClassifier((256,), alpha=1e-2, max_iter=60, random_state=0).fit((x[idx] - mu) / sd, dm[idx])
    C = np.ones((5, 9))
    np.add.at(C, (dm[r] - 1, sp[r] - 1), 1)
    shift = np.clip(np.log(1 / 9) - np.log(C / C.sum(1, keepdims=True)), -3.0, 3.0)

    def q(f):
        o = np.zeros((len(f), 5))
        o[:, clf.classes_ - 1] = clf.predict_proba((f - mu) / sd)
        return o
    return q, shift


def correct(p, q, shift, tau=0.15):
    l = np.log(p.astype(np.float64) + 1e-9) + tau * (q @ shift)
    e = np.exp(l - l.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fpr(p, y, t):
    fire = np.isin(p.argmax(1) + 1, [4, 5]) & (p.max(1) > t)
    return float(np.mean([fire[y == s].mean() for s in np.unique(y) if s not in (4, 5)]))


q, shift = domain_and_prior(np.ones(len(sp), bool))
v_ids = (FB / "val_ids.txt").read_text().split("\n")
vs, vd = parse(v_ids)
pv = correct(np.load(f"outputs_r7/ft_{tag}_valprobs.npy"), q(xv[[posv[i] for i in v_ids]]), shift)
n_ids = (FB / "valnd_ids.txt").read_text().split("\n")
ns, _ = parse(n_ids)
pn = correct(np.load(f"outputs_r7/ft_{tag}_valndprobs.npy"), q(xv[[posv[i] for i in n_ids]]), shift)
t_ids = (FB / "train_ids.txt").read_text().split("\n")
ts, td = parse(t_ids)
held = np.isin(ts, [1, 2, 3, 7]) & (td != 5)
qm, shm = domain_and_prior(~(np.isin(sp, [1, 2, 3, 7]) & (dm != 5)))
qh = qm(x[[post[i] for i, h in zip(t_ids, held) if h]])
pm = [correct(np.load(f"outputs_r7/ft_{m}_trainprobs.npy")[held], qh, shm) for m in ("m4_s0", "m4_s1")]
d5 = vd == 5
rows, pick = [], None
for t in np.round(np.arange(0.11, 1.0, 0.01), 2):
    g = [fpr(pv[d5], vs[d5], t), fpr(pn, ns, t), float(np.mean([fpr(p, ts[held], t) for p in pm]))]
    rows.append([float(t)] + g)
    if pick is None and g[0] <= 0.02 and g[1] <= 0.05 and g[2] <= 0.05:
        pick = float(t)
for r in rows[::8]:
    print("t %.2f  FPR val-D5 %.4f  val-D1..D4 %.4f  mimic %.4f" % tuple(r))
rec = {}
if pick is not None:
    fire = np.isin(pv.argmax(1) + 1, [4, 5]) & (pv.max(1) > pick)
    rec = {s: float((fire & (pv.argmax(1) + 1 == s))[d5 & (vs == s)].mean()) for s in (4, 5)}
    print("at t:", [r for r in rows if r[0] == pick][0], "| D5 validation recall via override", rec)
print("THRESHOLD", pick)
json.dump({"tag": tag, "threshold": pick, "rows": rows, "val_d5_recall": rec}, open("results_r17_threshold.json", "w"), indent=1)
