"""Round 18: the one pre-declared test scoring (METHOD.md 17.2): filtered REF (3 members x 3 seeds, 31k subset, view nr) + uniform-target correction
(cap 3, tau 0.15; domain classifier of the headline). Clean-audio REF on the same 31k subset is printed as a reference, not a candidate."""
import argparse, json
import numpy as np, torch
import probe, r7_train as R, r13_grouped as G
from probe import predict_proba
probe.BW = (0.5, 1.0, 2.0); probe.FEAT = "pool_max"; dev = torch.device("cuda")
strip = lambda f: [l.strip().removesuffix(".wav") for l in open(f) if l.strip()]
tid = strip("data/perch_aug/train_subset_ids.txt"); pos = {k: i for i, k in enumerate(strip("data/perch_embeddings/training_ids.txt"))}
sp = np.array([int(i.split("_")[1]) for i in tid]); dm = np.array([int(i.split("_")[3]) for i in tid])
base = dict(arch="mlp", drop=0.1, lr=1e-3, wd=1e-4, batch=512, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, tmmd=0.0, focal=0.0, grl=0.0, la=0.0)
MEM = [(512, .5, 30), (512, 0, 60), (1024, 0, 30)]


def ref(x, xt):
    return np.mean([predict_proba(R.train2(x, sp, dm, argparse.Namespace(**base, width=w, coral=c, epochs=e), k, dev), xt, dev) for w, c, e in MEM for k in range(3)], 0).astype(np.float64)


F = ref(np.load("data/r18/nr_train.npy"), np.load("data/r18/nr_test.npy")); np.save("outputs_r7/r18_nr_testprobs.npy", F.astype(np.float32))
K = ref(probe.load("training")[0][[pos[i] for i in tid]].astype(np.float32), probe.load("test")[0].astype(np.float32)); np.save("outputs_r7/r18_clean31k_testprobs.npy", K.astype(np.float32))
CORR = "unif|3.0|0.15"; rows = []; pred = {}
for n, p in {"FROZEN nr REF + correction": G.apply(F, CORR), "headline": G.apply(G.bases["gate[BM,CAT,WH]"], CORR), "ref: nr REF, no correction": F, "ref: clean 31k REF + correction": G.apply(K, CORR), "ref: clean 31k REF": K}.items():
    pr = p.argmax(1) + 1; pred[n] = pr
    rec = {int(c): float((pr[G.unseen & (G.spt == c)] == c).mean()) for c in range(1, 10)}
    r = {"system": n, "unseen": float(G.ba(pr[G.unseen], G.spt[G.unseen])), "ci": G.block_boot(pr, G.unseen, G.blocks(100)), "seen": float(G.ba(pr[~G.unseen], G.spt[~G.unseen])), "unseen_recall": rec}
    rows.append(r)
    print(f"{n:32} unseen {r['unseen']:.4f} CI [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] seen {r['seen']:.4f} | " + " ".join(f"s{c}:{v:.3f}" for c, v in rec.items()), flush=True)


def paired(a, b, seed=0):
    rng = np.random.default_rng(seed); grp = G.blocks(100); per = []
    for c in range(1, 10):
        m = G.unseen & (G.spt == c); _, inv = np.unique(grp[m], return_inverse=True)
        per.append((np.bincount(inv), np.bincount(inv, weights=(a[m] == c).astype(float) - (b[m] == c))))
    d = []
    for _ in range(2000):
        d.append(np.mean([h[k].sum() / n[k].sum() for n, h in per for k in [rng.integers(len(n), size=len(n))]]))
    return [float(np.mean([h.sum() / n.sum() for n, h in per]))] + [float(z) for z in np.percentile(d, [2.5, 97.5])]


diff = {o: paired(pred["FROZEN nr REF + correction"], pred[o]) for o in ("headline", "ref: clean 31k REF + correction")}
for o, d in diff.items():
    print(f"FROZEN minus {o}: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")
json.dump({"rows": rows, "diff": diff}, open("results_r18_test.json", "w"), indent=1)
