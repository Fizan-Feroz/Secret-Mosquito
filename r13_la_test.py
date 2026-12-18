"""Round 13: train the ref_coral member (width 512, CORAL 0.5, MMD 1.0, 30 epochs, 3 seeds) with training-time logit adjustment tau_la,
frozen from held-out training domains, and score once on the test set. Also combined with the frozen round-12 correction (uniform cap 3, tau 0.15).
Usage: python r13_la_test.py <tau_la>"""
import sys, json, argparse
import numpy as np, torch
import probe, protocol as P, r7_train as R
from probe import predict_proba
import r13_grouped as G
from r9_combine import load_probs
LA = float(sys.argv[1])
probe.FEAT = "pool_max"; probe.BW = (0.5, 1.0, 2.0)
x, sp, dm = probe.load("training"); xt = probe.load("test")[0].astype(np.float32); x = x.astype(np.float32)
C = np.ones((5, 9))
for s, d in zip(sp, dm): C[d - 1, s - 1] += 1
args = argparse.Namespace(arch="mlp", width=512, drop=0.1, lr=1e-3, wd=1e-4, batch=512, epochs=30, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, coral=0.5,
                          tmmd=0.0, bw="0.5,1,2", selftrain=0, testcl=0, testsrc="emb", aug="", aug_ce_only=False, aug_d5only=False, testview="clean",
                          feat="pool_max", std="none", step="13", reweight="none", wcap=20.0, focal=0.0, seed=0, ensemble=3, dshift=0.0,
                          la=LA, la_logpi=np.log(C / C.sum(1, keepdims=True)))
dev = torch.device("cuda"); ps = []
for k in range(3):
    m = R.train2(x, sp, dm, args, k, dev); ps.append(predict_proba(m, xt, dev)); print("seed", k, "done", flush=True)
p_la = np.mean(ps, 0); np.save(f"outputs_r7/la{LA}_testprobs.npy", p_la.astype(np.float32))
ids, spt, dmt, unseen = G.ids, G.spt, G.dmt, G.unseen
def report(name, p):
    pr = p.argmax(1) + 1; u = G.ba(pr[unseen], spt[unseen]); s = G.ba(pr[~unseen], spt[~unseen])
    lo, hi = G.block_boot(pr, unseen, G.blocks(100)); r = {c: float((pr[unseen & (spt == c)] == c).mean()) for c in (1, 4, 5)}
    print(f"{name:34} unseen {u:.4f} block-CI [{lo:.4f},{hi:.4f}] seen {s:.4f} gamb {r[4]:.3f} arab {r[5]:.3f} aeg {r[1]:.3f}", flush=True)
    return {"name": name, "unseen": u, "ci": [lo, hi], "seen": s, "gamb": r[4], "arab": r[5], "aeg": r[1]}
rows = []
for name, p in (("ref_coral (no la)", load_probs("ref_coral")), (f"ref_coral + la {LA}", p_la)):
    rows.append(report(name, p)); rows.append(report(name + " + frozen unif cap3 tau0.15", G.apply(p, "unif|3.0|0.15")))
json.dump(rows, open(f"results_r13_la_test_{LA}.json", "w"), indent=1)
