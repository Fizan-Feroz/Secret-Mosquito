"""Round 10 (2c): specialist probe on concatenated Perch max-pool + full-set Bird-MAE features, trained only on the clips of
species S = {aegypti, quinquefasciatus, gambiae, arabiensis, pipiens} (the targets and their main confusers). At test time the
specialist replaces the base probabilities on clips where the base argmax is in S (hard replacement 'repl', or averaged 'avg').
Same REF recipe (MMD 1.0 + CORAL 0.5, 3 seeds, 30 epochs) as the other probes."""
import argparse, numpy as np, torch
import probe, r7_train as R
import r9_bird as B
from probe import predict_proba

ap = argparse.ArgumentParser()
ap.add_argument("--classes", default="1,3,4,5,7"); ap.add_argument("--tag", default="spec"); ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--width", type=int, default=512); ap.add_argument("--coral", type=float, default=0.5); ap.add_argument("--reweight", default="none")
a = ap.parse_args()
S = [int(c) for c in a.classes.split(",")]
order, xb = B.full_train()
probe.FEAT = "pool_max"
xp, sp, dom = probe.load("training")
xtr = np.concatenate([xp.astype(np.float32), xb], 1)
xv_p = probe.load("validation")[0].astype(np.float32); xt_p = probe.load("test")[0].astype(np.float32)
_, xt_b = B.load_split("test"); _, xv_b = B.load_split("val")
xt = np.concatenate([xt_p, xt_b], 1); xv = np.concatenate([xv_p, xv_b], 1)
keep = np.isin(sp, S)
st = R.zfit(xtr[keep])
xtr_k, sp_k, dom_k = R.z(xtr[keep], st), sp[keep], dom[keep]
xt, xv = R.z(xt, st), R.z(xv, st)
ns = types = None
args = argparse.Namespace(arch="mlp", width=a.width, drop=0.1, lr=1e-3, wd=1e-4, batch=512, epochs=a.epochs, noise=0.05, fdrop=0.1, ls=0.0,
                          mmd=1.0, coral=a.coral, tmmd=0.0, bw="0.5,1,2", selftrain=0, testcl=0, testsrc="emb", aug="", aug_ce_only=False,
                          aug_d5only=False, testview="clean", feat="spec" + a.classes, std="global", step="10c", reweight=a.reweight, wcap=20.0, focal=0.0, seed=0, ensemble=3)
probe.BW = (0.5, 1.0, 2.0)
dev = torch.device("cuda")
sp_ps, sp_vs = [], []
for k in range(3):
    m = R.train2(xtr_k, sp_k, dom_k, args, k, dev, weight=R.make_weights(sp_k, dom_k, a.reweight))
    sp_ps.append(predict_proba(m, xt, dev)); sp_vs.append(predict_proba(m, xv, dev))
R.save_and_score(args, a.tag, np.stack(sp_ps), np.stack(sp_vs))
