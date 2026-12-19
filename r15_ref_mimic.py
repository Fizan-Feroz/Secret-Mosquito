"""Round 15 reference for the mimic cells: the frozen Bird-MAE embedding (mean over windows, 1024-d) with the REF CORAL probe recipe
(width 512, MMD 1.0, CORAL 0.5, 30 epochs, 2 seeds) trained on the 31,308-clip subset WITHOUT the non-D5 clips of species 1,2,3,7; scored on those
held-out clips and on the 6,000-clip validation subset (seen-site BA).  This is the 'K=0, probe on frozen features' comparison for r15_ft.py."""
import argparse, json
import numpy as np, torch
import r9_bird as B
import r7_train as R
import probe
from probe import predict_proba
from pathlib import Path

probe.BW = (0.5, 1.0, 2.0)
UNSEEN = {1: 3, 2: 2, 3: 1, 4: 1, 5: 1, 6: 4, 7: 3, 8: 2, 9: 4}
ids, x = B.load_split("train")
sp = np.array([int(i.split("_")[1]) for i in ids])
dm = np.array([int(i.split("_")[3]) for i in ids])
fb_ids = (Path("data/bm_fbank/train_ids.txt")).read_text().split("\n")
assert ids == fb_ids, "order differs from the cached spectrograms"
vids_all, xv_all = B.load_split("val")
pos = {k: i for i, k in enumerate(vids_all)}
vids = (Path("data/bm_fbank/val_ids.txt")).read_text().split("\n")
xv = xv_all[[pos[i] for i in vids]]
vsp = np.array([int(i.split("_")[1]) for i in vids])
vdm = np.array([int(i.split("_")[3]) for i in vids])
vseen = np.array([UNSEEN[int(s)] != int(d) for s, d in zip(vsp, vdm)])
held = np.isin(sp, [1, 2, 3, 7]) & (dm != 5)
tr = ~held
args = argparse.Namespace(arch="mlp", width=512, drop=0.1, lr=1e-3, wd=1e-4, batch=512, epochs=30, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, coral=0.5,
                          tmmd=0.0, bw="0.5,1,2", selftrain=0, testcl=0, testsrc="emb", aug="", aug_ce_only=False, aug_d5only=False, testview="clean",
                          feat="pool_max", std="none", step="15", reweight="none", wcap=20.0, focal=0.0, seed=0, ensemble=2, dshift=0.0, grl=0.0, la=0.0)
dev = torch.device("cuda")
ph, pv = [], []
for k in range(2):
    m = R.train2(x[tr].astype(np.float32), sp[tr], dm[tr], args, k, dev)
    ph.append(predict_proba(m, x[held].astype(np.float32), dev))
    pv.append(predict_proba(m, xv.astype(np.float32), dev))
ph, pv = np.mean(ph, 0), np.mean(pv, 0)


def ba(pred, true):
    return float(np.mean([(pred[true == c] == c).mean() for c in np.unique(true)]))


pr = ph.argmax(1) + 1
res = {"mimic_BA": ba(pr, sp[held]), "mimic_recall": {int(c): float((pr[sp[held] == c] == c).mean()) for c in np.unique(sp[held])},
       "val_seen_BA": ba(pv.argmax(1)[vseen] + 1, vsp[vseen]), "n_train": int(tr.sum()), "n_held": int(held.sum())}
print(json.dumps(res))
json.dump(res, open("results_r15_frozen_probe.json", "w"), indent=1)
