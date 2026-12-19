"""Round 16: build the probability arrays needed to compare the pre-declared combinations (METHOD.md section 14).
Usage: python r16_build.py mimic m4_s0 m4_s1        (mimic cells: the non-D5 clips of species 1,2,3,7 held out)
       python r16_build.py final f4_s0 f4_s1 f4_s2  (test set)
Outputs outputs_r7/r16_mimic.npz or r16_final.npz with the sources base, head, ftprobe, catprobe on the evaluation sets."""
import sys, argparse
from pathlib import Path
import numpy as np, torch
import probe, r7_train as R
from probe import predict_proba

mode, tags = sys.argv[1], sys.argv[2:]
probe.FEAT = "pool_max"
probe.BW = (0.5, 1.0, 2.0)
FB = Path("data/bm_fbank")
OUT = Path("outputs_r7")
dev = torch.device("cuda")
args = argparse.Namespace(arch="mlp", width=512, drop=0.1, lr=1e-3, wd=1e-4, batch=512, epochs=30, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, coral=0.5,
                          tmmd=0.0, bw="0.5,1,2", selftrain=0, testcl=0, testsrc="emb", aug="", aug_ce_only=False, aug_d5only=False, testview="clean",
                          feat="pool_max", std="none", step="16", reweight="none", wcap=20.0, focal=0.0, seed=0, ensemble=2, dshift=0.0, grl=0.0, la=0.0)
UNSEEN = {1: 3, 2: 2, 3: 1, 4: 1, 5: 1, 6: 4, 7: 3, 8: 2, 9: 4}


def strip(path):
    return [l.strip().removesuffix(".wav") for l in Path(path).read_text().splitlines() if l.strip()]


xf, spf, dmf = probe.load("training")
xf = xf.astype(np.float32)
idf = strip("data/perch_embeddings/training_ids.txt")
posf = {k: i for i, k in enumerate(idf)}
sub_ids = (FB / "train_ids.txt").read_text().split("\n")
sub_rows = np.array([posf[i] for i in sub_ids])
sp = spf[sub_rows]
dm = dmf[sub_rows]
perch_sub = xf[sub_rows]
val_ids = (FB / "val_ids.txt").read_text().split("\n")
xv_all = probe.load("validation")[0].astype(np.float32)
posv = {k: i for i, k in enumerate(strip("data/perch_embeddings/validation_ids.txt"))}
perch_val = xv_all[[posv[i] for i in val_ids]]
vsp = np.array([int(i.split("_")[1]) for i in val_ids])
vdm = np.array([int(i.split("_")[3]) for i in val_ids])
vseen = np.array([UNSEEN[int(s)] != int(d) for s, d in zip(vsp, vdm)])


def fit_predict(Xtr, ytr, dtr, Xevs, seeds=2):
    mu, sd_ = Xtr.mean(0), Xtr.std(0) + 1e-6
    ms = [R.train2(((Xtr - mu) / sd_).astype(np.float32), ytr, dtr, args, k, dev) for k in range(seeds)]
    return [np.mean([predict_proba(m, ((X - mu) / sd_).astype(np.float32), dev) for m in ms], 0) for X in Xevs]


res = {"vsp": vsp, "vseen": vseen}
if mode == "mimic":
    held = np.isin(sp, [1, 2, 3, 7]) & (dm != 5)
    tr = ~held
    full_tr = ~(np.isin(spf, [1, 2, 3, 7]) & (dmf != 5))
    hi = np.flatnonzero(held)
    res["yH"] = sp[hi]
    base_H, base_V = fit_predict(xf[full_tr], spf[full_tr], dmf[full_tr], [perch_sub[hi], perch_val])
    res["base_H"], res["base_V"] = base_H, base_V
    heads_H, heads_V, ftp_H, ftp_V, cat_H, cat_V = [], [], [], [], [], []
    for t in tags:
        etr = np.load(f"data/birdmae_ft/{t}_train_emb.npy").astype(np.float32)
        ev = np.load(f"data/birdmae_ft/{t}_val_emb.npy").astype(np.float32)
        heads_H.append(np.load(OUT / f"ft_{t}_trainprobs.npy")[hi])
        heads_V.append(np.load(OUT / f"ft_{t}_valprobs.npy"))
        a, b = fit_predict(etr[tr], sp[tr], dm[tr], [etr[hi], ev])
        ftp_H.append(a); ftp_V.append(b)
        a, b = fit_predict(np.concatenate([etr[tr], perch_sub[tr]], 1), sp[tr], dm[tr],
                           [np.concatenate([etr[hi], perch_sub[hi]], 1), np.concatenate([ev, perch_val], 1)])
        cat_H.append(a); cat_V.append(b)
        print("mimic tag", t, "done", flush=True)
    for k, v in (("head_H", heads_H), ("head_V", heads_V), ("ftprobe_H", ftp_H), ("ftprobe_V", ftp_V), ("catprobe_H", cat_H), ("catprobe_V", cat_V)):
        res[k] = np.mean(v, 0)
    np.savez(OUT / "r16_mimic.npz", **res)
else:
    pte = probe.load("test")[0].astype(np.float32)
    from r9_combine import load_probs
    res["base_T"] = load_probs("REF")
    heads, ftp, cat = [], [], []
    for t in tags:
        etr = np.load(f"data/birdmae_ft/{t}_train_emb.npy").astype(np.float32)
        ete = np.load(f"data/birdmae_ft/{t}_test_emb.npy").astype(np.float32)
        heads.append(np.load(OUT / f"ft_{t}_testprobs.npy"))
        ftp.append(fit_predict(etr, sp, dm, [ete])[0])
        cat.append(fit_predict(np.concatenate([etr, perch_sub], 1), sp, dm, [np.concatenate([ete, pte], 1)])[0])
        print("final tag", t, "done", flush=True)
    res["head_T"], res["ftprobe_T"], res["catprobe_T"] = np.mean(heads, 0), np.mean(ftp, 0), np.mean(cat, 0)
    res["tags"] = np.array(tags)
    np.savez(OUT / "r16_final.npz", **res)
print("saved", mode)
