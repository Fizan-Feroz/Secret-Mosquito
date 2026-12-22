"""Round 18 part 2 selection (METHOD.md 17.2): REF recipe on the 31k subset for the clean and filtered views, trained WITHOUT the mimic cells.
Held-out training/validation clips only; no test data. Usage: python r18_select.py clean bp nr"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
import probe, r7_train as R
from probe import predict_proba
probe.BW = (0.5, 1.0, 2.0); probe.FEAT = "pool_max"; dev = torch.device("cuda")
O = Path("data/r18"); MEM = {"coral": (512, .5, 30), "ep60": (512, 0, 60), "w1024": (1024, 0, 30)}
strip = lambda f: [l.strip().removesuffix(".wav") for l in open(f) if l.strip()]
tid = strip("data/perch_aug/train_subset_ids.txt"); vid = strip(O / "sel_val_ids.txt")[:6000]
par = lambda ids: (np.array([int(i.split("_")[1]) for i in ids]), np.array([int(i.split("_")[3]) for i in ids]))
sp, dm = par(tid); vs, vd = par(vid)
seen = np.array([probe.UNSEEN[s] != d for s, d in zip(vs, vd)]); held = np.isin(sp, [1, 2, 3, 7]) & (dm != 5)


def feats(v):
    if v == "clean":
        a = {k: i for i, k in enumerate(strip("data/perch_embeddings/training_ids.txt"))}; b = {k: i for i, k in enumerate(strip("data/perch_embeddings/validation_ids.txt"))}
        return probe.load("training")[0][[a[i] for i in tid]].astype(np.float32), probe.load("validation")[0][[b[i] for i in vid]].astype(np.float32)
    return np.load(O / f"{v}_train.npy"), np.load(O / f"{v}_val.npy")[:6000]


ba = lambda pr, y: float(np.mean([(pr[y == c] == c).mean() for c in np.unique(y)]))
base = dict(arch="mlp", drop=0.1, lr=1e-3, wd=1e-4, batch=512, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, tmmd=0.0, focal=0.0, grl=0.0, la=0.0)
print("held-out mimic clips", int(held.sum()), {int(c): int((sp[held] == c).sum()) for c in np.unique(sp[held])}, "| validation seen clips", int(seen.sum()))
out = {}
for v in sys.argv[1:]:
    x, xv = feats(v); H, W, rows = [], [], {}
    for n, (w, c, ep) in MEM.items():
        ms = [R.train2(x[~held], sp[~held], dm[~held], argparse.Namespace(**base, width=w, coral=c, epochs=ep), k, dev) for k in range(3)]
        h = np.mean([predict_proba(m, x[held], dev) for m in ms], 0); pv = np.mean([predict_proba(m, xv, dev) for m in ms], 0); H.append(h); W.append(pv)
        rows[n] = {"mimic_BA": ba(h.argmax(1) + 1, sp[held]), "val_seen_BA": ba(pv.argmax(1)[seen] + 1, vs[seen])}
    h, pv = np.mean(H, 0).argmax(1) + 1, np.mean(W, 0).argmax(1) + 1
    r = {"mimic_BA": ba(h, sp[held]), "val_seen_BA": ba(pv[seen], vs[seen]), "mimic_recall": {int(c): float((h[sp[held] == c] == c).mean()) for c in np.unique(sp[held])}, "members": rows}
    r["score"] = r["mimic_BA"] + r["val_seen_BA"]; out[v] = r
    print(f"{v:6} score {r['score']:.4f} mimic {r['mimic_BA']:.4f} val seen {r['val_seen_BA']:.4f} | recall " + " ".join(f"s{c}:{z:.3f}" for c, z in r["mimic_recall"].items()) + " | members mimic/seen " + " ".join(f"{n}:{m['mimic_BA']:.3f}/{m['val_seen_BA']:.3f}" for n, m in rows.items()), flush=True)
if "clean" in out:
    c = out["clean"]
    for v, r in out.items():
        if v != "clean":
            up = sum(r["members"][n]["mimic_BA"] > c["members"][n]["mimic_BA"] for n in MEM)
            r["pass"] = bool(r["score"] - c["score"] > 0.02 and up >= 2 and r["val_seen_BA"] >= c["val_seen_BA"] - 0.02)
            print(f"{v}: score gain {r['score'] - c['score']:+.4f}, members with higher mimic BA {up}/3, seen change {r['val_seen_BA'] - c['val_seen_BA']:+.4f} -> {'PASS' if r['pass'] else 'FAIL'}")
json.dump(out, open("results_r18_select.json", "w"), indent=1)
print("SELECT DONE")
