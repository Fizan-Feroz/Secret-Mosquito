"""Round 9: REF-style probe (MMD + CORAL) on Bird-MAE-Large embeddings.

Trains on the 31,308-clip training subset (all non-D5 clips + 30,000 D5) whose Bird-MAE embeddings were extracted by
embed_birdmae.py; predicts the full test and validation sets (same order as test_ids.txt / validation_ids.txt).
Uses train2 from r7_train.py unchanged, so the loss, schedule and noise match the Perch REF members.
Saves outputs_r7/<tag>_seedprobs.npy / _valprobs.npy and appends a scored row to results_r7.jsonl.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import probe
import r7_train as R
from probe import predict_proba

ROOT = Path(__file__).resolve().parent
BM = ROOT / "data/birdmae"


def load_split(name):
    ids, emb = [], []
    for f in sorted((BM / name).glob("[0-9][0-9][0-9][0-9].npz")):
        z = np.load(f)
        ids.extend(i.removesuffix(".wav") for i in z["ids"].tolist())
        emb.append(z["emb"].astype(np.float32))
    return ids, np.concatenate(emb)


def labels(ids):
    parts = [i.split("_") for i in ids]
    return np.array([int(p[1]) for p in parts]), np.array([int(p[3]) for p in parts])


def ref_ids(name):
    return [l.strip().removesuffix(".wav") for l in (ROOT / "data/perch_embeddings" / name).read_text().splitlines() if l.strip()]


def load_all():
    tr_ids, xtr = load_split("train")
    te_ids, xt = load_split("test")
    va_ids, xv = load_split("val")
    assert te_ids == ref_ids("test_ids.txt") and va_ids == ref_ids("validation_ids.txt"), "order differs from id files"
    sp, dom = labels(tr_ids)
    return xtr, sp, dom, xv, xt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mmd", type=float, default=1.0)
    p.add_argument("--coral", type=float, default=0.5)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--fdrop", type=float, default=0.1)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--ls", type=float, default=0.0)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ensemble", type=int, default=3)
    p.add_argument("--std", choices=["none", "global"], default="none")
    p.add_argument("--step", default="9b")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    # fields train2 / flags expect from r7_train's parser
    a.arch, a.bw, a.tmmd, a.selftrain, a.testcl, a.testsrc = "mlp", "0.5,1,2", 0.0, 0, 0, "emb"
    a.aug, a.aug_ce_only, a.aug_d5only, a.testview, a.feat = "", False, False, "clean", "birdmae"
    probe.BW = tuple(float(v) for v in a.bw.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xtr, sp, dom, xv, xt = load_all()
    if a.std == "global":
        st = R.zfit(xtr)
        xtr, xv, xt = R.z(xtr, st), R.z(xv, st), R.z(xt, st)
    seed_p, seed_v = [], []
    for k in range(a.ensemble):
        model = R.train2(xtr, sp, dom, a, a.seed + k, device)
        seed_p.append(predict_proba(model, xt, device))
        seed_v.append(predict_proba(model, xv, device))
    R.save_and_score(a, a.tag, np.stack(seed_p), np.stack(seed_v))


if __name__ == "__main__":
    main()
