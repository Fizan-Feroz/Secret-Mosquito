"""Round 17 reference: REF CORAL recipe probe (width 512, MMD 1.0, CORAL 0.5, 30 epochs, 2 seeds, global z-score) on the fine-tuned embeddings
of all training clips. Saves test probabilities; prints no test score. Usage: python r17_probe.py full2"""
import argparse, sys
import numpy as np, torch
import probe, r7_train as R
from probe import predict_proba

tag = sys.argv[1]
probe.BW = (0.5, 1.0, 2.0)
ids = open("data/bm_fbank/train_ids.txt").read().split("\n") + open("data/bm_fbank/train_rest_ids.txt").read().split("\n")
sp = np.array([int(i.split("_")[1]) for i in ids])
dm = np.array([int(i.split("_")[3]) for i in ids])
x = np.load(f"data/birdmae_ft/{tag}_train_emb.npy").astype(np.float32)
xt = np.load(f"data/birdmae_ft/{tag}_test_emb.npy").astype(np.float32)
assert len(x) == len(ids)
mu, sd = x.mean(0), x.std(0) + 1e-6
x, xt = (x - mu) / sd, (xt - mu) / sd
a = argparse.Namespace(arch="mlp", width=512, drop=0.1, lr=1e-3, wd=1e-4, batch=512, epochs=30, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, coral=0.5,
                       tmmd=0.0, focal=0.0, grl=0.0, la=0.0)
dev = torch.device("cuda")
p = np.mean([predict_proba(R.train2(x, sp, dm, a, k, dev), xt, dev) for k in range(2)], 0)
np.save(f"outputs_r7/r17_{tag}_probe_testprobs.npy", p.astype(np.float32))
print("probe saved", p.shape)
