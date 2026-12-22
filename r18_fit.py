"""Round 18: refit the headline members (their weights were never saved) and store the weights in models/r18/.  Recipes: run_r9.sh, run_r9f.sh,
METHOD.md section 5. Compares each refit member's validation softmax with the stored one. Usage: python r18_fit.py ref|bm|cat"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
import probe, r7_train as R, r9_bird as B
from probe import predict_proba
probe.BW = (0.5, 1.0, 2.0)
O = Path("models/r18"); O.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
which = sys.argv[1]
base = dict(arch="mlp", drop=0.1, lr=1e-3, wd=1e-4, batch=512, noise=0.05, fdrop=0.1, ls=0.0, mmd=1.0, tmmd=0.0, focal=0.0, grl=0.0, la=0.0)
st = None
if which == "ref":
    probe.FEAT = "pool_max"
    x, sp, dm = probe.load("training"); xv = probe.load("validation")[0].astype(np.float32); x = x.astype(np.float32)
    mem = [("v_coral", 512, .5, 30), ("v_ep60", 512, 0, 60), ("v_w1024", 1024, 0, 30)]
elif which == "bm":
    ids, x = B.load_split("train"); sp, dm = B.labels(ids); xv = B.load_split("val")[1]
    mem = [("bm_coral_ep100", 512, .5, 100), ("bm_mmd_ep100", 512, 0, 100), ("bm_coral_w1024_ep100", 1024, .5, 100)]
else:
    order, xb = B.full_train(); sp, dm = B.labels(order); probe.FEAT = "pool_max"
    x = np.empty((len(xb), 2560), np.float32); x[:, :1536] = probe.load("training")[0]; x[:, 1536:] = xb; del xb
    xv = np.concatenate([probe.load("validation")[0].astype(np.float32), B.load_split("val")[1]], 1)
    st = R.zfit(x); x -= st[0]; x /= st[1]; xv = R.z(xv, st)
    np.savez(O / "cat_std.npz", mu=st[0], sd=st[1])
    mem = [("catF_coral", 512, .5, 30), ("catF_coral_w1024", 1024, .5, 30)]
for tag, w, c, ep in mem:
    ps = []
    for k in range(3):
        t = time.time()
        m = R.train2(x, sp, dm, argparse.Namespace(**base, width=w, coral=c, epochs=ep), k, dev)
        torch.save({"sd": m.state_dict(), "dim": x.shape[1], "width": w}, O / f"{tag}_s{k}.pt")
        ps.append(predict_proba(m, xv, dev)); print(tag, k, f"{time.time() - t:.0f}s", flush=True)
    f = Path(f"outputs_r7/{tag}_valprobs.npy")
    if f.exists():
        old = np.load(f).mean(0); new = np.mean(ps, 0)
        print(f"  {tag}: refit vs stored validation softmax: max diff {np.abs(old - new).max():.3f}, argmax agreement {(old.argmax(1) == new.argmax(1)).mean():.4f}", flush=True)
print("FIT DONE", which, flush=True)
