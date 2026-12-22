"""Round 17 version of r15_ft.py: trains on ALL 213,647 training clips (train.npy + train_rest.npy), resumable every 500 steps, larger inference
batches, no test metric computed or printed. Original description follows.
Round 15: fine-tune Bird-MAE-Large (last K transformer blocks + fc_norm + new heads) on the 31,308-clip training subset with the REF domain losses.
Inputs: cached spectrograms from r15_cache.py (first 5 s window of each clip).  Model: embed_birdmae.BirdMAE (weights models/birdmae/model.safetensors).
Frozen part (patch embedding and blocks before the last K) runs under no_grad in fp16 autocast; the last K blocks, fc_norm, a species head
(Linear 1024->9) and a domain head (Linear 1024->5) train with AdamW (backbone lr --lr_bb, head lr --lr_head, weight decay 1e-4, 50 warm-up steps,
cosine decay), fp16 autocast with GradScaler.
Loss = CE(species; main batch) + 0.01 * CE(domain head) + --mmd * MMD + --coral * CORAL (+ --grl * adversarial domain CE on gradient-reversed embeddings).
MMD / CORAL are computed on the 1024-d embedding of the main batch plus a domain sub-batch of --dsub clips from each of D1..D4 (so the alignment losses
are active although D5 is 96% of the pool; cross-entropy is computed on the uniformly sampled main batch only, no re-weighting).
--mimic: remove ALL non-D5 clips of species 1,2,3,7 (aegypti, albopictus, quinquefasciatus, pipiens) from training, so each is seen only in D5, like
aegypti/gambiae/arabiensis on the test set; report recall on those held-out clips and seen-site BA on the validation subset.
Final runs (no --mimic) also save test probabilities/embeddings."""
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
import probe
from embed_birdmae import BirdMAE, WEIGHTS

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--K", type=int, default=2)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--dsub", type=int, default=4)
ap.add_argument("--lr_bb", type=float, default=1e-5)
ap.add_argument("--lr_head", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--mmd", type=float, default=1.0)
ap.add_argument("--coral", type=float, default=0.5)
ap.add_argument("--grl", type=float, default=0.0)
ap.add_argument("--mimic", action="store_true")
ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after this many steps")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
dev = torch.device("cuda")
probe.BW = (0.5, 1.0, 2.0)
FB = Path("data/bm_fbank")
UNSEEN = {1: 3, 2: 2, 3: 1, 4: 1, 5: 1, 6: 4, 7: 3, 8: 2, 9: 4}


def parse(ids):
    return (np.array([int(i.split("_")[1]) for i in ids]), np.array([int(i.split("_")[3]) for i in ids]))


def ids_of(split):
    return (FB / f"{split}_ids.txt").read_text().split("\n")


class Cat:
    """Row-indexable view over several memmaps."""
    def __init__(self, arrs):
        self.a, self.off = arrs, np.cumsum([0] + [len(x) for x in arrs])

    def __len__(self):
        return int(self.off[-1])

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        out = np.empty((len(idx), 512, 128), np.float16)
        for x, o, e in zip(self.a, self.off[:-1], self.off[1:]):
            m = np.flatnonzero((idx >= o) & (idx < e))
            if len(m):
                out[m] = x[idx[m] - o]
        return out


Xtr = Cat([np.load(FB / "train.npy", mmap_mode="r"), np.load(FB / "train_rest.npy", mmap_mode="r")])
sp, dm = parse(ids_of("train") + ids_of("train_rest"))
assert len(Xtr) == len(sp)
pool = np.arange(len(sp))
held = np.zeros(len(sp), bool)
if a.mimic:
    held = np.isin(sp, [1, 2, 3, 7]) & (dm != 5)
    pool = np.flatnonzero(~held)
print("train pool", len(pool), "held-out mimic clips", int(held.sum()), flush=True)
dom_pool = {d: pool[dm[pool] == d] for d in range(1, 5)}

model = BirdMAE()
model.load_state_dict(load_file(str(WEIGHTS)), strict=True)
model = model.to(dev)
for p in model.parameters():
    p.requires_grad = False
train_blocks = list(model.blocks)[-a.K:] if a.K > 0 else []
for mod in train_blocks + [model.fc_norm]:
    for p in mod.parameters():
        p.requires_grad = True
head = nn.Linear(1024, 9).to(dev)
dhead = nn.Linear(1024, 5).to(dev)
adv = nn.Sequential(nn.Linear(1024, 256), nn.GELU(), nn.Linear(256, 5)).to(dev) if a.grl > 0 else None


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


def tokens_before_trainable(x):
    x = model.patch_embed.proj(x).flatten(2).transpose(1, 2)
    x = x + model.pos_embed[:, 1:]
    cls = (model.cls_token + model.pos_embed[:, :1]).expand(len(x), -1, -1)
    x = torch.cat([cls, x], 1)
    for blk in list(model.blocks)[: len(model.blocks) - a.K]:
        x = blk(x)
    return x


def embed(x, grad):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        t = tokens_before_trainable(x)
    with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.float16):
        for blk in train_blocks:
            t = blk(t)
        return model.fc_norm(t[:, 1:].mean(1)).float()


def batch_x(idx):
    idx = np.sort(idx)
    return idx, torch.from_numpy(np.ascontiguousarray(Xtr[idx])).to(dev).float().unsqueeze(1)


params_bb = [p for m in train_blocks + [model.fc_norm] for p in m.parameters()]
params_hd = list(head.parameters()) + list(dhead.parameters()) + ([] if adv is None else list(adv.parameters()))
opt = torch.optim.AdamW([{"params": params_bb, "lr": a.lr_bb}, {"params": params_hd, "lr": a.lr_head}], weight_decay=a.wd)
spe = len(pool) // a.batch
total = int(spe * a.epochs)
if a.max_steps:
    total = min(total, a.max_steps)
warm = 50
base = [a.lr_bb, a.lr_head]
scaler = torch.amp.GradScaler()
t0 = time.time()
model.eval()  # no dropout in this backbone; keep LN behaviour fixed
step = 0
order = np.concatenate([rng.permutation(pool) for _ in range(int(math.ceil(a.epochs)) + 1)])
CK = Path(f"models/birdmae_ft/{a.tag}_resume.pt")
CK.parent.mkdir(parents=True, exist_ok=True)
step0 = 0
trained = nn.ModuleList(train_blocks + [model.fc_norm, head, dhead])
if CK.exists():
    c = torch.load(CK, map_location=dev)
    trained.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
    step = step0 = c["step"]
    rng = np.random.default_rng(a.seed + 1000 + step)
    print("resumed at step", step, flush=True)
while step < total:
    if step > step0 and step % 500 == 0:
        torch.save({"model": trained.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step}, str(CK) + ".tmp")
        os.replace(str(CK) + ".tmp", CK)
    mult = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    for g, b in zip(opt.param_groups, base):
        g["lr"] = b * mult
    main = order[step * a.batch:(step + 1) * a.batch]
    sub = np.concatenate([rng.choice(dom_pool[d], a.dsub, replace=False) for d in range(1, 5)]) if a.dsub > 0 else np.array([], int)
    allidx = np.concatenate([main, sub])
    idx_sorted, x = batch_x(allidx)
    order_back = np.argsort(np.argsort(allidx, kind="stable"), kind="stable")
    x = x[torch.as_tensor(order_back, device=dev)]  # back to allidx order
    h = embed(x, True)
    S = torch.as_tensor(sp[allidx] - 1, device=dev)
    D = torch.as_tensor(dm[allidx] - 1, device=dev)
    nm = len(main)
    ce = F.cross_entropy(head(h[:nm]), S[:nm])
    loss = ce + 0.01 * F.cross_entropy(dhead(h), D)
    if a.mmd > 0:
        loss = loss + a.mmd * probe.mmd_loss(h, D)
    if a.coral > 0:
        loss = loss + a.coral * probe.coral_loss(h, D)
    if adv is not None:
        loss = loss + a.grl * F.cross_entropy(adv(GradRev.apply(h)), D)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    step += 1
    if step % 100 == 0 or step == step0 + 1:
        print(f"step {step}/{total} loss {loss.item():.4f} ce {ce.item():.4f} | {(step - step0) * len(allidx) / (time.time() - t0):.1f} clips/s | mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


@torch.no_grad()
def predict(X, idx, want_emb=False):
    P, E = [], []
    for b in range(0, len(idx), 128):
        x = torch.from_numpy(np.ascontiguousarray(X[idx[b:b + 128]])).to(dev).float().unsqueeze(1)
        h = embed(x, False)
        P.append(F.softmax(head(h), 1).cpu().numpy())
        if want_emb:
            E.append(h.cpu().numpy().astype(np.float16))
    return np.concatenate(P), (np.concatenate(E) if want_emb else None)


def ba(pred, true):
    return float(np.mean([(pred[true == c] == c).mean() for c in np.unique(true)]))


Path("models/birdmae_ft").mkdir(parents=True, exist_ok=True)
torch.save({"blocks": [b.state_dict() for b in train_blocks], "fc_norm": model.fc_norm.state_dict(), "head": head.state_dict(), "K": a.K, "args": vars(a)},
           f"models/birdmae_ft/{a.tag}.pt")
res = {"tag": a.tag, "args": vars(a), "steps": step, "train_seconds": time.time() - t0}
Xv = np.load(FB / "val.npy", mmap_mode="r")
vsp, vdm = parse(ids_of("val"))
vseen = np.array([UNSEEN[int(s)] != int(d) for s, d in zip(vsp, vdm)])
pv, ev = predict(Xv, np.arange(len(vsp)), want_emb=True)
res["val_seen_BA"] = ba(pv.argmax(1)[vseen] + 1, vsp[vseen])
res["val_unseen_BA"] = ba(pv.argmax(1)[~vseen] + 1, vsp[~vseen]) if (~vseen).any() else None
Path("data/birdmae_ft").mkdir(parents=True, exist_ok=True)
np.save(f"data/birdmae_ft/{a.tag}_val_emb.npy", ev)
np.save(f"outputs_r7/ft_{a.tag}_valprobs.npy", pv.astype(np.float32))
print(json.dumps(res), flush=True)
json.dump(res, open(f"results_r17_{a.tag}.json", "w"), indent=1)
Xn = np.load(FB / "valnd.npy", mmap_mode="r")
pn, _ = predict(Xn, np.arange(len(Xn)))
np.save(f"outputs_r7/ft_{a.tag}_valndprobs.npy", pn.astype(np.float32))
Xte = np.load(FB / "test.npy", mmap_mode="r")
pt, et = predict(Xte, np.arange(len(Xte)), want_emb=True)
np.save(f"outputs_r7/ft_{a.tag}_testprobs.npy", pt.astype(np.float32))
np.save(f"data/birdmae_ft/{a.tag}_test_emb.npy", et)
print("test/val predictions saved (not scored)", flush=True)
ptr, etr = predict(Xtr, np.arange(len(sp)), want_emb=True)  # order: train_ids.txt then train_rest_ids.txt
np.save(f"data/birdmae_ft/{a.tag}_train_emb.npy", etr)
print("ALL DONE", flush=True)
