import time, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from embed_birdmae import load_model, embed_windows, features
from embed_aug import subset_ids, tiled
from embed_variants import load32
ids = subset_ids()
sp = np.array([int(i.split("_")[1]) for i in ids]); dom = np.array([int(i.split("_")[3]) for i in ids])
rng = np.random.default_rng(1)
sel = np.concatenate([rng.choice(np.flatnonzero(sp == s), 40, replace=False) for s in range(1, 10) if (sp == s).sum() >= 40])
model = load_model()
print("strict load OK; pos_embed finite", torch.isfinite(model.pos_embed).all().item(), "| params(M)", sum(p.numel() for p in model.parameters()) / 1e6)
pool = ThreadPoolExecutor(6)
t0 = time.time()
tl = [tiled(load32(ids[i])) for i in sel]
print("load", len(sel), "clips", round(time.time() - t0, 1), "s; windows", sum(len(t) for t in tl))
allw = np.concatenate(tl)
t0 = time.time(); e = embed_windows(model, allw, pool); torch.cuda.synchronize(); dt = time.time() - t0
print("windows/s", round(len(allw) / dt, 1), "| finite", np.isfinite(e).all(), "| norm mean", np.linalg.norm(e, axis=1).mean().round(2))
# fp32 vs fp16 autocast
x = features(allw[:8]).cuda()
with torch.inference_mode():
    a = model(x).float()
    with torch.autocast("cuda", dtype=torch.float16): b = model(x).float()
print("fp16 vs fp32 cosine min", torch.nn.functional.cosine_similarity(a, b).min().item())
# per-clip mean, species separation by nearest neighbour (leave-one-out) and domain leakage
k = 0; emb = []
for t in tl: emb.append(e[k:k + len(t)].mean(0)); k += len(t)
emb = np.stack(emb); y = sp[sel]; d = dom[sel]
z = (emb - emb.mean(0)) / (emb.std(0) + 1e-6)
z /= np.linalg.norm(z, axis=1, keepdims=True)
S = z @ z.T; np.fill_diagonal(S, -9)
nn_ = S.argmax(1)
print("LOO 1-NN species acc", (y[nn_] == y).mean().round(3), "| chance ~", round(1 / len(set(y)), 3))
print("species", sorted(set(y)), "domains in sample", sorted(set(d)))
