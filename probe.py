"""MMD-aligned probe on frozen Perch 2.0 embeddings.

Model: LayerNorm -> Linear(1536,256) -> 2 pre-LN residual blocks -> LayerNorm,
with a species head and a domain head. arch="linear" gives a single linear layer
(the linear-probe reference). Loss = CE(species) + mmd_weight * MMD(domains in batch).
Augmentation: Gaussian noise on embeddings (noise) and feature dropout (fdrop).

Two modes:
  val  : hold out one non-D5 training domain per species (held-out-site proxy).
         Trains without those clips and scores balanced accuracy on them.
  test : train on all training clips, score the official test set:
         BA_unseen (each species' designated unseen domain) and BA_seen.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
EMB = ROOT / "data/perch_embeddings"
META = ROOT / "CD-MSC/Development_data/metadata"
OUT = ROOT / "outputs_probe"
FEAT = ""  # set from --feat in main()
BW = (0.5, 1.0, 2.0)  # MMD bandwidth multipliers of the median distance, set from --bw
SPLIT = json.loads((META / "split_summary.json").read_text())["unseen_domain_by_species"]
SPECIES_IDS = {"Aedes aegypti": 1, "Aedes albopictus": 2, "Culex quinquefasciatus": 3,
               "Anopheles gambiae": 4, "Anopheles arabiensis": 5, "Anopheles dirus": 6,
               "Culex pipiens": 7, "Anopheles minimus": 8, "Anopheles stephensi": 9}
UNSEEN = {SPECIES_IDS[k]: int(v[1]) for k, v in SPLIT.items()}  # species id -> domain number


def load(split):
    ids = [l.strip().removesuffix(".wav") for l in (EMB / f"{split}_ids.txt").read_text().splitlines() if l.strip()]
    parts = [i.split("_") for i in ids]
    species = np.array([int(p[1]) for p in parts])  # 1..9
    domain = np.array([int(p[3]) for p in parts])   # 1..5
    if FEAT == "concat":  # max-pool + baseline mean embedding
        x = np.concatenate([np.load(ROOT / "data/perch_variants" / f"{split}_pool_max.npy"),
                            np.load(EMB / f"{split}.npy")], axis=1)
    elif FEAT:  # exploratory feature variant from embed_variants.py
        x = np.load(ROOT / "data/perch_variants" / f"{split}_{FEAT}.npy")
    else:
        x = np.load(EMB / f"{split}.npy")
    assert len(x) == len(ids)
    return x, species, domain


def balanced_acc(pred, true):
    recalls = [(pred[true == c] == c).mean() for c in np.unique(true)]
    return float(np.mean(recalls)) if recalls else float("nan")


class Probe(nn.Module):
    def __init__(self, arch, dim=1536, width=256, drop=0.1):
        super().__init__()
        self.arch = arch
        if arch == "linear":
            self.body = nn.Identity()
            feat = dim
        else:
            self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
            self.blocks = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(drop))
                for _ in range(2)])
            self.out_norm = nn.LayerNorm(width)
            feat = width
        self.species_head = nn.Linear(feat, 9)
        self.domain_head = nn.Linear(feat, 5)
        self.genus_head = nn.Linear(feat, 3)

    def forward(self, x):
        if self.arch == "linear":
            h = x
        else:
            h = self.inp(x)
            for b in self.blocks:
                h = h + b(h)
            h = self.out_norm(h)
        return self.species_head(h), self.domain_head(h), h


def mmd_rbf(a, b):
    """Multi-bandwidth RBF MMD^2 between two sets, bandwidths from the pooled median distance."""
    z = torch.cat([a, b])
    d2 = torch.cdist(z, z).pow(2)
    med = d2.detach().median().clamp_min(1e-6)
    k = sum(torch.exp(-d2 / (med * s)) for s in BW)
    n, m = len(a), len(b)
    kaa, kbb, kab = k[:n, :n], k[n:, n:], k[:n, n:]
    return kaa.mean() + kbb.mean() - 2 * kab.mean()


def mmd_loss(h, domain):
    """Average MMD between every pair of domains present in the batch (>=4 clips each)."""
    groups = [h[domain == d] for d in torch.unique(domain)]
    groups = [g for g in groups if len(g) >= 4]
    if len(groups) < 2:
        return h.sum() * 0
    terms = [mmd_rbf(groups[i], groups[j]) for i in range(len(groups)) for j in range(i + 1, len(groups))]
    return torch.stack(terms).mean()


def coral_loss(h, domain):
    """Average squared Frobenius distance between feature covariances of domain pairs (CORAL)."""
    groups = [h[domain == d] for d in torch.unique(domain)]
    groups = [g for g in groups if len(g) >= 4]
    if len(groups) < 2:
        return h.sum() * 0
    covs = []
    for g in groups:
        c = g - g.mean(0, keepdim=True)
        covs.append(c.T @ c / (len(g) - 1))
    d = h.shape[1]
    terms = [((covs[i] - covs[j]) ** 2).sum() / (4 * d * d)
             for i in range(len(covs)) for j in range(i + 1, len(covs))]
    return torch.stack(terms).mean()


def supcon_loss(h, y, tau):
    """Supervised contrastive loss on L2-normalised features; positives share the species label."""
    z = F.normalize(h, dim=1)
    sim = z @ z.T / tau
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    cnt = pos.sum(1)
    keep = cnt > 0
    if not keep.any():
        return h.sum() * 0
    per = -(log_prob.masked_fill(~pos, 0.0)).sum(1)[keep] / cnt[keep]
    return per.mean()


# Genus of each species id (1..9): Aedes, Culex, Anopheles
GENUS = torch.tensor([0, 0, 1, 2, 2, 2, 1, 2, 2])


def train(x, species, domain, args, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Probe(args.arch, dim=x.shape[1], width=args.width, drop=args.drop).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(x)
    steps_per_epoch = math.ceil(n / args.batch)
    total = steps_per_epoch * args.epochs
    warm = steps_per_epoch * 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    X = torch.as_tensor(x, dtype=torch.float32, device=device)
    S = torch.as_tensor(species - 1, device=device)
    D = torch.as_tensor(domain - 1, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    model.train()
    genus_of = GENUS.to(device)
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=device, generator=gen)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            xb = X[idx]
            if args.noise > 0:
                xb = xb + args.noise * torch.randn_like(xb)
            if args.fdrop > 0 and args.arch != "linear":
                xb = F.dropout(xb, p=args.fdrop, training=True)
            if args.mixup > 0:  # mix only within a domain, so domain labels and MMD groups stay clean
                partner = torch.arange(len(idx), device=device)
                for d in torch.unique(D[idx]):
                    group = torch.nonzero(D[idx] == d).flatten()
                    partner[group] = group[torch.randperm(len(group), device=device, generator=gen)]
                lam = float(np.random.beta(args.mixup, args.mixup))
                xb = lam * xb + (1 - lam) * xb[partner]
            s_logits, d_logits, h = model(xb)
            loss = F.cross_entropy(s_logits, S[idx], label_smoothing=args.ls)
            if args.mixup > 0:
                loss = lam * loss + (1 - lam) * F.cross_entropy(s_logits, S[idx][partner], label_smoothing=args.ls)
            loss = loss + 0.01 * F.cross_entropy(d_logits, D[idx])
            if args.genus > 0:
                g_logits = model.genus_head(h)
                loss = loss + args.genus * F.cross_entropy(g_logits, genus_of[S[idx]])
            if args.mmd > 0:
                loss = loss + args.mmd * mmd_loss(h, D[idx])
            if args.coral > 0:
                loss = loss + args.coral * coral_loss(h, D[idx])
            if args.supcon > 0:
                loss = loss + args.supcon * supcon_loss(h, S[idx], args.tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model


@torch.no_grad()
def predict_proba(model, x, device, bs=8192):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = torch.as_tensor(x[i:i + bs], dtype=torch.float32, device=device)
        out.append(F.softmax(model(xb)[0], dim=1).cpu().numpy())
    return np.concatenate(out)


def predict(model, x, device):
    return predict_proba(model, x, device).argmax(1) + 1


def run_val(args, device):
    x, species, domain = load("training")
    # held-out-site proxy: per species, the largest non-D5 training domain (if any)
    proxy = {}
    for s in range(1, 10):
        cands = [(int((domain[(species == s) & (domain == d)]).size), d) for d in (1, 2, 3, 4)]
        cands = [c for c in cands if c[0] > 0]
        if cands:
            proxy[s] = max(cands)[1]
    hold = np.zeros(len(x), dtype=bool)
    for s, d in proxy.items():
        hold |= (species == s) & (domain == d)
    model = train(x[~hold], species[~hold], domain[~hold], args, args.seed, device)
    pred = predict(model, x[hold], device)
    ba = balanced_acc(pred, species[hold])
    return {"mode": "val", "proxy_domains": proxy, "val_ba_heldout_sites": ba,
            "species_covered": sorted(proxy)}


def run_loso(args, device):
    """Leave-one-site-out: hold out each non-D5 recording site (domain 1..4) from training,
    score balanced accuracy on the held-out clips, and average over the folds."""
    x, species, domain = load("training")
    folds = {}
    for d in (1, 2, 3, 4):
        hold = domain == d
        if not hold.any():
            continue
        model = train(x[~hold], species[~hold], domain[~hold], args, args.seed, device)
        pred = predict(model, x[hold], device)
        folds[f"D{d}"] = {"ba": balanced_acc(pred, species[hold]),
                          "species": sorted(set(int(s) for s in species[hold]))}
    mean = float(np.mean([f["ba"] for f in folds.values()]))
    return {"mode": "loso", "folds": folds, "val_ba_mean": mean}


def run_test(args, device):
    x, species, domain = load("training")
    xt, st, dt = load("test")
    unseen = np.array([dt[i] == UNSEEN[st[i]] for i in range(len(st))])
    probs = []
    singles = []
    for k in range(args.ensemble):
        model = train(x, species, domain, args, args.seed + k, device)
        p = predict_proba(model, xt, device)
        probs.append(p)
        pred = p.argmax(1) + 1
        singles.append(balanced_acc(pred[unseen], st[unseen]))
    avg_p = np.mean(probs, axis=0)
    np.save(OUT / f"{args.tag}_probs_seed{args.seed}.npy", avg_p)  # for CNN+probe ensemble
    avg = avg_p.argmax(1) + 1
    ba_unseen = balanced_acc(avg[unseen], st[unseen])
    ba_seen = balanced_acc(avg[~unseen], st[~unseen])
    return {"mode": "test", "ba_unseen": ba_unseen, "ba_seen": ba_seen,
            "dsg": abs(ba_unseen - ba_seen), "n_unseen": int(unseen.sum()), "n_seen": int((~unseen).sum()),
            "ensemble": args.ensemble, "single_seed_ba_unseen": singles}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["val", "loso", "test"], required=True)
    p.add_argument("--arch", choices=["mlp", "linear"], default="mlp")
    p.add_argument("--mmd", type=float, default=0.25)
    p.add_argument("--coral", type=float, default=0.0)
    p.add_argument("--supcon", type=float, default=0.0)
    p.add_argument("--genus", type=float, default=0.0)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--ensemble", type=int, default=1)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--fdrop", type=float, default=0.1)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--mixup", type=float, default=0.0, help="Beta(a,a) mixup within domain")
    p.add_argument("--bw", type=str, default="0.5,1,2", help="MMD bandwidth multipliers")
    p.add_argument("--ls", type=float, default=0.0, help="label smoothing on species CE")
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--concat", action="store_true", help="concat pool_max + baseline mean embedding (3072-d)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", type=str, default="run")
    p.add_argument("--feat", type=str, default="", help="variant suffix: pool_max, pool_fmax (blank = baseline)")
    args = p.parse_args()
    global FEAT, BW
    BW = tuple(float(v) for v in args.bw.split(","))
    FEAT = "concat" if args.concat else args.feat
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "val":
        result = run_val(args, device)
    elif args.mode == "loso":
        result = run_loso(args, device)
    else:
        result = run_test(args, device)
    result.update({"args": vars(args), "device": str(device)})
    OUT.mkdir(exist_ok=True)
    (OUT / f"{args.tag}_{args.mode}_seed{args.seed}.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({k: v for k, v in result.items() if k != "args"}, default=str))


if __name__ == "__main__":
    main()
