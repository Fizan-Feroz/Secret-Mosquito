"""Round 7 training driver: probe variants with per-condition standardisation, transductive MMD and self-training.

Imports the model and losses from probe.py unchanged. Saves per-seed test and validation probabilities to
outputs_r7/ and appends a scored row to results_r7.jsonl (see protocol.py for the A/B protocol).

Transductive options (TRANSDUCTIVE rows): --std domain with --testcl K (KMeans on test embeddings),
--testsrc dom (KMeans on the probe's domain-head outputs), --tmmd W (test pool as an extra MMD group),
--selftrain R (class-balanced pseudo-labels). They use test features only: no labels, no domain ids,
no seen/unseen flag.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

import probe
import protocol as P
from probe import Probe, coral_loss, load, mmd_rbf, predict_proba

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_r7"
RESULTS = ROOT / "results_r7.jsonl"


def mmd_to_target(h, domain, hu):
    """Mean MMD between each training-domain group in the batch (>=4 clips) and the unlabeled test batch."""
    groups = [h[domain == d] for d in torch.unique(domain)]
    groups = [g for g in groups if len(g) >= 4]
    if not groups:
        return h.sum() * 0
    return torch.stack([mmd_rbf(g, hu) for g in groups]).mean()


class _GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


def make_weights(sp, dom, mode, cap=20.0):
    """Sample weights (mean 1). class: 1/n(species). cell: pi(s)/pi(s|d), which equalises the species mix of every domain
    to the global mix (needs training counts only). Capped at `cap`, then renormalised."""
    if mode == "none":
        return None
    n = len(sp)
    cs = np.bincount(sp, minlength=10)[1:].astype(float)
    if mode == "class":
        w = n / (9 * cs[sp - 1])
    elif mode == "cellbal":  # round 14: every present (domain, species) cell gets the same total weight
        cnt = np.zeros((6, 10))
        for d, s_ in zip(dom, sp):
            cnt[d, s_] += 1
        w = (n / (cnt > 0).sum()) / cnt[dom, sp]
    elif mode == "domain":  # round 14: every domain gets the same total weight
        cd = np.bincount(dom, minlength=6)[1:].astype(float)
        w = n / (max(1, (cd > 0).sum()) * cd[dom - 1])
    elif mode == "cell":
        cnt = np.zeros((6, 10))
        for d, s_ in zip(dom, sp):
            cnt[d, s_] += 1
        pid = (cnt[:, 1:] + 1) / (cnt[:, 1:] + 1).sum(1, keepdims=True)
        w = (cs / cs.sum())[sp - 1] / pid[dom, sp - 1]
    w = np.minimum(w, cap)
    return (w / w.mean()).astype(np.float32)


def train2(x, species, domain, args, seed, device, weight=None, xu=None, aug_mask=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Probe(args.arch, dim=x.shape[1], width=args.width, drop=args.drop).to(device)
    adv = None
    if getattr(args, "grl", 0) > 0:  # round 14: site-adversarial head on gradient-reversed features
        adv = nn.Sequential(nn.Linear(model.species_head.in_features, 256), nn.GELU(), nn.Linear(256, 5)).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + ([] if adv is None else list(adv.parameters())), lr=args.lr, weight_decay=args.wd)
    n = len(x)
    spe = math.ceil(n / args.batch)
    total, warm = spe * args.epochs, spe * 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    X = torch.as_tensor(x, dtype=torch.float32, device=device)
    S = torch.as_tensor(species - 1, device=device)
    D = torch.as_tensor(domain - 1, device=device)  # domain index 5 = pseudo-labelled test rows (no domain CE)
    W = None if weight is None else torch.as_tensor(weight, dtype=torch.float32, device=device)
    XU = None if xu is None else torch.as_tensor(xu, dtype=torch.float32, device=device)
    AM = None if aug_mask is None else torch.as_tensor(aug_mask, device=device)  # augmented rows: cross-entropy only
    gen = torch.Generator(device=device).manual_seed(seed)
    LP = None
    if getattr(args, "la", 0) > 0:
        LP = torch.as_tensor(args.la_logpi, dtype=torch.float32, device=device)  # [5, 9] log pi(s|d) from the training counts
    model.train()
    for _ in range(args.epochs):
        perm = torch.randperm(n, device=device, generator=gen)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            xb = X[idx]
            if args.noise > 0:
                xb = xb + args.noise * torch.randn_like(xb)
            if args.fdrop > 0:
                xb = F.dropout(xb, p=args.fdrop, training=True)
            s_logits, d_logits, h = model(xb)
            if LP is not None:  # round 13: domain-conditional logit adjustment, training only (dropped at test)
                s_logits = s_logits + args.la * LP[D[idx].clamp(max=4)]
            ce = F.cross_entropy(s_logits, S[idx], label_smoothing=args.ls, reduction="none")
            if getattr(args, "focal", 0) > 0:
                ce = ce * (1 - torch.exp(-ce.detach())) ** args.focal
            loss = ce.mean() if W is None else (ce * W[idx]).mean()
            m = D[idx] < 5
            if adv is not None and m.any():
                loss = loss + args.grl * F.cross_entropy(adv(_GradRev.apply(h[m])), D[idx][m])
            if m.any():
                loss = loss + 0.01 * F.cross_entropy(d_logits[m], D[idx][m])
            hk, dk = (h, D[idx]) if AM is None else (h[~AM[idx]], D[idx][~AM[idx]])
            if args.mmd > 0:
                loss = loss + args.mmd * probe.mmd_loss(hk, dk)
            if args.coral > 0:
                loss = loss + args.coral * coral_loss(hk, dk)
            if XU is not None and args.tmmd > 0:
                ub = XU[torch.randint(len(XU), (args.batch,), device=device, generator=gen)]
                hu = model(ub)[2]
                loss = loss + args.tmmd * mmd_to_target(h, D[idx], hu)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model


# ---------- standardisation ----------
def zfit(x):
    return x.mean(0), x.std(0) + 1e-6


def z(x, stats):
    return (x - stats[0]) / stats[1]


def zdomain(x, dom, stats_by_dom, fallback):
    out = np.empty_like(x)
    for d in np.unique(dom):
        m = dom == d
        out[m] = z(x[m], stats_by_dom.get(int(d), fallback))
    return out


def zclusters(x, labels):
    out = np.empty_like(x)
    for c in np.unique(labels):
        m = labels == c
        out[m] = z(x[m], zfit(x[m]) if m.sum() > 1 else (0, 1))
    return out


def kmeans_labels(feat, k, seed=0):
    return KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(feat)


AUG = ROOT / "data/perch_aug"


def load_aug_split(name, key):
    """Concatenate shards of data/perch_aug/<name>: returns ids and the <key>_max features (float32)."""
    ids, feats = [], []
    for f in sorted((AUG / name).glob("[0-9][0-9][0-9][0-9].npz")):
        z = np.load(f)
        ids.extend(z["ids"].tolist())
        feats.append(z[f"{key}_max"].astype(np.float32))
    return ids, np.concatenate(feats)


def aug_rows(views):
    """Augmented training rows (view features of the extraction subset) with the source clip's species and domain."""
    xs, ss, ds = [], [], []
    for v in views:
        ids, f = load_aug_split("train", v)
        xs.append(f)
        ss.append(np.array([int(i.split("_")[1]) for i in ids]))
        ds.append(np.array([int(i.split("_")[3]) for i in ids]))
    return np.concatenate(xs), np.concatenate(ss), np.concatenate(ds)


def view_features(name, view, ref_ids_file):
    ids, f = load_aug_split(name, view)
    ref = [l.strip().removesuffix(".wav") for l in (ROOT / "data/perch_embeddings" / ref_ids_file).read_text().splitlines() if l.strip()]
    assert ids == ref, "extraction order differs from the split id file"
    return f


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe.FEAT = args.feat
    probe.BW = tuple(float(v) for v in args.bw.split(","))
    xtr, sp, dom = load("training")
    xv, sv, dv = load("validation")
    xt, st, dt = load("test")
    xtr, xv, xt = (a.astype(np.float32) for a in (xtr, xv, xt))
    if args.testview != "clean":  # evaluate on another view of the same test and validation clips
        xt = view_features("test", args.testview, "test_ids.txt")
        xv = view_features("val", args.testview, "validation_ids.txt")
    aug_mask = None
    if args.aug:
        ax, asp, adom = aug_rows(args.aug.split(","))
        if args.aug_d5only:  # keep only augmented copies of D5 clips (leaves the rare non-D5 species alone)
            keep = adom == 5
            ax, asp, adom = ax[keep], asp[keep], adom[keep]
        aug_mask = np.concatenate([np.zeros(len(xtr), bool), np.ones(len(ax), bool)]) if args.aug_ce_only else None
        xtr = np.concatenate([xtr, ax])
        sp = np.concatenate([sp, asp])
        dom = np.concatenate([dom, adom])
    if args.dshift > 0:  # feature-space domain translation, estimated from training clips only
        shared = [1, 2, 7]  # species with clips in both D1 and D5
        delta = np.mean([xtr[(sp == s_) & (dom == 1)].mean(0) - xtr[(sp == s_) & (dom == 5)].mean(0) for s_ in shared], 0)
        rng = np.random.default_rng(args.seed)
        extra = []
        for s_ in [int(v) for v in args.dshift_species.split(",")]:
            pool = np.flatnonzero((sp == s_) & (dom == 5))
            extra.append(rng.choice(pool, min(args.dshift_n, len(pool)), replace=False))
        extra = np.concatenate(extra)
        print("dshift: |delta| =", float(np.linalg.norm(delta)), "rows added", len(extra), flush=True)
        xtr = np.concatenate([xtr, xtr[extra] + args.dshift * delta])
        sp = np.concatenate([sp, sp[extra]])
        dom = np.concatenate([dom, np.ones(len(extra), dtype=dom.dtype)])
    g_stats = zfit(xtr)
    xt_raw = xt
    if args.std == "global":
        xtr, xv, xt = z(xtr, g_stats), z(xv, g_stats), z(xt, g_stats)
    elif args.std == "domain":
        dstats = {int(d): zfit(xtr[dom == d]) for d in np.unique(dom)}
        xtr = zdomain(xtr, dom, dstats, g_stats)
        xv = zdomain(xv, dv, dstats, g_stats)
        if args.testcl > 0 and args.testsrc == "emb":
            labels = kmeans_labels(z(xt_raw, g_stats), args.testcl)
            xt = zclusters(xt_raw, labels)
        else:
            xt = z(xt_raw, g_stats)  # clustering by domain head happens after training
    seed_p, seed_v = [], []
    ps_view, pv_view = [], []
    if args.also_view:  # predict a second view of the same test/validation clips with the same models
        xt_view = view_features("test", args.also_view, "test_ids.txt")
        xv_view = view_features("val", args.also_view, "validation_ids.txt")
    for k in range(args.ensemble):
        seed = args.seed + k
        xu = xt if (args.tmmd > 0) else None
        model = train2(xtr, sp, dom, args, seed, device, xu=xu, aug_mask=aug_mask,
                       weight=make_weights(sp, dom, args.reweight, args.wcap))
        xt_use = xt
        if args.std == "domain" and args.testcl > 0 and args.testsrc == "dom":
            model.eval()
            with torch.no_grad():
                dl = model(torch.as_tensor(z(xt_raw, g_stats), dtype=torch.float32, device=device))[1].cpu().numpy()
            xt_use = zclusters(xt_raw, kmeans_labels(dl, args.testcl))
        seed_p.append(predict_proba(model, xt_use, device))
        seed_v.append(predict_proba(model, xv, device))
        if args.also_view:
            ps_view.append(predict_proba(model, xt_view, device))
            pv_view.append(predict_proba(model, xv_view, device))
    seed_p, seed_v = np.stack(seed_p), np.stack(seed_v)
    save_and_score(args, args.tag, seed_p, seed_v)
    if args.also_view:
        np.save(OUT / f"{args.tag}_seedprobs_{args.also_view}.npy", np.stack(ps_view).astype(np.float32))
        np.save(OUT / f"{args.tag}_valprobs_{args.also_view}.npy", np.stack(pv_view).astype(np.float32))
    if args.selftrain > 0:
        selftrain(args, device, xtr, sp, dom, xt, xv, seed_p, seed_v)


def save_and_score(args, tag, seed_p, seed_v, extra=None):
    OUT.mkdir(exist_ok=True)
    np.save(OUT / f"{tag}_seedprobs.npy", seed_p.astype(np.float32))
    np.save(OUT / f"{tag}_valprobs.npy", seed_v.astype(np.float32))
    row = make_row(tag, seed_p, seed_v, flags(args), extra)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("name", "unseen_A", "unseen_B", "unseen_full", "seen_full", "atc", "agreement")}), flush=True)
    return row


def flags(args):
    transductive = (args.std == "domain" and args.testcl > 0) or args.tmmd > 0 or args.selftrain > 0
    return {"feat": args.feat, "width": args.width, "mmd": args.mmd, "coral": args.coral, "epochs": args.epochs,
            "std": args.std, "testcl": args.testcl, "testsrc": args.testsrc, "tmmd": args.tmmd,
            "selftrain": args.selftrain, "ls": args.ls, "aug": args.aug, "aug_ce_only": args.aug_ce_only, "aug_d5only": args.aug_d5only, "reweight": args.reweight, "dshift": args.dshift, "dshift_species": args.dshift_species, "dshift_n": args.dshift_n, "wcap": args.wcap, "focal": args.focal, "testview": args.testview, "seeds": args.ensemble, "step": args.step,
            "transductive": bool(transductive)}


def make_row(name, seed_p, seed_v, fl, extra=None):
    ens = seed_p.mean(0)
    row = {"name": name, **fl, **P.score(ens), "atc": P.atc(seed_v.mean(0), ens), "agreement": P.agreement(seed_p)}
    if extra:
        row.update(extra)
    return row


def selftrain(args, device, xtr, sp, dom, xt, xv, seed_p, seed_v):
    prev = seed_p.mean(0)
    prev_counts = {c: int((prev.argmax(1) + 1 == c).sum()) for c in (P.GAMBIAE, P.ARABIENSIS)}
    for r in range(1, args.selftrain + 1):
        pred, conf = prev.argmax(1) + 1, prev.max(1)
        keep = {}
        for c in range(1, 10):
            idx = np.flatnonzero(pred == c)
            if len(idx):
                top = idx[np.argsort(-conf[idx])][: max(1, int(0.2 * len(idx)))]
                keep[c] = top
        cap = 3 * min(len(v) for v in keep.values())
        sel = np.concatenate([v[:cap] for v in keep.values()])
        x2 = np.concatenate([xtr, xt[sel]])
        s2 = np.concatenate([sp, pred[sel]])
        d2 = np.concatenate([dom, np.full(len(sel), 6)])  # domain index 5 -> MMD group only
        w2 = np.concatenate([np.ones(len(xtr)), np.full(len(sel), 0.5)])
        ps, vs = [], []
        for k in range(args.ensemble):
            model = train2(x2, s2, d2, args, args.seed + k, device, weight=w2, xu=xt if args.tmmd > 0 else None)
            ps.append(predict_proba(model, xt, device))
            vs.append(predict_proba(model, xv, device))
        ps, vs = np.stack(ps), np.stack(vs)
        cur = ps.mean(0)
        counts = {c: int((cur.argmax(1) + 1 == c).sum()) for c in (P.GAMBIAE, P.ARABIENSIS)}
        stop = any(counts[c] < prev_counts[c] / 2 for c in counts)
        save_and_score(args, f"{args.tag}_st{r}", ps, vs, {"pseudo_rows": int(len(sel)), "stopped": bool(stop),
                                                       "anopheles_pred_counts": counts})
        if stop:
            print(f"stop: Anopheles predicted counts fell by more than half {prev_counts} -> {counts}", flush=True)
            break
        prev, prev_counts = cur, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="mlp")
    p.add_argument("--feat", default="pool_max")
    p.add_argument("--mmd", type=float, default=1.0)
    p.add_argument("--coral", type=float, default=0.0)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--fdrop", type=float, default=0.1)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--ls", type=float, default=0.0)
    p.add_argument("--bw", default="0.5,1,2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ensemble", type=int, default=3)
    p.add_argument("--std", choices=["none", "global", "domain"], default="none")
    p.add_argument("--testcl", type=int, default=0)
    p.add_argument("--testsrc", choices=["emb", "dom"], default="emb")
    p.add_argument("--tmmd", type=float, default=0.0)
    p.add_argument("--selftrain", type=int, default=0)
    p.add_argument("--aug", default="", help="comma list of augmented train views: eq1,eq2,wh")
    p.add_argument("--dshift", type=float, default=0.0, help="scale of the D1-minus-D5 feature shift added to synthetic D1 rows")
    p.add_argument("--dshift_species", default="3,4,5")
    p.add_argument("--dshift_n", type=int, default=5000)
    p.add_argument("--reweight", choices=["none", "class", "cell", "domain", "cellbal"], default="none")
    p.add_argument("--wcap", type=float, default=20.0)
    p.add_argument("--focal", type=float, default=0.0)
    p.add_argument("--aug_d5only", action="store_true", help="augment D5 clips only")
    p.add_argument("--also_view", default="", help="also predict this test/validation view (e.g. wh) and save it")
    p.add_argument("--aug_ce_only", action="store_true", help="augmented rows count in cross-entropy only, not in MMD/CORAL")
    p.add_argument("--testview", default="clean", help="test/validation view: clean or wh")
    p.add_argument("--step", default="")
    p.add_argument("--tag", required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
