"""Round 7 post-hoc methods on saved probabilities (no training).

Usage: python r7_post.py --name NAME --tags tagA tagB ... --feat pool_max --methods la0.5 la1 bcts em lame5 lame10

  laT      logit adjustment, logits - T * log(train class prior). No test audio.
  bcts     bias-corrected temperature scaling fitted on the seen validation set (Alexandari 2020). No test audio.
  em       bcts, then EM re-estimation of test class priors (Saerens 2002) on the test pool.   TRANSDUCTIVE
  lameK    Laplacian-regularised output refinement on a kNN graph of test embeddings (Boudiaf 2022).  TRANSDUCTIVE

Base rows come from one or more training runs in outputs_r7/ (seeds of all tags are pooled).
ATC for adjusted rows uses the same transform on the validation probabilities where the transform is defined
without test data (la, bcts); for em and lame the validation probabilities are left unchanged.
"""
import argparse
import json

import numpy as np
import torch
from scipy import sparse

import protocol as P
from r7_train import OUT, RESULTS, ROOT, make_row


def train_prior():
    ids = [l.strip().removesuffix(".wav") for l in (ROOT / "data/perch_embeddings/training_ids.txt").read_text().splitlines() if l.strip()]
    sp = np.array([int(i.split("_")[1]) for i in ids])
    return np.bincount(sp - 1, minlength=9) / len(sp)


def softmax(a):
    a = a - a.max(1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(1, keepdims=True)


def la(p, tau, prior):
    return softmax(np.log(p + 1e-12) - tau * np.log(prior))


def fit_bcts(pv, yv):
    """Temperature T and per-class bias b on validation: minimise NLL of softmax(log p / T + b)."""
    lv = torch.as_tensor(np.log(pv + 1e-12), dtype=torch.float32)
    y = torch.as_tensor(yv - 1)
    logT = torch.zeros(1, requires_grad=True)
    b = torch.zeros(9, requires_grad=True)
    opt = torch.optim.LBFGS([logT, b], lr=0.5, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lv / logT.exp() + b, y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp()), b.detach().numpy()


def apply_bcts(p, T, b):
    return softmax(np.log(p + 1e-12) / T + b)


def em_priors(p, prior_src, iters=200, tol=1e-8):
    """Saerens EM: re-estimate target class priors and re-weight posteriors."""
    pi = prior_src.copy()
    for _ in range(iters):
        q = p * (pi / prior_src)
        q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    q = p * (pi / prior_src)
    return q / q.sum(1, keepdims=True), pi


def knn_affinity(x, k, device="cuda"):
    z = torch.nn.functional.normalize(torch.as_tensor(x, dtype=torch.float32, device=device), dim=1)
    n = len(z)
    rows, cols = [], []
    for i in range(0, n, 2048):
        sim = z[i:i + 2048] @ z.T
        sim[torch.arange(sim.shape[0]), torch.arange(i, i + sim.shape[0])] = -2
        idx = sim.topk(k, dim=1).indices.cpu().numpy()
        rows.append(np.repeat(np.arange(i, i + len(idx)), k))
        cols.append(idx.ravel())
    a = sparse.csr_matrix((np.ones(n * k), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return (a + a.T) / 2


def lame(p, w, lam=1.0, iters=15):
    logp = np.log(p + 1e-12)
    z = p.copy()
    for _ in range(iters):
        z = softmax(logp + lam * (w @ z))
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--feat", default="pool_max")
    ap.add_argument("--methods", nargs="+", default=["la0.5", "la1", "bcts", "em", "lame5", "lame10"])
    ap.add_argument("--step", default="")
    ap.add_argument("--base_row", action="store_true", help="also write the unadjusted pooled row")
    a = ap.parse_args()
    sp = np.concatenate([np.load(OUT / f"{t}_seedprobs.npy") for t in a.tags])
    sv = np.concatenate([np.load(OUT / f"{t}_valprobs.npy") for t in a.tags])
    pt, pv = sp.mean(0), sv.mean(0)
    yv, _ = P.val_meta()
    prior = train_prior()
    rows = []
    base_flags = {"feat": a.feat, "seeds": len(sp), "step": a.step, "transductive": False}
    if a.base_row:
        rows.append(make_row(a.name, sp, sv, base_flags))
        np.save(OUT / f"{a.name}_testprobs.npy", pt.astype(np.float32))
    for m in a.methods:
        if m.startswith("la") and not m.startswith("lame"):
            tau = float(m[2:])
            ft, fv, trans = la(pt, tau, prior), la(pv, tau, prior), False
        elif m == "bcts":
            T, b = fit_bcts(pv, yv)
            ft, fv, trans = apply_bcts(pt, T, b), apply_bcts(pv, T, b), False
        elif m == "em":
            T, b = fit_bcts(pv, yv)
            ft, pi = em_priors(apply_bcts(pt, T, b), prior)
            fv, trans = apply_bcts(pv, T, b), True
        elif m.startswith("lame"):
            x = np.load(ROOT / "data/perch_variants" / f"test_{a.feat}.npy").astype(np.float32)
            k, _, lam = m[4:].partition("@")  # lame5 (lambda 1) or lame5@0.25
            ft, fv, trans = lame(pt, knn_affinity(x, int(k)), lam=float(lam or 1.0)), pv, True
        else:
            raise SystemExit(f"unknown method {m}")
        # per-seed arrays are unchanged, so agreement is inherited from the base seeds
        fl = {**base_flags, "post": m, "transductive": trans}
        row = {"name": f"{a.name}+{m}", **fl, **P.score(ft), "atc": P.atc(fv, ft), "agreement": P.agreement(sp)}
        rows.append(row)
        np.save(OUT / f"{a.name}+{m}_testprobs.npy", ft.astype(np.float32))
    with open(RESULTS, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            print(json.dumps({k: r[k] for k in ("name", "unseen_A", "unseen_B", "unseen_full", "seen_full", "rec_gambiae", "rec_arabiensis", "atc")}), flush=True)


if __name__ == "__main__":
    main()
