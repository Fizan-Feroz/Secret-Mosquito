"""Round 7 evaluation protocol: A/B halves of the dev-test set, scoring, ATC, seed agreement, bootstrap.

Half split: stratified by species x domain, seed 0. The metadata has no source-recording id, so clips
cannot be grouped by recording; clips of one recording can land in both halves.
Unseen = clip whose domain is the species' designated unseen domain. BA = mean per-species recall.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
META = ROOT / "CD-MSC/Development_data/metadata"
SPLIT_FILE = ROOT / "splits/halfAB.json"
SPECIES = ["Aedes aegypti", "Aedes albopictus", "Culex quinquefasciatus", "Anopheles gambiae",
           "Anopheles arabiensis", "Anopheles dirus", "Culex pipiens", "Anopheles minimus",
           "Anopheles stephensi"]
UNSEEN_DOMAIN = {i + 1: int(v[1]) for i, k in enumerate(SPECIES)
                 for v in [json.loads((META / "split_summary.json").read_text())["unseen_domain_by_species"][k]]}
GAMBIAE, ARABIENSIS = 4, 5


def test_meta():
    ids = [l.strip().removesuffix(".wav") for l in (ROOT / "data/perch_embeddings/test_ids.txt").read_text().splitlines() if l.strip()]
    parts = [i.split("_") for i in ids]
    sp = np.array([int(p[1]) for p in parts])
    dom = np.array([int(p[3]) for p in parts])
    unseen = np.array([dom[i] == UNSEEN_DOMAIN[sp[i]] for i in range(len(ids))])
    return ids, sp, dom, unseen


def make_split(seed=0):
    ids, sp, dom, _ = test_meta()
    rng = np.random.default_rng(seed)
    half = np.zeros(len(ids), dtype=bool)  # True = A
    for s in np.unique(sp):
        for d in np.unique(dom[sp == s]):
            idx = np.flatnonzero((sp == s) & (dom == d))
            rng.shuffle(idx)
            half[idx[: (len(idx) + 1) // 2]] = True
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    SPLIT_FILE.write_text(json.dumps({
        "seed": seed, "stratified_by": "species x domain", "grouped_by_recording": False,
        "note": "no recording id in metadata; clips of one recording may fall in both halves",
        "A": [ids[i] for i in np.flatnonzero(half)], "B": [ids[i] for i in np.flatnonzero(~half)]}))
    return half


def load_half():
    if not SPLIT_FILE.exists():
        make_split()
    ids, *_ = test_meta()
    a = set(json.loads(SPLIT_FILE.read_text())["A"])
    return np.array([i in a for i in ids])


def ba(pred, true):
    r = [(pred[true == c] == c).mean() for c in np.unique(true)]
    return float(np.mean(r)) if r else float("nan")


def recall(pred, true, c):
    m = true == c
    return float((pred[m] == c).mean()) if m.any() else float("nan")


def score(probs):
    """probs (N,9) in test_ids order -> dict of unseen BA on A, B, full; seen BA; Anopheles recalls (unseen clips)."""
    ids, sp, dom, unseen = test_meta()
    a = load_half()
    pred = probs.argmax(1) + 1
    return {
        "unseen_A": ba(pred[unseen & a], sp[unseen & a]),
        "unseen_B": ba(pred[unseen & ~a], sp[unseen & ~a]),
        "unseen_full": ba(pred[unseen], sp[unseen]),
        "seen_full": ba(pred[~unseen], sp[~unseen]),
        "rec_gambiae": recall(pred[unseen], sp[unseen], GAMBIAE),
        "rec_arabiensis": recall(pred[unseen], sp[unseen], ARABIENSIS),
        "pred_count_gambiae": int((pred == GAMBIAE).sum()),
        "pred_count_arabiensis": int((pred == ARABIENSIS).sum()),
    }


def val_meta():
    ids = [l.strip().removesuffix(".wav") for l in (ROOT / "data/perch_embeddings/validation_ids.txt").read_text().splitlines() if l.strip()]
    return np.array([int(i.split("_")[1]) for i in ids]), np.array([int(i.split("_")[3]) for i in ids])


def atc(val_probs, test_probs):
    """Average-thresholded confidence. Threshold t on max-softmax is set on the (seen) validation set so that
    the share of clips above t equals validation accuracy. Predicted test accuracy = share of ALL test clips above t."""
    vs, _ = val_meta()
    vconf = val_probs.max(1)
    vacc = float((val_probs.argmax(1) + 1 == vs).mean())
    t = np.quantile(vconf, 1 - vacc)
    return float((test_probs.max(1) > t).mean())


def agreement(seed_probs):
    """Mean pairwise agreement of argmax between seeds over all test clips. seed_probs (K,N,9)."""
    p = seed_probs.argmax(2)
    k = len(p)
    pairs = [(p[i] == p[j]).mean() for i in range(k) for j in range(i + 1, k)]
    return float(np.mean(pairs)) if pairs else float("nan")


def bootstrap_ci(probs, half, n=1000, seed=0):
    """95% bootstrap interval of unseen BA on one half (half = 'A' or 'B'): resample clips within species."""
    ids, sp, dom, unseen = test_meta()
    a = load_half()
    mask = unseen & (a if half == "A" else ~a)
    pred = probs.argmax(1) + 1
    rng = np.random.default_rng(seed)
    idx_by = {c: np.flatnonzero(mask & (sp == c)) for c in np.unique(sp[mask])}
    vals = []
    for _ in range(n):
        rec = [(pred[rng.choice(ix, len(ix))] == c).mean() for c, ix in idx_by.items()]
        vals.append(np.mean(rec))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


if __name__ == "__main__":
    h = make_split()
    ids, sp, dom, unseen = test_meta()
    print("A", int(h.sum()), "B", int((~h).sum()), "unseen A", int((unseen & h).sum()), "unseen B", int((unseen & ~h).sum()))
