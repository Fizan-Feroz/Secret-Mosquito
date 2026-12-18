"""Round 9: combine the Perch REF ensemble with a second model (Bird-MAE-Large probe).

Rules (each a deterministic function of the two models' test probabilities; nothing uses test labels):
  avg@w      : w * P + (1 - w) * Q                                  (w = Perch weight)
  geo@w      : softmax(w * log P + (1 - w) * log Q)
  gateQ      : label where argmax P == argmax Q, else argmax Q       (agree -> shared label, disagree -> Bird-MAE)
  gateC@s    : agree -> shared label; disagree -> the more confident model, with Bird-MAE confidence scaled by s
  gateA@w    : agree -> shared label; disagree -> argmax of avg@w
  gateT@t    : agree and joint confidence >= t -> shared label; otherwise argmax of avg@0.5   (t on sqrt(maxP*maxQ))
  gate3      : (only with --third) unanimous three voters -> shared label, else argmax avg of the three
Protocol as round 7: the rule and its parameter are chosen on half A of the test clips; half B is reported once with a
95% bootstrap interval, plus Anopheles gambiae / arabiensis recall on the unseen clips. The swap (choose on B, report A)
is printed too. Candidates counted: every rule x parameter below, so the pick is best-of-N and exploratory.

Usage: python r9_combine.py --perch REF [REFview] --bird TAG [TAG ...] [--third NAME]
"""
import argparse
import json
from pathlib import Path

import numpy as np

import protocol as P

OUT = Path(__file__).resolve().parent / "outputs_r7"
EPS = 1e-9


def load_probs(name):
    """REF-style names point at *_testprobs.npy; run tags at *_seedprobs.npy (mean over seeds)."""
    t = OUT / f"{name}_testprobs.npy"
    if t.exists():
        return np.load(t).astype(np.float64)
    return np.load(OUT / f"{name}_seedprobs.npy").mean(0).astype(np.float64)


def onehot(pred):
    o = np.zeros((len(pred), 9))
    o[np.arange(len(pred)), pred] = 1.0
    return o


def rules(p, q, third=None):
    out = {}
    pp, qp = p.argmax(1), q.argmax(1)
    agree = pp == qp
    cp, cq = p.max(1), q.max(1)
    for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
        out[f"avg@{w}"] = w * p + (1 - w) * q
    for w in (0.3, 0.5, 0.7):
        lg = w * np.log(p + EPS) + (1 - w) * np.log(q + EPS)
        out[f"geo@{w}"] = np.exp(lg - lg.max(1, keepdims=True))
    out["gateQ"] = onehot(np.where(agree, pp, qp))
    for s in (0.5, 0.75, 1.0, 1.5, 2.0):
        out[f"gateC@{s}"] = onehot(np.where(agree, pp, np.where(s * cq > cp, qp, pp)))
    for w in (0.3, 0.5, 0.7):
        out[f"gateA@{w}"] = onehot(np.where(agree, pp, (w * p + (1 - w) * q).argmax(1)))
    joint = np.sqrt(cp * cq)
    base = (0.5 * p + 0.5 * q).argmax(1)
    for t in (0.3, 0.5, 0.7, 0.9):
        out[f"gateT@{t}"] = onehot(np.where(agree & (joint >= t), pp, base))
    if third is not None:
        tp = third.argmax(1)
        unan = agree & (tp == pp)
        out["gate3"] = onehot(np.where(unan, pp, ((p + q + third) / 3).argmax(1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perch", nargs="+", default=["REF"])
    ap.add_argument("--bird", nargs="+", required=True)
    ap.add_argument("--third", default="")
    ap.add_argument("--out", default="results_r9.json")
    a = ap.parse_args()
    half = P.load_half()
    ids, sp, dom, unseen = P.test_meta()
    third = load_probs(a.third) if a.third else None
    rows = []
    for pn in a.perch:
        for bn in a.bird:
            p, q = load_probs(pn), load_probs(bn)
            for name, probs in rules(p, q, third).items():
                s = P.score(probs)
                rows.append({"perch": pn, "bird": bn, "rule": name, **{k: s[k] for k in (
                    "unseen_A", "unseen_B", "unseen_full", "seen_full", "rec_gambiae", "rec_arabiensis")}, "_p": probs})
    # single models for reference
    for n in a.perch + a.bird:
        s = P.score(load_probs(n))
        rows.append({"perch": n, "bird": "-", "rule": "single", **{k: s[k] for k in (
            "unseen_A", "unseen_B", "unseen_full", "seen_full", "rec_gambiae", "rec_arabiensis")}, "_p": load_probs(n)})
    summary = {"n_candidates": len(rows)}
    for pick, report in (("unseen_A", "B"), ("unseen_B", "A")):
        best = max(rows, key=lambda r: r[pick])
        lo, hi = P.bootstrap_ci(best["_p"], report)
        summary[f"pick_on_{pick[-1]}"] = {k: best[k] for k in ("perch", "bird", "rule", "unseen_A", "unseen_B", "unseen_full",
                                                                   "seen_full", "rec_gambiae", "rec_arabiensis")}
        summary[f"pick_on_{pick[-1]}"]["report_half"] = report
        summary[f"pick_on_{pick[-1]}"]["ci95"] = [lo, hi]
    rows_out = [{k: v for k, v in r.items() if k != "_p"} for r in rows]
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows_out}, indent=1))
    top = sorted(rows_out, key=lambda r: -r["unseen_A"])[:12]
    print(f"{'perch':8} {'bird':16} {'rule':10} {'A':>7} {'B':>7} {'full':>7} {'seen':>7} {'gamb':>6} {'arab':>6}")
    for r in top:
        print(f"{r['perch']:8} {r['bird']:16} {r['rule']:10} {r['unseen_A']:7.4f} {r['unseen_B']:7.4f} {r['unseen_full']:7.4f} "
              f"{r['seen_full']:7.4f} {r['rec_gambiae']:6.3f} {r['rec_arabiensis']:6.3f}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
