"""Round 16: apply the pre-declared selection rule (METHOD.md section 14.3) on the mimic cells + validation seen BA.  No test data is read.
Prints every candidate and writes results_r16_select.json with the frozen choice.  Also provides combine() used by r16_score.py."""
import json, itertools
import numpy as np

SRC = ("head", "ftprobe", "catprobe")
TS = (0.3, 0.5, 0.7, 0.9)
WS = (0.25, 0.5, 0.75)
TRIPLES = (("base", "head", "ftprobe"), ("base", "head", "catprobe"), ("base", "ftprobe", "catprobe"))
ORDER = {"ref": 0, "avg": 1, "override": 2, "gate": 3}


def candidates():
    c = [("ref", "base", None), ("ref", "head", None), ("ref", "ftprobe", None), ("ref", "catprobe", None)]
    c += [("override", s, t) for s in SRC for t in TS]
    c += [("avg", s, w) for s in SRC for w in WS]
    c += [("gate", tr, None) for tr in TRIPLES]
    return c


def combine(cand, P, target):
    """P: dict source -> probabilities [n, 9] for one evaluation set; target: 0-based class indices for the override."""
    kind, s, par = cand
    base = P["base"]
    if kind == "ref":
        return P[s]
    if kind == "avg":
        return (1 - par) * base + par * P[s]
    if kind == "override":
        q = P[s]
        fire = np.isin(q.argmax(1), target) & (q.max(1) > par)
        out = base.copy()
        out[fire] = q[fire]
        return out
    vs = [P[v] for v in s]
    am = np.stack([v.argmax(1) for v in vs], 1)
    out = base.copy()
    for i in range(len(base)):
        cls, cnt = np.unique(am[i], return_counts=True)
        if cnt.max() >= 2:
            k = cls[cnt.argmax()]
            out[i] = np.mean([vs[j][i] for j in range(3) if am[i, j] == k], 0)
    return out


def ba(pred, true):
    return float(np.mean([(pred[true == c] == c).mean() for c in np.unique(true)]))


if __name__ == "__main__":
    Z = np.load("outputs_r7/r16_mimic.npz")
    target = [0, 1, 2, 6]
    rows = []
    for cand in candidates():
        pH = combine(cand, {"base": Z["base_H"], "head": Z["head_H"], "ftprobe": Z["ftprobe_H"], "catprobe": Z["catprobe_H"]}, target)
        pV = combine(cand, {"base": Z["base_V"], "head": Z["head_V"], "ftprobe": Z["ftprobe_V"], "catprobe": Z["catprobe_V"]}, target)
        m = ba(pH.argmax(1) + 1, Z["yH"])
        v = ba(pV.argmax(1)[Z["vseen"]] + 1, Z["vsp"][Z["vseen"]])
        rows.append({"cand": [cand[0], cand[1] if isinstance(cand[1], str) else list(cand[1]), cand[2]], "mimic": m, "val_seen": v, "sum": m + v})
    best = max(r["sum"] for r in rows)
    near = [r for r in rows if r["sum"] >= best - 0.005]
    pick = min(near, key=lambda r: (ORDER[r["cand"][0]], -r["sum"]))
    for r in sorted(rows, key=lambda r: -r["sum"]):
        print(f"{str(r['cand']):52} mimic {r['mimic']:.3f} val {r['val_seen']:.3f} sum {r['sum']:.3f}")
    print("best sum", round(best, 4), "| within 0.005:", len(near), "| FROZEN:", pick["cand"], flush=True)
    json.dump({"rows": rows, "frozen": pick["cand"], "n_candidates": len(rows)}, open("results_r16_select.json", "w"), indent=1)
