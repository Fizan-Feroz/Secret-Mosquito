"""Round 12: apply a setting chosen on TRAINING-ONLY held-out cells to the test set with no test-based pick.
Rule (i): maximise the mean BA over all six held-out-cell folds. Rule (ii): maximise it over the D5-heavy folds F4-F6 (held-out cells of
aegypti / albopictus / pipiens in D1, the closest analogue of gambiae / arabiensis / quinquefasciatus in D1).
Each fixed setting is scored on the full test set, on A and on B (bootstrap CI each), for two bases."""
import json
import numpy as np
import probe, protocol as P
from r9_combine import load_probs
R = json.load(open("results_r12_lodo2.json"))
folds = R["folds"]; FN = [f for f in folds if not f.endswith("_rec")]
keys = [k for k in folds["F1"] if "|" in k and not k.startswith("q_")]
mean_all = {k: np.mean([folds[f][k] for f in FN]) for k in keys}
mean_d5 = {k: np.mean([folds[f][k] for f in ("F4", "F5", "F6")]) for k in keys}
sel = {"(i) all folds": max(mean_all, key=mean_all.get), "(ii) D5-heavy folds": max(mean_d5, key=mean_d5.get)}
print("uncorrected fold means: all", round(np.mean([folds[f]["none"] for f in FN]), 4), "| D5-heavy", round(np.mean([folds[f]["none"] for f in ("F4", "F5", "F6")]), 4))
for n, k in sel.items(): print(n, "->", k, "| held-out BA all", round(mean_all[k], 4), "D5-heavy", round(mean_d5[k], 4))
print("D5-heavy top 5:", [(k, round(v, 3)) for k, v in sorted(mean_d5.items(), key=lambda kv: -kv[1])[:5]])
ids, spt, dmt, unseen = P.test_meta()
probe.FEAT = "pool_max"
sp_tr, dm_tr = probe.load("training")[1:]
C = np.ones((5, 9))
for s, d in zip(sp_tr, dm_tr): C[d - 1, s - 1] += 1
logpi_d = np.log(C / C.sum(1, keepdims=True)); logpi = np.log(C.sum(0) / C.sum())
q = np.load("outputs_r7/domq_test_mlp.npy").astype(np.float64)
def sm(l): e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def gate(base, vs, tau=0.0):
    am = np.stack([v.argmax(1) for v in vs], 1); cf = np.stack([v.max(1) for v in vs], 1)
    fire = (am == am[:, :1]).all(1) & (cf.min(1) > tau); out = base.copy(); out[fire] = np.mean([v[fire] for v in vs], 0); return out
L = load_probs
REF = L("REF")
bases = {"REF": REF, "REFview": L("REFview"), "gate[BM,CAT,WH]": gate(REF, [L("BMens"), L("CATFens"), L("REFwh")])}
def apply(p, setting):
    parts = setting.split("|"); lp = np.log(p + 1e-9)
    if parts[0] == "glob": return sm(lp - float(parts[1]) * (q @ (logpi_d - logpi[None])))
    return sm(lp + float(parts[2]) * (q @ np.clip(np.log(1 / 9) - logpi_d, -float(parts[1]), float(parts[1]))))
half = P.load_half()
print(f"\n{'base':16} {'setting':22} {'A':>7} {'B':>7} {'full':>7} {'seen':>7} {'gamb':>6} {'arab':>6} {'aeg':>6}")
out = []
for bn, b in bases.items():
    for name, st in [("none", None)] + list(sel.items()):
        p = b if st is None else apply(b, st)
        s = P.score(p); aeg = float((p.argmax(1)[unseen & (spt == 1)] == 0).mean())
        loA, hiA = P.bootstrap_ci(p, "A"); loB, hiB = P.bootstrap_ci(p, "B")
        label = "none" if st is None else st
        print(f"{bn:16} {label:22} {s['unseen_A']:7.4f} {s['unseen_B']:7.4f} {s['unseen_full']:7.4f} {s['seen_full']:7.4f} {s['rec_gambiae']:6.3f} {s['rec_arabiensis']:6.3f} {aeg:6.3f}  CI A [{loA:.3f},{hiA:.3f}] B [{loB:.3f},{hiB:.3f}]")
        out.append({"base": bn, "rule": name, "setting": label, **{k: s[k] for k in ("unseen_A", "unseen_B", "unseen_full", "seen_full", "rec_gambiae", "rec_arabiensis")}, "aeg_D3": aeg, "ciA": [loA, hiA], "ciB": [loB, hiB]})
json.dump({"selected": sel, "rows": out, "n_settings_in_grid": len(keys)}, open("results_r12_test.json", "w"), indent=1)
