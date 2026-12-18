"""Round 9 step 1-2: the winner's unanimous agreement gate (read from their public code, not run), applied to our probes.
Rule (their models/stacking.py unanimous_gate): fire = all voters share the argmax AND min over voters of max-prob > tau;
where fired the output is the mean of the voters' softmax vectors, elsewhere the unchanged base (Perch) softmax.
tau default in their code is 0.3. Candidates: base x voter set x tau x fire mode ('mean' = theirs; 'mean+base' adds the base
to the average). Chosen on half A, reported on half B with a bootstrap interval; swap printed too. Exploratory (best-of-N)."""
import json
import itertools
import numpy as np
import protocol as P
from pathlib import Path
from r9_combine import load_probs

OUT = Path("outputs_r7")
wh = np.mean([np.load(OUT / f"{m}_seedprobs_wh.npy").mean(0) for m in ("v_coral", "v_ep60", "v_w1024")], 0)
np.save(OUT / "REFwh_testprobs.npy", wh.astype(np.float32))
bases = {"REF": load_probs("REF"), "REFview": load_probs("REFview")}
V = {"harm": load_probs("hm_ce_ep60"), "birdmae": load_probs("BMens"), "perchWH": wh, "cat": load_probs("cat_coral_ep100"),
     "birdmaeF": load_probs("BMFens"), "catF": load_probs("CATFens")}
sets = [("harm", "birdmae"), ("harm", "birdmae", "perchWH"), ("birdmae", "cat"), ("harm", "birdmae", "cat"), ("harm", "cat"),
        ("birdmae", "perchWH"), ("harm", "birdmae", "cat", "perchWH"),
        ("birdmaeF", "perchWH"), ("birdmaeF", "catF"), ("birdmaeF", "catF", "perchWH"), ("harm", "birdmaeF", "perchWH"),
        ("catF", "perchWH"), ("harm", "birdmaeF", "catF"), ("harm", "birdmaeF", "catF", "perchWH")]


def gate(base, voters, tau, mode):
    am = np.stack([v.argmax(1) for v in voters], 1)
    cf = np.stack([v.max(1) for v in voters], 1)
    fire = (am == am[:, :1]).all(1) & (cf.min(1) > tau)
    out = base.copy()
    vs = list(voters) + ([base] if mode == "mean+base" else [])
    out[fire] = np.mean([v[fire] for v in vs], 0)
    return out, float(fire.mean())


rows = []
for bn, base in bases.items():
    s0 = P.score(base)
    rows.append({"base": bn, "voters": "-", "tau": None, "mode": "base", "fire": 0.0, "p": base, **s0})
    for vs, tau, mode in itertools.product(sets, (0.0, 0.2, 0.3, 0.4, 0.5, 0.6), ("mean", "mean+base")):
        out, fr = gate(base, [V[v] for v in vs], tau, mode)
        rows.append({"base": bn, "voters": "+".join(vs), "tau": tau, "mode": mode, "fire": fr, "p": out, **P.score(out)})
keys = ("base", "voters", "tau", "mode", "fire", "unseen_A", "unseen_B", "unseen_full", "seen_full", "rec_gambiae", "rec_arabiensis")
clean = [{k: r[k] for k in keys} for r in rows]
print(f"{len(rows)} candidates")
for r in sorted(clean, key=lambda r: -r["unseen_A"])[:10]:
    print(f"{r['base']:8} {r['voters']:22} tau {str(r['tau']):4} {r['mode']:9} fire {r['fire']:.3f} A {r['unseen_A']:.4f} B {r['unseen_B']:.4f} full {r['unseen_full']:.4f} seen {r['seen_full']:.4f} g {r['rec_gambiae']:.3f} a {r['rec_arabiensis']:.3f}")
print("their default (tau 0.3, 'mean'):")
for r in clean:
    if r["tau"] == 0.3 and r["mode"] == "mean" and r["base"] == "REF":
        print(f"  {r['voters']:30} fire {r['fire']:.3f} A {r['unseen_A']:.4f} B {r['unseen_B']:.4f} full {r['unseen_full']:.4f} seen {r['seen_full']:.4f}")
summ = {}
for pick, rep in (("unseen_A", "B"), ("unseen_B", "A")):
    b = max(rows, key=lambda r: r[pick]); lo, hi = P.bootstrap_ci(b["p"], rep)
    summ[f"pick_{pick[-1]}"] = {**{k: b[k] for k in keys}, "report": rep, "ci95": [lo, hi]}
print(json.dumps(summ, indent=1))
Path("results_r9_gate.json").write_text(json.dumps({"summary": summ, "rows": clean}, indent=1))
