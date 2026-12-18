"""Round 9 check (a): test-time views. The three REF members (CORAL, 60 epochs, width 1024; 3 seeds each) predict the clean
and the background-whitened version of every test clip. Compare clean, whitened, and the average of both. No retraining,
no labels used: the average is a fixed rule. Chosen on half A, reported on half B (round 7 protocol)."""
import json
import numpy as np
import protocol as P
from pathlib import Path

OUT = Path("outputs_r7")
MEM = ["v_coral", "v_ep60", "v_w1024"]
clean = np.mean([np.load(OUT / f"{m}_seedprobs.npy").mean(0) for m in MEM], 0)
wh = np.mean([np.load(OUT / f"{m}_seedprobs_wh.npy").mean(0) for m in MEM], 0)
ref = np.load(OUT / "REF_testprobs.npy")
print("max |clean members mean - stored REF| =", float(np.abs(clean - ref).max()))
cands = {"REF (clean)": clean, "whitened view only": wh}
for w in (0.25, 0.5, 0.75):
    cands[f"clean {1 - w:.2f} + whitened {w:.2f}"] = (1 - w) * clean + w * wh
rows = []
for n, p in cands.items():
    s = P.score(p)
    rows.append((n, s))
    print(f"{n:28} A {s['unseen_A']:.4f}  B {s['unseen_B']:.4f}  full {s['unseen_full']:.4f}  seen {s['seen_full']:.4f}  gamb {s['rec_gambiae']:.3f}  arab {s['rec_arabiensis']:.3f}")
best = max(rows, key=lambda r: r[1]["unseen_A"])
lo, hi = P.bootstrap_ci(cands[best[0]], "B")
print("picked on A:", best[0], "| B =", round(best[1]["unseen_B"], 4), "95% CI", (round(lo, 4), round(hi, 4)))
np.save(OUT / "REFview_testprobs.npy", cands["clean 0.50 + whitened 0.50"].astype(np.float32))
Path("results_r9_views.json").write_text(json.dumps({n: s for n, s in rows}, indent=1))
