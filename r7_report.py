"""Round 7 report: table, ATC/agreement correlations, A-picked config with B score and bootstrap interval."""
import json

import numpy as np
from scipy.stats import spearmanr

import protocol as P
from r7_train import OUT, RESULTS

rows = {}
for line in RESULTS.read_text().splitlines():
    r = json.loads(line)
    rows[r["name"]] = r  # last write wins
rows = list(rows.values())


def probs(name):
    f = OUT / f"{name}_testprobs.npy"
    if f.exists():
        return np.load(f)
    return np.load(OUT / f"{name}_seedprobs.npy").mean(0)


out = ["| Row | Step | TRANSDUCTIVE | Unseen A | Unseen B | Unseen full | Seen | Rec gambiae | Rec arabiensis | ATC | Agreement |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    out.append(f"| {r['name']} | {r.get('step','')} | {'YES' if r.get('transductive') else ''} | {r['unseen_A']:.4f} | {r['unseen_B']:.4f} | "
               f"{r['unseen_full']:.4f} | {r['seen_full']:.4f} | {r['rec_gambiae']:.3f} | {r['rec_arabiensis']:.3f} | "
               f"{r['atc']:.4f} | {r['agreement']:.4f} |")
A = np.array([r["unseen_A"] for r in rows])
for key in ("atc", "agreement"):
    rho, pv = spearmanr([r[key] for r in rows], A)
    out.append(f"\nSpearman({key}, unseen_A) over {len(rows)} rows: rho={rho:.3f}, p={pv:.3f}")


def pick(select, report, pool, label):
    best = max(pool, key=lambda r: r[select])
    lo, hi = P.bootstrap_ci(probs(best["name"]), report[-1])
    return (f"\n{label}: picked on {select[-1]}: **{best['name']}** ({select}={best[select]:.4f}); "
            f"{report} = {best[report]:.4f}, 95% bootstrap [{lo:.4f}, {hi:.4f}]")


out.append(pick("unseen_A", "unseen_B", rows, "All rows"))
out.append(pick("unseen_A", "unseen_B", [r for r in rows if not r.get("transductive")], "Non-transductive rows only"))
out.append(pick("unseen_B", "unseen_A", rows, "Swap, all rows"))
out.append(pick("unseen_B", "unseen_A", [r for r in rows if not r.get("transductive")], "Swap, non-transductive only"))
text = "\n".join(out)
(P.ROOT / "results_r7.md").write_text(text, encoding="utf-8")
print(text)
