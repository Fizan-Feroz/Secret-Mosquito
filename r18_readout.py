"""Round 18 part 1, read-out only (no headline weights needed): logistic regression trained on each view, tested on the same view; D5 clips only."""
import warnings, json
import numpy as np
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
par = lambda f: np.array([[int(i.split("_")[1]), int(i.split("_")[3])] for i in open(f).read().split("\n")]).T
vs, vd = par("data/r18/mask_val_ids.txt"); ts, _ = par("data/r18/mask_train_ids.txt"); d5 = vd == 5; out = {}
for v in ("orig", "pass4000", "stop4000", "pass2500", "stop2500", "floor"):
    z = np.load(f"data/r18/mask_{v}.npz"); tr, P = z["tr"], z["perch"][d5]; m, s = tr.mean(0), tr.std(0) + 1e-6; y = vs[d5]
    pr = LogisticRegression(C=0.01, max_iter=500).fit((tr - m) / s, ts).predict((P - m) / s)
    r = {int(c): float((pr[y == c] == c).mean()) for c in np.unique(y)}; f = {int(c): float((pr[y != c] == c).mean()) for c in np.unique(y)}
    out[v] = {"BA6": float(np.mean(list(r.values()))), "recall": r, "false_call": f}
    print(f"{v:9} BA6 {out[v]['BA6']:.3f} (chance 0.167) | " + " ".join(f"s{c}:{r[c]:.2f}/{f[c]:.2f}" for c in r))
json.dump(out, open("results_r18_readout.json", "w"), indent=1)
