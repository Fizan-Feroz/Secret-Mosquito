import numpy as np, protocol as P
from r9_combine import load_probs
O = "outputs_r7/"
ids, sp, dom, unseen = P.test_meta()
names = [s.split()[-1][:6] for s in P.SPECIES]
def gate(base, vs, tau=0.0):
    am = np.stack([v.argmax(1) for v in vs], 1); cf = np.stack([v.max(1) for v in vs], 1)
    fire = (am == am[:, :1]).all(1) & (cf.min(1) > tau); out = base.copy(); out[fire] = np.mean([v[fire] for v in vs], 0); return out
REF, BM, BMF, CAT = (load_probs(n) for n in ("REF", "BMens", "BMFens", "CATFens"))
WH = load_probs("REFwh")
M = {"REF": REF, "BMens(31k)": BM, "BMFens(full)": BMF, "CATFens": CAT, "GATE pick": gate(REF, [BM, WH])}
for c in (4, 5):
    m = unseen & (sp == c)
    print(f"\n=== true {P.SPECIES[c-1]}: unseen clips {m.sum()}, unseen domain {P.UNSEEN_DOMAIN[c]}")
    for n, p in M.items():
        pr = p.argmax(1) + 1
        cnt = np.bincount(pr[m], minlength=10)[1:]
        top = np.argsort(-cnt)[:4]
        print(f"{n:14} recall {cnt[c-1]/m.sum():.3f} | top preds: " + ", ".join(f"{names[i]}({i+1}) {cnt[i]/m.sum():.2f}" for i in top))
    # oracle: any model right
    right = np.stack([(p.argmax(1) + 1 == c) for p in M.values()])
    print("any model right:", round(right[:, m].any(0).mean(), 3), "| REF right:", round(right[0][m].mean(), 3), "| BMF right & REF wrong:", round((right[2] & ~right[0])[m].mean(), 3), "| CAT right & REF wrong:", round((right[3] & ~right[0])[m].mean(), 3))
    # mean prob mass on true class
    print("mean prob on true class  ", {n: round(float(p[m, c-1].mean()), 3) for n, p in M.items()})
# who is predicted as gambiae/arabiensis (precision) on unseen + seen
pr = M["GATE pick"].argmax(1) + 1
for c in (4, 5):
    k = pr == c
    print(f"\npredicted {P.SPECIES[c-1]} (n={k.sum()}): true species mix", {names[i-1]: int(((sp == i) & k).sum()) for i in range(1, 10) if ((sp == i) & k).sum()})
    print("   of those unseen:", int((k & unseen).sum()), "seen:", int((k & ~unseen).sum()))
print("\ndomains of gambiae/arabiensis test clips:", {c: {int(d): int(((sp == c) & (dom == d)).sum()) for d in np.unique(dom[sp == c])} for c in (4, 5)})
