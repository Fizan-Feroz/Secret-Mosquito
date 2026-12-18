"""Domain classifiers used by the round 10-12 prior corrections (fit on TRAINING clips only).
Input: Perch 2.0 max-pool embedding (1536-d, data/perch_variants/*_pool_max.npy), standardised with the mean/std of the fit subset.
Fit subset: all non-D5 training clips (1,308) + 30,000 D5 clips drawn with numpy default_rng(0).choice (without replacement).
Target: training domain id 1..5 (parsed from the file name). Models (fixed seeds):
  mlp  : sklearn MLPClassifier(hidden=(256,), alpha=1e-2, max_iter=60, random_state=0)       -> outputs_r7/domq_test_mlp.npy
  C0.5 : LogisticRegression(C=0.5,  max_iter=300, class_weight="balanced")                    -> outputs_r7/domq_test_C0.5.npy
  C0.05: LogisticRegression(C=0.05, max_iter=300, class_weight="balanced")                    -> outputs_r7/domq_test_C0.05.npy
  knn  : KNeighborsClassifier(10, weights="distance")                                         -> outputs_r7/domq_test_knn.npy
Output: class probabilities q(d|x) for every test clip (N x 5). Test labels and test domain ids are never read here.
Usage: python domain_clf.py [--out-suffix _rebuilt] ; compares with the stored files if they exist."""
import argparse, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import probe
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--out-suffix", default="_rebuilt"); a = ap.parse_args()
probe.FEAT = "pool_max"
xtr, sp, dm = probe.load("training"); xt = probe.load("test")[0].astype(np.float32); xtr = xtr.astype(np.float32)
rng = np.random.default_rng(0)
idx = np.concatenate([np.flatnonzero(dm != 5), rng.choice(np.flatnonzero(dm == 5), 30000, replace=False)])
mu, sd = xtr[idx].mean(0), xtr[idx].std(0) + 1e-6
X, Xt = (xtr[idx] - mu) / sd, (xt - mu) / sd
models = {"mlp": MLPClassifier((256,), alpha=1e-2, max_iter=60, random_state=0),
          "C0.5": LogisticRegression(C=0.5, max_iter=300, class_weight="balanced"),
          "C0.05": LogisticRegression(C=0.05, max_iter=300, class_weight="balanced"),
          "knn": KNeighborsClassifier(10, weights="distance", n_jobs=4)}
for name, m in models.items():
    m.fit(X, dm[idx]); q = np.zeros((len(Xt), 5)); q[:, m.classes_ - 1] = m.predict_proba(Xt)
    np.save(f"outputs_r7/domq_test_{name}{a.out_suffix}.npy", q.astype(np.float32))
    try:
        old = np.load(f"outputs_r7/domq_test_{name}.npy")
        print(f"{name:6} rebuilt vs stored: max |diff| {np.abs(old - q).max():.2e}, argmax agreement {(old.argmax(1) == q.argmax(1)).mean():.4f}", flush=True)
    except FileNotFoundError:
        print(name, "no stored file to compare", flush=True)
