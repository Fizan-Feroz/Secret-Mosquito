"""Exploratory: average CNN (MTRCNN seed 42 final/best) and Perch probe softmax, test only.

Fixed equal weight (0.5), chosen a priori, not tuned on test.
Usage: python ensemble_eval.py <probe_probs.npy> [cnn_jsonl]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
META = ROOT / "CD-MSC/Development_data/metadata"
SPLIT = json.loads((META / "split_summary.json").read_text())["unseen_domain_by_species"]
SPECIES_IDS = {"Aedes aegypti": 1, "Aedes albopictus": 2, "Culex quinquefasciatus": 3,
               "Anopheles gambiae": 4, "Anopheles arabiensis": 5, "Anopheles dirus": 6,
               "Culex pipiens": 7, "Anopheles minimus": 8, "Anopheles stephensi": 9}
UNSEEN = {SPECIES_IDS[k]: int(v[1]) for k, v in SPLIT.items()}


def ba(pred, true):
    return float(np.mean([(pred[true == c] == c).mean() for c in np.unique(true)]))


def main():
    probe_p = np.load(sys.argv[1])  # (N,9), rows in data/perch_embeddings/test_ids.txt order
    cnn_path = Path(sys.argv[2] if len(sys.argv) > 2 else
                    ROOT / "CD-MSC/outputs_local/MTRCNN_seed42_B64_E100_earlystop_min10_pati5/final_model_eval/test_predictions.jsonl")
    ids = [l.strip().removesuffix(".wav") for l in (ROOT / "data/perch_embeddings/test_ids.txt").read_text().splitlines() if l.strip()]
    cnn = {}
    for line in cnn_path.read_text().splitlines():
        r = json.loads(line)
        cnn[r["file_id"]] = np.array(r["species_probabilities"], dtype=np.float64)
    cnn_p = np.stack([cnn[i] for i in ids])
    parts = [i.split("_") for i in ids]
    st = np.array([int(p[1]) for p in parts])
    dt = np.array([int(p[3]) for p in parts])
    unseen = np.array([dt[i] == UNSEEN[st[i]] for i in range(len(st))])

    def score(p):
        pred = p.argmax(1) + 1
        return ba(pred[unseen], st[unseen]), ba(pred[~unseen], st[~unseen])

    pu, ps = score(probe_p)
    cu, cs = score(cnn_p)
    eu, es = score(0.5 * probe_p + 0.5 * cnn_p)
    print(json.dumps({"probe_unseen": pu, "probe_seen": ps, "cnn_unseen": cu, "cnn_seen": cs,
                      "ensemble_unseen": eu, "ensemble_seen": es}, indent=2))


if __name__ == "__main__":
    main()
