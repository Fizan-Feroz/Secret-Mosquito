"""Write dashboard/status.json from the logs and results.

Run: python dashboard/progress.py   (rewrites status.json every 15 s)
Sources: embed.log (Perch embedding), train.log (training), outputs_local/ (test results).
ETA uses elapsed time between log lines, so it does not depend on the PC clock.
"""
import ast
import json
import re
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EMBED_LOG = ROOT / "embed.log"
TRAIN_LOG = ROOT / "train.log"
RESULTS = ROOT / "CD-MSC" / "outputs_local" / "MTRCNN_seed42_B64_E100_earlystop_min10_pati5"
OUT = Path(__file__).resolve().parent / "status.json"
MAX_EPOCHS = 100
PATIENCE_STOP_AT = 19  # released seed 42 stopped here; rough guide only

LINE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ \| INFO \| (\{.*\})$")
PROGRESS_RE = re.compile(r"^\[(\w+)\] (\d+)/(\d+)(?: \| ([\d.]+) clips/s)?")

# Goal: unseen-domain balanced accuracy (BA_unseen), higher is better.
TARGETS = [
    {"name": "Released MTRCNN baseline (10 seeds)", "ba_unseen": 0.175, "source": "paper"},
    {"name": "Frozen linear probe on Perch (paper)", "ba_unseen": 0.241, "source": "arXiv 2610.09737"},
    {"name": "Perch + MMD + augmentation (paper)", "ba_unseen": 0.296, "source": "arXiv 2610.09737"},
]


def parse_train(path: Path):
    epochs, notes = [], []
    if not path.exists():
        return epochs, notes
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINE_RE.match(line)
        if m:
            row = ast.literal_eval(m.group(2))
            row["_time"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            epochs.append(row)
        elif any(k in line for k in ("Early stopping", "Saved final", "Evaluating", "Traceback")):
            notes.append(line[-200:])
    return epochs, notes


def parse_progress(path: Path):
    """Latest '[split] done/total' line from a log. Returns None if nothing yet."""
    if not path.exists():
        return None
    last = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-200:]:
        m = PROGRESS_RE.match(line)
        if m:
            last = m
    if last is None:
        return None
    done, total = int(last.group(2)), int(last.group(3))
    return {
        "split": last.group(1),
        "done": done,
        "total": total,
        "percent": round(100 * done / total, 1),
        "clips_per_s": float(last.group(4)) if last.group(4) else None,
    }


def read_test(name: str):
    path = RESULTS / name / "test_metrics.json"
    if not path.exists():
        return None
    m = json.loads(path.read_text(encoding="utf-8"))
    return {
        "ba_seen": round(m["BA_seen"], 4),
        "ba_unseen": round(m["BA_unseen"], 4),
        "dsg": round(m["DSG"], 4),
    }


def build():
    epochs, notes = parse_train(TRAIN_LOG)
    finished = any("Early stopping" in n or "Saved final" in n for n in notes)
    status = {
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "embedding": parse_progress(EMBED_LOG),
        "training": {
            "epochs_done": len(epochs),
            "max_epochs": MAX_EPOCHS,
            "finished": finished,
            "notes": notes,
        },
        "epochs": [],
        "best": None,
        "eta_minutes": None,
        "minutes_per_epoch": None,
        "results": {
            "ours_seed42_best": read_test("best_model_eval"),
            "ours_seed42_final": read_test("final_model_eval"),
        },
        "targets": TARGETS,
    }
    if epochs:
        best = max(epochs, key=lambda r: r["val_species_balanced_accuracy"])
        status["best"] = {"epoch": best["epoch"], "val_species_balanced_accuracy": best["val_species_balanced_accuracy"]}
        # Ignore gaps over 30 min: a clock change or restart is not epoch time.
        gaps = [
            (b["_time"] - a["_time"]).total_seconds()
            for a, b in zip(epochs, epochs[1:])
            if (b["_time"] - a["_time"]).total_seconds() <= 1800
        ]
        if gaps and not finished:
            per_epoch = sum(gaps[-5:]) / len(gaps[-5:])
            remaining = max(0, PATIENCE_STOP_AT - len(epochs))
            status["eta_minutes"] = round(per_epoch * remaining / 60, 1)
        if gaps:
            status["minutes_per_epoch"] = round(sum(gaps[-5:]) / len(gaps[-5:]) / 60, 2)
        status["epochs"] = [
            {
                "epoch": r["epoch"],
                "train_loss": r["train_loss"],
                "val_loss": r["val_loss"],
                "val_species_balanced_accuracy": r["val_species_balanced_accuracy"],
                "val_species_accuracy": r["val_species_accuracy"],
            }
            for r in epochs
        ]
    OUT.write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    while True:
        build()
        time.sleep(15)
