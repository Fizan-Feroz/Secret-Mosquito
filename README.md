# Secret-Mosquito

Mosquito species classification from wingbeat/flight-tone audio, targeting **unseen recording sites**. Dataset: BioDCASE 2026 CD-MSC development set.

**Goal:** raise balanced accuracy on unseen domains (BA_unseen). Baseline is 0.16 on our seed 42 run.

## Results so far (test set)

| Run | BA seen | BA unseen | DSG |
|---|---|---|---|
| Ours, seed 42, best checkpoint | 0.8819 | 0.1606 | 0.7213 |
| Ours, seed 42, final checkpoint | 0.8880 | 0.1662 | 0.7218 |
| Released baseline, seed 42 (reproduced on our features) | 0.8813 | 0.1557 | 0.7255 |

Paper targets for unseen BA: linear probe on Perch 0.241, Perch + MMD + augmentation 0.296 (arXiv 2610.09737).

## Layout

Files mirror the project folder. Paths are relative to the project root.

| Path | What |
|---|---|
| `NOTES.md` | Full project notes: setup, dataset, decisions |
| `SUMMARY.md` | Short progress summary |
| `embed_perch.py` | Perch 2.0 embedding script (ONNX, GPU) |
| `dashboard/` | Live progress page and writer (`progress.py`, `index.html`) |
| `CD-MSC/configs/local.json` | Our training config (output to `outputs_local/`, `num_workers` 0) |
| `CD-MSC/outputs_local/` | Our seed 42 run: metrics, configs, logs, checkpoints |
| `*.log` | Extraction, embedding, training and evaluation logs |

## Large files (not in git)

| File | Size | Get it from |
|---|---|---|
| Dataset `Development_data.zip` | 3.8 GB | https://zenodo.org/records/19095788 (md5 `dbf35b9066e82cdee5461fca138f4986`) |
| Perch 2.0 ONNX model `perch_v2_no_dft.onnx` | 413 MB | https://huggingface.co/justinchuby/Perch-onnx (sha256 `4dcf71c18a147198545944bb5149697e89e3ad2e16637fa8f0edf6d13035a017`) |
| Extracted MTRCNN features | 5.3 GB | Regenerate: `python extract_features.py --config configs/default_experiment.json` |
| Perch embeddings `data/perch_embeddings/*.npy` | 0.8 GB | Regenerate: `python embed_perch.py` |
| Per-clip predictions `*_predictions.jsonl` | about 100 MB | Regenerate: `python evaluate.py ...` (see upstream README) |

Baseline code (not copied here): https://github.com/Yuanbo2020/CD-MSC. Clone it into `CD-MSC/` and copy `CD-MSC/configs/local.json` into it.

## Reproduce

1. Clone upstream baseline into `CD-MSC/`, then copy our `configs/local.json` there.
2. Download the dataset into `CD-MSC/Development_data/`.
3. `python extract_features.py --config configs/local.json`
4. `python train.py --config configs/local.json`
5. Perch: download the ONNX model into `models/perch/`, then `python embed_perch.py`.

## Notes

- Sample rates are mixed (8 kHz for most clips). Clips are cut to 8 kHz before upsampling.
- Our `embed/` folder holds the first copy of the Perch script and log; the root copies are the same files.
