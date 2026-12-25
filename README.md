# Secret-Mosquito

Mosquito species classification from wingbeat/flight-tone audio, targeting **unseen recording sites**. Dataset: BioDCASE 2026 CD-MSC development set.

**Full method, every parameter, commands, per-round results and the leakage audit: [docs/METHOD.md](docs/METHOD.md).** Headline, with the correction strength fixed on held-out training data (the gate model under it was picked earlier using test half A): unseen BA 0.3770 (gate + frozen uniform-target correction, block-bootstrap CI [0.333, 0.419]) against 0.3612 for the same gate without correction.

**Goal:** raise balanced accuracy on unseen domains (BA_unseen). Baseline is 0.16 on our seed 42 run.

## Results so far (dev test set)

**Read the test-picked rows as exploratory.** Most settings were picked on the test set, and the A/B protocol from round 7 on does not hold out half B or separate recordings. See the leakage audit in `NOTES.md`.

| Run | BA seen | BA unseen | Notes |
|---|---|---|---|
| Ours, MTRCNN baseline, seed 42, best checkpoint | 0.8819 | 0.1606 | |
| Released baseline, seed 42 (reproduced on our features) | 0.8813 | 0.1557 | |
| Perch linear probe | 0.78 | 0.239 | Matches the paper (0.241) |
| Perch MLP, paper setting (MMD 0.25) | 0.83 | 0.287 | Paper: 0.296 |
| Perch max-pool, MMD 1.0 (REF ensemble) | 0.825 | 0.3555 | Settings test-picked (rounds 4 to 6) |
| REF + domain-prior correction | 0.7485 | 0.395 | Round 10, picked on half A, reported on B |
| REF + uniform-prior correction | 0.62 to 0.85 | 0.417 to 0.424 | Round 11, picked on half A, reported on B |
| Gate (Perch + Bird-MAE voters), no correction | 0.8412 | 0.3612 | Full test set |
| **Gate + frozen uniform-target correction (headline)** | **0.8447** | **0.3770** | Round 12b, full test set, CI [0.333, 0.419] |

Paper targets for unseen BA: linear probe on Perch 0.241, Perch + MMD + augmentation 0.296 (arXiv 2610.09737). The challenge winner scored 0.313 on the official evaluation set, so our dev-test numbers are not directly comparable.

Unseen recall stays low for An. gambiae (0.039) and An. arabiensis (0.088) with the headline model. The held-out-domain gain of the correction comes from D4 only; D1 to D3 lose 0.006 to 0.010.

Not helpful: augmentation before Perch, zero-padded windowing, mixup, class and focal weighting, transductive MMD, self-training, domain translation, training-time logit adjustment, site-balanced training, adversarial loss, per-site standardisation, Bird-MAE fine-tuning, noise-floor removal (rounds 13 to 18).

## Open items

- The BioDCASE evaluation set (Zenodo record 20478577) has no labels, so it cannot be scored here.
- Clips cannot be grouped by recording; the block proxy (species, domain, clip index // 100) is the closest substitute.
- The dev test set has been scored in almost every round, so a truly held-out estimate is still missing.

## Layout

Files mirror the project folder. Paths are relative to the project root.

| Path | What |
|---|---|
| `NOTES.md` | Full project notes: setup, dataset, rounds 1 to 18, leakage audit |
| `docs/METHOD.md` | Full method, parameters, commands and per-round results |
| `SUMMARY.md` | Short progress summary (dated 2026-12-16, older than the notes) |
| `embed_perch.py`, `embed_variants.py`, `embed_birdmae.py` | Perch 2.0 and Bird-MAE embedding scripts |
| `probe.py`, `r7_train.py`, `protocol.py` | Probe model, training driver, A/B scoring protocol |
| `r9_*.py`, `r10_*.py`, `r11*.py` | Combination, gate and prior-correction experiments |
| `domain_clf.py` | Builds the domain classifiers used by the correction |
| `r12_*.py` to `r18_*.py` | Held-out selection, training variants, Bird-MAE fine-tuning, masking test |
| `results_*.json*`, `outputs_probe/` | Scored results per round |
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
