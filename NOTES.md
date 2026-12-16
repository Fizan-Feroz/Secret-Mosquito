# Mosquito species classification from audio: project notes

Last updated: 2026-12-16

Proposal: https://claude.ai/artifact/91xcA9vkEKNeURHxHRXdhL

## Status

| Item | State |
|---|---|
| Baseline code (`CD-MSC/`, commit `a7b36f5`) | Cloned |
| Python environment (`.venv/`, torch 2.8.0+cu128) | Ready, GPU detected (RTX 2070 Super) |
| Dataset (`data/Development_data.zip`, 3.8 GB) | Verified (md5 OK), unzipped to `CD-MSC/Development_data/` |
| Feature extraction | Done (5.3 GB) |
| Pipeline check: released seed 42 checkpoint on our features | Matches: seen 0.8813, unseen 0.1557 |
| Seed 42 training (`CD-MSC/configs/local.json`, output `CD-MSC/outputs_local/`, log `train.log`) | Done. Early stop at epoch 22, best epoch 17 (val BA 0.866) |

## Main dataset: BioDCASE 2026 CD-MSC development set

- Source: https://zenodo.org/records/19095788 (CC-BY-4.0)
- Zenodo has a newer version (record 20478577) that adds an evaluation set. The development zip is identical (md5 `dbf35b9066e82cdee5461fca138f4986`).
- 271,380 clips, 60.66 hours, 9 species, 5 domains (recording conditions).
- Filename format: `S_<speciesID>_D_<domainID>_<clipIndex>`.
- The figures here come from the paper, repository README and Zenodo page. They are not yet checked against the files.

| ID | Species | Clips |
|---|---|---|
| 1 | Aedes aegypti | 81,587 |
| 2 | Aedes albopictus | 18,517 |
| 3 | Culex quinquefasciatus | 72,056 |
| 4 | Anopheles gambiae | 46,998 |
| 5 | Anopheles arabiensis | 21,117 |
| 6 | Anopheles dirus | 127 |
| 7 | Culex pipiens | 29,754 |
| 8 | Anopheles minimus | 550 |
| 9 | Anopheles stephensi | 674 |

| Domain | Clips |
|---|---|
| D1 | 4,065 |
| D2 | 784 |
| D3 | 679 |
| D4 | 200 |
| D5 | 265,652 |

Split: 213,647 train, 30,516 validation, 27,217 test.

Risks:

- D5 holds 98% of the clips, so a model can learn its recording signature instead of the species.
- Classes are very imbalanced, so the metric is balanced accuracy.
- D5 has no dirus, minimus or stephensi.

## Baseline to reproduce

- Paper: https://arxiv.org/abs/2603.20118
- Code: https://github.com/Yuanbo2020/CD-MSC
- Input: 8 kHz audio, 64-band log-mel, 512-point FFT, 10 ms hop, peak-normalised.
- Model: MTRCNN, 0.22M parameters, species head plus auxiliary domain head.
- Training: AdamW, learning rate 0.001, batch 64, up to 100 epochs, early stopping (patience 5 after epoch 10), 2 s random crop.
- Seeds: 42, 3407, 1234, 2023, 2024, 1024, 2048, 4096, 8192, 10086.

| Balanced accuracy, 10 seeds | Paper | Repository README |
|---|---|---|
| Seen domains | 0.881 | 0.879 |
| Unseen domains | 0.175 | 0.185 |

## Results: seed 42 (our run, test set)

| Checkpoint | BA seen | BA unseen | DSG |
|---|---|---|---|
| Best validation (epoch 17) | 0.8819 | 0.1606 | 0.7213 |
| Final (epoch 22) | 0.8880 | 0.1662 | 0.7218 |
| Released seed 42, best checkpoint | 0.8813 | 0.1557 | 0.7255 |

Single seed. Released 10-seed std for unseen BA is about 0.02, so the 0.005 gap to release is within noise.

## Perch 2.0 embeddings (started 2026-12-16)

- Model: `models/perch/perch_v2_no_dft.onnx` (413 MB), third-party ONNX conversion of Google's Perch v2, Apache-2.0, from https://huggingface.co/justinchuby/Perch-onnx (sha256 `4dcf71c1...a017`).
- Runtime: onnxruntime-gpu 1.22.0 in `.venv`. GPU and CPU outputs differ by at most 8e-7 on 8 clips. Not compared with Google's own release.
- Script: `embed_perch.py`, log `embed.log`, output `data/perch_embeddings/` (float16, 1536-d).
- Sample rates are mixed: 269,620 clips at 8 kHz, 1,749 at 44.1 kHz, 11 at 48 kHz. All are cut to 8 kHz before upsampling, so bandwidth does not mark the domain.
- Median clip length by domain: D1 2.9 s, D2 2.0 s, D3 2.0 s, D4 55 s, D5 0.62 s.
- Windowing: resample to 32 kHz; tile short clips to 5 s; split longer clips into 5 s windows and average.
- This may differ from the windowing in arXiv 2610.09737, which is not known.
- Check before new methods: a frozen linear probe should score roughly 0.24 unseen balanced accuracy.

## Other candidate datasets (none downloaded)

| Dataset | Intended use | Notes |
|---|---|---|
| Abuzz (Stanford, Prakash Lab) | Outside unseen-domain test | Phone recordings. Check for overlap with BioDCASE sources first. |
| Wingbeats / MosquitoSound (Potamitis and Fanioudakis) | Pretraining only | Optical (infrared) sensor, not microphone audio. 279,566 clips, 6 species (IDs 1, 2, 3, 4, 5, 7). |
| Tiny MosquitoSong (MosquitoSong+, 2024) | Undecided | Species, licence and source recordings not yet checked. |

- Wingbeats links: https://www.kaggle.com/datasets/potamitis/wingbeats and https://www.timeseriesclassification.com/description.php?Dataset=MosquitoSound
- Sample rate to confirm: the supplied description says 6,000 Hz. From memory, the Kaggle WAV files are 8 kHz and 6 kHz is the UCR version.
- If optical data is used, the proposal's "audio only" statement needs a note.

## Order of work

1. Finish the BioDCASE baseline with no extra data (one seed first).
2. Test that model on Abuzz.
3. If unseen accuracy needs help, try Wingbeats pretraining and compare with and without it.
4. Use Tiny MosquitoSong only after checking its species and licence.

## Decisions

- `claude-orchestrate` (https://github.com/AhadIKK/claude-orchestrate) is not installed. A single training script does not need parallel workers. Its hooks and scripts have not been reviewed beyond the README and hook config.
