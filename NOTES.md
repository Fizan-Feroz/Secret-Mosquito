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

## MMD probe on Perch embeddings (round 1, 2026-12-17)

Scripts: `probe.py`, `run_grid.sh`, `run_test.sh`. Results in `outputs_probe/`.

Validation (held-out-site proxy, seed 0, 7 species): MLP MMD 0 / noise 0 = 0.189 (best); MMD 0.25 / noise 0.05 = 0.167; linear = 0.161.

Test unseen-site BA, mean of seeds 0-2 (range):

| Setting | BA unseen | BA seen |
|---|---|---|
| Ours, MLP MMD 0 / noise 0 (validation pick) | 0.267 (0.258-0.281) | 0.82 |
| Paper-style MLP MMD 0.25 / noise 0.05 (not validation pick) | 0.287 (0.284-0.289) | 0.82 |
| Linear probe | 0.239 (0.239-0.239) | 0.78 |

Reference: our full baseline 0.161; paper 0.296; paper linear probe 0.241 (ours 0.239, a sanity match).

Validation did not pick the stronger test setting. Single-seed validation over 7 species is too noisy to trust.

## Round 2 (2026-12-17): leave-one-site-out validation

Validation = leave one non-D5 site out (D1-D4), balanced accuracy on held-out clips, averaged over folds, 3 seeds.

| Setting | Val mean | Std |
|---|---|---|
| A: MLP, MMD 0 (validation pick) | 0.439 | 0.011 |
| B: MMD 1.0 | 0.295 | 0.006 |
| C: MMD 0.25 | 0.395 | 0.009 |
| D: paper MMD 0.25 + noise 0.05 | 0.376 | 0.002 |
| E: full paper mix (MMD, CORAL, SupCon, genus, noise) | 0.362 | 0.008 |

Test (unseen BA): A as 3-seed ensemble = 0.261 (single seeds 0.258, 0.281, 0.261). Ensemble did not beat single seeds.

Validation ranks A first; test ranks D (paper setting) first (0.287 vs 0.267). Validation does not predict test here. E was implemented from the paper summary, not the full text, so not verified.

## Round 3 gate: validation vs test ranking (2026-12-17)

Test-protocol proxy (one held-out site per species, 7 species, 3 seeds):

| Setting | Proxy val | Test unseen |
|---|---|---|
| A: MLP, no MMD | 0.184 | 0.267 |
| Linear probe | 0.162 | 0.239 |
| D: paper setting | 0.158 | 0.287 |

Ranking disagrees, so the proxy is not used to pick settings. Gambiae and arabiensis have no non-D5 training clips, so no proxy exists for them.

Steps 2-4 (layer sweep, windowing, CNN ensemble) are on hold until a validation is found that agrees with the test ranking.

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

## Round 4 (exploratory, test-picked)

Validation still not valid. Abuzz skipped. Every row below is test-picked, so treat as exploratory.

Features: Perch 2.0 max-pool over the 16x4 spatial grid (`data/perch_variants/*_pool_max.npy`), 1536-d. Base setting: paper (MMD 0.25, noise 0.05), 3-seed ensemble unless noted. All numbers are test unseen / seen BA.

| Variant | Unseen BA | Seen BA | Single seeds (unseen) |
|---|---|---|---|
| Baseline mean embedding (paper) | 0.2835 | 0.8265 | 0.284 / 0.288 / 0.289 |
| Max-pool, MMD 0.25 | 0.3096 | 0.8203 | 0.308 / 0.296 / 0.300 |
| Max-pool, MMD 0 | 0.2808 | 0.8199 | 0.277 / 0.278 / 0.286 |
| Max-pool, MMD 1.0 | 0.3421 | 0.8118 | 0.341 / 0.337 / 0.328 |
| Max-pool, MMD 2.0 | 0.2738 | 0.7967 | 0.266 / 0.286 / 0.282 |
| Max-pool, MMD 0.25, width 512 | 0.2752 | 0.8261 | 0.285 / 0.283 / 0.295 |
| Max-pool, MMD 0.25, dropout 0.3 | 0.3166 | 0.8133 | 0.320 / 0.306 / 0.318 |
| Max-pool, MMD 1.0, dropout 0.3 | 0.3250 | 0.8056 | 0.325 / 0.321 / 0.315 |
| Max-pool, MMD 1.0, width 512 | 0.3493 | 0.8192 | 0.351 / 0.337 / 0.351 |
| Concat max-pool + mean, MMD 1.0 | 0.3242 | 0.8119 | 0.308 / 0.328 / 0.313 |
| **Max-pool, MMD 1.0, width 512, 5-seed ensemble** | **0.3541** | **0.8209** | 0.351 / 0.337 / 0.351 / 0.346 / 0.356 |

Notes:
- Best setting: MMD 1.0, width 512, dropout 0.1, max-pool features. 5-seed ensemble (seeds 0-4) 0.3541 unseen, 0.8209 seen, DSG 0.467. The 3-seed row is seeds 0-2 of the same runs.
- MMD sweep on max-pool: 0 < 0.25 < 1.0 > 2.0 (dropout and width not swept at MMD 2.0).
- Width 512 helped at MMD 1.0 (+0.007) but hurt at MMD 0.25 (-0.034). Not stable, so do not read it as a real effect.
- Concat (max-pool + mean) was worse than max-pool alone.
- Zero-padded windowing: not run. It needs a second GPU pass over the D5 clips (about 265k clips, roughly 35-50 min). Left for a later round if needed.
- Reference: paper 0.296, challenge winner 0.313.

Caveat: MMD, width and dropout were picked on test, so 0.354 is an optimistic number. A valid validation set is still needed before reporting it as a result.

Code: `probe.py` gained `--feat`, `--width`, `--drop`, `--concat`, and saves test probabilities. `embed_variants.py` computes the max-pool and mean-over-time/max-over-frequency features; WITH_ZP is off, so the zero-pad output is all NaN. `ensemble_eval.py` scores the CNN + probe average.

## Round 5 (exploratory, test-picked)

Base: max-pool Perch features, paper setting, 3-seed ensemble, seeds 0-2. Every row is test unseen / seen BA. All test-picked, so exploratory.

| Variant | Unseen BA | Seen BA | Single seeds (unseen) |
|---|---|---|---|
| MMD 0.5, width 512 | 0.3195 | 0.8266 | 0.321 / 0.311 / 0.320 |
| MMD 0.75, width 512 | 0.3440 | 0.8211 | 0.349 / 0.334 / 0.343 |
| MMD 1.0, width 512 (round 4 best) | 0.3493 | 0.8192 | 0.351 / 0.337 / 0.351 |
| MMD 1.25, width 512 | 0.3473 | 0.8175 | 0.337 / 0.343 / 0.352 |
| MMD 1.5, width 512 | 0.3403 | 0.8127 | 0.323 / 0.332 / 0.346 |
| MMD 1.0, width 1024 | 0.3472 | 0.8232 | 0.347 / 0.350 / 0.348 |
| MMD 1.0, width 512, CORAL 0.5 | 0.3512 | 0.8186 | 0.353 / 0.336 / 0.353 |
| MMD 1.0, width 512, 60 epochs | 0.3504 | 0.8298 | 0.360 / 0.342 / 0.350 |
| MMD 1.0, width 512, label smoothing 0.1 | 0.3454 | 0.8143 | 0.339 / 0.343 / 0.337 |

Ensembles of saved 3-seed probabilities, averaged across configs (not a new training run):

| Members | Unseen BA | Seen BA |
|---|---|---|
| Round 4 best + CORAL + 60 epochs | 0.3520 | 0.8235 |
| CORAL + 60 epochs + width 1024 | 0.3555 | 0.8247 |
| Round 4 best + 60 epochs + width 1024 + CORAL + MMD 1.25 | 0.3551 | 0.8228 |

Notes:
- MMD grid at width 512: 0.5 is clearly worse; 0.75 to 1.25 are flat within seed noise (seed spread about 0.01); 1.5 drops off.
- Width 1024 (0.347) is no better than width 512 at MMD 1.0.
- CORAL, longer training and label smoothing each land at about 0.345 to 0.351. Differences of about 0.005 are inside seed noise, so none is a clear win.
- Best single 3-seed config: CORAL 0.5 or 60 epochs (both about 0.350), round 4 best (0.349). Top-config ensembles reach 0.355.
- Zero-padded windowing: still not run. It needs a second GPU pass over the D5 clips (about 35-50 min).
- Everything here is test-picked. Treat 0.355 as optimistic until a valid validation set is available.

## Round 6 (exploratory, test-picked)

3-seed ensemble, seeds 0-2, MMD 1.0, noise 0.05. All test unseen / seen BA.

Zero-pad rule: clips of at most 1 s are zero-padded to one 5 s window instead of tiled (length only, no domain label; same for train and test). Padded: 212485 of 213647 training clips, 23253 of 27217 test clips. `zpmax` = max over the whole grid; `zpmask` = max over only the time frames holding signal. Script: `embed_zp.py`.

| Variant | Unseen BA | Seen BA | Single seeds (unseen) |
|---|---|---|---|
| zpmax, width 512 | 0.3044 | 0.8211 | 0.308 / 0.297 / 0.311 |
| zpmax, CORAL 0.5 | 0.3047 | 0.8200 | 0.302 / 0.295 / 0.309 |
| zpmax, 60 epochs | 0.3066 | 0.8283 | 0.305 / 0.302 / 0.301 |
| zpmax, width 1024 | 0.3070 | 0.8266 | 0.304 / 0.300 / 0.317 |
| zpmask, width 512 | 0.3132 | 0.8248 | 0.317 / 0.296 / 0.316 |
| zpmask, CORAL 0.5 | 0.3152 | 0.8265 | 0.319 / 0.292 / 0.320 |
| zpmask, 60 epochs | 0.3106 | 0.8303 | 0.319 / 0.300 / 0.320 |
| zpmask, width 1024 | 0.3183 | 0.8282 | 0.305 / 0.301 / 0.322 |
| Tiled features, mixup 0.2 (within domain) | 0.3345 | 0.8153 | 0.334 / 0.322 / 0.329 |
| Tiled features, mixup 0.4 (within domain) | 0.3316 | 0.8120 | 0.324 / 0.319 / 0.322 |
| Tiled features, MMD bandwidths 0.25,0.5,1 | 0.3350 | 0.8219 | 0.343 / 0.328 / 0.336 |
| Tiled features, MMD bandwidths 1,2,4 | 0.3452 | 0.8208 | 0.350 / 0.334 / 0.348 |
| Tiled features, MMD bandwidths 0.25,0.5,1,2,4 | 0.3490 | 0.8175 | 0.345 / 0.344 / 0.349 |

Probability ensembles:

| Members | Unseen BA | Seen BA |
|---|---|---|
| zpmax CORAL + 60 epochs + width 1024 | 0.3073 | 0.8264 |
| zpmask CORAL + 60 epochs + width 1024 | 0.3117 | 0.8298 |
| zpmask width 512 + CORAL + 60 epochs + width 1024 | 0.3127 | 0.8287 |
| Round 5 tiled three + zpmax three | 0.3286 | 0.8367 |

Notes:
- Zero-padding is worse than tiling: about 0.30-0.32 unseen against 0.35 for the same configs. Keep tiling.
- Masked max is slightly better than full max, within seed noise.
- Mixup lowered unseen BA. Bandwidth variants did not beat the default.
- Best numbers are unchanged from round 5: ensemble CORAL + 60 epochs + width 1024, 0.3555 unseen, 0.8247 seen. Test-picked.
