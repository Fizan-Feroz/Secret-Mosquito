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

## Round 7 (honest A/B protocol, exploratory)

Goal from the user: beat the BioDCASE winner's 0.362 dev-test unseen BA with an honest selection protocol. The 0.362 figure comes from the other session's note and has not been checked against the challenge sources.

Protocol (`protocol.py`):
- Dev-test clips split into halves A and B, stratified by species x domain, seed 0 (`splits/halfAB.json`; A 13612 clips, B 13605; unseen clips A 2102, B 2100). The metadata has no source-recording id, so clips of one recording can fall in both halves. Choosing on A and reporting B therefore controls clip-level selection noise only. Both halves come from the same unseen sites, so site-level selection bias is not controlled.
- Every row: 3 seeds minimum (one row pools 9). Unseen BA on A, B and full test; seen BA; recall for An. gambiae and An. arabiensis on their unseen clips; ATC (threshold on seen validation max-softmax, applied to all test clips); mean pairwise seed agreement on all test clips.
- TRANSDUCTIVE rows use all dev-test clips as one pool, with no labels, no domain ids and no seen/unseen flag. Per-condition test standardisation, transductive MMD, self-training, EM and LAME are transductive.
- REF = round 5 ensemble (CORAL 0.5, 60 epochs, width 1024; MMD 1.0, max-pool), re-trained and re-scored under the protocol.
- ATC for adjusted rows: logit adjustment and BCTS apply the same transform to validation; EM and LAME leave validation probabilities unchanged. Seed agreement for post-hoc rows is inherited from the base seeds.
- The probe samples classes by uniform random permutation, so class frequencies follow the training set (no class balancing).
- Validation max-pool features were added (`embed_val.py`) so ATC has seen-validation probabilities.

Results, all rows (one row per method; best-of-many selection applies):

| Row | Step | TRANSDUCTIVE | Unseen A | Unseen B | Unseen full | Seen | Rec gambiae | Rec arabiensis | ATC | Agreement |
|---|---|---|---|---|---|---|---|---|---|---|
| ref_coral | REF |  | 0.3526 | 0.3497 | 0.3512 | 0.8186 | 0.027 | 0.077 | 0.7967 | 0.9512 |
| ref_ep60 | REF |  | 0.3502 | 0.3505 | 0.3504 | 0.8298 | 0.031 | 0.045 | 0.7957 | 0.9424 |
| ref_w1024 | REF |  | 0.3591 | 0.3352 | 0.3472 | 0.8232 | 0.023 | 0.065 | 0.7972 | 0.9479 |
| REF | 1 |  | 0.3571 | 0.3538 | 0.3555 | 0.8247 | 0.029 | 0.056 | 0.7971 | 0.9432 |
| REF+la0.5 | 1 |  | 0.3007 | 0.2803 | 0.2905 | 0.8361 | 0.010 | 0.024 | 0.8019 | 0.9432 |
| REF+la1 | 1 |  | 0.2369 | 0.2286 | 0.2328 | 0.8398 | 0.000 | 0.001 | 0.8405 | 0.9432 |
| REF+bcts | 1 |  | 0.3560 | 0.3430 | 0.3495 | 0.8257 | 0.018 | 0.049 | 0.7963 | 0.9432 |
| REF+em | 1 | YES | 0.2302 | 0.2478 | 0.2390 | 0.7843 | 0.002 | 0.000 | 0.8497 | 0.9432 |
| REF+lame5 | 1 | YES | 0.3478 | 0.3377 | 0.3428 | 0.7441 | 0.004 | 0.007 | 0.9400 | 0.9432 |
| REF+lame10 | 1 | YES | 0.3240 | 0.3038 | 0.3139 | 0.6876 | 0.004 | 0.000 | 0.9713 | 0.9432 |
| REF+lame5@0.1 | 4 | YES | 0.3624 | 0.3439 | 0.3532 | 0.8184 | 0.023 | 0.055 | 0.8152 | 0.9432 |
| REF+lame5@0.25 | 4 | YES | 0.3628 | 0.3425 | 0.3527 | 0.8098 | 0.021 | 0.048 | 0.8429 | 0.9432 |
| REF+lame5@0.5 | 4 | YES | 0.3527 | 0.3458 | 0.3493 | 0.7879 | 0.017 | 0.031 | 0.8850 | 0.9432 |
| REF+lame10@0.1 | 4 | YES | 0.3640 | 0.3432 | 0.3537 | 0.8133 | 0.020 | 0.052 | 0.8329 | 0.9432 |
| REF+lame10@0.25 | 4 | YES | 0.3557 | 0.3445 | 0.3501 | 0.7875 | 0.016 | 0.025 | 0.8812 | 0.9432 |
| REF+lame10@0.5 | 4 | YES | 0.3399 | 0.3287 | 0.3343 | 0.7465 | 0.004 | 0.003 | 0.9386 | 0.9432 |
| s2_none | 2 |  | 0.3516 | 0.3469 | 0.3493 | 0.8192 | 0.024 | 0.071 | 0.7957 | 0.9509 |
| s2_global | 2 |  | 0.3298 | 0.3532 | 0.3415 | 0.8411 | 0.018 | 0.057 | 0.8009 | 0.9183 |
| s2_dom_k5 | 2 | YES | 0.3030 | 0.3355 | 0.3192 | 0.7737 | 0.066 | 0.086 | 0.7239 | 0.8627 |
| s2_dom_k8 | 2 | YES | 0.3001 | 0.3011 | 0.3006 | 0.6774 | 0.073 | 0.084 | 0.6646 | 0.8313 |
| s2_dom_dk5 | 2 | YES | 0.3479 | 0.3625 | 0.3552 | 0.8189 | 0.022 | 0.044 | 0.7890 | 0.8890 |
| s2_dom_dk8 | 2 | YES | 0.3586 | 0.3588 | 0.3587 | 0.8158 | 0.024 | 0.050 | 0.7869 | 0.8845 |
| s3_t025 | 3 | YES | 0.3425 | 0.3243 | 0.3335 | 0.8187 | 0.057 | 0.300 | 0.7901 | 0.9490 |
| s3_t05 | 3 | YES | 0.3301 | 0.3248 | 0.3275 | 0.8182 | 0.068 | 0.356 | 0.7858 | 0.9510 |
| s3_st | 3 | YES | 0.3425 | 0.3243 | 0.3335 | 0.8187 | 0.057 | 0.300 | 0.7901 | 0.9490 |
| s3_st_st1 | 3 | YES | 0.3258 | 0.3309 | 0.3284 | 0.8219 | 0.056 | 0.257 | 0.7861 | 0.9471 |
| s3_st_st2 | 3 | YES | 0.3216 | 0.3310 | 0.3263 | 0.8190 | 0.061 | 0.247 | 0.7816 | 0.9462 |
| s5_dk8_t025 | 5 | YES | 0.3347 | 0.3263 | 0.3305 | 0.8206 | 0.075 | 0.202 | 0.7757 | 0.8867 |
| s2_dom_dk8+lame5@0.1 | 4 | YES | 0.3616 | 0.3708 | 0.3662 | 0.8093 | 0.021 | 0.042 | 0.8021 | 0.8845 |
| s2_dom_dk8+lame10@0.1 | 4 | YES | 0.3589 | 0.3798 | 0.3693 | 0.8038 | 0.017 | 0.038 | 0.8161 | 0.8845 |
| s5_dk8_t025+lame5@0.1 | 5 | YES | 0.3416 | 0.3362 | 0.3389 | 0.8172 | 0.066 | 0.209 | 0.7906 | 0.8867 |
| s5_dk8_t025+lame10@0.1 | 5 | YES | 0.3479 | 0.3455 | 0.3467 | 0.8089 | 0.057 | 0.211 | 0.8031 | 0.8867 |

Spearman(atc, unseen_A) over 32 rows: rho=0.256, p=0.158

Spearman(agreement, unseen_A) over 32 rows: rho=0.007, p=0.968

All rows: picked on A: **REF+lame10@0.1** (unseen_A=0.3640); unseen_B = 0.3432, 95% bootstrap [0.3188, 0.3671]

Non-transductive rows only: picked on A: **ref_w1024** (unseen_A=0.3591); unseen_B = 0.3352, 95% bootstrap [0.3092, 0.3597]

Swap, all rows: picked on B: **s2_dom_dk8+lame10@0.1** (unseen_B=0.3798); unseen_A = 0.3589, 95% bootstrap [0.3285, 0.3870]

Swap, non-transductive only: picked on B: **REF** (unseen_B=0.3538); unseen_A = 0.3571, 95% bootstrap [0.3331, 0.3810]

Findings:
- REF re-scored: A 0.3571, B 0.3538, full 0.3555.
- Logit adjustment hurt (tau 0.5: full 0.291; tau 1.0: full 0.233). BCTS alone is flat (0.350). EM prior re-estimation hurt (0.239). LAME at lambda 1 hurt (0.343 and 0.314); with lambda 0.1 it is within noise of REF (full 0.353 to 0.354).
- Global z-score control: full 0.342. Domain z-score with test clusters from the raw embedding hurt (k=5: 0.319, k=8: 0.301). Clusters from the probe's domain-head outputs were flat to slightly better (k=5: 0.355, k=8: 0.359), within seed noise of REF.
- Transductive MMD (weight 0.25 and 0.5) lowered unseen BA (0.334, 0.328) but raised An. arabiensis recall from about 0.07 to 0.30 and 0.36. An. gambiae recall stayed under 0.07.
- Self-training (2 rounds on the A-best weight 0.25) did not help: full 0.333, 0.328, 0.326. The stop rule (Anopheles counts falling by more than half) never fired.
- Stack of A-best settings (domain-head clusters k=8 + transductive MMD 0.25): 0.331, worse than either alone. Domain-head clusters k=8 plus LAME (k=5 or 10, lambda 0.1): full 0.366 and 0.369, A 0.362 and 0.359, B 0.371 and 0.380. This is the highest full-test score, but it was assembled from the best of about 30 rows, so it is optimistic.
- ATC and seed agreement do not predict the A score across rows (Spearman values above; both near zero). ATC rises with transductive smoothing even when accuracy falls, so it is not a usable selection signal here.
- Protocol pick on A: REF+lame10@0.1 (A 0.3640), whose B score is 0.3432 (bootstrap 95% interval 0.3188 to 0.3671), below REF's B of 0.3538. Swap (pick on B): s2_dom_dk8+lame10@0.1, A 0.3589. The A-pick interval contains 0.362.
- Not done: attention pooling. The full Perch feature map is not cached, only max-pool and mean-over-time/max-over-frequency pools, so a learned pooling layer would need another embedding pass.

Honest reading: nothing in round 7 reliably beats REF. Differences of about 0.01 are inside seed noise and the bootstrap interval half-width of about 0.025. No honest claim of beating 0.362 on dev-test.

## Round 8 (device-response augmentation before Perch, exploratory)

Goal: make Perch features robust to unseen recording devices by augmenting training waveforms before extraction. Same A/B protocol as round 7 (choose on A, report B; test clips never augmented).

Extraction (`embed_aug.py`, resumable in 1000-clip shards under `data/perch_aug/`, not in git, 17 GB):
- Subset: all 1308 non-D5 training clips plus 30000 D5 clips (species-balanced where possible; species 6, 8, 9 exist only outside D5). 31308 clips.
- Views per clip, applied to the 32 kHz waveform before tiling: clean; two random-EQ copies (6-10 bands, +-6 to 12 dB, PCHIP over log frequency, optional low/high shelves, level kept at clip RMS); one background-whitened view (STFT divided by a 1.5 kHz median-filtered RMS spectrum). Whitened views and full spatial maps (16x4x1536, float16) were also extracted for all validation and test clips.
- No microphone impulse responses (no public IR set fetched); EQ and shelves stand in.
- Check: the new clean max-pool equals the stored `pool_max` exactly (max abs diff 0.0). Augmented views sit at cosine 0.96 (EQ) and 0.90 (whitened) to the clean vector.
- Speed: 240k Perch forwards in about 50 minutes. The first version padded every call to a batch of 32 and was about 30 times slower; fixed by batching across clips.
- Not extracted: the full spatial map for all 213k training clips (about 42 GB, 30 more minutes). Attention pooling was therefore not tried: with only the 31k-clip subset cached it would train without the MMD-aligned REF data and would not be a fair comparison.

Training: REF recipe, CORAL 0.5 member only (MMD 1.0, width 512, max-pool), 3 seeds; clean training rows plus augmented rows. Reference without augmentation: A 0.3526, B 0.3497, full 0.3512 (`ref_coral`).

| Row | Unseen A | Unseen B | Full | Seen | Rec gambiae | Rec arabiensis |
|---|---|---|---|---|---|---|
| clean + EQ, augmented rows in MMD/CORAL | 0.2142 | 0.1979 | 0.2061 | 0.7269 | 0.060 | 0.026 |
| clean + EQ, augmented rows cross-entropy only | 0.2522 | 0.2710 | 0.2616 | 0.8186 | 0.013 | 0.019 |
| clean + whitened, cross-entropy only | 0.2980 | 0.3170 | 0.3075 | 0.8228 | 0.020 | 0.029 |
| clean + EQ + whitened, cross-entropy only | 0.2433 | 0.2551 | 0.2492 | 0.8204 | 0.006 | 0.012 |
| clean + whitened rows, whitened test and validation view | 0.2892 | 0.3069 | 0.2981 | 0.8205 | 0.024 | 0.025 |

Findings:
- Every augmented variant is below the unaugmented CORAL member (0.351). Augmentation did not help; EQ hurt most.
- With augmented rows inside MMD/CORAL the model stopped predicting An. dirus, minimus and stephensi (species 6, 8, 9) and seen BA fell to 0.727. Cause: these species have only about 1000 non-D5 training clips, so batches rarely hold the 4 clips per domain that MMD needs; tripling them with augmented copies switched MMD/CORAL on for tiny, noisy groups. Excluding augmented rows from MMD/CORAL (`--aug_ce_only`) restored seen BA (0.819) and the rare species.
- Even then, unseen BA stayed 0.25 to 0.31. Aegypti unseen recall fell from 0.81 (REF CORAL) to 0.22 with EQ. The background-whitened view helped aegypti-like cases least harm among the views but did not beat clean.
- Selection under the round 7 protocol is unchanged: A-picked REF+lame10@0.1 (A 0.3640, B 0.3432, bootstrap 95% [0.3188, 0.3671]). The round 8 rows would not be picked.
- Only the CORAL member was trained for the EQ-only and whitened-only variants; the 60-epoch and width-1024 members, and the 9-model pooled variants in `run_r8.sh`, were not run after the diagnosis above.

What remains: nothing blocks resuming. Extraction is complete and cached. Ideas not tried: milder EQ (the +-12 dB plus shelves used here may be too strong), augmenting only D5 rows, EQ applied to clips at test time as a view ensemble, and attention pooling after a full-training-set spatial cache.

## Round 9 (test-time views, D5-only augmentation, second model: Bird-MAE-Large; exploratory)

Protocol as round 7: choose on half A of the test clips, report half B once with a 95% bootstrap interval. All numbers are unseen-domain balanced accuracy (BA) unless stated. Every pick below is best-of-N over the candidates named, so it is exploratory.

### Official target, checked this round
The official results page (https://biodcase.github.io/challenge2026/task5-results, read through a sub-agent) lists the first-place team, Shestakov_JKU, at **0.313** unseen BA, seen BA 0.651, domain-shift gap (DSG) 0.338, on the challenge evaluation set; the baseline is 0.172. Their system is described there as a softmax-mean seed ensemble on Perch 2.0 (1536-d) and Bird-MAE-Large (1024-d) embeddings plus a "unanimous-3 agreement gate (foreground-harmonic voter)". The 2-voter variant is another submission. The page does not say what the gate outputs when voters disagree, and the report PDF text could not be read. A figure of 0.362 for the winner was not found anywhere; it is unverified. Our numbers are on the development test split, not the evaluation set, so they are not directly comparable with 0.313.

### Quick checks on the cached views
Test-time views, no retraining (the three REF members re-run with `--also_view wh`; stored REF reproduced to 1.8e-7):

| Variant | A | B | Full | Seen |
|---|---|---|---|---|
| REF, clean test view | 0.3571 | 0.3538 | 0.3555 | 0.8247 |
| whitened test view only | 0.3513 | 0.3422 | 0.3467 | 0.5693 |
| clean 0.75 + whitened 0.25 | 0.3603 | 0.3396 | 0.3500 | 0.8304 |
| clean 0.50 + whitened 0.50 (called REFview) | 0.3606 | 0.3505 | 0.3556 | 0.7685 |
| clean 0.25 + whitened 0.75 | 0.3534 | 0.3509 | 0.3521 | 0.6060 |

A-pick: REFview, B 0.3505 [0.3254, 0.3739]. The A gain over REF is 0.0035 and B is 0.003 lower, with seen BA down 0.056. No real gain. The probe was trained on clean clips, so the whitened view alone costs seen BA heavily.

Augmentation from D5 rows only (CORAL member, cross-entropy only, 3 seeds; reference without augmentation A 0.3526, B 0.3497):

| Augmented D5 copies | A | B | Full | Seen |
|---|---|---|---|---|
| EQ x2 | 0.3021 | 0.3048 | 0.3034 | 0.8230 |
| whitened | 0.3190 | 0.3398 | 0.3294 | 0.8233 |
| EQ x2 + whitened | 0.2592 | 0.2658 | 0.2625 | 0.8209 |

Leaving the rare non-D5 species out of the augmentation keeps seen BA at 0.82 but unseen BA is still below the unaugmented member. Augmentation does not help.

### Second model: Bird-MAE-Large
- Weights: `DBD-research-group/Bird-MAE-Large` on Hugging Face, `model.safetensors`, 1,211,391,512 bytes, no login, not gated, no licence tag found. Only the weights were downloaded (not committed; fetch from `https://huggingface.co/DBD-research-group/Bird-MAE-Large/resolve/main/model.safetensors` into `models/birdmae/`). The repo's own Python was never run: `embed_birdmae.py` has its own ViT-L loader.
- Loader check (`check_birdmae.py`): strict state-dict load passes (302.8M parameters); outputs finite; fp16 autocast vs fp32 cosine 0.9999999; leave-one-out 1-NN species accuracy 0.622 on 360 clips (chance 0.111). Input: 32 kHz, 5 s tiled windows as for Perch, Kaldi fbank (128 mel, 10 ms shift), normalised with mean -7.2 and std 4.43 x 2; embedding = layer-normalised mean of the 256 patch tokens; windows averaged per clip. The fbank is padded with the clip minimum, not the batch minimum the reference class uses, which only differs for multi-clip batches.
- Extraction: 31,308 training-subset clips, 27,217 test, 30,516 validation = 89,041 clips in 1000-clip shards (`data/birdmae/`, resumable), about 38 minutes at ~40 clips/s while the GPU was shared. `torchaudio==2.8.0` (no deps) and `safetensors` were installed in the venv.
- Probe: the REF recipe (`r9_bird.py`, `train2` from `r7_train.py`), trained on the 31,308-clip subset only, 3 seeds.

| Bird-MAE probe | A | B | Full | Seen | gambiae rec. | arabiensis rec. |
|---|---|---|---|---|---|---|
| MMD 1.0 + CORAL 0.5, 30 epochs | 0.1965 | 0.1962 | 0.1964 | 0.7345 | 0.137 | 0.030 |
| MMD 1.0 + CORAL 0.5, 100 epochs | 0.2082 | 0.2069 | 0.2075 | 0.7498 | 0.156 | 0.016 |
| MMD 1.0, 100 epochs | 0.2094 | 0.2081 | 0.2088 | 0.7497 | 0.154 | 0.016 |
| cross-entropy only, 100 epochs | 0.1926 | 0.1972 | 0.1949 | 0.8370 | 0.000 | 0.000 |
| MMD + CORAL, width 1024, 100 epochs | 0.2085 | 0.2138 | 0.2111 | 0.7564 | 0.200 | 0.024 |
| mean of the three 100-epoch MMD runs (BMens) | 0.2083 | 0.2116 | 0.2100 | 0.7535 | 0.176 | 0.018 |

Bird-MAE alone is far below Perch (0.21 against 0.355 unseen, 0.75 against 0.82 seen), so the 31k subset and a single mean-pooled vector are weak here. MMD matters: cross-entropy only never predicts An. gambiae or arabiensis. Its gambiae recall (0.15 to 0.20) is much higher than Perch's 0.03.

### Combination with Perch (`r9_combine.py`, 112 candidates)
Rules: weighted probability average, weighted geometric mean, and agreement gates (agree: shared label; disagree: Bird-MAE, the more confident model with Bird-MAE confidence scaled, the weighted average, or a joint-confidence threshold). A gate that falls back to Perch on disagreement is Perch alone by construction.

| Candidate | A | B | Full | Seen | gambiae rec. | arabiensis rec. |
|---|---|---|---|---|---|---|
| Perch REF alone | 0.3571 | 0.3538 | 0.3555 | 0.8247 | 0.029 | 0.056 |
| REF + BMens, average, Perch weight 0.7 | 0.3644 | 0.3543 | 0.3594 | 0.8262 | 0.031 | 0.049 |
| REF + BMens, average 0.5 (best A for plain REF) | 0.3648 | 0.3392 | 0.3520 | 0.8291 | 0.038 | 0.035 |
| **A-picked: REFview + BMens, geometric mean 0.7** | **0.3707** | **0.3572** | 0.3640 | 0.7999 | 0.024 | 0.039 |
| B-picked (swap): REFview + bm_mmd_ep100, gate "more confident, Bird scaled 0.75" | 0.3671 | 0.3608 | 0.3640 | 0.7696 | 0.021 | 0.038 |

- A-picked result: B **0.3572**, 95% bootstrap [0.3360, 0.3775]. REF alone is B 0.3538. The difference (+0.003) is far inside the interval. **No A-picked result exceeds 0.362 on B.** The swap pick gets A 0.3671 [0.3424, 0.3911] when reported on A; its B number is the pick score, so it is optimistic.
- A and B differ by up to 0.015 for the same candidate (average 0.5: A 0.3648, B 0.3392), so single-half differences below about 0.01 are noise. Combining helps only a little and not reliably.
- Gates behave like averages: they only matter when the two models disagree, and the Bird-MAE model is much weaker. The Bird-MAE gambiae signal does not survive combining; both Anopheles recalls stay at 0.02 to 0.06.
- Not done: the winner's third voter (a hand-built foreground-harmonic classifier) and Bird-MAE fine-tuning or seed ensembles on the full 213k training set. The 3-voter option exists in `r9_combine.py` (`--third`) but was not run.
- After this round `r7_report.py` over 48 rows gives Spearman(ATC, A) 0.357 (p 0.013) and Spearman(agreement, A) -0.058; the all-rows A-pick there is unchanged (REF+lame10@0.1), since the round 9 combination rows live in `results_r9.json`, not in `results_r7.jsonl`.

Files: `embed_birdmae.py`, `check_birdmae.py`, `r9_bird.py`, `r9_combine.py`, `r9_views.py`, `run_r9.sh`, `results_r9.json`, `results_r9_views.json`; `r7_train.py` gained `--aug_d5only` and `--also_view`.

### Round 9b: the winner's gate rule, harmonic voter, concatenated probe

Source: the first-place team's public code (github.com/aptemvs/Cross-Domain-Mosquito-Species-Classification), read only through a sub-agent, nothing run; their report PDF was unreadable, and the files for how checkpoints were produced were not read.
- Gate (`models/stacking.py` unanimous_gate): base = Perch probe softmax. Voters (their "arms"): harmonic (102-d, small MLP), Bird-MAE (1024-d), background-whitened (257-d). `fire` = all voters share the argmax AND the smallest of the voters' top probabilities is above tau (default 0.3). Where fired, the output is the mean of the voters' softmax vectors (the base is not in the mean); everywhere else it is the unchanged Perch base. Test time is plain eval with no TTA; tau and the seed set are not justified in the files read. Their README reports base Perch 0.318 and gate 0.362 on the development test (not re-run here).
- Harmonic feature (`analysis/extract_harmonic_fg_full.py`): 16 kHz mono, 1 s, peak-normalised; STFT 512/128; mean log-spectrum over the loudest 50% of frames; cepstrum liftered to quefrencies 13..105 (93 values); YIN f0 150-1200 Hz (median, std, voiced fraction); six harmonic amplitudes of the whitened spectrum at k*f0 -> 102-d. The files do not show whether their deployed voter used this foreground variant or the whole-clip one.
- Our version: `embed_harm.py` re-implements this from that description (89,041 clips, 0.13 s/clip on 8 processes, no zero rows). Our "bgwhiten 257-d" voter is unknown to us; the stand-in is the Perch REF members applied to the whitened test view (`perchWH`), which is a different thing.

Probes (REF recipe, 3 seeds, train subset only unless noted):

| Probe | A | B | Full | Seen |
|---|---|---|---|---|
| harmonic 102-d, CE only, 60 ep, width 256 | 0.1714 | 0.2124 | 0.1918 | 0.7612 |
| harmonic 102-d, MMD + CORAL | 0.1395 | 0.1371 | 0.1383 | 0.6945 |
| Perch max-pool + Bird-MAE concat, MMD + CORAL, 100 ep | 0.2637 | 0.2631 | 0.2634 | 0.8673 |

The concatenated probe on the 31k subset is far below Perch REF (trained on 213k), so the subset size, not the feature set, is the limit. `cat_mmd_ep100` also ran; see `results_r7.jsonl`.

Gate rule on our probes (`r9_gate.py`, 170 candidates = base x voter set x tau x fire mode; REF as base unless stated). Their default tau 0.3 with the mean-of-voters rule:

| Voters | Fired | A | B | Full | Seen |
|---|---|---|---|---|---|
| harmonic + Bird-MAE | 63% | 0.3499 | 0.3546 | 0.3522 | 0.8265 |
| harmonic + Bird-MAE + Perch-whitened | 41% | 0.3604 | 0.3603 | 0.3604 | 0.8261 |
| Bird-MAE + Perch-whitened | 49% | 0.3623 | 0.3640 | 0.3632 | 0.8150 |

- **A-picked: base REF, voters Bird-MAE + Perch-whitened view, tau 0.0, mean-of-voters: A 0.3634, B 0.3636, 95% bootstrap [0.3366, 0.3875]; seen 0.8126; gambiae recall 0.028, arabiensis 0.050.** Perch REF alone is B 0.3538. This is the first A-picked B above 0.362, by 0.002, and the interval spans 0.337 to 0.387, so it is not a reliable win; it is best-of-170 and half of the voters' strength comes from a second Perch model, not from Bird-MAE or the harmonic feature.
- The harmonic voter does not help on our features: sets containing it are no better than without it. Anopheles recalls do not move (0.03 and 0.05).
- Swap (pick on B, report A): the same voters with the mean+base mode, A 0.3617 [0.3387, 0.3854].

Step 4 (extend Bird-MAE to the rest of the training set): extraction of the remaining 182,339 clips started at ~76 clips/s (`embed_birdmae.py --splits train_rest`, resumable, `data/birdmae/train_rest/`).

Files added: `embed_harm.py`, `r9_gate.py`, `results_r9_gate.json`; `r9_bird.py` gained `--harm` and `--concat`.

### Round 9c: Bird-MAE on the whole training set (step 4)

Extraction of the remaining 182,339 training clips finished (`embed_birdmae.py --splits train_rest`, ~72 clips/s, about 42 minutes; shards in `data/birdmae/train_rest/`). Probes now see the same 213k clips as Perch REF (`r9_bird.py --full`, 3 seeds, MMD 1.0):

| Probe | A | B | Full | Seen | gambiae rec. | arabiensis rec. |
|---|---|---|---|---|---|---|
| Bird-MAE, CORAL 0.5, 30 ep | 0.2645 | 0.2549 | 0.2597 | 0.8273 | 0.000 | 0.004 |
| Bird-MAE, CORAL 0.5, 60 ep | 0.2752 | 0.2777 | 0.2764 | 0.8413 | 0.001 | 0.002 |
| Bird-MAE, CORAL 0.5, width 1024 | 0.2668 | 0.2637 | 0.2652 | 0.8298 | 0.000 | 0.002 |
| Bird-MAE, MMD only | 0.2640 | 0.2540 | 0.2590 | 0.8251 | 0.000 | 0.004 |
| Perch max-pool + Bird-MAE concat, CORAL 0.5, 30 ep | 0.3147 | 0.3364 | 0.3255 | 0.9036 | 0.010 | 0.021 |
| concat, width 1024 | see `results_r7.jsonl` (`catF_coral_w1024`) | | | | | |

- More data lifts Bird-MAE alone from 0.21 to 0.27 unseen and 0.75 to 0.84 seen, but the Anopheles recalls fall to about zero: the subset-trained probe's gambiae recall (0.15 to 0.20) came from its weakness, not signal. The concatenated probe has the highest seen BA we have (0.90) and 0.33 unseen, still below Perch REF (0.355).
- Gate rule re-run with BMFens (mean of the three CORAL probes), CATFens (the two concat probes) and the earlier voters: 338 candidates. **The A-pick is unchanged**: REF base, Bird-MAE (subset) + Perch-whitened voters, tau 0.0: A 0.3634, B 0.3636 [0.3366, 0.3875]. Sets with the full-set voters score A 0.325 to 0.356, so the stronger Bird-MAE does not help the gate.
- Probability average / geometric mean / gates over 167 candidates (`results_r9_full.json`): A-pick unchanged: REFview + BMens, geometric mean 0.7: A 0.3707, B 0.3572 [0.3360, 0.3775].

Summary of the best A-picked B so far (all exploratory, best-of-N, intervals about +-0.025): Perch REF alone 0.3538; Perch + Bird-MAE average/geometric rules 0.3572; the winner's unanimous gate with Bird-MAE + Perch-whitened voters 0.3636. The gate figure is the only one above 0.362 and its interval contains REF alone. Anopheles gambiae and arabiensis recall stay at 0.03 and 0.05, which is where the remaining headroom is.

Files: `run_r9f.sh`, `results_r9_full.json`; `r9_bird.py` gained `--full`.

## Round 10 (gambiae / arabiensis)

Diagnosis (`r10_diag.py`, unseen clips = domain D1 for both species; training D1 has only 634 clips from 6 other species, none of gambiae, arabiensis or quinquefasciatus):
- Current gate pick, true gambiae: 67% predicted *Ae. aegypti*, 8% stephensi, 6% minimus; true arabiensis: 45% aegypti, 17% quinquefasciatus, 14% pipiens. The two are barely confused with each other; they are absorbed by D1-training species.
- Recall on unseen D1: Perch REF 0.029/0.056 (gambiae/arabiensis), subset Bird-MAE 0.176/0.018, full-set Bird-MAE 0.000/0.002, concat 0.017/0.019. Any of the five models right: 0.21 / 0.08. Full-set Bird-MAE and concat add essentially nothing over REF for these two.
- Most predictions of gambiae (3,561) are true gambiae clips from D5 (seen); only 39 are unseen.

Fixes (`r10_prior.py`; domain classifiers use training clips only, the test domain id is used only to report their accuracy):
- Domain-conditional prior correction: logit_s -= tau * sum_d q(d|x) [log pi(s|d) - log pi(s)] with pi the training species frequencies per domain and q a domain classifier. Domain classifiers: LR C 0.05 / 0.5, kNN10, MLP256 (D1 recall 0.64 / 0.65 / 0.66 / 0.75).
- Per-class bias: nine log-biases fit by coordinate search on the labelled unseen clips of one half, reported on the other half. This uses labelled target-domain clips, so it is a calibration upper bound and not an unseen-site result.

| Family | Pick on | Picked candidate | A | B | Full | Seen | gambiae | arabiensis | 95% CI on reported half |
|---|---|---|---|---|---|---|---|---|---|
| reference | - | Perch REF | 0.3571 | 0.3538 | 0.3555 | 0.8247 | 0.029 | 0.056 | - |
| label-free | A (270 cand.) | REFview + prior (MLP domain clf), tau 0.3 | 0.4050 | **0.3949** | 0.4000 | 0.7485 | 0.062 | 0.108 | B [0.3715, 0.4182] |
| label-free | B | REFview + prior (MLP), tau 0.2 | 0.4038 | 0.3990 | 0.4014 | 0.7643 | 0.040 | 0.088 | A [0.3818, 0.4247] |
| bias fit on labelled half | A (286 cand.) | REF + prior (MLP) 0.5 + biases fit on A | 0.4574 | 0.4312 | 0.4443 | 0.8101 | 0.111 | 0.295 | B [0.3996, 0.4605] |
| bias fit on labelled half | B | REF + prior (MLP) 0.5 + biases fit on B | 0.4497 | 0.4600 | 0.4548 | 0.8171 | 0.115 | 0.114 | A [0.4202, 0.4752] |

Cross-fit (pick on A report B, pick on B report A, mean): label-free **0.3994**, bias-fit 0.4404. Candidates searched: 270 label-free, 286 including the bias fits.

### Round 10 continued: weighted losses, specialist, gate voters, final label-free selection

Class-weighted / domain-cell-weighted / focal training (REF CORAL member, 3 seeds, `--reweight`, `--focal`; reference 0.3526 / 0.3497 on A / B):

| Variant | A | B | Full | Seen | gambiae | arabiensis |
|---|---|---|---|---|---|---|
| class weights 1/n | 0.2897 | 0.3039 | 0.2968 | 0.8376 | 0.004 | 0.039 |
| domain-cell weights pi(s)/pi(s given d) (cap 20 or 100, identical) | 0.2699 | 0.2598 | 0.2649 | 0.8170 | 0.028 | 0.093 |
| focal gamma 2 | 0.2881 | 0.2718 | 0.2799 | 0.7929 | 0.043 | 0.077 |
| cell weights + focal 2 | 0.2357 | 0.2353 | 0.2355 | 0.7805 | 0.060 | 0.071 |
| full-set Bird-MAE, class weights | 0.1868 | 0.1946 | 0.1907 | 0.8529 | 0.000 | 0.011 |
| full-set Bird-MAE, cell weights | 0.2212 | 0.1999 | 0.2106 | 0.8264 | 0.000 | 0.003 |
| full-set Bird-MAE, focal 2 | 0.2288 | 0.1852 | 0.2071 | 0.7725 | 0.011 | 0.051 |

All lower than the unweighted probes. They raise the Anopheles recalls a little (up to 0.06 and 0.09) but lose more elsewhere. Averaged with REF they only help after the prior correction (REF + class-weighted member + prior, MLP, tau 0.3: B 0.3912, seen 0.833, gambiae 0.068, arabiensis 0.143).

Specialist (`r10_spec.py`; probe on Perch + full-set Bird-MAE concat, trained only on aegypti, quinquefasciatus, gambiae, arabiensis, pipiens; alone A 0.2294 / B 0.2286, which is capped because it cannot name the other four species): replacing or averaging it with the base where the base picks one of those five lowers B (about 0.367 to 0.369 against 0.395 without it) and cuts both Anopheles recalls to 0.02-0.03. The specialist inherits the same D5-trained shortcut. Not useful.

Gate voters (their rule, now with the full-set Bird-MAE and concat probes), with and without the prior correction (best correction row by A for each base):

| Base / voters | Uncorrected A / B | Seen | With prior: A | B | Seen | gambiae | arabiensis |
|---|---|---|---|---|---|---|---|
| gate[Bird-MAE 31k, Perch-whitened] | 0.3634 / 0.3636 | 0.813 | 0.3896 | 0.3849 | 0.809 | 0.065 | 0.104 |
| gate[Bird-MAE 31k, concat, whitened] | 0.3602 / 0.3621 | 0.841 | 0.3936 | 0.3899 | 0.841 | 0.061 | 0.109 |
| gate[Bird-MAE full, whitened] | 0.3569 / 0.3574 | 0.836 | 0.3894 | 0.3677 | 0.835 | 0.044 | 0.087 |
| gate[concat full, whitened] | 0.3525 / 0.3529 | 0.850 | 0.3978 | 0.3830 | 0.847 | 0.059 | 0.109 |
| gate[Bird-MAE full, concat full, whitened] | 0.3525 / 0.3533 | 0.843 | 0.3897 | 0.3745 | 0.842 | 0.060 | 0.104 |
| REF alone | 0.3571 / 0.3538 | 0.825 | 0.3890 | 0.3791 | 0.825 | 0.062 | 0.117 |

The full-set voters do not beat the subset Bird-MAE voter, and the correction does most of the work (+0.025 to +0.04 on every base).

Domain classifiers: an oversampled 5-seed MLP ensemble did not beat the single MLP (D1 recall 0.75 against 0.75; the missed D1 clips look like D5), so the single MLP stays.

**Final label-free selection (`r10_final.py`, 370 candidates = 10 bases x 2 domain classifiers x 6 taus x {none, specialist replace, specialist average}, plus the 10 uncorrected bases):**
- Picked on A: REFview (clean + whitened views of the REF members) + domain-prior correction (MLP domain classifier, tau 0.3): A 0.4050, **B 0.3949**, 95% bootstrap on B [0.3715, 0.4182]; seen 0.7485; gambiae recall 0.062, arabiensis recall 0.108.
- Picked on B: the same family at tau 0.2: B 0.3990, reported on A 0.4038 [0.3818, 0.4247].
- Cross-fit mean (pick on A report B, pick on B report A): **0.3994**. Perch REF alone is 0.3538 on B, so the gain is about +0.04 and the lower bootstrap bound (0.37) is above REF's B. It costs seen BA (0.7485 against 0.8247 for REF); the same correction on the REF base alone gives B 0.3791 with seen unchanged at 0.825, and the class-weight-averaged base gives 0.3912 at seen 0.833, so the seen cost is not forced.
- The correction uses only training-set statistics (species counts per domain) and a domain classifier trained on training clips; it does not use test labels or test domain ids. The per-class bias fit on a labelled half (0.43 to 0.46 on B) does use labels of the unseen test clips and is a calibration upper bound, not a deployable result.
- Caveats: still best-of-N on half-A pick; halves are not grouped by recording; the domain classifier's D1 recall on the test set (0.75) was looked at when choosing which classifiers to include; gambiae and arabiensis recall are still only 0.06 and 0.11, so most of the gain is on the other species. The bias-fit oracle (gambiae 0.47, arabiensis 0.58 in the first run) shows the signal is present in the probabilities and mis-scaled by domain.

Files: `r10_diag.py`, `r10_prior.py`, `r10_spec.py`, `r10_final.py`, `run_r10b.sh`, `run_r10b2.sh`, `results_r10_prior.json`, `results_r10_final.json`; `r7_train.py` gained `--reweight --wcap --focal`, `r9_bird.py` gained `--reweight --focal`.

## Round 11 (gambiae / arabiensis, label-free; checkpoint)

Everything here is label-free: the domain classifier, species-per-domain counts and class priors come from training clips; test features are used transductively where stated; test labels only score. Halves A/B as before.

Idea checks:
1. Genus first: no. With the round 10 pick, only 14% of unseen gambiae and 14% of arabiensis clips are even predicted as Anopheles (REF: 19% and 25%); the mean Anopheles probability mass on them is 0.24 against 0.15 on D1 quinquefasciatus. The failure is at the genus level, so a genus head cannot fix a within-genus split.
2. Wingbeat f0 per domain: no. YIN f0 medians on test clips: gambiae 162 Hz in D1 against 797 Hz in D5; arabiensis 291 against 723 Hz; the D1 values sit near the 150 Hz search floor, so the estimate is dominated by low-frequency noise, and no per-domain scalar normalisation aligns D1 with D5.
3. Capped EM on class priors inside the D1-like test group (`r11.py`; group = 2,886 test clips the domain classifier calls D1, 87% truly D1; transductive; shift capped at |log ratio| 0.5 to 2.0): A-pick REFview + prior 0.3 + EM (cap 0.5, 3 iterations) A 0.4065, B 0.4012 [0.3790, 0.4229], cross-fit 0.3999, 60 candidates; against 0.3994 cross-fit without EM. No real gain.
4. Sinkhorn matching of the D1-like clips to per-domain z-scored training class centroids (`r11.py`): hurts (best B 0.379 against 0.395 without it).
5. Feature-space domain translation (`--dshift`, estimated D1-minus-D5 mean shift from the species present in both domains, added to D5 gambiae / arabiensis / quinquefasciatus rows labelled D1): first variant A 0.2974 / B 0.3068 (unaugmented member 0.3526 / 0.3497); other variants below.

Uniform-target prior correction (`r11b.py`): the round 10 correction restores the global training prior in D1-like clips; here the target prior is uniform over the nine species instead, with the shift capped, adj = log p + tau * q(d|x) . clip(log(1/9) - log pi(s|d), -cap, cap). The assumption is that an unseen site has no known species mix (the rule is derived from training counts only, but it implies boosting species that are rare in the detected domain; it also boosts dirus, minimus and stephensi in D5-like clips, since they have no D5 training clips). 116 candidates = 4 bases x 4 caps x 7 taus plus the bases.

| Selection | A | B | Full | Seen | gambiae | arabiensis | aegypti (D3) | CI on reported half |
|---|---|---|---|---|---|---|---|---|
| Perch REF | 0.3571 | 0.3538 | 0.3555 | 0.8247 | 0.029 | 0.056 | 0.83 | - |
| round 10 pick (REFview + prior 0.3) | 0.4050 | 0.3949 | 0.4000 | 0.7485 | 0.062 | 0.108 | 0.85 | B [0.3715, 0.4182] |
| any seen BA: pick on A: REFview + uniform cap 2, tau 1.0 | 0.4572 | **0.4237** | 0.4405 | 0.6242 | 0.097 | 0.197 | 0.63 | B [0.3937, 0.4529] |
| any seen BA: pick on B: REFview + uniform cap 2, tau 0.75 | 0.4499 | 0.4288 | 0.4394 | 0.6565 | 0.071 | 0.165 | 0.71 | A [0.4257, 0.4746] |
| seen >= 0.80: pick on A: gate[Bird-MAE, concat, whitened] + uniform cap 2, tau 0.75 | 0.4455 | **0.4170** | 0.4313 | 0.8469 | 0.086 | 0.182 | 0.70 | B [0.3873, 0.4439] |
| seen >= 0.80: pick on B: same gate, tau 1.0 | 0.4357 | 0.4205 | 0.4281 | 0.8395 | 0.117 | 0.223 | 0.62 | A [0.4058, 0.4640] |

Cross-fit mean (pick on A report B, pick on B report A): any seen BA **0.4368**, seen >= 0.80 **0.4263**; 116 candidates (63 satisfy the seen >= 0.80 filter, which uses test seen-clip scores to filter, so it is itself a selection step).

Reading: boosting species rare in the detected domain lifts both Anopheles recalls (gambiae up to 0.12, arabiensis up to 0.22 at seen >= 0.80) and overall unseen BA, but costs aegypti recall (0.83 to 0.62-0.70) and, for the whitened-view base, seen BA. The seen-preserving gate base keeps seen BA at 0.84-0.85 (above REF). The picks sit at the edge of the tau grid in places and the intervals (width about 0.06) overlap the round 10 pick, so the step from 0.395 to 0.42 is suggestive, not established.

Files: `r11.py`, `r11b.py`, `run_r11.sh`, `results_r11.json`, `results_r11b.json`; `r7_train.py` gained `--dshift --dshift_species --dshift_n`.

Domain translation, all variants (REF CORAL member recipe, 3 seeds; unaugmented member A 0.3526, B 0.3497, full 0.3512):

| Variant | A | B | Full | Seen | gambiae | arabiensis |
|---|---|---|---|---|---|---|
| shift x1.0, species 3,4,5 (5000 rows each, labelled D1) | 0.2974 | 0.3068 | 0.3021 | 0.8177 | 0.027 | 0.088 |
| shift x1.0, species 4,5 | 0.2971 | 0.3051 | 0.3011 | 0.8163 | 0.010 | 0.138 |
| shift x0.5, species 3,4,5 | 0.2978 | 0.3057 | 0.3017 | 0.8189 | 0.029 | 0.070 |
| shift x1.5, species 3,4,5 | see `results_r7.jsonl` (`ds_345_15`) | | | | | |

All about 0.30, below the unaugmented member: the mean D1-minus-D5 shift estimated from three shared species does not look like the real gambiae / arabiensis D1 shift, and the extra D1-labelled rows enter MMD/CORAL. Not useful.

Status at the 10:10 UTC checkpoint: the best A-picked B is 0.4170 (seen BA kept at 0.847; cross-fit 0.4263) or 0.4237 without a seen-BA floor (seen 0.624; cross-fit 0.4368). Both come from the uniform-target prior correction; gambiae and arabiensis recall are 0.09 and 0.18 at best with the seen floor. Not tried: using the held-out-domain structure of the benchmark (each species has one unseen domain) as a prior, which would be a protocol-aware oracle and not a deployable rule.

## Leakage audit (2026-12-18)

Code read: `protocol.py`, `probe.py`, `r7_train.py`, `r10_prior.py`, `r10_final.py`, `r11.py`, `r11b.py`. Nothing was run; the data and `outputs_r7/` were not available. Findings come from the code and these notes.

**Verdict:** no test label is used to train a model or inside a candidate, but the A/B protocol controls much less than rounds 7 to 11 imply. Treat REF (0.3555) and the domain-prior corrections (0.395 to 0.437) as in-sample tuning scores, not estimates for a new recording site.

Serious:
1. **Half B is not held out.** B is reported every round and each round's design follows from the previous one. Round 9's A-pick (the gate) becomes a base in rounds 10 and 11, and the swap picks (pick on B, report A) put B's labels into selection. Treat A+B as one tuning set.
2. **Both halves come from the same sites, probably the same recordings.** There is no recording id and the split is stratified by species x domain (stated in `protocol.py`). A-to-B agreement shows consistency within D1, not transfer to another site. Bootstrap intervals resample clips, so they are too narrow; the effective sample size is closer to the number of recordings.
3. **The correction was designed from test labels.** `r10_diag.py` read unseen-clip confusions off test labels (gambiae 67% predicted aegypti), and the correction targets exactly that. The genus, f0, EM, OT and domain-shift ideas were also judged on test labels. No A/B split protects against this.
4. **The prior correction uses how the benchmark was built.** A species absent from a domain in training is, by construction, that species' unseen test cell, so boosting "species rare in the detected domain" boosts the held-out cells. Round 11b (uniform target prior) leans on this more than the round 10 rule. On a real new site the signal may not exist.
5. **REF was picked on the full test set before A/B existed.** Rounds 4 to 6 chose max-pool, MMD 1.0, width 512, CORAL and 60 epochs on full-test unseen BA (about 30 configs). Round 7 re-scored REF, but both halves were already inside that selection. Likely a small bias (the MMD sweep is a plateau from 0.75 to 1.25), not zero.

Moderate:
6. `domq_test_mlp.npy` and `domq_test_knn.npy` are only loaded; no script in the repo creates them, so "trained on training clips only" cannot be verified. Classifiers were also chosen after looking at D1 recall on test.
7. Candidate counts are large and selection repeats (270, 370, 338, 116 across rounds; tau and cap picks sit at grid edges in places).
8. The `seen >= 0.80` filter in round 11b uses test seen-clip scores, so it is itself a selection step.
9. `r7_train.py` with `--std domain` uses validation domain ids at inference. Affects only rows already ruled out.

Clean: no training on validation or test; fixed epochs with no early stopping on test; transductive rows are flagged and label-free; the train/validation/test split is the official one; `--dshift` uses training clips only.

Recommended next steps:
- Add the script that makes the domain classifiers and re-run it from scratch.
- Check the correction on training sites: leave out D2, D3 or D4, retrain the domain classifier, apply the rule, and confirm it helps without retuning.
- Fix one tau and one cap now, then score once on the BioDCASE evaluation set (Zenodo record 20478577).
- Report 0.355, 0.395 and 0.437 as exploratory tuning-set scores, with caveats 1 to 4.

## Round 12 (making the round 11 gain firm; label-free)

### Item 2: split luck (`r12_splits.py`)
20 random A/B splits stratified by species x seen/unseen; per split the cross-fit is the mean of (pick on A, score B) and (pick on B, score A). Round 10 family = 130 candidates (10 bases, none or prior correction with two domain classifiers and six taus); round 11 family = round 10 plus 112 uniform-target corrections = 242 candidates; 173 of them have seen BA >= 0.80.

| Rule | Cross-fit mean | SD over splits | Min | Max |
|---|---|---|---|---|
| Perch REF (no pick) | 0.3555 | 0 | 0.3554 | 0.3556 |
| round 10 rule | 0.3939 | 0.0049 | 0.3829 | 0.4000 |
| round 11 rule | 0.4330 | 0.0054 | 0.4237 | 0.4405 |
| round 11 rule, seen >= 0.80 | 0.4258 | 0.0031 | 0.4210 | 0.4312 |

Round 11 minus round 10: mean +0.039 (SD 0.007), better in 20 of 20 splits; round 10 minus REF: +0.039, 20 of 20. The A/B split is not the source of the gain. This does not remove the best-of-N effect within a family, and the halves share recordings.

### Item 1: choose the setting without the test set (`r12_lodo.py`, `r12_lodo2.py`, `r12_test.py`)
The prescribed leave-one-domain-out would hide a domain from the domain classifier, which is not the test situation (D1 is known; certain species are missing from it). Instead species x domain cells are held out of training: each fold removes 3 to 4 such cells (at least 50 clips, outside D5), retrains the REF CORAL member (2 seeds), refits the MLP domain classifier and the species-per-domain counts on what remains, and scores the correction on the held-out cells (mean per-species recall). Folds F1 to F3 hold out mostly minor species (dirus, minimus, stephensi, which have no D5 data); F4 to F6 hold out D1 and D2 cells of D5-heavy species (aegypti, albopictus, pipiens), the closest analogue of gambiae, arabiensis and quinquefasciatus in D1.

| Fold | Held-out cells (species, domain) | Uncorrected BA | Best global-target (tau) | Best uniform-target |
|---|---|---|---|---|
| F1 | stephensi D1, minimus D3, pipiens D2, aegypti D1 | 0.366 | 0.372 (0.15) | 0.373 |
| F2 | minimus D1, stephensi D3, pipiens D1 | 0.583 | 0.542 (0.1) | 0.578 |
| F3 | stephensi D2, dirus D1, albopictus D1 | 0.273 | 0.262 (0.1) | 0.271 |
| F4 | aegypti D1, pipiens D1 | 0.346 | 0.377 (0.2) | 0.346 |
| F5 | albopictus D1, pipiens D2, aegypti D4 | 0.043 | 0.386 (1.0) | 0.159 |
| F6 | aegypti D1, albopictus D1, pipiens D1, pipiens D2 | 0.085 | 0.186 (2.0) | 0.161 |

Mean over all six folds: uncorrected 0.2827; best setting glob tau 0.15 = 0.2833 (no real gain), best uniform setting (cap 2, tau 0.1) 0.2816. The uniform-target correction never beats the global-target one on held-out cells, and large taus hurt the minor-species folds (F2 drops from 0.583 to 0.54). Where a D5-heavy species is missing from a known domain (F5, F6) the model fails the same way as on the test set (BA 0.04 to 0.09) and the global-target correction helps strongly (to 0.19 to 0.39), but with a large tau.

Two selection rules applied to the test set with no test-based pick (the choice of rule (ii) was made after seeing the folds, so it is not pre-declared):

| Base | Setting | A | B | Full | Seen | gambiae | arabiensis | aegypti (D3) | CI on B |
|---|---|---|---|---|---|---|---|---|---|
| REF | none | 0.3571 | 0.3538 | 0.3555 | 0.8247 | 0.029 | 0.056 | 0.83 | [0.328, 0.379] |
| REF | (i) all folds: global tau 0.15 | 0.3834 | 0.3732 | 0.3783 | 0.8246 | 0.040 | 0.097 | 0.87 | [0.346, 0.399] |
| REF | (ii) D5-heavy folds: global tau 1.0 | 0.2605 | 0.2492 | 0.2549 | 0.8199 | 0.225 | 0.119 | 0.60 | [0.226, 0.272] |
| gate[Bird-MAE, concat, whitened] | none | 0.3602 | 0.3621 | 0.3612 | 0.8412 | 0.029 | 0.054 | 0.83 | [0.336, 0.386] |
| gate[Bird-MAE, concat, whitened] | (i) global tau 0.15 | 0.3854 | 0.3834 | 0.3845 | 0.8412 | 0.039 | 0.091 | 0.87 | [0.358, 0.407] |
| gate[Bird-MAE, concat, whitened] | (ii) global tau 1.0 | 0.2334 | 0.2226 | 0.2280 | 0.3541 | 0.215 | 0.105 | 0.60 | [0.202, 0.243] |
| REFview | (i) global tau 0.15 | 0.3974 | 0.3777 | 0.3876 | 0.7663 | 0.035 | 0.077 | 0.89 | [0.355, 0.399] |

Conclusion: a test-free setting (rule (i), global-target, tau 0.15) gives a modest but consistent gain: B 0.3834 on the gate base against 0.3621 without it (+0.021, seen BA unchanged at 0.841, aegypti recall up from 0.83 to 0.87, both Anopheles recalls up to 0.04 and 0.09), and +0.019 on plain REF. Both A and B move the same way, but the intervals still overlap the uncorrected ones. The larger gains reported in rounds 10 and 11 (0.395 to 0.424 on B) use strengths picked on the test set (tau 0.3 and tau 0.75 to 1.0 with the uniform target) and are not supported by this training-only check: the D5-heavy-fold rule (tau 1.0) is far worse on the test set (B 0.22 to 0.25) because the test set contains seen clips and other species the held-out cells do not represent. So 0.3834 is the number with no test-based pick; 0.395 to 0.424 are best-of-N test picks and should be read as optimistic.

Not done: item 3 (Bird-MAE weight for the Anopheles classes inside D1-like clips) for lack of time.

Files: `r12_lodo.py`, `r12_lodo2.py`, `r12_splits.py`, `r12_test.py`, `results_r12_lodo.json`, `results_r12_lodo2.json`, `results_r12_splits.json`, `results_r12_test.json`.

## Round 12b: leakage-audit fixes (see docs/METHOD.md, sections 1, 6, 7.2, 8)
- Domain classifiers: `domain_clf.py` committed; rebuilt from scratch, reproduces the stored `domq_test_*` files (max abs difference 0 to 3e-8, identical argmax).
- Held-out training domains (D1 to D4, `r12_lodo_domain.py`): best test-free setting is the uniform-target rule, cap 3, tau 0.15 (mean held-out BA 0.3872 vs 0.3682 uncorrected); the global-target prior gives no gain. Gain comes from D4 only; D1 to D3 lose 0.006 to 0.010.
- Frozen setting scored once on the test set: gate base 0.3770 unseen BA (no correction 0.3612), block-bootstrap CI [0.333, 0.419]; seen 0.8447; gambiae 0.039, arabiensis 0.088, aegypti 0.844. Held-out-cell setting (global tau 0.15): 0.3845.
- Evaluation labels: Zenodo 20478577 has no evaluation labels (file names randomised); not downloaded.
- Recording grouping: not possible exactly; block proxy (species, domain, clip index // 100) lowers the round 11 cross-fit from 0.433 to 0.415 and widens the CI.
- 0.355, 0.395, 0.417, 0.437 are exploratory tuning-set scores.

## Round 13: training-time logit adjustment (negative)
Held-out training domains, mean BA: none 0.3682; la 0.5 0.3518; la 1.0 0.3454; with the round-12 correction on top 0.3377 / 0.3234 (vs 0.3872 without la). Not adopted, no test score computed. Per-domain standardisation not attempted. Details in docs/METHOD.md section 11.

## Round 14: site-balanced training, adversarial loss, per-site standardisation (negative)
Held-out-domain mean BA: baseline 0.368; domain-balanced weights 0.474; cell-balanced 0.477; per-predicted-domain z-score 0.378; GRL 0.3 below baseline. Frozen domain-balanced REF on the test: 0.272 (0.346 with the held-out-best correction), against 0.3555 REF and the 0.3770 headline: the weighting strengthens the domain shortcut (aegypti/albopictus/quinquefasciatus/gambiae/arabiensis unseen recall collapse, pipiens/minimus/stephensi rise). Per-predicted-domain standardisation member: 0.315 vs 0.351. Held-out-domain checks reward the wrong thing for the D5-heavy species. Details in docs/METHOD.md section 12.

## Round 15: Bird-MAE fine-tune (last 2 blocks + head), negative for the headline
Mimic-cell validation (species seen only in D5; `--mimic`) picks K=2, lr 1e-5, 2 epochs (mimic BA 0.166, val seen BA 0.583; frozen probe 0.195/0.467). Frozen test scores: FT alone 0.239 (seen 0.659; gambiae 0.089, arabiensis 0.219; with correction 0.254, 0.216, 0.366); gate with FT voter 0.3606 / 0.3768 with correction (reference gate 0.3612 / 0.3770). Details and all parameters in docs/METHOD.md section 13.

## Round 16: stronger fine-tune + probes on fine-tuned embeddings + pre-declared combinations (no gain)
Rule committed before test scoring (da32bfe, 5c465c5). Frozen by mimic cells + validation seen BA: 0.5 REF + 0.5 probe on fine-tuned embeddings. Test: 0.3444 unseen BA (0.3743 with the round-12 correction) vs REF 0.3555 (0.3709) and headline 0.3770; seen BA 0.870 vs 0.825; aegypti recall 0.55. Two final seeds only. Details in docs/METHOD.md section 14.

## Round 17: Bird-MAE fine-tune on all 213,647 training clips + Anopheles override (negative)
Rule and threshold (t = 0.49, from held-out training/validation clips) committed before test scoring (82ccd9d, 56a9014). Test: 0.3669 unseen BA against the 0.3770 headline (difference -0.0101 [-0.0147, -0.0054]); seen 0.8281 against 0.8447. The full-set fine-tune is worse at unseen sites than the 31k-subset one (corrected head 0.198 against 0.254; arabiensis 0.026 against 0.366), one seed. Headline unchanged. Details in docs/METHOD.md section 16.

## Round 18: masking test and input filtering (negative for the headline)
Masking on D5 validation clips: the headline falls from 0.852 to 0.206 six-way BA (chance 0.167) without the wingbeat band and never calls gambiae or arabiensis there, so it mostly uses the wingbeat band. Background still contains species information (read-out trained on it: 0.39 to 0.42). Noise-floor removal passed the held-out check (0.8227 against 0.7518) but failed on the test: 0.2283 against the 0.3770 headline; the fair comparison, clean REF on the same 31k clips, is 0.2436 (difference -0.0152 [-0.0327, -0.0002]). PCEN and restricted gradient reversal not run. Details in docs/METHOD.md section 17.
