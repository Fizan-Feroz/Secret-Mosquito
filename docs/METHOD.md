# Method, parameters, commands and results (BioDCASE 2026 CD-MSC, unseen-site mosquito species classification)

This file lets you rebuild every number in the repository. `NOTES.md` holds the round-by-round log; this file holds the settled recipe.
Paths are relative to the project folder (`C:\Projects\Mosquito-FIzan` on the machine that produced the results). This repository mirrors the code and result files, without data, caches or model weights.

**Read the "Leakage audit" section (8) first.** Every score above 0.36 in this repository was reached with some use of test-set labels in the choice of the method or its strength, and is labelled exploratory. The only numbers chosen without test labels are the frozen settings in section 1.

---

## 1. Headline (no test-based choice of the setting)

The setting was chosen from training data only (held-out training domains, section 7.2), frozen, then scored once on the full test set (27,217 clips; 4,202 unseen-domain clips; 23,015 seen-domain clips).

| Base | Correction | Unseen BA | Block-bootstrap 95% CI (K=100) | Seen BA | gambiae recall | arabiensis recall | aegypti (D3) recall |
|---|---|---|---|---|---|---|---|
| Perch REF | none | 0.3555 | [0.310, 0.399] | 0.8247 | 0.029 | 0.056 | 0.828 |
| gate[Bird-MAE, concat, whitened] | none | 0.3612 | [0.317, 0.404] | 0.8412 | 0.029 | 0.054 | 0.833 |
| Perch REF | uniform-target, cap 3, tau 0.15 | 0.3709 | [0.326, 0.413] | 0.8286 | 0.040 | 0.094 | 0.839 |
| **gate + uniform-target, cap 3, tau 0.15 (headline)** | frozen from held-out training domains | **0.3770** | **[0.333, 0.419]** | **0.8447** | 0.039 | 0.088 | 0.844 |
| gate + global-target prior, tau 0.15 | frozen from held-out training cells (second test-free setting) | 0.3845 | [0.341, 0.428] | 0.8412 | 0.039 | 0.091 | 0.870 |

Two test-free rules were tried (held-out domains and held-out species-by-domain cells). The held-out-domain rule is the headline because the audit asked for it. The gain over the same base without correction is +0.016 (headline) and +0.023 (cells). The intervals overlap heavily, so this is a modest improvement, not a significant one. Recall of gambiae and arabiensis stays below 0.10, which is the real problem (section 9).

For context only: the official BioDCASE winner reports 0.313 on the evaluation set and the task paper's baseline about 0.296. Our development-test numbers are not comparable with those (different set, our own seen/unseen definition; the evaluation labels are not public, section 6).

---

## 2. Data

* Source: BioDCASE 2026 Cross-Domain Mosquito Species Classification development set (Zenodo record 20478577, CC-BY-4.0). 271,380 clips, 9 species, 5 domains (recording sites or devices).
* File names are `S_<species 1..9>_D_<domain 1..5>_<clip index>.wav`. The metadata has no recording id.
* Official lists in `CD-MSC/Development_data/metadata/`: `Training_ids.txt` (213,646 clips), `Validation_ids.txt` (30,516), `Test_ids.txt` (27,217), `TrainVal_ids.txt`. (`wc -l` on our id copies reads one lower because the last line has no newline.) Embedding order follows `data/perch_embeddings/{training,validation,test}_ids.txt`.
* Species ids: 1 aegypti, 2 albopictus, 3 quinquefasciatus, 4 gambiae, 5 arabiensis, 6 dirus, 7 pipiens, 8 minimus, 9 stephensi.
* Training counts, species by domain D1..D5: aegypti [95,0,0,19,64137]; albopictus [67,0,15,0,14500]; quinquefasciatus [0,0,0,12,56733]; gambiae [0,0,0,0,37011]; arabiensis [0,0,0,0,16630]; dirus [76,0,0,0,0]; pipiens [52,52,0,0,23328]; minimus [176,0,170,49,0]; stephensi [168,178,179,0,0]. D5 holds about 98% of the training clips.
* **Unseen-domain definition used for scoring** (one designated unseen domain per species): aegypti D3, albopictus D2, quinquefasciatus D1, gambiae D1, arabiensis D1, dirus D4, pipiens D3, minimus D2, stephensi D4. Test clips of a species in its designated domain are "unseen"; all other test clips are "seen".
* **Metric**: balanced accuracy = mean over species of per-species recall, computed separately over the unseen clips (BA_unseen, the ranking metric) and the seen clips (BA_seen). Code: `protocol.py` (`ba`, `score`).
* **31,308-clip training subset** (used by the Bird-MAE subset probes and the audio-view embeddings): all 1,308 non-D5 training clips plus 30,000 D5 clips. D5 clips are drawn species-balanced: 3,333 (= 30,000 // 9) per species with `numpy.random.default_rng(0).choice(pool, k, replace=False)`, then the remainder up to 30,000 from the leftover D5 clips with the same generator. Species with fewer D5 clips contribute all they have. Code: `embed_aug.py:subset_ids` (cached in `data/aug/train_subset_ids.txt`).
* **A/B halves** (`splits/halfAB.json`): the test set split in two, stratified by species x domain, seed 0. **Not grouped by recording.** Protocol: pick a method on A, report on B; swap = pick on B and report on A; cross-fit = mean of the two. Code in `protocol.py`: `score`, `bootstrap_ci` (1,000 clip-level resamples), `load_half`, `test_meta`, `agreement`, `atc`.

---

## 3. Features

### 3.1 Perch 2.0 (main features): `embed_perch.py`, `embed_variants.py`
* Model: Perch 2.0, ONNX file `models/perch/perch_v2_no_dft.onnx`, run with onnxruntime CUDA.
* Audio: mono (channel mean). Any rate other than 8 kHz is first resampled to 8 kHz (so bandwidth does not reveal the domain), then to 32 kHz (`soxr`).
* Windows: 5 s (160,000 samples). Clips shorter than 5 s are **tiled** (repeated, not zero-padded). Longer clips are cut into consecutive 5 s windows and the last one is filled by tiling (`np.resize`).
* Embedding: 1536-d. Baseline = mean over windows. **`pool_max` = max-pool over windows** (`embed_variants.py`). All current results use `pool_max`.
* Storage: `data/perch_embeddings/` and `data/perch_variants/`. Not in the repository.

### 3.2 Background-whitened view ("wh"): `embed_aug.py`
Per clip at 32 kHz: STFT with `nperseg = min(1024, max(64, 2^floor(log2 n)))`, overlap 3/4; RMS spectrum over time; median filter along frequency with width 1500 Hz (odd number of bins, at least 3, reflect mode); floor the background at `1e-3 * max + 1e-12`; divide the STFT by it; inverse STFT; rescale to the clip's original RMS; tile and embed with Perch as in 3.1. Views computed: `clean`, `wh`, and two random-EQ views `eq1`, `eq2` (these hurt and are not used). Test and validation get `clean` and `wh`; the train subset gets all four. Stored in `data/aug/`.

### 3.3 Bird-MAE-Large: `embed_birdmae.py`, `check_birdmae.py`
* Weights: `DBD-research-group/Bird-MAE-Large` on Hugging Face, `model.safetensors` (1,211,391,512 bytes, ungated). Not committed; put it in `models/birdmae/`. Only the weights are used; the ViT-L/16 is re-implemented in `embed_birdmae.py` (no code from the model authors is run).
* Preprocessing: waveform at 32 kHz (same 8 kHz-then-32 kHz resampling, 5 s tiled windows) -> subtract DC -> Kaldi fbank (128 mel bins, Hanning window, 10 ms shift, `htk_compat=True`, `use_energy=False`) -> 498 frames padded to 512 with the clip minimum -> `(x - (-7.2)) / (2 * 4.43)`.
* Network: ViT-L/16 (24 blocks, dim 1024, 16 heads, pre-LN, sin-cos positional embedding stored in the weights, 302.8M parameters, strict state-dict load checked).
* Embedding: `fc_norm(mean over the 256 patch tokens)`, 1024-d, mean over windows, stored in fp16 in 1000-clip shards `data/birdmae/{train,train_rest,test,val}/NNNN.npz`. Checks: fp16 autocast vs fp32 cosine 0.9999999; 1-NN species accuracy 0.622 on 360 clips.
* Sizes: train subset 31,308 clips, `train_rest` the other 182,338 training clips, test 27,217, validation 30,516. About 40 to 76 clips/s on an RTX 2070 SUPER.

### 3.4 Concatenation and harmonic features
* **concat**: Perch `pool_max` (1536-d) + Bird-MAE (1024-d) = 2560-d, standardised with training mean/std (`--std global`).
* **harmonic (102-d)**, `embed_harm.py`, `data/harm/`: 16 kHz, 1 s window, STFT 512/hop 128, mean log spectrum over the loudest 50% of frames, liftered cepstrum at quefrencies 13..105 (93 values), YIN f0 (150 to 1200 Hz; median, standard deviation, voiced fraction), six harmonic amplitudes. Did not help (section 9).

---

## 4. Probe models and every training parameter

Code: `probe.py` (model, MMD, CORAL), `r7_train.py` (`train2`, `run`, `save_and_score`), `r9_bird.py` (Bird-MAE and concat probes).

### 4.1 Architecture (`probe.py:Probe`, `--arch mlp`)
`LayerNorm(dim) -> Linear(dim, width)`, then 2 residual blocks `h = h + Dropout(GELU(Linear(LayerNorm(h))))`, then `LayerNorm(width)`. Heads on the final `h`: species (9), domain (5), genus (3, unused). `dim` = 1536 (Perch), 1024 (Bird-MAE), 2560 (concat).

### 4.2 Loss (per batch, `train2`)
`loss = CE(species; label_smoothing = --ls) + 0.01 * CE(domain head) + --mmd * MMD + --coral * CORAL`.
* MMD (`mmd_loss`): average over all pairs of domains present in the batch (each needs at least 4 clips in the batch) of the multi-bandwidth RBF MMD^2 on the last-layer features `h`. Kernel `sum_s exp(-d2 / (median(d2) * s))` for `s` in `--bw` (default 0.5, 1, 2; median of the pooled squared distances, detached).
* CORAL (`coral_loss`): average over domain pairs of `||C_i - C_j||_F^2 / (4 d^2)`, with `C` the per-domain feature covariance in the batch.
* Off in all headline runs: focal factor `(1 - exp(-ce))^--focal`, class or cell weights (`--reweight`, cap `--wcap 20`), transductive MMD to test rows (`--tmmd`), augmentation rows (`--aug`, `--aug_d5only`, `--aug_ce_only`), self-training (`--selftrain`), domain-shift synthesis (`--dshift`).

### 4.3 Optimisation (`train2`)
AdamW, lr 1e-3, weight decay 1e-4, batch 512, linear warm-up over the first 2 epochs then cosine decay to zero, input Gaussian noise 0.05, feature dropout 0.1 (on the input, `F.dropout`), block dropout 0.1, label smoothing 0, `torch.manual_seed(seed)`. A seed ensemble averages the softmax of `--ensemble` models (default 3) with seeds `seed, seed+1, seed+2`. Trained on all training clips for the stated epochs. **No validation-based early stopping or checkpoint selection.**

### 4.4 The three Perch REF members (`r7_train.py`)
Common flags: `--feat pool_max --mmd 1.0 --ensemble 3 --seed 0 --arch mlp --noise 0.05 --fdrop 0.1 --drop 0.1 --ls 0 --bw 0.5,1,2 --batch 512 --lr 1e-3 --wd 1e-4`.

| Tag | width | epochs | CORAL |
|---|---|---|---|
| `ref_coral` | 512 | 30 (default) | 0.5 |
| `ref_ep60` | 512 | 60 | 0 |
| `ref_w1024` | 1024 | 30 | 0 |

**REF** = mean of the three members' softmax outputs (each already a 3-seed average) = `outputs_r7/REF_testprobs.npy`, built by `r7_post.py --name REF --tags ref_coral ref_ep60 ref_w1024`. REF unseen BA: A 0.3571, B 0.3538, full 0.3555, seen 0.8247. (`run_r7a.sh` holds the exact lines for `ref_ep60` and `ref_w1024`; `ref_coral` was trained in the earlier round-5 run with the same flags.)

The `v_*` runs (`v_coral`, `v_ep60`, `v_w1024`; same recipes, `--step 9 --also_view wh`, see `run_r9.sh`) also save predictions on the whitened view. **REFwh** = mean over the three members of the whitened-view probabilities. **REFview** = 0.5 * clean REF-style probabilities + 0.5 * REFwh (`r9_views.py`, `r9_gate.py`).

### 4.5 Bird-MAE and concat probes (`r9_bird.py`)
Common: `--mmd 1.0 --width 512 --noise 0.05 --fdrop 0.1 --drop 0.1 --ls 0 --batch 512 --lr 1e-3 --wd 1e-4 --ensemble 3 --seed 0`. **Subset probes** train on the 31,308-clip subset; **full-set probes** (`--full`) train on all 213,646 training clips.

| Probe | flags | role |
|---|---|---|
| `bm_coral_ep100` | `--coral 0.5 --epochs 100` (subset) | member of BMens |
| `bm_mmd_ep100` | `--coral 0 --epochs 100` (subset) | member of BMens |
| `bm_coral_w1024_ep100` | `--coral 0.5 --width 1024 --epochs 100` (subset) | member of BMens |
| `bmF_coral_ep60`, `bmF_coral_w1024`, `bmF_mmd` | `--full`; CORAL 0.5, 60 ep; CORAL 0.5, width 1024, 30 ep; CORAL 0, 30 ep | BMFens (mean of the three; membership as recorded in NOTES round 9c) |
| `catF_coral`, `catF_coral_w1024` | `--full --concat --std global --coral 0.5 --epochs 30` (second adds `--width 1024`) | CATFens (mean of the two) |
| `cat_coral_ep100` | `--concat`, subset | earlier concat voter |
| `hm_ce_ep60` | `--harm`, 60 epochs | harmonic voter (not in the final gate) |

**BMens** = mean of the three subset probes' test softmax. Probability files live in `outputs_r7/` (`*_seedprobs.npy`, `*_testprobs.npy`; not in the repository). Exact lines: `run_r9.sh`, `run_r9f.sh`, `run_r10b.sh`, `run_r10b2.sh`.

---

## 5. Post-hoc steps (label-free)

### 5.1 Gate (`r9_gate.py`, the winner's public rule re-implemented)
Base = REF softmax. Voters = a list of probability arrays. For each test clip: **fire** if all voters have the same argmax and the minimum of their max-probabilities exceeds `tau` (0.0 in the headline, so agreement only). On fire the output is the mean of the voters' softmax vectors; otherwise the base output is kept. Headline gate `gate[BM,CAT,WH]`: base REF, voters BMens (subset Bird-MAE), CATFens (full-set concat), REFwh (whitened Perch). Each clip is handled independently (no test-set statistic).

### 5.2 Domain classifier: `domain_clf.py`
Committed in round 12. Rebuilt from scratch with fixed seeds, it reproduced the stored files exactly (max absolute difference 0 for mlp, C0.05, C0.5; 3e-8 for knn; identical argmax).
* Input: Perch `pool_max` embedding, standardised with the mean/std of the fit subset.
* Fit data: **training clips only**: all 1,308 non-D5 clips plus 30,000 D5 clips drawn with `np.random.default_rng(0).choice(..., replace=False)`. Labels: the domain id in the file name. Test labels and test domain ids are not read.
* Models: `MLPClassifier(hidden=(256,), alpha=1e-2, max_iter=60, random_state=0)` (**used in the headline**); `LogisticRegression(C=0.5 or 0.05, max_iter=300, class_weight="balanced")`; `KNeighborsClassifier(10, weights="distance")`.
* Output `q(d|x)` for every test clip (N x 5): `outputs_r7/domq_test_{mlp,C0.5,C0.05,knn}.npy`. It finds D1 test clips with recall about 0.75, so `q` is a soft, noisy estimate. Each clip is classified on its own (not transductive).

### 5.3 Training species-by-domain prior
`C[d,s]` = training count of species `s` in domain `d`, plus 1. `pi(s|d) = C[d,s] / sum_s C[d,s]`; `pi(s) = sum_d C[d,s] / sum C`.

### 5.4 Round 10: domain-prior correction (global target)
`logit_s = log p_s - tau * sum_d q(d|x) * [log pi(s|d) - log pi(s)]`, then softmax. Parameter `tau`. Round 10's test-picked value was 0.3 on REFview (exploratory). The test-free value from held-out training cells is 0.15.

### 5.5 Round 11: uniform-target correction
`logit_s = log p_s + tau * sum_d q(d|x) * clip(log(1/9) - log pi(s|d), -cap, +cap)`, then softmax. Parameters `tau` and `cap` (the cap limits the boost for species absent from a domain in training). Round 11's test-picked values were cap 2, tau 0.75 to 1.0. The test-free value from held-out training domains is **cap 3, tau 0.15** (headline). Caveat in section 8, finding 4.

Other post-hoc methods tried (label shift, BCTS, EM, LAME, capped-EM prior matching, optimal transport, a per-class bias fitted on labelled clips, domain translation) are in `NOTES.md` and gave no reliable gain.

---

## 6. Evaluation set and recording grouping (audit steps 3 and 4)

* **Official evaluation labels are not available.** Zenodo record 20478577 ("BioDCASE 2026 Challenge: Cross-Domain Mosquito Species Classification", v2, open access, CC-BY-4.0) lists two files: `Development_data.zip` (3.8 GB) and `Evaluation_data.zip` (471.2 MB, md5 03366159e5fdad8c4b94648429b99793). Evaluation file names are randomised (no species, domain or seen/unseen id). The page lists no label file and says submissions go through the task's submission system. Nothing was downloaded. The frozen setting cannot be scored against official evaluation labels here; the evaluation audio could only be predicted and submitted to the organisers.
* **Recording grouping is not possible exactly.** Names carry species, domain and a clip index only. Neighbouring indices are much more alike than distant ones (mean cosine of z-scored max-pool embeddings for the same species and domain: index gap 1 to 2: 0.45; 3 to 9: 0.38; 10 to 29: 0.34; 30 to 99: 0.31; 100 to 999: 0.29; 1000 or more: 0.19), so clips of one recording probably have neighbouring indices. As a proxy, `r13_grouped.py` defines **blocks = (species, domain, clip index // K)** with K = 100 (2,686 blocks) or K = 300 (922 blocks), assigns whole blocks to A or B, and bootstraps over blocks. A recording can still straddle two blocks, so the proxy reduces the leak but does not remove it.

---

## 7. Results

### 7.1 Per-round log
Unseen BA on the test set. "Pick" rows were chosen with test labels from half A (or B) and are exploratory. Species recalls are in the unseen cell of each species. "Cand." = number of candidates searched.

| Round | Setting | A | B | B 95% CI (clip) | Seen BA | gambiae | arabiensis | Cand. | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 5/7 | Perch REF (no pick) | 0.3571 | 0.3538 | [0.328, 0.379] | 0.8247 | 0.029 | 0.056 | 1 | aegypti D3 recall 0.83 |
| 8 | augmented training (EQ, whitening) | 0.21 to 0.31 | | | | | | few | hurt |
| 9 | REFview (clean 0.5 + whitened 0.5) | 0.3606 | 0.3505 | [0.325, 0.374] | 0.7685 | 0.021 | 0.041 | | no gain |
| 9 | Bird-MAE subset probe alone | about 0.21 | about 0.21 | | 0.75 | 0.15 to 0.20 | 0.02 | | weaker than Perch |
| 9 | Bird-MAE full set / concat full | 0.26 to 0.28 / 0.33 | | | 0.83 to 0.84 / 0.90 | about 0 | | | |
| 9 | REFview + BMens, geometric mean 0.7 (A-pick) | 0.3707 | 0.3572 | [0.336, 0.378] | 0.7999 | 0.024 | 0.039 | 167 | |
| 9 | gate: REF base, voters BMens + REFwh, tau 0 (A-pick) | 0.3634 | 0.3636 | [0.337, 0.387] | | | | 170 (338 with full-set voters) | |
| 10 | REFview + prior (MLP domain clf), tau 0.3 (A-pick) | 0.4050 | 0.3949 | [0.372, 0.418] | 0.7485 | 0.062 | 0.108 | 370 | cross-fit 0.3994; swap (tau 0.2) A 0.3818 to 0.4247 |
| 10 | REF + prior, tau 0.25 | | 0.3791 | | 0.825 | | | | |
| 11 | REFview + uniform-target cap 2, tau 1.0 (A-pick, any seen) | 0.4572 | 0.4237 | [0.394, 0.453] | 0.6242 | 0.097 | 0.197 | 116 | aegypti 0.63; swap (tau 0.75) A 0.4499 [0.426, 0.475]; cross-fit 0.4368 |
| 11 | gate + uniform-target cap 2, tau 0.75 (A-pick, seen >= 0.80 only) | 0.4455 | 0.4170 | [0.387, 0.444] | 0.8469 | 0.086 | 0.182 | 116 | aegypti 0.698; swap (tau 1.0) A 0.4357 [0.406, 0.464]; cross-fit 0.4263 |
| 12 | gate + global tau 0.15 (test-free, from held-out cells) | 0.3854 | 0.3834 | [0.358, 0.407] | 0.8412 | 0.039 | 0.091 | 46 settings on training only | full 0.3845 |
| 12 | **gate + uniform cap 3, tau 0.15 (test-free, from held-out domains)** | | | | 0.8447 | 0.039 | 0.088 | 46 settings on training only | full 0.3770, block CI [0.333, 0.419] |

### 7.2 Round 12 (leakage-audit round): settings chosen without the test set
* **Held-out training domains** (`r12_lodo_domain.py`). Each of D1, D2, D3, D4 is removed from the training data in turn. A REF CORAL member (2 seeds, width 512, MMD 1.0, CORAL 0.5, 30 epochs) is retrained, the MLP domain classifier and the species-per-domain counts are refit without that domain, and the correction is scored on the held-out domain's clips (mean per-species recall over the species present). Grid: global-target tau in {0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0}; uniform-target cap in {2, 3, 5, 8} x the same taus (46 settings including none). Results, mean over the four domains: no correction 0.3682 (D1 0.345, D2 0.418, D3 0.480, D4 0.230); best global-target (tau 0.1) 0.3682, no gain; **best uniform-target, cap 3, tau 0.15: 0.3872** (D1 0.339, D2 0.408, D3 0.471, D4 0.332). The gain comes entirely from D4 (+0.10). D1, D2 and D3 lose 0.006 to 0.010. In this check the domain classifier never saw the held-out domain and assigns its clips to other domains, so the test is harsher than the real situation, and D1 is the held-out domain that most resembles the gambiae and arabiensis problem; the rule does not help there.
* **Held-out species-by-domain cells** (`r12_lodo.py`, `r12_lodo2.py`; six folds F1 to F6). Each fold removes 2 to 4 (species, domain) cells with at least 50 training clips outside D5, retrains the same member, refits the domain classifier and counts, and scores the held-out clips. Mean over six folds: no correction 0.2827; best global-target tau 0.15 = 0.2833; best uniform (cap 2, tau 0.1) 0.2816. The D5-heavy folds (F4 to F6) alone prefer tau 1.0, which is far worse on the test set (B 0.22 to 0.25), so that rule was rejected after the fact.
* Frozen settings scored once on the test set: section 1. Script `r13_grouped.py`, which also produces the K=100 and K=300 block-bootstrap CIs.
* Result files: `results_r12_lodo.json`, `results_r12_lodo2.json`, `results_r12_lodo_domain.json`, `results_r12_lodo_domain_summary.json`, `results_r12_test.json`, `results_r12_splits.json`, `results_r13_grouped_K100.json`, `results_r13_grouped_K300.json`.

### 7.3 Round 10 versus round 11 over 20 random A/B splits (`r12_splits.py`, `r13_grouped.py`)
Round 10 family: 130 candidates. Round 11 family: 242 candidates (173 with seen BA >= 0.80). Cross-fit = mean of (pick on A, score B) and (pick on B, score A). Mean (SD) over 20 splits:

| Rule | clip-level splits | block-grouped K=100 | block-grouped K=300 (unreliable, see note) |
|---|---|---|---|
| Perch REF (no pick) | 0.3555 (0.000) | 0.3495 (0.016) | 0.2695 (0.010) |
| round 10 rule | 0.3939 (0.005) | 0.3870 (0.016) | 0.2751 (0.034) |
| round 11 rule | 0.4330 (0.005) | 0.4152 (0.029) | 0.3483 (0.020) |
| round 11 rule, seen >= 0.80 only | 0.4258 (0.003) | 0.4242 (0.019) | 0.3494 (0.033) |

Round 11 beats round 10 in 20 of 20 clip-level splits, and round 10 beats REF in 20 of 20. Grouping by blocks lowers the cross-fit by about 0.01 and widens the spread. K=300 is unreliable: with only 922 blocks some species' unseen cells sit in one block, so one half has no clips of them and the BAs of the halves are not comparable (REF itself drops to 0.27). Use K=100.

---

## 8. Leakage audit

Findings and status:

1. **Half B is not held out.** It was used in later rounds' choices and in the swap. Status: open for the old results. The headline uses no half.
2. **Clip-level A/B halves and bootstraps share recordings** (no recording id), so the clip-level CIs are too narrow. Status: partly fixed. Block grouping (section 6) gives a lower cross-fit (about 0.01 lower for round 11) and a wider CI (about 0.085 wide instead of about 0.05). Exact recording ids are not available.
3. **The round 10 and 11 corrections were designed after looking at test-label diagnostics** (per-species confusion in the unseen cells). Status: open. The rule family is test-informed even though the headline strength is not.
4. **The uniform-target rule favours species absent from a domain in training; in this benchmark those are exactly the species whose unseen cell is in that domain.** It may therefore not carry over to a genuinely new site. It also boosts dirus, minimus and stephensi in D5-like clips. Status: open. The held-out-domain check shows no gain in D1, D2 and D3 and a gain in D4.
5. **Rounds 4 to 6 tuned the base on full-test BA** (pool_max, CORAL, width and epoch set of REF). Status: open. The REF recipe is test-informed (the validation split gave no usable signal).
6. **The script that builds the domain classifiers was not in the repository.** Status: fixed. `domain_clf.py` rebuilds all four from scratch with fixed seeds and reproduces the stored files.
7. **The "seen BA >= 0.80" filter is itself a test-based selection.** Status: open for the round 11 numbers; not used in the headline.
8. No model was trained on test or validation clips. The domain classifier and counts use training data only. The official splits were used. No test-set statistic enters the headline (test features are used only clip by clip).

**All of 0.355, 0.395, 0.417 and 0.437 are exploratory tuning-set scores** (0.355: REF with a test-informed recipe; 0.395: round 10 A-pick scored on B; 0.417: round 11 A-pick scored on B with the seen filter; 0.437: round 11 cross-fit, any seen). They are not generalisation estimates. The headline is **0.3770 unseen BA** (gate + uniform-target cap 3, tau 0.15, frozen from held-out training domains), block-bootstrap CI [0.333, 0.419], a small gain over the same gate without correction (0.3612) that is not statistically distinguishable.

---

## 9. What did not work, briefly

* Augmenting the training audio (random EQ, whitening, D5-only variants): 0.21 to 0.33 against 0.351 for REF.
* Class or cell reweighting and focal loss: lower unseen BA.
* Test-time adaptation (label-shift EM, LAME, BCTS, logit adjustment): no gain or a loss. Capped EM in a D1-like group: B 0.4012, no real gain over round 10. Optimal transport: B at most 0.379.
* Domain translation (shifting D5 features towards D1): about 0.30.
* A specialist Anopheles classifier, harmonic features (D1 gambiae f0 median 162 Hz, close to the 150 Hz floor), a genus head: no gain. Only 14 to 25% of unseen gambiae and arabiensis clips are predicted as any Anopheles.
* Bird-MAE alone is weaker than Perch (0.21 subset, 0.26 to 0.28 full set). It helps only as a voter in the gate.
* A per-class bias fitted on labelled test clips gave 0.43 to 0.46, but it uses test labels and cannot be deployed.
* Why gambiae and arabiensis stay near 0.05: all their unseen clips are in D1, training D1 has 634 clips and none of gambiae, arabiensis or quinquefasciatus, so the probe has only seen them in D5 and predicts aegypti for 67% and 45% of them.

---

## 10. Commands in order

Environment: `.venv` with torch 2.8.0+cu128, `torchaudio==2.8.0` (installed with `--no-deps`), `safetensors`, onnxruntime-gpu, soundfile, soxr, scipy, scikit-learn, numpy. Hardware used: RTX 2070 SUPER, 8 GB. The dataset must be in `CD-MSC/`. The commands for steps 1 to 7 are reconstructed from the `run_*.sh` scripts and each script's argparse defaults; the `run_*.sh` files remain the record of what was actually run.

```
# 1. Perch embeddings and the max-pool variant
python embed_perch.py                       # -> data/perch_embeddings/
python embed_variants.py                    # -> data/perch_variants/*_pool_max.npy
# 2. Whitened and EQ views (31,308-clip train subset, test, validation)
python embed_aug.py                         # -> data/aug/
# 3. Bird-MAE (download model.safetensors into models/birdmae/ first)
python embed_birdmae.py                     # train subset, test, val -> data/birdmae/
python embed_birdmae.py --splits train_rest
python embed_harm.py                        # optional: harmonic 102-d
# 4. Perch REF members and ensemble
R="python r7_train.py --feat pool_max --mmd 1.0 --ensemble 3 --seed 0 --width 512"
$R --tag ref_coral --coral 0.5 --step REF
$R --tag ref_ep60 --epochs 60 --step REF
$R --tag ref_w1024 --width 1024 --step REF
python r7_post.py --name REF --tags ref_coral ref_ep60 ref_w1024 --step 1       # -> outputs_r7/REF_testprobs.npy
# 5. Whitened-view members for REFview and REFwh
B="python r7_train.py --feat pool_max --mmd 1.0 --ensemble 3 --seed 0 --step 9"
$B --width 512 --coral 0.5 --also_view wh --tag v_coral
$B --width 512 --epochs 60 --also_view wh --tag v_ep60
$B --width 1024 --also_view wh --tag v_w1024
python r9_views.py                          # -> REFview_testprobs.npy
# 6. Bird-MAE and concat probes, then the gate
P="python r9_bird.py --ensemble 3 --seed 0"
$P --tag bm_coral_ep100 --coral 0.5 --epochs 100
$P --tag bm_mmd_ep100 --coral 0 --epochs 100
$P --tag bm_coral_w1024_ep100 --coral 0.5 --width 1024 --epochs 100
$P --full --tag bmF_coral_ep60 --coral 0.5 --epochs 60
$P --full --tag bmF_coral_w1024 --coral 0.5 --width 1024 --epochs 30
$P --full --tag bmF_mmd --coral 0 --epochs 30
$P --full --concat --std global --tag catF_coral --coral 0.5 --epochs 30
$P --full --concat --std global --tag catF_coral_w1024 --coral 0.5 --width 1024 --epochs 30
python r9_gate.py                           # also writes REFwh_testprobs.npy
# 7. Domain classifiers (training clips only) -> outputs_r7/domq_test_*.npy
python domain_clf.py --out-suffix _rebuilt  # compares with the stored files
# 8. Held-out training domains (headline setting) and held-out cells
python r12_lodo_domain.py                   # -> results_r12_lodo_domain.json
python r12_lodo2.py                         # -> results_r12_lodo2.json
# 9. Frozen settings scored once on the test set, with block-bootstrap CIs
python r13_grouped.py '{"none":"none","domain-LODO":"unif|3.0|0.15","cell-folds":"glob|0.15"}'
python r12_splits.py                        # 20 clip-level splits, round 10 vs 11 families
python r12_test.py                          # cell-fold setting on A, B, full with clip-level CI
```

Ensemble files (`BMens`, `BMFens`, `CATFens`, `REF`, `REFview`, `REFwh`) are those read by `r9_combine.py:load_probs`. If one is missing, build it as the mean of the members' `*_seedprobs.npy` (mean over seeds first, then over members).

---

## 11. Round 13: training-time domain-conditional logit adjustment (negative result; nothing frozen or scored on the test set)

Idea: attack the domain-to-species shortcut during training. Add `la * log pi(s|d)` (training species mix of the clip's domain, add-one smoothed, from the counts of the training clips that remain) to the species logits during training only, and drop it at test (`r7_train.py:train2`, argument `args.la`/`args.la_logpi`; script `r13_la_lodo.py <la>`).

Check on held-out training domains (same protocol and recipe as section 7.2: one REF CORAL member, 2 seeds, width 512, MMD 1.0, CORAL 0.5, 30 epochs, retrained without the held-out domain; mean per-species recall on the held-out domain). Selection used training data only.

| Variant | D1 | D2 | D3 | D4 | Mean | Mean with round-12 uniform correction (cap 3, tau 0.15) |
|---|---|---|---|---|---|---|
| no adjustment (la 0) | 0.345 | 0.418 | 0.480 | 0.230 | 0.3682 | 0.3872 |
| la 0.5 | 0.339 | 0.389 | 0.455 | 0.224 | 0.3518 | 0.3377 |
| la 1.0 | 0.327 | 0.372 | 0.438 | 0.245 | 0.3454 | 0.3234 |

Both strengths are worse than no adjustment on three of four held-out domains and on the mean, and they make the round-12 correction harmful (the training-time adjustment already removes part of the prior, so the post-hoc step over-corrects). The best correction for either variant (0.3573 at la 0.5) stays below the unadjusted baseline. **Decision: not adopted; no test-set score was computed for this variant** (the frozen test score remains the section 1 headline). `r13_la_test.py` (the single-score script for a frozen la) was written but not run.

Not done in round 13: per-domain feature standardisation (item 2). It needs a domain id for every test clip, which in this setting means using the domain classifier's soft output (about 0.75 recall for D1), so it was not attempted in the time available.

Files: `r13_la_lodo.py`, `r13_la_test.py`, `results_r13_la_0.5.json`, `results_r13_la_1.0.json`, `results_r13_la_summary.json`, logs `r13_la05.log`, `r13_la10.log`. (The logs end in a harmless `KeyError: 'F1'` from a summary line that assumed fold names F1..; per-domain results were saved before it.)

---

## 12. Round 14: site-balanced training, site-adversarial loss, per-predicted-site standardisation (negative; the held-out-domain check misled)

Same honest rules as rounds 12 and 13: settings chosen on held-out training domains (D1 to D4 removed in turn, one REF CORAL member, 2 seeds, width 512, MMD 1.0, CORAL 0.5, 30 epochs, domain classifier and counts refit without the held-out domain; `r14_lodo.py`) and on held-out species-by-domain cells (`r14_cells.py`, the six folds of section 7.2); the chosen variant was frozen and scored once on the test set (`r14_test.py`, `r14_pz_test.py`). Code: `r7_train.py` gains `--reweight domain|cellbal`, and a gradient-reversal adversary (`args.grl`); `run_r14.sh`, `run_r14_final.sh`.

Variants (mean balanced accuracy on the held-out domain over D1 to D4; the baseline is 0.3682, and 0.3872 with the round-12 correction):

| Variant | Mean, no correction | Best mean with a correction | Notes |
|---|---|---|---|
| `--reweight cell` (weight pi(s)/pi(s\|d), cap 5), the round 8 weighting | 0.1320 | 0.1514 | collapses: it down-weights the few non-D5 clips of their own domains |
| `--reweight cellbal`, cap 5 (each present domain-species cell gets equal total weight) | 0.4648 | 0.4742 | |
| `--reweight cellbal`, cap 20 | 0.4772 | 0.5093 (cap 5, tau 0.75) | |
| `--reweight domain`, cap 20 (each domain gets equal total weight) | 0.4741 | 0.5288 (uniform cap 3, tau 1.0) | **frozen** (tie-break among variants within 0.01: simplest, smallest cap) |
| `--reweight domain`, cap 60 | 0.4785 | 0.5117 | |
| gradient-reversal domain adversary, weight 0.3 | D1 0.343, D2 0.353, D3 0.376 (D4 not run; run stopped) | | below the baseline (0.345, 0.418, 0.480) on every finished domain; weight 1.0 not run |
| per-predicted-domain z-score (`--pz`) | 0.3776 | 0.3705 | D1 0.367, D2 0.411, D3 0.351, D4 0.381; the round-12 correction hurts (0.358) |

Held-out cells (six folds), mean: baseline 0.2827; domain-balanced cap 20: 0.3767 (F1 0.505, F2 0.720, F3 0.292, F4 0.463, F5 0.231, F6 0.050); cell-balanced cap 20: 0.3851.

**Frozen scores on the test set (one scoring each; unseen BA, block-bootstrap 95% CI with K=100 blocks):**

| System | Correction | Unseen BA | CI | Seen BA | gambiae | arabiensis | aegypti (D3) |
|---|---|---|---|---|---|---|---|
| domain-balanced REF (3 members x 3 seeds) | none | 0.2721 | [0.226, 0.326] | 0.8077 | 0.001 | 0.004 | 0.151 |
| domain-balanced REF | uniform cap 3, tau 1.0 (the held-out-domain best for this variant) | 0.3463 | [0.332, 0.367] | 0.8281 | 0.077 | 0.112 | 0.255 |
| domain-balanced REF, gate base | none / tau 1.0 | 0.2867 / 0.3129 | | 0.8292 / 0.7931 | | | |
| per-predicted-domain standardised member (single CORAL member, 3 seeds) | none | 0.3154 | [0.261, 0.353] | 0.8416 | 0.095 | 0.079 | 0.333 |
| plain member (reference for the line above) | none | 0.3512 | [0.305, 0.397] | 0.8186 | 0.027 | 0.077 | 0.807 |

Both frozen variants are **worse than the plain REF on the test set** (0.272 and 0.346 against 0.3555 for REF, and against the section 1 headline 0.3770). Validation-set seen BA of the domain-balanced REF is 0.840.

**Why the held-out-domain check misled.** Per species, the domain-balanced member raises the unseen recall of pipiens (0.87 to 0.96), minimus (0.69 to 0.80) and stephensi (0.12 to 0.37) but collapses aegypti (0.81 to 0.14), albopictus (0.37 to 0.17), quinquefasciatus (0.20 to 0.04), gambiae (0.03 to 0.00) and arabiensis (0.08 to 0.00). Up-weighting the 1,300 non-D5 clips strengthens the link "site-like features imply species present at that site in training": the pipiens, minimus and stephensi clips of the held-out domain benefit because the same species appear in other non-D5 domains in training, whereas the test's unseen cells of aegypti, albopictus, quinquefasciatus, gambiae and arabiensis have no non-D5 training clips of that species at all. Held-out-domain and held-out-cell scores are therefore biased towards methods that strengthen the domain shortcut. The gradient-reversal run, which attacks the shortcut directly, did not help either on the held-out domains.

**Exploratory (test labels seen, not a frozen result):** the plain REF with the uniform correction at tau 1.0 (cap 3) scores 0.4197 unseen BA (CI [0.369, 0.463]), seen 0.8395, gambiae 0.167, arabiensis 0.266, aegypti 0.578; with the gate base 0.3962 (seen 0.8035). This tau is not the one chosen from held-out training domains (0.15); it is shown only because the large-tau behaviour on the held-out D5-species cells (F5, F6 prefer tau 1.0 or more) points in the same direction. A rule choosing tau from those cells alone was rejected in round 12 for hurting the gate-base seen BA and minor species; treat 0.42 as an upper bound, not a result.

Files: `r14_lodo.py`, `r14_cells.py`, `r14_test.py`, `r14_pz_test.py`, `results_r14_*.json`, `results_r14c_*.json`, `r14_*.log`, `r14c_*.log`.

---

## 13. Round 15: fine-tuning Bird-MAE-Large (last blocks + head) with the REF domain losses

Code: `r15_cache.py` (spectrogram cache), `r15_ft.py` (fine-tuning), `r15_ref_mimic.py` (frozen-feature reference), `r15_test.py` (frozen test scoring), `run_r15.sh`. Checkpoints in `models/birdmae_ft/{tag}.pt` (not committed), test embeddings `data/birdmae_ft/final_K2_test_emb.npy`, test/validation probabilities `outputs_r7/ft_final_K2_{test,val}probs.npy` (not committed).

### 13.1 Setup (all parameters)
* **Input**: the first 5 s window of each clip (tiled if shorter), same audio path and Kaldi fbank as section 3.3, cached as fp16 `data/bm_fbank/{train,val,test}.npy` (N x 512 x 128). Training pool: the 31,308-clip subset (section 2). Validation: 6,000 random validation clips (`default_rng(0)`; all in seen domains). Test: all 27,217 clips. (Only the first window is used for fine-tuning and inference; frozen embeddings elsewhere average over windows.)
* **Model**: `embed_birdmae.BirdMAE` with the Hugging Face weights. The patch embedding and the first (24 - K) blocks are frozen and run under `no_grad` in fp16; the last K blocks and `fc_norm` train. New heads: species `Linear(1024, 9)` and domain `Linear(1024, 5)` on the `fc_norm(mean of patch tokens)` embedding. Optional gradient-reversal adversary (`--grl`, off in all runs).
* **Optimiser**: AdamW, backbone lr `--lr_bb` (1e-5), head lr 1e-3, weight decay 1e-4, 50 warm-up steps then cosine decay, fp16 autocast with `GradScaler`, batch 64 main clips, 2 epochs (about 978 steps), seed 0. Peak GPU memory 3 to 5 GB (K=2 to 4), about 90 to 100 clips/s, about 14 minutes for 2 epochs.
* **Loss** = CE(species, main batch only) + 0.01 CE(domain head) + 1.0 MMD (bandwidths 0.5/1/2 of the median) + 0.5 CORAL, with MMD and CORAL computed on the 1024-d embedding of the main batch plus a **domain sub-batch of 4 clips from each of D1 to D4** (so the alignment terms are active although D5 is 96% of the pool; cross-entropy sees the uniformly sampled main batch only, no re-weighting). Groups need at least 4 clips.
* Commands: `python r15_cache.py train val test`; `python r15_ft.py --tag final_K2 --K 2` (final); mimic runs `--mimic` (below).

### 13.2 Validation that avoids the round 14 trap: "mimic cells"
With `--mimic`, **all non-D5 training clips of species 1, 2, 3 and 7** (aegypti 114, albopictus 82, quinquefasciatus 12, pipiens 104 = 312 clips) are removed from training, so each of these species is seen only in D5, like aegypti, gambiae and arabiensis in the test's unseen cells. Scores: BA over these four species on the 312 held-out clips ("mimic BA"), and BA on the 6,000 validation clips ("val seen BA"). **Rule declared before the final run: maximise mimic BA + val seen BA.**

| Config | Mimic BA | aegypti | albopictus | quinqu. | pipiens | Val seen BA | Sum |
|---|---|---|---|---|---|---|---|
| frozen Bird-MAE embedding + REF CORAL probe (K=0, `r15_ref_mimic.py`) | 0.195 | 0.38 | 0.00 | 0.00 | 0.40 | 0.467 | 0.662 |
| **fine-tune K=2, lr_bb 1e-5 (frozen)** | 0.166 | 0.39 | 0.00 | 0.00 | 0.28 | 0.583 | **0.749** |
| fine-tune K=4, lr_bb 1e-5 | 0.194 | 0.54 | 0.01 | 0.00 | 0.22 | 0.540 | 0.734 |
| fine-tune K=4, lr_bb 3e-5 | 0.155 | 0.39 | 0.01 | 0.00 | 0.21 | 0.478 | 0.633 |

The mimic cells are hard (albopictus and quinquefasciatus recall is 0 in every variant; only 12 quinquefasciatus clips), and the differences are within what 312 clips and one seed can resolve, so the choice of K=2 is weakly supported. Fine-tuning does not improve the mimic BA over the frozen probe; it improves the validation seen BA.

### 13.3 Frozen scores on the test set (one scoring; block-bootstrap CI, K=100 blocks)
The model was retrained on the whole 31,308-clip subset (`final_K2`; validation seen BA of this model on all 6,000 validation clips is in `results_r15_final_K2.json`). Pre-declared systems: the fine-tuned head alone, and as a fourth voter of the gate [BMens, CATFens, REFwh] on the REF base, each plain and with the round-12 correction (uniform cap 3, tau 0.15).

| System | Correction | Unseen BA | CI | Seen BA | gambiae | arabiensis | aegypti (D3) |
|---|---|---|---|---|---|---|---|
| fine-tuned head alone | none | 0.2393 | [0.217, 0.256] | 0.659 | 0.089 | 0.219 | 0.797 |
| fine-tuned head alone | cap 3, tau 0.15 | 0.2538 | [0.232, 0.271] | 0.661 | 0.216 | 0.366 | 0.688 |
| gate[BM, CAT, WH] (section 1 reference) | none | 0.3612 | [0.317, 0.404] | 0.8412 | 0.029 | 0.054 | 0.833 |
| gate[BM, CAT, WH] (section 1 headline) | cap 3, tau 0.15 | 0.3770 | [0.333, 0.419] | 0.8447 | 0.039 | 0.088 | 0.844 |
| **gate[BM, CAT, WH, FT]** | none | 0.3606 | [0.316, 0.404] | 0.8377 | 0.029 | 0.055 | 0.833 |
| **gate[BM, CAT, WH, FT]** | cap 3, tau 0.15 | 0.3768 | [0.332, 0.419] | 0.8410 | 0.039 | 0.092 | 0.844 |

Not pre-declared (shown for information, after seeing the table; **exploratory**): gate[FT, WH] 0.3578 / 0.3810 with correction (seen 0.785 / 0.788); REF + FT average (0.5/0.5) 0.3454 / 0.3688 (seen 0.822 / 0.828; arabiensis 0.078 / 0.160).

**Result: no gain.** The fine-tuned model alone is a weak classifier overall (unseen 0.239, seen 0.659 on the test set, lower than the frozen-feature probes), and as a gate voter it changes nothing (0.3768 against 0.3770, the unanimity rule leaves almost every clip to the base). Its one notable property is that it recovers more gambiae and arabiensis than any model of this repository: unseen recall 0.089 and 0.219 alone, 0.216 and 0.366 with the correction, at the price of low seen BA. This points at a use for a later round (a combination that takes the Anopheles decision from this model only when it is confident, validated on mimic cells for Anopheles species that do not exist in D1 training), but nothing of that kind was tuned or scored here.

Not done: more than one seed per config, more than 2 epochs, fine-tuning on the full 213,646-clip training set, using the fine-tuned embedding in a REF-style probe.

---

## 14. Round 16: stronger fine-tune, probes on fine-tuned embeddings, pre-declared combinations (selection rule written before any test scoring)

**Status of this section: the rule below was committed before the test set was scored; results are added below it when they exist.**

### 14.1 Fixed settings
* Fine-tune: `r15_ft.py --K 2 --epochs 4 --lr_bb 1e-5` (all other arguments as section 13.1), seeds 0, 1, 2 for the final models (train on the whole 31,308-clip subset) and seeds 0, 1 for the mimic models (train without the non-D5 clips of species 1, 2, 3, 7). Not extended to more of the 213,646 training clips (the spectrogram cache covers the subset only; no time).
* Probes on fine-tuned embeddings: the REF CORAL recipe (width 512, MMD 1.0, CORAL 0.5, 30 epochs, 2 seeds, standardisation of the 1024-d fine-tuned embedding, `--std global`) on (i) the 1024-d fine-tuned embedding of the 31,308-clip subset ("ftprobe") and (ii) the concatenation [fine-tuned embedding, Perch max-pool] (2560-d, "catprobe"). In the mimic setting the probes are trained without the held-out clips on the mimic models' embeddings. The fine-tuned model has seen its own training clips, so its training embeddings are over-fit; this is a known limitation of the probes.
* Base ("REF"): in the mimic setting a Perch REF CORAL member (2 seeds) trained on the full training set without the held-out clips; in the final setting the section 4.4 REF ensemble.

### 14.2 Pre-declared candidates (every one is scored; nothing else is added after seeing results)
Sources `S` in {head (softmax of the fine-tuned species head, mean over seeds), ftprobe, catprobe}.
* (a) Override: if the argmax of `S` is in the target set `T` and its probability exceeds `t`, output `S`'s probabilities, else the base's. `t` in {0.3, 0.5, 0.7, 0.9}. In the final setting `T` = {gambiae, arabiensis}. In the mimic setting `T` = {aegypti, albopictus, quinquefasciatus, pipiens} (the species seen only in D5 in that setting; no Anopheles species has a non-D5 clip to hold out, so this is the analogue, see limitation below).
* (b) Weighted average: `(1 - w) * base + w * S`, `w` in {0.25, 0.5, 0.75}.
* (c) Majority gate (2 of 3 voters agree on the argmax -> mean of the agreeing voters' probabilities, else the base's): voter triples (base, head, ftprobe), (base, head, catprobe), (base, ftprobe, catprobe).
* Also scored for reference: base alone, and each source alone.
That is 12 + 9 + 3 = 24 candidates plus 4 references.

### 14.3 Selection rule
Score each candidate on the mimic cells (BA over the four species on the 312 held-out clips, mean over the 2 mimic seeds' probability averages) plus BA on the 6,000-clip validation subset (seen sites); **choose the candidate with the highest sum**, as in section 13.2. Ties within 0.005 go to the simpler candidate in the order references < (b) < (a) < (c). Freeze that single candidate, score it once on the test set with and without the round-12 correction (uniform cap 3, tau 0.15), report CIs (block-bootstrap K=100), seen BA, and gambiae / arabiensis / aegypti recall.

**Limitation declared in advance:** the mimic cells contain no gambiae or arabiensis, so the (a) override set differs between selection and test; a candidate that wins on the mimic cells only shows that "trust the fine-tuned model for classes seen only at the main site" works for aegypti, albopictus, quinquefasciatus and pipiens. The selection also cannot see the Anopheles false-positive cost on seen D5 clips except through the validation seen BA (which includes D5 gambiae and arabiensis clips).

### 14.4 Selection result (mimic cells + validation seen BA; two mimic seeds; no test data read)
Mimic models: `m4_s0`, `m4_s1` (K=2, 4 epochs). Single-model mimic BA of the fine-tuned head: 0.147 (seed 0; aegypti 0.39, albopictus 0, quinquefasciatus 0, pipiens 0.19), validation seen BA 0.611. Probes and base as in 14.1. Full table of the 28 scored rows: `r16_select_out.txt`, `results_r16_select.json`.

| Candidate | Mimic BA | Val seen BA | Sum |
|---|---|---|---|
| **avg: 0.5 base + 0.5 ftprobe** (frozen) | 0.057 | 0.875 | 0.932 |
| majority gate (base, head, ftprobe) | 0.079 | 0.852 | 0.931 |
| avg: 0.5 base + 0.5 head | 0.054 | 0.868 | 0.922 |
| override, ftprobe, t 0.7 | 0.049 | 0.866 | 0.915 |
| override, head, t 0.5 | 0.075 | 0.835 | 0.910 |
| reference: base (Perch REF member) | 0.047 | 0.857 | 0.904 |
| reference: head alone | 0.149 | 0.611 | 0.760 |
| reference: catprobe alone | 0.082 | 0.574 | 0.656 |
| reference: ftprobe alone | 0.079 | 0.570 | 0.649 |

The top two are within 0.005, so the tie rule (simpler first: weighted average before gate) froze **the 0.5 / 0.5 average of the REF base and the fine-tuned-embedding probe ("ftprobe")**. The mimic BA is small for every candidate (the Perch base member recovers little of the four D5-only species); the sum is therefore decided mostly by validation seen BA, and a gain of 0.03 in the sum is within what a single seed and 312 mimic clips can resolve. The fine-tuned head alone has the highest mimic BA (0.149) but the lowest validation seen BA (0.611).

### 14.5 Frozen test scores (one scoring of the frozen candidate; block-bootstrap CI, K=100; `r16_score.py`, `results_r16_test.json`)
Final models: **two seeds only (`f4_s2`, `f4_s0`)** instead of three: the third run (`f4_s1`) was stopped for lack of time before the deadline. Each is K=2, lr_bb 1e-5, 4 epochs, trained on the whole 31,308-clip subset; the probes use the two models' embeddings (2 probe seeds each).

| System | Correction | Unseen BA | CI | Seen BA | gambiae | arabiensis | aegypti (D3) |
|---|---|---|---|---|---|---|---|
| **FROZEN: 0.5 REF + 0.5 ftprobe** | none | 0.3444 | [0.298, 0.389] | 0.8699 | 0.021 | 0.031 | 0.552 |
| **FROZEN: 0.5 REF + 0.5 ftprobe** | cap 3, tau 0.15 | 0.3743 | [0.329, 0.416] | 0.8730 | 0.050 | 0.057 | 0.599 |
| REF base (reference) | none / cap 3, tau 0.15 | 0.3555 / 0.3709 | | 0.8247 / 0.8286 | 0.029 / 0.040 | 0.056 / 0.094 | 0.828 / 0.839 |
| fine-tuned head alone, mean of 2 seeds (reference) | none / cap 3, tau 0.15 | 0.2544 / 0.2861 | | 0.7054 / 0.7059 | 0.059 / 0.144 | 0.142 / 0.212 | 0.766 / 0.719 |
| ftprobe alone (reference) | none / cap 3, tau 0.15 | 0.2402 / 0.2657 | | 0.8709 / 0.8750 | 0.104 / 0.176 | 0.026 / 0.045 | 0.172 / 0.240 |
| catprobe alone (reference) | none / cap 3, tau 0.15 | 0.2756 / 0.2904 | | 0.8688 / 0.8708 | 0.022 / 0.064 | 0.048 / 0.092 | 0.688 / 0.740 |

### 14.6 Result
**No gain on the unseen BA.** The frozen candidate scores 0.3444 without and 0.3743 with the round-12 correction, against 0.3555 and 0.3709 for the REF base and 0.3770 for the section 1 headline (the gate with the correction); the intervals overlap completely. The one change is the seen BA, which rises from 0.825 to 0.870 (0.873 with the correction) because the probe on the fine-tuned embedding is a strong seen-domain classifier (0.871 alone), but the aegypti (D3) recall falls from 0.83 to 0.55 because the same probe puts most unseen aegypti clips in the wrong class (0.17 alone). The head's gambiae and arabiensis strength from round 15 weakens with 4 epochs and two seeds (0.059 and 0.142 alone, against 0.089 and 0.219 for the 2-epoch single run) and is diluted to 0.021 and 0.031 in the frozen average. The pre-declared override (a) and gate (c) candidates did not win the selection; they were not scored on the test set.

Why the selection did not find the useful part: the mimic cells contain no Anopheles, the base is a single Perch member that recovers almost nothing there (mimic BA 0.047), and the rule's sum is dominated by validation seen BA, which favours the probe that is best at seen sites. The fine-tuned head has the best mimic BA (0.149) and the lowest validation seen BA (0.611), so the sum rule never selects it. A rule that weights the mimic BA more (or a combination that only lets the head decide for Anopheles classes) was not tested because it would have been chosen after seeing the table.

Not done: the third final seed, extending the spectrogram cache to the 213,646-clip training set, a REF-style probe that uses several windows per clip, and any use of the head for Anopheles only with an Anopheles-specific mimic (impossible with the current data: gambiae and arabiensis have no non-D5 training clip).

---

## 15. Files kept out of git (rebuild instructions)

Everything small (all scripts, run scripts, logs, result JSON, `NOTES.md`, `SUMMARY.md`, the `splits/`, `dashboard/` and `outputs_probe/` folders, and the small prediction files in `outputs_r7/` such as `*_testprobs.npy`, `domq_test_*.npy`, `r16_*.npz`) is committed. Left out (in `.gitignore`, or too large):

| Path (in the working folder) | Size | What it is | How to rebuild |
|---|---|---|---|
| `data/Development_data.zip` | 3.6 GB | the dataset archive | download from Zenodo record 20478577 |
| `CD-MSC/Development_data/` | about 3.8 GB | unzipped audio and metadata | unzip the archive |
| `data/perch_embeddings/` | 799 MB | Perch baseline embeddings and id lists | `python embed_perch.py` (section 10) |
| `data/perch_variants/` | 3.8 GB | Perch `pool_max` and other pooling variants | `python embed_variants.py` |
| `data/perch_aug/` | 17 GB | Perch embeddings of the augmented/whitened views | `python embed_aug.py` |
| `data/birdmae/` | 544 MB | Bird-MAE embeddings (frozen) | `python embed_birdmae.py` |
| `data/birdmae_ft/` | 934 MB | fine-tuned Bird-MAE embeddings (train/val/test) | `python r15_ft.py` (sections 13, 14), `python r17_ft.py` (section 16) |
| `data/bm_fbank/` | 31 GB | cached Bird-MAE spectrograms (fp16 memmaps) | `python r15_cache.py train val test`, then `python r17_cache.py` |
| `data/r18/` | 1.2 GB | masked and filtered Perch / Bird-MAE embeddings of round 18 | `r18_mask_extract.py`, `r18_view_extract.py` (section 17) |
| `models/r18/` | 210 MB | refitted headline member weights | `python r18_fit.py ref`, `bm`, `cat` |
| `data/harm/` | 40 MB | harmonic features | `python embed_harm.py` |
| `models/perch/` | 395 MB | Perch 2.0 ONNX | download the Perch 2.0 `perch_v2_no_dft.onnx` |
| `models/birdmae/` | 1.2 GB | Bird-MAE-Large weights | Hugging Face `DBD-research-group/Bird-MAE-Large`, `model.safetensors` |
| `models/birdmae_ft/` | 1.6 GB | fine-tuned checkpoints (`full2.pt` and `full2_resume.pt` from `r17_ft.py`; `final_K2.pt`, `f4_s*.pt`, `m4_s*.pt`, `m_K*.pt`) | `python r15_ft.py --tag ... --K 2` |
| `outputs_r7/*seedprobs*`, `outputs_r7/*valprobs*` | about 380 MB | per-seed test and validation probabilities of every run | re-run the run scripts (`run_*.sh`, `r7_train.py`, `r9_bird.py`); the ensemble files needed by the final analyses (`REF`, `REFview`, `REFwh`, `BMens`, `BMFens`, `CATFens` test probabilities, `domq_test_*`, `ft_*_testprobs`, `r16_*.npz`) are committed |

The trained REF probe weights are not saved (probes are retrained in minutes from the embeddings).

---

## 16. Round 17: Bird-MAE fine-tune on the full training set, with an Anopheles override (rule committed before the model was trained or any test scoring)

### 16.1 Fixed settings
* Fine-tune (`r17_ft.py --tag full2 --K 2 --epochs 2 --lr_bb 1e-5 --seed 0`): the frozen round 15 recipe (section 13.1) on **all 213,647 training clips** instead of the 31,308-clip subset. One seed. Spectrogram cache extended by `r17_cache.py`.
* A REF-recipe probe on the resulting embeddings is trained and reported as a reference only; it is not part of the rule.

### 16.2 The one combination rule
* `B` = the section 1 headline system: gate[BMens, CATFens, REFwh] on REF, then the uniform-target correction (cap 3, tau 0.15).
* `F` = softmax of the fine-tuned species head, then the same correction.
* Output `F` for a clip if `argmax F` is gambiae or arabiensis **and** `max F > t`; otherwise output `B`.

### 16.3 How the threshold `t` is set (no test data)
False-positive rate (FPR) = share of clips of the *other* species for which the override fires, averaged over the species present. `t` is the smallest value on the grid 0.11, 0.12, ..., 0.99 for which all three hold; if none does, the override is not used:
1. validation clips from D5 (in the 6,000-clip validation cache): FPR <= 2% (protects seen-site accuracy);
2. all 182 validation clips from D1 to D4: FPR <= 5%;
3. the 312 mimic clips of section 13.2 (species at sites where they were not trained), using the round 16 mimic models `m4_s0` and `m4_s1`, mean of the two: FPR <= 5%.

For groups 2 and 3 the correction uses a domain classifier (and, for group 3, species counts) fit without the held-out clips. The limits 2% and 5% were set by a cost argument: an override costs at most (FPR x base recall) on each of the seven other species, so 5% costs at most about 0.15 in summed recall.

**Declared in advance:** the *idea* of trusting the fine-tuned head for gambiae and arabiensis comes from round 15's test scores, so the design is test-informed even though the threshold is not. No held-out data shows gambiae or arabiensis at an unseen site, so the gain cannot be estimated before scoring; only the false positives can be controlled.

### 16.4 Threshold (committed before test scoring)
`python r17_threshold.py full2` gives **t = 0.49**. At that value the false-positive rate is 1.95% on D5 validation clips (the binding limit), 0.30% on D1 to D4 validation clips and 0.55% on the mimic clips. The D5 validation recall obtained through the override is 0.713 for gambiae and 0.176 for arabiensis.
The fine-tuned head alone has validation seen-site BA 0.4715.

### 16.5 Test results (rule and threshold frozen in commits 82ccd9d and 56a9014; negative)
Confidence intervals: block bootstrap, K=100. "Corrected" = uniform-target correction, cap 3, tau 0.15.

| System | Unseen BA | 95% CI | Seen BA | gambiae | arabiensis | aegypti | albopictus | pipiens |
|---|---|---|---|---|---|---|---|---|
| Headline (section 1) | **0.3770** | [0.333, 0.419] | 0.8447 | 0.039 | 0.088 | 0.844 | 0.368 | 0.912 |
| **Round 17 rule, t = 0.49** | 0.3669 | [0.326, 0.406] | 0.8281 | 0.045 | 0.090 | 0.844 | 0.313 | 0.868 |
| Reference: fine-tuned head | 0.1961 | [0.186, 0.206] | 0.7031 | 0.114 | 0.019 | 0.729 | 0.014 | 0.603 |
| Reference: fine-tuned head, corrected | 0.1978 | [0.188, 0.208] | 0.7177 | 0.188 | 0.026 | 0.667 | 0.010 | 0.529 |
| Reference: REF-recipe probe on the embeddings | 0.2692 | [0.222, 0.307] | 0.8973 | 0.039 | 0.001 | 0.026 | 0.303 | 0.912 |
| Reference: same probe, corrected | 0.2908 | [0.238, 0.329] | 0.9026 | 0.040 | 0.001 | 0.036 | 0.260 | 0.941 |

* Rule minus headline: -0.0101, paired block-bootstrap interval [-0.0147, -0.0054]. Blocks per species (1 to 9) are 2, 5, 7, 9, 19, 1, 1, 3, 2, so this interval is probably too narrow.
* The override fires on 3,143 test clips, only 87 of them unseen-site. It gains 0.006 (gambiae) and 0.002 (arabiensis) recall and loses 0.055 (albopictus) and 0.044 (pipiens).
* **The headline stays 0.3770.** The rule was not changed after scoring.

### 16.6 Observations and caveats
* Training on all clips was worse than the 31,308-clip subset for unseen sites: the corrected head scores 0.198 against 0.254 in round 15, and arabiensis recall falls from 0.366 to 0.026. A possible cause, not tested: D5 is 99.4% of the full set against 95.8% of the subset, and the subset draws D5 clips species-balanced. This is one seed, and the number of optimiser steps differs too (6,676 against 978).
* The probe on these embeddings has the higher seen BA (0.903 corrected) but loses aegypti at its unseen site (0.036).
* The false-positive limits held on held-out clips but did not carry over to the unseen test sites for albopictus and pipiens. Groups 2 and 3 are small (182 and 312 clips), and pipiens and albopictus have few non-D5 clips.
* The override idea came from round 15 test scores (section 16.3).
* `r17_score.py` was run twice with the same frozen rule: first for the rule, then again to add the probe rows. The rule's numbers are identical (`r17_score_first.log`, `r17_score.log`).

### 16.7 Parameters, commands and run time
Fine-tune: last 2 of 24 blocks + fc_norm + species and domain heads; AdamW, backbone lr 1e-5, head lr 1e-3, weight decay 1e-4; batch 64 plus 4 clips from each of D1 to D4; 50 warm-up steps then cosine decay; loss CE + 0.01 domain CE + 1.0 MMD (bandwidths 0.5/1/2 x median) + 0.5 CORAL; 2 epochs, 6,676 steps, seed 0. Probe: width 512, 30 epochs, batch 512, lr 1e-3, weight decay 1e-4, dropout 0.1, noise 0.05, feature dropout 0.1, MMD 1.0, CORAL 0.5, 2 seeds.

| Step | Command | Time (RTX, 8 GB) |
|---|---|---|
| Spectrogram cache | `python r17_cache.py` | about 17 min |
| Fine-tune (also exports embeddings) | `bash run_r17.sh` | 88 min training, about 30 min export |
| Threshold | `python r17_threshold.py full2` | under 5 min |
| Reference probe | `python r17_probe.py full2` | about 2 min |
| Scoring | `python r17_score.py full2` | under 1 min |

---

## 17. Round 18: wingbeat or background? Masking test and input filtering (criteria written before any result was seen)

### 17.1 Masking test (validation and training clips only)
**Sample rate.** All D5 clips checked (all 30,334 in validation, 4,000 sampled in training) are 8,000 Hz mono files of 0.62 s. The 44.1 and 48 kHz files are all outside D5. The pipeline brings every clip to 8 kHz first, so nothing exists above 4,000 Hz. A 200 to 4,000 Hz band-stop therefore leaves only 0 to 200 Hz, and the matching band-pass is a high-pass at 200 Hz. Two conditions were added so that more background survives.

| View | Kept | Purpose |
|---|---|---|
| `orig` | all | reference |
| `pass4000` / `stop4000` | 200-4,000 Hz / 0-200 Hz | the requested pair |
| `pass2500` / `stop2500` | 200-2,500 Hz / 0-200 and 2,500-4,000 Hz | keeps background above the main harmonics (but also any harmonics above 2,500 Hz) |
| `floor` | noise with the clip's smoothed floor spectrum and level | background colour only: no tone, no timing |

Clips: 400 D5 validation clips per species for the six species recorded in D5 (1, 2, 3, 4, 5, 7), plus the 182 D1 to D4 validation clips for the domain classifier. Filter details: `r18_lib.py`. Filtered clips are rescaled to the original RMS. The band-stop lowers the strongest wingbeat peak by at least 137 dB in 95% of clips checked.

Systems: the refitted headline system and its members (`r18_fit.py`; the original weights were never saved), the Perch probe (REF), the Bird-MAE probe, and a **read-out trained on each view** (logistic regression on 500 D5 training clips per species). The first group shows what the models *use*; the read-out shows what information is *present*. Chance is 1/6 for the read-out. Each recall is reported with the false-call rate (share of other species' clips given that label), because a model that defaults to one label gets a high recall for it.

**Limit of this test.** D5 is a single site for all six species, so the test cannot show use of the site as such. It shows whether species can be told apart from background, which can only reflect recording-session differences between species. Validation and training clips may come from the same recordings.

### 17.2 Decision criteria (fixed in advance)
* **Part 1 supports band-passing (`bp`)** if, on `stop4000`, the read-out has six-way balanced accuracy of at least 0.25, or the headline or REF has recall minus false-call rate of at least 0.10 for gambiae or arabiensis.
* **It supports noise-floor removal (`nr`)** if the same holds on `floor`.
* **Part 2 selection.** The REF recipe (CORAL; 60 epochs; width 1024; 3 seeds each) is trained on the 31k subset for `clean` and each supported view. Score = mimic BA (section 13.2: species 1, 2, 3, 7 trained only in D5, tested on their 312 non-D5 training clips) + validation seen BA (the 6,000-clip subset). A view passes if its score beats `clean` by more than 0.02, its mimic BA is higher in at least 2 of the 3 members, and its validation seen BA is at most 0.02 lower. If several pass, the best score is taken.
* **Test.** Only if a view passes: the three-member filtered REF with the uniform-target correction (cap 3, tau 0.15) is scored once against 0.3770. Otherwise the test set is not scored.

`bp` = `pass4000`. `nr` = `bp` followed by noise-floor subtraction: floor = time-median STFT magnitude (64 ms window, 75% overlap), then a 400 Hz running 25th percentile over frequency; gain = sqrt(max(1 - (1.5 floor / magnitude)^2, 0.01)). It differs from the round 8 whitening, which *divides* by the smoothed spectrum and so amplifies weak bands; this gain never exceeds 1 and mainly attenuates bins near the floor (the whole clip is then rescaled to its original RMS). On D5 clips it raises the median peak-to-median ratio in 250 to 1,200 Hz by about 3 to 7 dB.

### 17.3 Selection result (committed before test scoring)
Read-out balanced accuracy is 0.416 on `stop4000` and 0.389 on `floor` (chance 0.167), so both `bp` and `nr` were tried.

| View | Score | Mimic BA | Validation seen BA | aegypti | albopictus | quinquefasciatus | pipiens | Members with higher mimic BA |
|---|---|---|---|---|---|---|---|---|
| `clean` | 0.7518 | 0.2560 | 0.4958 | 0.272 | 0.024 | 0.333 | 0.394 | |
| `bp` | 0.7993 | 0.3027 | 0.4965 | 0.333 | 0.012 | 0.250 | 0.615 | 3/3 |
| **`nr`** | **0.8227** | **0.3298** | 0.4928 | 0.272 | 0.012 | 0.333 | 0.702 | 3/3 |

Both pass; **`nr` is frozen**. Almost all of its gain is pipiens; aegypti and quinquefasciatus do not change and albopictus drops slightly. The mimic set is only 312 clips (114, 82, 12 and 104 for the four species) and holds no Anopheles.

### 17.4 Masking results
Six-way balanced accuracy on 2,400 D5 validation clips (chance 0.167). The first three systems were trained on original audio; the read-out was trained on each view.

| View | Headline | Perch (REF) | Bird-MAE | Read-out |
|---|---|---|---|---|
| original | 0.852 | 0.826 | 0.746 | 0.724 |
| wingbeat band only, 200-4,000 Hz | 0.809 | 0.803 | 0.632 | 0.731 |
| wingbeat band removed (0-200 Hz left) | 0.206 | 0.201 | 0.175 | 0.416 |
| 200-2,500 Hz only | 0.560 | 0.549 | 0.645 | 0.694 |
| 200-2,500 Hz removed | 0.155 | 0.154 | 0.195 | 0.525 |
| floor-coloured noise | 0.224 | 0.215 | 0.180 | 0.389 |

Recall / false-call rate per species (recall equal to the false-call rate means no discrimination):

| System | View | aegypti | albopictus | quinquefasciatus | gambiae | arabiensis | pipiens |
|---|---|---|---|---|---|---|---|
| Headline | original | 0.85 / 0.05 | 0.85 / 0.01 | 0.97 / 0.03 | 0.89 / 0.06 | 0.63 / 0.02 | 0.92 / 0.02 |
| Headline | wingbeat band only, 200-4,000 Hz | 0.88 / 0.08 | 0.78 / 0.01 | 0.93 / 0.02 | 0.89 / 0.08 | 0.52 / 0.02 | 0.86 / 0.02 |
| Headline | wingbeat band removed (0-200 Hz left) | 0.31 / 0.26 | 0.47 / 0.44 | 0.28 / 0.06 | 0.00 / 0.00 | 0.00 / 0.00 | 0.17 / 0.19 |
| Perch (REF) | original | 0.86 / 0.06 | 0.79 / 0.01 | 0.96 / 0.03 | 0.90 / 0.07 | 0.59 / 0.02 | 0.86 / 0.02 |
| Perch (REF) | wingbeat band only, 200-4,000 Hz | 0.88 / 0.08 | 0.76 / 0.01 | 0.93 / 0.02 | 0.90 / 0.08 | 0.51 / 0.02 | 0.83 / 0.02 |
| Perch (REF) | wingbeat band removed (0-200 Hz left) | 0.37 / 0.31 | 0.45 / 0.43 | 0.23 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 | 0.16 / 0.19 |
| Bird-MAE | original | 0.75 / 0.09 | 0.73 / 0.02 | 0.95 / 0.05 | 0.77 / 0.08 | 0.49 / 0.03 | 0.78 / 0.03 |
| Bird-MAE | wingbeat band only, 200-4,000 Hz | 0.85 / 0.26 | 0.74 / 0.08 | 0.89 / 0.04 | 0.33 / 0.02 | 0.31 / 0.02 | 0.68 / 0.03 |
| Bird-MAE | wingbeat band removed (0-200 Hz left) | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.09 / 0.05 | 0.96 / 0.94 | 0.00 / 0.00 |
| Read-out | original | 0.65 / 0.07 | 0.78 / 0.03 | 0.83 / 0.04 | 0.65 / 0.06 | 0.61 / 0.08 | 0.82 / 0.05 |
| Read-out | wingbeat band only, 200-4,000 Hz | 0.68 / 0.07 | 0.79 / 0.03 | 0.83 / 0.03 | 0.67 / 0.06 | 0.60 / 0.08 | 0.82 / 0.05 |
| Read-out | wingbeat band removed (0-200 Hz left) | 0.42 / 0.10 | 0.41 / 0.12 | 0.49 / 0.09 | 0.40 / 0.13 | 0.36 / 0.13 | 0.40 / 0.13 |

Domain classifier (trained on original clips), recall per true domain:

| View | D1 | D2 | D3 | D4 | D5 |
|---|---|---|---|---|---|
| original | 0.84 | 0.70 | 0.74 | 0.67 | 1.00 |
| wingbeat band only, 200-4,000 Hz | 0.68 | 0.70 | 0.66 | 0.67 | 1.00 |
| wingbeat band removed (0-200 Hz left) | 0.72 | 0.00 | 0.28 | 0.33 | 0.18 |
| 200-2,500 Hz only | 0.57 | 0.70 | 0.06 | 0.67 | 0.96 |
| 200-2,500 Hz removed | 0.95 | 0.03 | 0.06 | 0.33 | 0.05 |
| floor-coloured noise | 0.61 | 0.87 | 0.34 | 0.00 | 0.93 |

D1 to D4 have only 182 clips together (3 in D4), so their rows are rough.

**Reading.**
* The headline system and REF **mostly use the wingbeat band**. With it removed they are close to chance (0.206 and 0.201) and never call gambiae or arabiensis. With only that band kept, the headline keeps most of its accuracy (0.852 to 0.809).
* The Bird-MAE probe leans more on the part below 200 Hz: band-passing lowers it from 0.746 to 0.632, and gambiae from 0.77 to 0.33. With the band removed it calls almost everything arabiensis (0.96 / 0.94), which is a default label and not recognition.
* Background still **contains** species information: a read-out trained on it reaches 0.416 (0-200 Hz only) and 0.389 (floor-coloured noise). Since all six species share site D5, this must come from session or recording differences. The models trained on full audio make little visible use of it.
* The domain classifier's output changes strongly without the wingbeat band (D5 recall 1.00 to 0.18), and for noise with the clip's floor it still says D5 for 93% of D5 clips.
* Caveats: masked clips are unlike the training audio, so a low score can also mean "unfamiliar input", not only "cue missing". Training and validation clips may share recordings, which would inflate the read-out.
* The refitted members reproduce the stored validation probabilities (maximum difference 0.000, identical labels) for all eight members (`r18_fit_*.log`).

### 17.5 Is `nr` a repeat of the round 8 whitening?
No. Median centred cosine to the clean embedding is 0.902 for `nr` and 0.567 for the whitened view. The whitened view, put through the same selection, scores 0.6997 (mimic BA 0.2034), below `clean` (0.7518), so this check would have rejected it. This comparison was run after `nr` was frozen.

### 17.6 Test result (`nr` frozen in commit 8b9a9c2; scored once; negative)

| System | Unseen BA | 95% CI (block bootstrap, K=100) | Seen BA | aegypti | albopictus | quinquefasciatus | gambiae | arabiensis | pipiens | minimus |
|---|---|---|---|---|---|---|---|---|---|---|
| Headline (section 1) | **0.3770** | [0.333, 0.419] | 0.8447 | 0.844 | 0.368 | 0.260 | 0.039 | 0.088 | 0.912 | 0.747 |
| **Frozen: `nr` REF (31k) + correction** | 0.2283 | [0.205, 0.254] | 0.7535 | 0.266 | 0.217 | 0.347 | 0.160 | 0.257 | 0.809 | 0.000 |
| Reference: clean REF (31k) + correction | 0.2436 | [0.214, 0.271] | 0.7624 | 0.234 | 0.313 | 0.385 | 0.160 | 0.291 | 0.809 | 0.000 |
| Reference: `nr` REF (31k), no correction | 0.2233 | [0.197, 0.251] | 0.7484 | 0.328 | 0.267 | 0.263 | 0.109 | 0.204 | 0.838 | 0.000 |
| Reference: clean REF (31k), no correction | 0.2335 | [0.202, 0.264] | 0.7589 | 0.260 | 0.346 | 0.286 | 0.115 | 0.227 | 0.868 | 0.000 |

* Frozen minus headline: -0.1487 [-0.1803, -0.1159]. **This gap is mostly not the filter**: the headline's REF is trained on all 213,647 clips, while the frozen system uses the 31,308-clip subset with the same number of epochs, so about a seventh of the optimiser steps. The clean 31k REF falls almost as far.
* The filter's own effect is `nr` minus clean on the same 31k clips: **-0.0152 [-0.0327, -0.0002]**, so no gain and possibly a small loss.
* **The headline stays 0.3770.** Nothing was changed after scoring.
* The held-out check misled again: `nr` gained 0.074 on the mimic cells, nearly all from pipiens, but pipiens on the test set was 0.809 with and without the filter.
* The clean 31k REF has higher gambiae and arabiensis recall than the headline (0.160 and 0.291 against 0.039 and 0.088) and loses aegypti and minimus. The subset is species-balanced within D5 and gets fewer steps; which of the two matters was not tested. **This observation comes from test labels and is exploratory.**

### 17.7 Not done
* **PCEN** (item 3): not run, no time. It needs a small CNN or a fine-tune, because both encoders expect their own log-mel input. A slow smoothing constant would be needed so that steady tones survive.
* **Gradient reversal** (item 4): not rerun. The round 14 run was **not** limited to species recorded both in D5 and elsewhere: the adversary saw every training clip of all nine species (`train2`, `args.grl`). Limiting it to species 1, 2, 3 and 7 is an **untested variant**.
* A filtered REF on the full 213,647 clips was not trained, so the filter was not compared with the headline on equal training data.

### 17.8 Parameters, commands and run time
Filters: applied at 8 kHz before resampling to 32 kHz; zero-phase FFT masks with 40 Hz raised-cosine edges, reflection padding of up to 0.2 s, output rescaled to the clip's RMS. `nr` as in 17.2. Probe members: width 512, CORAL 0.5, 30 epochs; width 512, 60 epochs; width 1024, 30 epochs; each MMD 1.0, batch 512, lr 1e-3, weight decay 1e-4, dropout 0.1, noise 0.05, feature dropout 0.1, 3 seeds, no standardisation. Read-out: standardised Perch max-pool embedding, logistic regression, C = 0.01. Correction: uniform target, cap 3, tau 0.15; for the frozen system it uses the domain classifier on the *clean* test embeddings, as in the headline.

| Step | Command | Time (several jobs shared the GPU) |
|---|---|---|
| Refit headline members | `python r18_fit.py ref`, then `bm`, then `cat` | about 65 min |
| Masked embeddings | `python r18_mask_extract.py` | about 16 min |
| Masking scores | `python r18_readout.py`, `python r18_mask_score.py` | about 2 and 5 min |
| Filtered views (train, validation) | `python r18_view_extract.py bp nr` | about 30 min |
| Selection | `python r18_select.py clean bp nr` | about 8 min |
| Test embeddings, one scoring | `python r18_view_extract.py nr --test`, `python r18_test.py` | about 12 and 12 min |
