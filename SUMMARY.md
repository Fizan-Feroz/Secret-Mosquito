# Progress summary (2026-12-16)

**Goal:** raise balanced accuracy on unseen recording sites when classifying 9 mosquito species from audio.

## Done

- Proposal reviewed. BioDCASE 2026 dataset (271,380 clips) downloaded and verified.
- Official CNN baseline reproduced (seed 42).
- Perch 2.0 encoder set up on the RTX 2070 Super.
- Live dashboard: http://100.108.223.12:8765/index.html

## Scores (test set, balanced accuracy)

| Model | Seen | Unseen |
|---|---|---|
| Our baseline, seed 42, best checkpoint | 0.882 | 0.161 |
| Released baseline, seed 42 | 0.881 | 0.156 |
| Paper: linear probe on Perch (target) | - | 0.241 |
| Paper: Perch + alignment + augmentation (target) | - | 0.296 |

## In progress

- Perch embeddings of all clips: about half of the training split done at the time of writing.

## Next

1. Linear probe on the embeddings, to check the setup against 0.241.
2. Add MMD alignment and augmentation.
3. Try further gains: balanced sampling, combined encoders, seed ensembles.

Methods are to be chosen on held-out-site validation, not on the test set.

## More detail

Full notes are in [NOTES.md](NOTES.md).
