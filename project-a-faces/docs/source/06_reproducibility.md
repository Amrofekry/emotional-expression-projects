---
title: "Reproducibility Instructions"
subtitle: "Facial Emotional Expression Classification from Face Images"
---

# Run everything again

```
python scripts/01_download.py      # CREMA-D videos, checked against their checksums (about 1.7 GB)
python scripts/02_prepare.py       # faces, clips.csv and the split by actor
python scripts/run_experiments.py  # all trainings and choices; stops before the test
python scripts/05_test.py FINAL    # FINAL is the name printed by the step before
python scripts/06_figures.py       # every figure of the report
python docs/build.py               # Word and PDF documents, with numbers read from results/
```

`run_experiments.py` can be stopped and started again; it goes on after the last complete epoch. To train one network only, use `python scripts/04_train.py NAME --model resnet18`.

# What each step needs

| Step | Time on 4 processor cores | Writes |
|---|---|---|
| Download | Depends on the connection | `data/raw/` |
| Prepare | About 10 minutes | `data/processed/` |
| Trainings | Several hours | `runs/`, `logs/`, `results/choices.json` |
| Test | A few minutes | `results/test_results.json`, `results/predictions_test.npz` |
| Figures | About 1 minute | `figures/` |

: Times are approximate and were noted on a shared machine.

# What makes the result repeatable

- **Fixed seeds** for the split, the first weights, the order of clips, the augmentation and dropout.
- **Pinned versions** in `requirements.txt`.
- **Written protocol** (`PROTOCOL.md`), fixed before training.
- **One test.** `05_test.py` was run on the test actors once, after all choices were saved in `results/choices.json`. It was repeated later only in a clean copy of the project, to check that the delivered model gives the same numbers.
- **No typed numbers.** The report reads every measured value from the files in `results/`.

A different processor, thread count or PyTorch version can change the last digits, because the order of additions changes. The three seeds in the report show how large such luck can be.

# Tests

`python -m pytest -q` checks known answers: actors never cross sets, eyes land at the planned place, colours are in the right order, the HOG code sees edge directions, each network gives six outputs, training learns an easy task, an interrupted training gives exactly the same weights, and the scores are correct for perfect and useless predictions.
