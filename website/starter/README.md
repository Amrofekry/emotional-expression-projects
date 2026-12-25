# Emotional expression classification: starter code

Two projects that share the same rules and scores: face images, and near-infrared
(NIR) videos of dorsal hand veins.

## Set up

```
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q               # checks that everything works
```

A GPU is only useful for the face network (`--model resnet`).

## Try it on made-up data

```
python scripts/make_synthetic.py
python scripts/train_face.py data/synthetic/faces/manifest.csv

python scripts/extract_veins.py data/synthetic/veins_pulse/manifest.csv
python scripts/train_veins.py data/synthetic/veins_pulse/manifest.csv --model frame
python scripts/train_veins.py data/synthetic/veins_pulse/manifest.csv --model temporal
python scripts/check_confounds.py data/synthetic/veins_pulse/manifest.csv
```

Then repeat the vein commands with `veins_none` and `veins_order`:

| Folder | What is built in | What you should see |
| --- | --- | --- |
| `veins_none` | Nothing related to emotion | Every model near chance (0.143) |
| `veins_pulse` | Emotion changes the pulse rate | `frame` at chance, `temporal` well above it |
| `veins_order` | No emotion, but a fixed recording order while the hand warms up | Scores above chance, and a warning from `check_confounds.py` |

The third case is the trap: a convincing score with no emotion behind it.
Synthetic scores only show that the code works. **Never report them as findings.**

## Use real data

Write a `manifest.csv` with one row per image or video. Paths are relative to the CSV.

```
path,subject_id,emotion,order
videos/017_fear.avi,017,fear,3
```

`order` is the position in which that person's clip was recorded. Only the
confound check needs it. For the KDEF face dataset, `scripts/make_kdef_manifest.py`
builds the manifest from the file names.

After `extract_veins.py`, open `preview.png` and check that the outline follows the
hand. The code assumes a bright hand on a darker background; if yours differs,
change `hand_mask` in `emobio/veins.py`.

## Compare fairly

The baselines are cross-validated over everyone. The networks (`resnet`, `network`)
are tested once, on 20% of the people. To compare the two, rerun the baseline with
`--held-out`, which scores exactly the people the network was tested on. Use the same
`--seed` for both.

## What is where

| File | Purpose |
| --- | --- |
| `emobio/manifest.py` | Reads the CSV and splits **by person** |
| `emobio/evaluate.py` | Scores, confidence interval, permutation test. Do not change it |
| `emobio/classical.py` | Baselines |
| `emobio/veins.py` | Video to signals (brightness, vein contrast, motion) to features |
| `emobio/networks.py` | ResNet-18 for faces, 1-D network for vein signals, training loop |
| `scripts/` | The commands above |

Results go to `results/`: one JSON file and one confusion matrix per model.
