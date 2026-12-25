---
title: "Dataset Documentation"
subtitle: "Emotional Expression Classification Using Dorsal Hand Veins in NIR Videos"
---

# Data situation

{{include part_dataset.md}}

# Files made by the scripts

| File | Content |
|---|---|
| `data/raw/veins/` | The 1,782 NIR images of [2] |
| `data/raw/case/sub1.npz` to `sub30.npz` | Pulse, ECG and temperature of each person, cut out of the original archive |
| `results/pulse_features.npz` | The seven features for every film and resting minute |
| `data/processed/simulated.npz` | Simulated videos: 240 clips as 8 × 8 tiles, with labels and people |
| `data/processed/control.npz` | Positive control: heart rate set by the label |

# How to add your own videos

Make a table (CSV) with one row per video and run `scripts/07_analyse_videos.py`.

| Column | Meaning |
|---|---|
| `path` | Video file |
| `person` | Code of the person. Never a name |
| `expression` | Label |
| `order` | Position of the recording in the session. Optional, but strongly recommended |

# Known limits

- CASE measures reactions to films, not facial expressions.
- The film type is not proof of a feeling.
- The vein images show healthy volunteers with a controlled camera; they are not video.
- The README of the vein repository mentions four images per hand for Database 2, but the files contain three.

{{include references.md}}
