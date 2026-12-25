---
title: "Dataset Documentation"
subtitle: "Facial Emotional Expression Classification from Face Images"
---

# Choice of dataset

{{include part_candidates.md}}

{{include part_dataset.md}}

# Files made by the preparation script

| File | Content |
|---|---|
| `data/processed/faces.npy` | 7,438 × 5 × 128 × 128 × 3 bytes: aligned faces, blue-green-red order |
| `data/processed/clips.csv` | One row per clip: actor, sentence, label, strength, age, sex, race, votes of the raters, frames with a detected face, split |

The numbers 0 to 5 in the column `label` stand for anger, disgust, fear, happy, neutral and sad.

# Known limits

- **Acted, not felt.** The labels say what an actor was asked to show.
- **Speech.** Actors were talking. Mouth movement from speech is mixed with the expression, and every actor spoke the same twelve sentences.
- **Studio.** One background and frontal faces. Performance on ordinary photographs is unknown.
- **People.** Most actors are Caucasian or African American; other groups are too few for a separate score.
- **Ambiguity.** People themselves agree with the intended label in little more than half of the judgements.

# Permission and privacy

CREMA-D may be used and shared under the Open Database License with attribution. Its authors ask users to fill in the short form linked in the README of the repository. The project package contains example images in figures, the trained weights and the code, but not the videos.

{{include references.md}}
