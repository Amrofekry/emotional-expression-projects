---
title: "Research Proposal"
subtitle: "Facial Emotional Expression Classification from Face Images"
---

# Background and problem

People read faces all the time, and software that recognises expressions is used in research on communication, in animation and in human-computer interaction. Two problems limit what is known about how well it works. Scores are often measured on faces of people the model has already seen, and expressions are often treated as if they revealed feelings, which the evidence does not support [4].

**Problem statement.** Given one still image of a face, decide which of six expressions the person was asked to show, for people the model has never seen, and state how certain the score is.

# Research questions

1. How accurately can a model classify six posed expressions from one image of an unseen person?
2. How much do pretrained deep networks gain over a classical method and over a network trained from nothing?
3. How much is the score inflated when images of one person appear in both training and test data?
4. How does the model compare with people who judged the same clips without sound?
5. Does accuracy differ between groups of people?

# Objectives

- Build a complete, reproducible pipeline from open video data to a working demo.
- Compare five models, from simple to advanced, under one fixed protocol.
- Report every score with an interval over people.
- State clearly what the result does not show.

# Hypotheses

| | Hypothesis | Rejected if |
|---|---|---|
| H1 | The final model is better than chance (16.7%) on unseen actors | The 95% interval includes 16.7% |
| H2 | It is better than HOG with a linear classifier | The interval of the difference includes 0 |
| H3 | ImageNet weights help | The interval of the difference includes 0 |
| H4 | A random split of clips gives a higher score than a split by actor | The leaky score lies inside the interval of the honest one |

# Method in brief

**Data.** CREMA-D [1]: 7,442 clips of 91 actors. 59 actors train the models, 14 guide the choices, 18 are used once for the final test.

**Models.** HOG with a linear classifier; a small CNN; MobileNetV3-Large, ResNet-18 and EfficientNet-B0 with ImageNet weights.

**Scores.** Balanced accuracy is the main score. Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, model size and speed are also reported.

The full protocol was written before training and is in `PROTOCOL.md`.

# Ethics

The data are recordings of adult actors, published for research under an open licence. The project uses no private photographs. The model must not be used to judge, hire, grade or monitor people. In the European Union, systems that infer emotions at work or in education are prohibited, except for medical or safety reasons [30].

# Expected contribution

The project does not aim at a record score. It offers a leak-free result with honest uncertainty, a direct measurement of what a wrong split would have claimed, and a comparison with human judges on the same faces.

# Work plan

| Weeks | Work | Result |
|---|---|---|
| 1–2 | Literature, dataset check, protocol | Proposal |
| 3–4 | Face detection, alignment, split | Prepared data, tests |
| 5–6 | Classical and small-network baselines | First validation scores |
| 7–8 | Pretrained networks, tuning | Frozen recipe |
| 9 | Final test, side experiments | Result files |
| 10–11 | Error analysis, demo, report | Draft report |
| 12 | Presentation and defence | Final delivery |

: Suggested plan for a twelve-week term.

{{include references.md}}
