---
title: "Facial Emotional Expression Classification from Face Images"
subtitle: "Project report"
---

**Course:** [course name and code], Spring 2027

**Department and university:** [department], [university]

**Students:** [names and student numbers]

**Supervisor:** [name]

**Date:** [date of submission]

**Statement on the use of AI tools.** The code, the experiments and the first version of this report were made with the help of Claude, an AI assistant by Anthropic. The students are responsible for the content and must check, understand and be able to explain every part. [Adapt this statement to the rules of your university.]

{{page}}

# Abstract {-}

{{include part_abstract.md}}

**Keywords:** facial expression recognition; transfer learning; convolutional neural networks; subject-independent evaluation; data leakage; CREMA-D

{{page}}

**Contents**

{{toc}}

{{page}}

# Introduction

Facial expressions are part of almost every conversation. Programs that recognise them are used in research on communication, in animation and in the study of human-computer interaction. Published scores are often high, but they are hard to compare. Some systems are tested on people who were also in the training data. Many reports give one number without its uncertainty. Few say how well people do on the same images.

This project builds a complete system for six posed expressions and tests it on people it has never seen. It asks not only "how accurate?" but also "how certain?", "compared with whom?" and "what would a careless test have claimed?".

The system names the expression that a face **shows**. It makes no statement about what the person feels.

# Background and literature review

{{include part_literature.md}}

# Problem statement

Given one still image of a face, decide which of six expressions the person was asked to show: anger, disgust, fear, happy, neutral or sad. The person must be unknown to the model. The answer must come with an honest measure of its uncertainty.

# Objectives

1. Build a reproducible pipeline from open video data to a working demo.
2. Compare a classical method, a small network and three pretrained networks under one fixed protocol.
3. Measure how much a wrong split between training and test data inflates the score.
4. Compare the model with people who judged the same clips without sound.
5. Look for differences between groups of people.

# Methodology

{{include part_methods.md}}

# Dataset description

{{include part_candidates.md}}

{{include part_dataset.md}}

# Experimental setup

All choices were made on the 14 validation actors. First, three pretrained networks were trained with the same settings. The best one was then trained with two other learning rates, and after that with two other values of weight decay. The recipe with the best validation score was frozen, and the test set was opened once. That single run also scored the other settings and seeds, for information only; nothing was changed afterwards.

The final recipe was also trained with two more random seeds, to show how much the score moves by luck. The delivered model is the one with seed 0, as fixed in the protocol, whatever the other seeds give.

Four side experiments use the final recipe:

- **No pretraining**: the same network from random weights, with 20 epochs instead of 10.
- **Leaky split**: clips are dealt out at random, so the same actors occur in training and test. This design is wrong on purpose.
- **People**: the crowd raters of CREMA-D who saw the same test clips without sound.
- **Groups**: the score by sex, age, race and intended strength.

One more experiment was not in the protocol and is exploratory: half of the face is hidden, to see which half the model needs.

{{include part_results.md}}

# Limitations

- **Acted expressions.** Actors were asked to show an expression. Spontaneous expressions are weaker and more mixed; accuracy will be lower.
- **One studio.** Every clip has the same background, camera and light. The system was not tested on photographs from daily life.
- **Speech.** Actors were talking, so mouth shapes from speech are mixed with the expression.
- **Few test actors.** 18 people give wide intervals, and groups inside them are smaller still.
- **Limited search.** Only the learning rate and the weight decay were tuned, on one network, because no graphics card was available. A longer search could give a somewhat better model.
- **Single images.** Movement is used only through an average of five frames.
- **Labels.** People themselves disagree about many of these clips.

# Ethical considerations

A face image can identify a person, and a wrong statement about someone's emotion can harm them. An expression does not reveal a feeling [4], so the output must never be used as if it did. The model must not be used to judge, hire, grade, monitor or diagnose people. The European Union prohibits systems that infer emotions at work or in education, except for medical or safety reasons [30].

The training data show adult actors who took part in a published research dataset. The groups in the data are not balanced, and earlier studies found unequal errors between groups in similar systems [28, 29]. The scores by group in this report have wide intervals and cannot prove that the model is fair.

The demo runs on the user's own computer and stores no pictures.

# Conclusion

{{include part_conclusion.md}}

# Future work

1. Train on natural images as well, for example RAF-DB or AffectNet after permission, and test across datasets.
2. Learn from the full distribution of the human votes instead of one label [8].
3. Use movement with a network over time.
4. Record or obtain more test people, so that groups can be compared with useful certainty.
5. Check whether the probabilities can be trusted, and let the system answer "not sure".

{{include references.md}}

# Appendix A. Project files {-}

| Path | Content |
|---|---|
| `PROTOCOL.md` | The rules fixed before training |
| `fer/` | Package: data, faces, HOG, models, training, evaluation, Grad-CAM |
| `scripts/` | Steps 01 to 06, `run_experiments.py`, `predict.py` |
| `app.py`, `model/` | Demo and the delivered model |
| `runs/`, `results/`, `figures/` | Training histories, result files, figures |
| `tests/` | Tests with known answers |

# Appendix B. All validation scores {-}

{{include part_appendix.md}}

# Appendix C. Commands {-}

The document "Reproducibility Instructions" lists every command in order.
