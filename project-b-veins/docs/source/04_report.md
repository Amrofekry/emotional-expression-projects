---
title: "Emotional Expression Classification Using Dorsal Hand Veins in NIR Videos"
subtitle: "Project report: a feasibility study"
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

**Keywords:** dorsal hand veins; near-infrared video; photoplethysmography; emotion recognition; subject-independent evaluation; data leakage; feasibility study

{{page}}

**Contents**

{{toc}}

{{page}}

# Introduction

Near-infrared (NIR) cameras make the veins on the back of the hand visible. The method is cheap, needs no contact and works in the dark. It is used to recognise people. A new idea is to use the same videos to tell which emotional expression a person is showing.

The idea is attractive, and it is also easy to get wrong. The most visible information in the image, the vein pattern, is anatomy. It tells who the person is, not what the person expresses. If a program is trained and tested on the same people, or if the expressions were always recorded in the same order, it can reach a high accuracy without any relation to emotion.

The only dataset that fits the question is shared on request and was not available for this work. This report therefore does **not** give an accuracy for emotion from hand-vein video. It tests, one by one, the links on which the idea depends. It also delivers an analysis program that is ready for the real videos.

# Background and literature review

{{include part_literature.md}}

{{include part_evidence.md}}

# Problem statement

Decide whether NIR video of the back of the hand can carry information about the emotional expression of a person the model has never seen, and which conditions a study must meet to prove it.

# Objectives

1. Measure what a still vein image carries, and whether it can create a false emotion result.
2. Test whether a real pulse separates emotional conditions in new people.
3. Find out how strong the pulse must be in a video to survive noise and hand movement.
4. Calculate how large an effect 200 people could reveal.
5. Deliver software and a recording protocol for the real experiment.

# Methodology

{{include part_methods.md}}

# Dataset description

{{include part_dataset.md}}

# Experimental setup

The protocol was fixed before any result was computed. All splits are made by person. Intervals are 95% bootstrap intervals from resampling people 2,000 times (200 times for the equal error rate). Every p-value comes from 1,000 shuffles within people. Network settings were fixed beforehand and not tuned.

One part of the video pipeline was changed after a first trial of the simulation: the method that follows the hand. The first version (phase correlation) lost restless hands. It was replaced by alignment with the enhanced correlation coefficient. The choice was made by the error against the **known** simulated movement, not by any emotion result, and all simulations were then run again from the beginning.

The program ran on a computer with 4 processor cores at 2.8 GHz and no graphics card.

{{include part_results.md}}

# Limitations

- **No hand-vein videos with expression labels.** The main question stays open.
- **Films, not expressions.** Link 2 uses emotional films. Watching a film for minutes is a stronger and longer event than holding a facial expression, so the effect of an expression may be smaller.
- **Contact sensor, not camera.** The pulse in Link 2 is cleaner than any camera signal.
- **Film type is not emotion type.** There are only two films of each type. Differences may come from the single films.
- **Simulation.** Link 3 shows what the pipeline can recover under the assumed camera model. The film-type test used the strongest pulse only. Real skin, lamps and video compression add effects that the model leaves out.
- **Vein width was not tested.** We found no open video that shows the veins of the same person over time in different emotional states.
- **Thirty people** are few. Intervals are wide, and small effects would be missed.
- **Region of interest.** It was checked by eye on sample images, not against hand-drawn outlines.

# Ethical considerations

Vein patterns are biometric identifiers. Unlike a password, they cannot be changed after a leak. Videos must be stored encrypted, and names must be replaced by codes. New recordings need approval by an ethics committee and written consent.

A system that claims to read emotion from a hand can harm people even if it works no better than chance, because others may believe it. For this reason the demo shows the vein map, the pulse and the heart rate, and names no emotion. The European Union prohibits systems that infer emotions at work or in education, except for medical or safety reasons [38].

The vein images used here come from an open repository without a stated licence. They are not passed on with this project, and the figures of this public copy show drawn hands instead.

# Conclusion

{{include part_conclusion.md}}

# Future work

1. Obtain BADAWI-AGC and run `scripts/07_analyse_videos.py` on it. The letter of request is in the document "Recording Protocol and Data Request".
2. If the order of its expressions was fixed, record a new set with a random order and a pulse sensor on the other hand.
3. Measure vein width over time as a second signal, together with skin temperature.
4. Test the effect of real video compression on the pulse.
5. Compare posed expressions with emotional films in the same people.

{{include references.md}}

# Appendix A. Project files {-}

| Path | Content |
|---|---|
| `PROTOCOL.md` | The rules fixed before the results |
| `veinemo/` | Package: hand region, vein map, pulse, video, simulation, networks, evaluation |
| `scripts/` | Steps 01 to 08 and `make_example.py` |
| `app.py` | Demo |
| `results/`, `figures/` | Result files and figures |
| `tests/` | Tests with known answers |

# Appendix B. All results of Link 2 {-}

{{include part_appendix.md}}

# Appendix C. Commands {-}

The document "Reproducibility Instructions" lists every command in order.
