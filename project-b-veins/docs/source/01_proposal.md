---
title: "Research Proposal"
subtitle: "Emotional Expression Classification Using Dorsal Hand Veins in NIR Videos: A Feasibility Study"
---

# Background and problem

Near-infrared cameras show the veins on the back of the hand. The pattern is used to recognise people [5]. Badawi et al. recorded NIR hand videos of 200 people during seven facial expressions and suggested emotion detection as future work [1]. Nobody has yet shown that it can work.

**Problem statement.** Decide whether NIR video of the back of the hand can carry information about the emotional expression of a person the model has never seen, and which conditions a study must meet to prove it.

{{include part_evidence.md}}

# The open problem

The only dataset that fits is available on request and was not available here. The project is therefore a **feasibility study**. It reports no accuracy for emotion from hand-vein video, and it delivers software that is ready for the videos.

# Research questions

1. What does the still vein image carry, and can it create a false emotion result?
2. Does a real pulse separate emotional conditions in new people?
3. How strong must the pulse be in the video to survive noise and hand movement?
4. How large an effect could 200 people reveal?

# Hypotheses

| | Hypothesis | Rejected if |
|---|---|---|
| H1 | A random split of images gives a high score even for meaningless labels, and a split by person does not | The two scores are alike |
| H2 | Pulse features separate four film types in new people | The 95% interval includes 25% |
| H3 | The pulse is recovered from video of a hand held still | Heart rate is wrong by 5 beats per minute or more in most videos |

# Objectives

- Test each link with real open data where it exists, and with labelled simulation where it does not.
- Give every test a control that can expose a false result.
- Deliver a complete analysis program for real hand videos, checked on videos with known answers.
- Write a recording protocol that avoids the errors found.

# Method in brief

**Data.** 1,782 real NIR vein images [2]; real pulse of 30 people during eight emotional films [3]; simulated videos that combine both.

**Models.** Logistic regression on seven pulse features is the main model. A support vector machine, a random forest, a 1-D CNN, a CNN + GRU, a video CNN + GRU and a 3-D CNN are compared with it.

**Scores.** Balanced accuracy with intervals from resampling people, permutation tests, equal error rate and heart-rate error.

# Ethics

Vein patterns are biometric identifiers, and emotion recognition is sensitive. New recordings need approval by an ethics committee and written consent. The software names no emotion for an individual person. In the European Union, systems that infer emotions at work or in education are prohibited, except for medical or safety reasons [38].

# Work plan

| Weeks | Work | Result |
|---|---|---|
| 1–2 | Literature, data search, protocol; request for the dataset | Proposal |
| 3–4 | Hand region, vein map, Link 1 | Identity and leakage results |
| 5–6 | Pulse processing, check against ECG, Link 2 | Pulse results and controls |
| 7–8 | Simulation, Link 3 | Limits of the camera |
| 9 | Networks, Link 4 | Learning results, power |
| 10–11 | Report, demo; analysis of the real videos if they have arrived | Draft report |
| 12 | Presentation and defence | Final delivery |

: Suggested plan for a twelve-week term.

{{include references.md}}
