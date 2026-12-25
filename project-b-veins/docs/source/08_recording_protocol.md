---
title: "Recording Protocol and Data Request"
subtitle: "How to collect hand-vein videos that can answer the question"
---

# Why a protocol

The experiments of this project show three ways to obtain a false result: the same person in training and test, a fixed recording order, and changes of light or temperature. The protocol below removes them. **No recording may start before an ethics committee has approved it.**

# Design

| Item | Rule | Reason |
|---|---|---|
| People | At least 40; better 100 or more | See the power calculation in the report |
| Conditions | Seven expressions and a **neutral** recording before each one | Changes are measured against the person's own rest |
| Order | A different random order for each person, written down | Otherwise time and expression cannot be separated |
| Repeats | Two sessions on different days, if possible | Shows whether an effect is stable |
| What is asked | "Show this expression and hold it", or a film; never mix the two | A shown expression and a felt emotion are different things |
| Check of the expression | Face video, judged by two people who do not know the instruction | The label must be correct |
| Rating | The person rates the feeling after each recording | Separates showing from feeling |

# Recording

1. The person sits for 10 minutes in the room before the first video. Record room and hand temperature before every video.
2. The hand rests as a fist on a fixed support, at heart level, always in the same place.
3. NIR light and camera are fixed. Exposure, gain and focus are set by hand and never changed.
4. 60 frames per second, one minute for each video, 10 or more bits if the camera allows, lossless storage.
5. A pulse sensor on a finger of the **other** hand records at the same time. It shows whether the camera sees the pulse at all.
6. Rest of two minutes between videos.
7. The operator does not say or type the expression where it could appear in the file name seen by the analyst.

# Checks on every recording day

- Run the demo on the first video of each person. The heart rate must agree with the finger sensor within 5 beats per minute.
- Look for brightness jumps and saturated (pure white) skin.
- Write down everything unusual: caffeine, exercise, illness, medicine, cold hands.

# Analysis plan, fixed beforehand

- Main score: balanced accuracy for people who are not in the training set, with `scripts/07_analyse_videos.py`.
- Success: the 95% interval excludes chance, and both controls are at chance.
- One main analysis. Everything else is called exploratory.

# Consent form: points to include

- Purpose, duration and what is recorded.
- Vein patterns can identify a person. How the data are encrypted, who can open them, and when they are deleted.
- Taking part is voluntary; stopping is possible at any time without a reason and without disadvantage.
- Whether data may be shared with other researchers: a separate yes or no.
- Contact of the researchers and of the ethics committee.

# Letter to request BADAWI-AGC

> **To:** Prof. Ahmed Badawi, Cairo University
>
> **Subject:** Request for access to the BADAWI-AGC dataset for a university project
>
> Dear Prof. Badawi,
>
> We are students at [university, department], supervised by [name of supervisor]. We read your article "Gender classification using dorsal NIR hand veins imaging" (*Neural Computing and Applications*, 2025), in which you name emotion detection as future work.
>
> We have built and tested an analysis program for this question. It recovers the pulse from NIR hand video, tests expressions on people who are not in the training data, and includes controls for recording order and hand position. We would like to run it on the emotion videos of BADAWI-AGC, for non-profit academic use only.
>
> We would be grateful for the videos of the back of the hand with their expression labels, and for answers to five questions:
>
> 1. Were the expressions posed or caused by an event, and how were they confirmed?
> 2. Was the order of the seven expressions the same for all participants?
> 3. Were hand temperature and rest time controlled?
> 4. In which format and with which compression were the videos stored?
> 5. For how many participants are all seven videos available?
>
> We will store the data encrypted, will not pass them on, will delete them when the project ends, and will cite your work. We will gladly sign a data agreement and share our results with you.
>
> Yours sincerely,
> [names of students] and [name and signature of supervisor]
