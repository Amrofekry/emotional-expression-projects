---
title: "Viva Questions with Model Answers"
subtitle: "Emotional Expression Classification Using Dorsal Hand Veins in NIR Videos"
---

Learn the ideas, not the sentences. An examiner will ask "why?" after every answer.

# The problem

**1. Can you classify emotions from hand veins?**
We do not know, and nobody has shown it. The only suitable dataset is shared on request and we did not have it. We tested the links on which the idea depends. We report no accuracy for emotion from hand-vein video.

**2. Then what is your contribution?**
Four measured answers, a list of errors that would create a false result, a tested program that is ready for the real videos, and a recording protocol.

**3. Does the vein pattern change with emotion?**
There is no evidence for that. The pattern is anatomy. The width of the veins can change, because nerves and temperature act on the vein wall, but this has not been linked to single expressions.

**4. Which signal could carry emotion, then?**
Something that changes over time: the pulse, the filling of the skin vessels, or the vein width. The pulse is the best established one, so we studied it.

**5. Expression or emotion: which one do you mean?**
An expression is what the face shows. An emotion is what the person experiences. They are related but not the same. The target dataset has labels for expressions; the open pulse data have labels for the type of film.

# Physiology and optics

**6. Why near-infrared light?**
It passes through skin better than visible light, and blood in the veins absorbs it more than the tissue around. The veins therefore look dark.

**7. How can a camera see the pulse?**
With each beat the light returned by the skin changes slightly. Averaging many pixels makes this small change visible. Whether it comes from more blood or from tissue pressed by the arteries is still discussed.

**8. Do veins pulse?**
Hardly. The pulse in skin comes from arteries and small vessels. This is why the program uses the brightness of the whole skin area, not only the veins.

**9. Which other things change the signal?**
Hand movement, light, room and skin temperature, caffeine, exercise, illness, age and time since the start of the session.

# Method

**10. What is leave-one-person-out testing?**
The model is trained on 29 people and tested on the one left out. This is repeated 30 times. The model never sees the test person.

**11. What does your experiment with meaningless labels show?**
We gave every hand a random label from 1 to 7. With images split at random, the classifier reached {{vein_identity:DB1.meaningless_labels.random_image_split.0|pct}}. With people split, it reached {{vein_identity:DB1.meaningless_labels.split_by_person.0|pct}}, which is chance. The first number is pure recognition of the hand. A study that splits images at random could report it as "emotion accuracy".

**12. How do you find the heart beats?**
The wave is filtered, its strongest frequency between 42 and 180 beats per minute is found, and peaks are searched at about that distance. Against the ECG, {{pulse_emotion:pulse_vs_ecg.within_2_bpm|pct}} of the usable minutes agree within 2 beats per minute.

**13. Why do you subtract the resting minute?**
One person has a resting heart rate of 60, another of 85. This difference between people is larger than any effect of a film. The change from the person's own rest removes it.

**14. What is a permutation test?**
We shuffle the labels within each person, repeat the whole analysis 1,000 times and count how often chance does at least as well as our result. That share is the p-value.

**15. Why is logistic regression the main model and not a deep network?**
There are 240 cases from 30 people. A simple model with seven meaningful inputs suits this amount. The networks were tested too, and the report shows their scores next to it.

**16. How does the program follow the hand?**
It aligns every second frame with the first one by shift and rotation. It maximises the correlation of local contrast, so slow changes of light do not disturb it.

**17. Explain a GRU in one minute.**
It reads the signal step by step and keeps a memory. An update gate decides how much of the memory is replaced, and a reset gate decides how much of the past is used for the new content.

**18. Why a 3-D CNN as well?**
Its filters extend over height, width and time, so it can learn a local change of brightness directly. It needs more weights than the CNN with a GRU.

# Results

**19. What did you find with the real pulse?**
The film type was recognised in {{pulse_emotion:main_logistic.balanced_accuracy|pct}} of the cases (95% interval {{pulse_emotion:main_logistic.interval.0|pct}} to {{pulse_emotion:main_logistic.interval.1|pct}}); chance is 25%. When the film itself was also new, the score was {{pulse_emotion:unseen_film.balanced_accuracy|pct}} ({{pulse_emotion:unseen_film.interval.0|pct}} to {{pulse_emotion:unseen_film.interval.1|pct}}).

**20. Is that good enough for an application?**
No. Most single answers would be wrong.

**21. Does it prove that emotions change the pulse?**
It shows a relation between film type and pulse in this group. Films also differ in length, loudness and movement, so the emotion need not be the cause.

**22. Why did you simulate videos?**
We found no open video with both the hand and a known pulse. In a simulation the true pulse is known, so the error of the pipeline can be measured. The result depends on the assumed camera model, and every figure says "simulated".

**23. What are the positive and the negative control?**
Positive: the label sets the heart rate, so a working network must succeed. If it fails, the network is broken. Negative: one still frame contains no change over time, so it must score at chance.

**24. Your video networks stayed at chance. Is your code broken?**
No. In the positive control, where the label sets the heart rate, the same networks reach {{learning:positive_control__video_cnn_gru.balanced_accuracy|pct}} and {{learning:positive_control__video_3d_cnn.balanced_accuracy|pct}}. With the real, weak differences they learn the 240 training clips by heart. The simple pulse features reach {{learning:simulated_video_features.balanced_accuracy|pct}}, because we told them what to measure.

**25. How many people does a real study need?**
With 200 people and seven expressions, a true accuracy of about {{power:smallest_accuracy_with_80_percent_power.200|pct}} would be found in 80% of the studies; chance is 14.3%. With 40 people it would have to be about {{power:smallest_accuracy_with_80_percent_power.40|pct}}. This is about proving that an effect exists, not about being useful.

# Critical questions

**26. If BADAWI-AGC arrives and gives 60%, do you believe it?**
Only if the test people were new, a single still frame scores at chance, and the recording order cannot explain it. We would check these three first.

**27. Why is a fixed recording order a problem?**
If everybody shows anger first and surprise last, then "first" and "anger" are the same thing. The hand relaxes, warms or cools during the session, and a model can learn the time instead of the expression.

**28. What about privacy?**
Vein patterns identify people and cannot be changed. The data must be encrypted, names replaced by codes, and consent given in writing. We do not pass on the vein images.

**29. Which part did you make yourselves, and which part comes from others?**
Answer honestly. From others: the vein images, the CASE recordings and the libraries. The code and the first report were made with an AI assistant. Explain what you checked, changed and understood.
