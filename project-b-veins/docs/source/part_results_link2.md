## Link 2: a real pulse carries a weak trace of the film type

**Is the measurement right?** The heart rate from the pulse wave was compared with the ECG in {{pulse_emotion:pulse_vs_ecg.minutes|,}} minutes from 30 people. Only {{pulse_emotion:pulse_vs_ecg.unusable}} minutes were unusable. In {{pulse_emotion:pulse_vs_ecg.within_2_bpm|pct}} of the others both agree within 2 beats per minute (Figure @fig-pulse).

![Figure @fig-pulse. Left: beats found in one real pulse recording, with the ECG as reference. Right: heart rate from both signals, one dot per minute.](figures/06_pulse_check.png){width=95%}

**Main result.** For people who were not in the training data, the main model names the type of film in {{pulse_emotion:main_logistic.balanced_accuracy|pct}} of the cases (95% interval {{pulse_emotion:main_logistic.interval.0|pct}} to {{pulse_emotion:main_logistic.interval.1|pct}}; chance 25%). None of the 1,000 runs with shuffled labels reached this value, so p {{pulse_emotion:main_logistic.p|p}}, the smallest value this test can give. The area under the ROC curve is {{pulse_emotion:main_logistic.macro_auc|.2f}}, where 0.5 is guessing.

![Figure @fig-emotion. Accuracy with 95% intervals. Left: type of film from the real pulse. Right: control, the quarter of the session in which the film was shown.](figures/07_emotion_from_pulse.png){width=100%}

![Figure @fig-confusion. Answers of the main model for new people, in percent of each row (number of cases). Left: the film was in the training data of other people. Right: the film is new as well.](figures/08_confusion.png){width=85%}

Boring films are recognised best ({{pulse_emotion:main_logistic.recall.boring|pct}}), relaxing films worst ({{pulse_emotion:main_logistic.recall.relaxing|pct}}) (Figure @fig-confusion). The two networks on the pulse wave both score {{learning:real_pulse__pulse_cnn.balanced_accuracy|pct}}, less than the simple models. The random forest scores {{pulse_emotion:forest.balanced_accuracy|pct}} and the support vector machine {{pulse_emotion:svm.balanced_accuracy|pct}}. The logistic regression remains the main result, because it was named in advance; to pick the best of several models after seeing the scores would exaggerate the effect. All experiments are listed in Appendix B.

**Resting minute.** Without subtracting the minute before the film, the score falls to {{pulse_emotion:no_resting_baseline.balanced_accuracy|pct}}. A likely reason is that people differ more from each other than one person differs from film to film.

**Control A, unseen film.** When the test film is new as well, the score is {{pulse_emotion:unseen_film.balanced_accuracy|pct}} ({{pulse_emotion:unseen_film.interval.0|pct}} to {{pulse_emotion:unseen_film.interval.1|pct}}). The interval still excludes chance. The lower score suggests that part of the main result belongs to the particular films, not to their type; the smaller training set may also play a role.

**Control B, order.** The same features do not reveal the quarter of the session: {{pulse_emotion:order_from_change.balanced_accuracy|pct}} ({{pulse_emotion:order_from_change.interval.0|pct}} to {{pulse_emotion:order_from_change.interval.1|pct}}), p {{pulse_emotion:order_from_change.p|p}}. The control passes. The raw pulse gives {{pulse_emotion:order_from_raw.balanced_accuracy|pct}} (p {{pulse_emotion:order_from_raw.p|p}}). Skin temperature, an extra check that was not in the protocol, gives {{pulse_emotion:order_from_temperature.balanced_accuracy|pct}}, *below* chance. This is no sign of a usable order signal; why it lies below chance was not examined. The film order was different for each person; with a fixed order this check would be impossible.

**What changes?** The clearest change is the height of the pulse (Figure @fig-changes). It grows by about 10% in boring films and shrinks by about 15% in amusing and scary films. This would fit a narrowing of the skin vessels during arousal, but the study cannot prove the cause. The average heart rate moves by less than 2 beats per minute.

![Figure @fig-changes. Mean change from the resting minute for seven pulse features, with 95% intervals over people.](figures/09_feature_changes.png){width=100%}
