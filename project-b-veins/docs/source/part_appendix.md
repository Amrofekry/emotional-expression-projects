| Experiment | Balanced accuracy | 95% interval | Chance | p |
|---|---|---|---|---|
| Logistic regression (main) | {{pulse_emotion:main_logistic.balanced_accuracy|pct}} | {{pulse_emotion:main_logistic.interval.0|pct}} to {{pulse_emotion:main_logistic.interval.1|pct}} | 25% | {{pulse_emotion:main_logistic.p|p}} |
| Support vector machine | {{pulse_emotion:svm.balanced_accuracy|pct}} | {{pulse_emotion:svm.interval.0|pct}} to {{pulse_emotion:svm.interval.1|pct}} | 25% | – |
| Random forest | {{pulse_emotion:forest.balanced_accuracy|pct}} | {{pulse_emotion:forest.interval.0|pct}} to {{pulse_emotion:forest.interval.1|pct}} | 25% | – |
| 1-D CNN on the pulse wave | {{learning:real_pulse__pulse_cnn.balanced_accuracy|pct}} | {{learning:real_pulse__pulse_cnn.interval.0|pct}} to {{learning:real_pulse__pulse_cnn.interval.1|pct}} | 25% | – |
| CNN + GRU on the pulse wave | {{learning:real_pulse__pulse_cnn_gru.balanced_accuracy|pct}} | {{learning:real_pulse__pulse_cnn_gru.interval.0|pct}} to {{learning:real_pulse__pulse_cnn_gru.interval.1|pct}} | 25% | – |
| Main model without the resting minute | {{pulse_emotion:no_resting_baseline.balanced_accuracy|pct}} | {{pulse_emotion:no_resting_baseline.interval.0|pct}} to {{pulse_emotion:no_resting_baseline.interval.1|pct}} | 25% | {{pulse_emotion:no_resting_baseline.p|p}} |
| Control A: film not in training | {{pulse_emotion:unseen_film.balanced_accuracy|pct}} | {{pulse_emotion:unseen_film.interval.0|pct}} to {{pulse_emotion:unseen_film.interval.1|pct}} | 25% | – |
| Which of the eight films? | {{pulse_emotion:which_film.balanced_accuracy|pct}} | {{pulse_emotion:which_film.interval.0|pct}} to {{pulse_emotion:which_film.interval.1|pct}} | 12.5% | – |
| Control B: quarter of the session, from change | {{pulse_emotion:order_from_change.balanced_accuracy|pct}} | {{pulse_emotion:order_from_change.interval.0|pct}} to {{pulse_emotion:order_from_change.interval.1|pct}} | 25% | {{pulse_emotion:order_from_change.p|p}} |
| Quarter of the session, from raw features | {{pulse_emotion:order_from_raw.balanced_accuracy|pct}} | {{pulse_emotion:order_from_raw.interval.0|pct}} to {{pulse_emotion:order_from_raw.interval.1|pct}} | 25% | {{pulse_emotion:order_from_raw.p|p}} |
| Quarter of the session, from skin temperature | {{pulse_emotion:order_from_temperature.balanced_accuracy|pct}} | {{pulse_emotion:order_from_temperature.interval.0|pct}} to {{pulse_emotion:order_from_temperature.interval.1|pct}} | 25% | {{pulse_emotion:order_from_temperature.p|p}} |
| Film type, from skin temperature | {{pulse_emotion:emotion_from_temperature.balanced_accuracy|pct}} | {{pulse_emotion:emotion_from_temperature.interval.0|pct}} to {{pulse_emotion:emotion_from_temperature.interval.1|pct}} | 25% | {{pulse_emotion:emotion_from_temperature.p|p}} |

: Table @tab-all. All classical experiments on the real pulse, 30 people, 240 cases.
