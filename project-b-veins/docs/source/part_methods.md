## Overview

![Figure @fig-design. Study design: four links, each with a control.](figures/01_study_design.png){width=100%}

The question cannot be answered directly without the labelled videos. The idea depends on a chain, however, and each link can be tested alone. A link "holds" only if its 95% interval excludes chance **and** its controls pass. This rule and the protocol were written before any result was computed (`PROTOCOL.md`).

![Figure @fig-pipeline. The pipeline for a hand video.](figures/02_video_pipeline.png){width=100%}

| Stage | What is done | Why |
|---|---|---|
| Hand region | Otsu threshold, largest bright area; the hand axis turns the image upright; a square of 128 × 128 pixels inside the outline | Same skin area for every person |
| Vein map | CLAHE [29], then the larger Hessian eigenvalue at three scales, in the spirit of [30] | Dark lines of different width stand out |
| Following the hand | Shift and rotation of every second frame against the first, by maximising the enhanced correlation coefficient [31] on local contrast | Movement is the largest disturbance |
| Pulse | Brightness of 8 × 8 tiles, 0.5 to 8 Hz; tiles with a clear rhythm count more | Averaging removes noise; the pulse is not equally strong everywhere |
| Features | Seven numbers per minute (Table @tab-features) | Known meaning, few settings |
| Split | Always by person | The model must not succeed by recognising a hand |

: Table @tab-stages. Stages of the pipeline.

![Figure @fig-steps. Preprocessing of three drawn hands. The study used the real images of [2]; they are not shown because their source states no licence.](figures/03_vein_preprocessing.png){width=80%}

## Mathematics

**Vein map.** At scale $\sigma$ the image is smoothed and its second derivatives form the Hessian matrix $H$, with eigenvalues $\lambda_1 \ge \lambda_2$. A dark line has a large positive curvature across it and almost none along it, so the map is

$$ V(x) = \max_{\sigma \in \{2,3,4\}} \max\left(\lambda_1 - \text{abs}(\lambda_2),\, 0\right) . $$

**Beats.** The strongest frequency between 0.7 and 3 Hz gives the approximate heart rate $f_0$. The wave is then smoothed with a band-pass filter from 0.5 Hz to $2.5 f_0$, and its peaks, at least $0.6/f_0$ apart, are the beats. The smoothing makes the timing robust, but it moves the marks slightly beside the visible tips. The pulse height and the rise time are therefore measured at the smoothed peak, in the same way for every person and film. In the figures and in the demo the marks are drawn on the tips.

**Camera model (simulation).** With $P(t)$ the pulse wave scaled to a beat height of 1, $k$ its strength, $w(x)$ an uneven map of sensitivity, $\ell(t)$ slow light changes, $T_t$ the movement of the hand and $n$ sensor noise,

$$ I(x,t) = T_t\left[\, I_0(x)\,\left(1 - k\, w(x)\, P(t)\right) \ell(t) \right] + n(x,t) . $$

**Pulse from tiles.** For tile $j$ with brightness $b_j(t)$ the signal is $s_j(t) = -\left(b_j(t)/\bar b_j - 1\right)$, because more blood means less light. The wave is a weighted mean, $s = \sum_j q_j s_j / \sum_j q_j$, where $q_j$ is the share of the tile's power near the common heart rate; the weaker half of the tiles gets weight 0.

**Change from rest.** People differ greatly in heart rate. Each feature $f$ enters as the difference $\Delta f = f_\text{film} - f_\text{rest}$ from the minute of blue screen before the film.

| Feature | Meaning |
|---|---|
| Heart rate | Beats per minute |
| SDNN, RMSSD [27] | Spread of the beat intervals; change from beat to beat (log scale) |
| Pulse height, height variation | Median height of the beats (log scale); their relative spread |
| Rise time [28] | Seconds from the foot to the peak of a beat |
| Heart-rate trend | Slope of the heart rate within the minute |

: Table @tab-features. The seven features.

**Permutation test.** Labels are shuffled within each person, the whole leave-one-person-out procedure is repeated 1,000 times, and $p = (1 + m) / (1 + 1000)$, where $m$ is the number of shuffled scores that are at least as high as the observed one.

## Models

| Model | Input | Weights | Reason |
|---|---|---|---|
| Logistic regression (main) | 7 features | 32 | Few people need a simple model |
| Support vector machine, random forest | 7 features | – | Can the relation be non-linear? |
| 1-D CNN | Pulse waves of film and rest | 28,580 | Learns the shape of a beat |
| CNN + GRU [32] | Pulse waves | 27,204 | Adds order in time |
| Video CNN + GRU | 8 × 8 tile video, 15 frames per second | 31,364 | Space, then time |
| 3-D CNN [33] | Same video | 99,164 | Space and time together |

: Table @tab-models. Models. The networks are small on purpose: 240 examples cannot train millions of weights.

![Figure @fig-networks. The four networks.](figures/13_networks.png){width=100%}

Video transformers and optical flow were considered. Transformers need far more data. Flow measures movement, and movement is the disturbance here, not the signal.

All networks use cross-entropy with label smoothing 0.05, AdamW with a one-cycle learning rate up to 0.002, weight decay 0.02, batches of 24, 40 passes, dropout 0.4 and random time crops. These values were fixed beforehand; nothing was tuned on test people. Five folds are grouped by person, and three random seeds are averaged.

## Experiments

**Link 1, anatomy.** Vein maps are compared by their highest correlation within small shifts. The score is the equal error rate (EER), where false matches and false rejections are equally frequent. Then every hand receives a **meaningless** label from 1 to 7, and the same classifier is tested with images split at random and with people split.

**Link 2, physiology.** 30 people × 8 films = 240 cases; chance is 25%. The last minute of each film is used. Controls: (A) the test film was never in training; (B) the same features predict the *quarter of the session* instead of the film type.

**Link 3, camera.** The heart rate found in simulated video is compared with the true one, for six pulse strengths and three recording situations. Then film types are predicted from simulated video. Negative control: one still frame. Positive control: videos whose heart rate is set by the label.

**Link 4, sample size.** Simulated experiments with 20 to 200 people and seven expressions give the smallest true accuracy that would be detected in 80% of the studies.
