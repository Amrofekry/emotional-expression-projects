# Project B protocol, fixed before any result was computed

**Question.** Can near-infrared (NIR) video of the back of the hand tell which emotional expression a
person was showing?

**What blocks a direct answer.** The one dataset built for this question, BADAWI-AGC (Cairo
University: 200 people, one-minute 60 fps videos of the fisted hand, seven facial expressions), is
shared on request only and was not available here. No other hand-vein video with emotion labels was
found. This study therefore tests, on real open data, each link the idea depends on. It does
**not** report an accuracy for emotion from hand-vein video.

**Link 1: what the vein pattern itself carries.** (1,782 real NIR images, 138 + 113 people)
- Verification test: are two images of the same hand more alike than images of two hands? Score: equal error rate.
- Leakage test: every hand gets a random, meaningless "emotion". Compare a random image split with a
  split by person. A high score in the first would show how a wrong split invents a result.

**Link 2: does the pulse separate emotional conditions in new people?** (CASE: 30 people, 8 films, 4 types)
- The pulse is the established signal that skin video can carry; here it comes from a contact sensor,
  which is cleaner than any camera. The result is a realistic ceiling for pulse-based video methods
  on this task.
- Unit: one person watching one film (240 cases, chance 25%). Window: the last 60 s of the film.
- Main model: logistic regression on pulse features, each expressed as the change from the 60 s of
  blue screen just before the film. Test: leave one person out.
- Main score: balanced accuracy, 95% interval from resampling people, p-value from shuffling labels
  within each person (1,000 times).
- Comparisons: same features without the resting baseline; random forest; support vector machine;
  1-D CNN and CNN + GRU on the pulse wave (people-grouped 5 folds).
- Control A, unseen film: train on one film of each type, test on the other film with new people.
  This separates "emotion type" from "this particular film".
- Control B, recording order: predict *when* in the session a film was shown. If that works, any study
  that records expressions in a fixed order would show a false emotion result.

**Link 3: does the camera keep the pulse?** (simulation; always labelled as such)
- Real vein images are animated with the real CASE pulse waves, plus sensor noise, hand movement and
  slow lighting drift, then sent through the full video pipeline.
- Scores: heart-rate error against the known pulse for several pulse strengths; and the Link 2
  accuracy again, from the recovered signal.
- Negative control: a single frame must score at chance. Positive control: videos whose pulse rate is
  set by the label must score high, or the video network is broken.

**Link 4: is BADAWI-AGC big enough?** Simulated power for 200 people and seven expressions.

**Decision rule.** A link "holds" only if its interval excludes chance *and* its controls pass.
