# Discussion

**The most important finding is a warning.** Labels without any meaning were "predicted" almost perfectly when images were split at random. The same happened with frames of simulated video. A high accuracy for emotion from hand-vein images says nothing until it is shown that no person occurs in both training and test.

**The pulse carries something, but little.** The main result is clearly above chance, and the control for recording order passes. Yet more than six of ten answers are wrong, and the score falls when the film is new. The changes behind it are averages over people. This agrees with the largest meta-analysis, which found average changes with large variation and no fixed bodily pattern for each emotion [20].

**The result is not about emotion alone.** The films differ in length, sound, tempo and content. The label says which type of film was shown, not what a person felt. The study therefore shows an association between film type and pulse in this group. It does not show that an emotion caused the change.

**A camera makes it harder.** The contact sensor in Link 2 is cleaner than any camera, so its result is an optimistic guide for video. In the simulation the pulse survives if the hand is still and the pulse is strong enough. How strong it is at the back of the hand in NIR light must be measured on real videos.

**Bigger networks are not the answer here.** Simple features with a known meaning did better than every network. The networks failed on simulated video although they can read a pulse rhythm, most likely because 240 clips are too few for them. For a first study on real videos, pulse features should be the main method and networks a comparison.

**What it means for facial expressions.** Watching a film for minutes is a longer and probably stronger event than holding a facial expression. Whether a posed expression changes the pulse enough is open. We therefore expect a small effect in BADAWI-AGC, if there is one. The study is large enough to find a small effect, but a small effect would not make a useful classifier.

**Two practical rules follow.** First, the order of the expressions must be random. If everyone shows "anger" first, a slow drift in temperature or posture looks like emotion, and no analysis can repair it. Second, every study should report a still-frame control. If one frame alone predicts the expression, the model uses something other than the pulse.
