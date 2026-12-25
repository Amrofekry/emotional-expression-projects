# Discussion

**Is 58% a good result?** It is three and a half times the score of guessing, and about the level of a single untrained person on the same material. It is also wrong in four of ten cases. For a task in which people disagree, the human score is a better yardstick than 100%.

**The split matters more than the network.** The step from the classical method to the best network adds {{test_results:final_minus_other.hog_linear.difference|pp}} points. The wrong split adds almost twice as much without any improvement. A published score is therefore hard to judge if the report does not say whether the test people were new.

**The limit lies partly in the labels.** The model was asked to find what the actor was told to show. Not every actor showed it clearly. Where people call a "sad" clip neutral, one still image can hardly prove them wrong.

**More tuning would not change the picture.** All settings of ResNet-18 and all three random seeds lie between {{test_results:models.final_seed1.image.balanced_accuracy|pct}} and {{final:image.balanced_accuracy|pct}} on the test. The delivered model is the highest of the three seeds; the average of the three is a little lower. More people in the training data, spontaneous expressions and movement promise more than further settings.
