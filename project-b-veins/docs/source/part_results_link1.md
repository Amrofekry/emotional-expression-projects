## Link 1: the vein map tells who, not what

Two images of the same hand are far more alike than images of two people (Figure @fig-identity, left). The equal error rate is {{vein_identity:DB1.eer|pct}} in Database 1 (95% interval {{vein_identity:DB1.eer_interval.0|pct}} to {{vein_identity:DB1.eer_interval.1|pct}}) and {{vein_identity:DB2.eer|pct}} in Database 2 ({{vein_identity:DB2.eer_interval.0|pct}} to {{vein_identity:DB2.eer_interval.1|pct}}). The most similar image belongs to the same hand in {{vein_identity:DB1.rank1|pct}} and {{vein_identity:DB2.rank1|pct}} of the cases.

![Figure @fig-identity. Left: similarity of vein maps from the same hand and from different people. Right: accuracy for labels that were drawn at random and mean nothing.](figures/04_identity_and_leakage.png)

Every hand then received one of seven labels at random. With images split at random, the classifier "predicts" these meaningless labels with {{vein_identity:DB1.meaningless_labels.random_image_split.0|pct}} and {{vein_identity:DB2.meaningless_labels.random_image_split.0|pct}} accuracy. With people split, it falls to {{vein_identity:DB1.meaningless_labels.split_by_person.0|pct}} and {{vein_identity:DB2.meaningless_labels.split_by_person.0|pct}}; chance is 14.3%.

The high scores come only from recognising the hand. Still images of a person who is also in the training data can therefore produce an excellent and completely false emotion accuracy.
