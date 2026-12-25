# Project A protocol, fixed before any model was trained

**Question.** From one still image of a face, how well can a model recognize which of six
expressions an actor was asked to show, when it has never seen that actor?

**Data.** CREMA-D: 7,442 clips, 91 actors, six intended expressions (anger, disgust, fear, happy,
neutral, sad). Four clips that the dataset authors list as damaged are removed.

**Unit.** Five frames per clip, evenly spaced from 10% to 90% of its length. The *image* result uses
the middle frame only. The *clip* result averages the five predicted probabilities.

**Split.** By actor: 59 train, 14 validation, 18 test, balanced for sex and race. No actor is in two sets.

**Main score.** Balanced accuracy of the middle frame on test actors, with a 95% interval from
resampling actors. Chance is 1/6 = 16.7%.

**Also reported.** Accuracy, macro precision, recall and F1, one-vs-rest ROC-AUC, confusion matrix,
per-expression recall, parameters, operations and inference time.

**Models, simplest first.**
1. Edge histograms (HOG) with a linear classifier.
2. A small CNN trained from nothing.
3. MobileNetV3-Large, ResNet-18 and EfficientNet-B0, pretrained on ImageNet and fine-tuned.

A Vision Transformer is not trained: about 4,800 training clips and no GPU do not suit it.

**Training length.** 10 passes over the training clips for pretrained networks, 20 for networks that
start from random weights. The pass with the best validation score is kept.

**Choices are made on validation actors only.** For the pretrained network that validates best, learning
rate (0.0001, 0.0003, 0.001) and then weight decay (0.005, 0.05, 0.2) are searched one after the other.
The final recipe is trained with three random seeds. The test set is scored once, after every choice is
fixed.

**Planned side experiments.**
- No pretraining: same network from random weights.
- Leaky split: same network with clips split at random, to measure how much that inflates the score.
- Humans: the dataset's own raters who saw the face without sound, on the same test clips.
- Groups: score by sex, age, race and intended intensity.

**Comparisons between models** use the paired difference over the same resampled actors.

**Headline model.** The final recipe with seed 0 is the delivered model and gives the headline number.
Seeds 1 and 2 only show how much the score moves by luck.

**Human comparison.** Raters saw the whole silent clip, so they are compared with the clip result.
Each vote counts once; the score is averaged over the six expressions.
