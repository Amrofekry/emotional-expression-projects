## Expressions and emotions

Ekman and Friesen found that people in an isolated culture matched photographs of posed expressions to emotional stories in much the same way as people elsewhere [3]. This result supports the idea of a small set of widely recognised expressions. It does not show that an expression reveals an inner state. A later review by five researchers with different theoretical views examined the wider evidence and concluded that the link is not reliable enough for that inference: people express the same emotion in different ways, and the same facial movement occurs in different emotional states [4].

The distinction between **posed** and **spontaneous** expressions matters for any classifier. Krumhuber et al. compared people and a commercial-type classifier on both kinds of video. Both did better on posed expressions; the machine was superior on posed, prototypical displays and similar to people on spontaneous ones [14]. A score on acted data is therefore an upper estimate for daily life.

## From hand-made features to deep learning

Early systems described the face with hand-made features and passed them to a classical classifier; Zeng et al. review this period [5]. Histograms of oriented gradients (HOG) [15] are a strong and fast example. Their limit is that the features are fixed before the data are seen.

Convolutional networks learn their features. The FER-2013 contest made this visible: 35,887 small web images, with human accuracy of about 65% and deep networks near 70% [7]. Barsoum et al. then asked ten people to label each image again and showed that learning from the whole distribution of votes helps, because many expressions are ambiguous [8]. RAF-DB [9] and AffectNet [10] added larger and more varied web images.

In their survey, Li and Deng name two main obstacles: too little training data, which causes overfitting, and variation unrelated to expression, such as lighting, head pose and **identity** [6]. Both shape the design used here. Transfer learning from ImageNet [16] addresses the first. Alignment, augmentation [23] and a split by person address the second.

## Architectures

ResNet adds shortcut connections, so deeper networks can be trained [17]. MobileNetV3 replaces ordinary convolutions with depthwise separable ones and adds channel attention, for use on small devices [18]. EfficientNet scales depth, width and resolution together [19]. Vision Transformers divide the image into patches and use attention; they compete with convolutional networks when pretrained on very large image sets [20].

## Evaluation and fairness

When images of one person occur in both training and test data, a model can succeed by recognising the person. Saeb et al. demonstrated how record-wise splits overstate accuracy compared with subject-wise splits [27]. Kapoor and Narayanan found leakage of this and other kinds in hundreds of published papers across 17 fields [26].

Expression classifiers can also be unequal. Xu et al. measured differences between demographic groups and showed that balanced training data reduce but do not remove them [28]. Rhue found that two commercial services assigned more negative emotions to Black than to White players in official team photographs [29].

## Research gap

Many published scores come from web images without person identity, so a leak between training and test people cannot be excluded. Few studies report how far a score moves when the split is wrong, how uncertain the score is, and how people perform on exactly the same faces. This project reports all three for one open dataset.
