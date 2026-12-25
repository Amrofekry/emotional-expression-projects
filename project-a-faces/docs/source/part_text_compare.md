The delivered model is better than the classical baseline and the small CNN; both intervals exclude zero. Its lead over MobileNetV3 and EfficientNet-B0 is smaller than the uncertainty of this test, so the data do not show which pretrained network is best. MobileNetV3 is more than twice as fast as ResNet-18 and would be a sensible choice for a slow device.

Even the classical method with edge histograms scores {{test_results:models.hog_linear.image.balanced_accuracy|pct}}. Deep learning adds about seven points to this. It does not change the difficulty of the task.

The delivered model scored {{choices:validation.base_resnet18|pct}} on the validation actors and {{final:image.balanced_accuracy|pct}} on the test actors. Such a fall is expected: the model was chosen because it did well on the validation actors, and 14 or 18 people are few. This is the reason for a separate test set.
