| Run | Validation balanced accuracy |
|---|---|
| HOG + linear classifier | {{choices:validation.hog_linear|pct}} |
| MobileNetV3-Large, first settings | {{choices:validation.base_mobilenet_v3_large|pct}} |
| ResNet-18, first settings | {{choices:validation.base_resnet18|pct}} |
| EfficientNet-B0, first settings | {{choices:validation.base_efficientnet_b0|pct}} |
| Best network, learning rate 0.0001 | {{choices:validation.tune_lr_0.0001|pct}} |
| Best network, learning rate 0.001 | {{choices:validation.tune_lr_0.001|pct}} |
| Best network, weight decay 0.005 | {{choices:validation.tune_wd_0.005|pct}} |
| Best network, weight decay 0.2 | {{choices:validation.tune_wd_0.2|pct}} |

: Table @tab-validation. Every score that was used to make a choice, on the 14 validation actors.
