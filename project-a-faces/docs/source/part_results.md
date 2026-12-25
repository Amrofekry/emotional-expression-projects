# Results

## Main result

On {{final:image.clips|,}} images of 18 actors who were never seen before, the delivered model reaches a balanced accuracy of **{{final:image.balanced_accuracy|pct}}** (95% interval {{final:image.interval.0|pct}} to {{final:image.interval.1|pct}}; chance 16.7%). Table @tab-main gives all scores.

| Score | One image | Five images of the clip |
|---|---|---|
| Balanced accuracy | {{final:image.balanced_accuracy|pct}} ({{final:image.interval.0|pct}} to {{final:image.interval.1|pct}}) | {{final:clip.balanced_accuracy|pct}} ({{final:clip.interval.0|pct}} to {{final:clip.interval.1|pct}}) |
| Accuracy | {{final:image.accuracy|pct}} | {{final:clip.accuracy|pct}} |
| Macro precision | {{final:image.macro_precision|pct}} | {{final:clip.macro_precision|pct}} |
| Macro recall | {{final:image.macro_recall|pct}} | {{final:clip.macro_recall|pct}} |
| Macro F1 | {{final:image.macro_f1|pct}} | {{final:clip.macro_f1|pct}} |
| Macro ROC-AUC | {{final:image.macro_auc|.3f}} | {{final:clip.macro_auc|.3f}} |

: Table @tab-main. Scores of the delivered model on the test actors.

The average of five images changes the score by {{test_results:clip_minus_image.difference|pp}} percentage points against one image ({{test_results:clip_minus_image.interval.0|pp}} to {{test_results:clip_minus_image.interval.1|pp}}), which may be chance.

With two other random seeds the same recipe gives {{test_results:models.final_seed1.image.balanced_accuracy|pct}} and {{test_results:models.final_seed2.image.balanced_accuracy|pct}}.

## Training and choice of the model

Figure @fig-curves shows the training. On the validation actors ResNet-18 was the best pretrained network ({{choices:validation.base_resnet18|pct}}). Neither the other learning rates nor the other values of weight decay did better (Figure @fig-tuning, Appendix B), so the first settings were kept. The differences between the settings are very small, less than half a point for the best four.

![Figure @fig-curves. Loss and balanced accuracy during training. The orange dot marks the epoch that was kept.](figures/06_training_curves.png){width=100%}

![Figure @fig-tuning. Search for the learning rate and the weight decay on the validation actors.](figures/07_tuning.png){width=85%}

## Comparison of the models

| Model | One image | 95% interval | Five images | Delivered model minus this one | Time per face |
|---|---|---|---|---|---|
| HOG + linear classifier | {{test_results:models.hog_linear.image.balanced_accuracy|pct}} | {{test_results:models.hog_linear.image.interval.0|pct}} to {{test_results:models.hog_linear.image.interval.1|pct}} | {{test_results:models.hog_linear.clip.balanced_accuracy|pct}} | {{test_results:final_minus_other.hog_linear.difference|pp}} ({{test_results:final_minus_other.hog_linear.interval.0|pp}} to {{test_results:final_minus_other.hog_linear.interval.1|pp}}) | – |
| Small CNN | {{test_results:models.base_small_cnn.image.balanced_accuracy|pct}} | {{test_results:models.base_small_cnn.image.interval.0|pct}} to {{test_results:models.base_small_cnn.image.interval.1|pct}} | {{test_results:models.base_small_cnn.clip.balanced_accuracy|pct}} | {{test_results:final_minus_other.base_small_cnn.difference|pp}} ({{test_results:final_minus_other.base_small_cnn.interval.0|pp}} to {{test_results:final_minus_other.base_small_cnn.interval.1|pp}}) | {{test_results:models.base_small_cnn.ms_per_face|.0f}} ms |
| MobileNetV3-Large | {{test_results:models.base_mobilenet_v3_large.image.balanced_accuracy|pct}} | {{test_results:models.base_mobilenet_v3_large.image.interval.0|pct}} to {{test_results:models.base_mobilenet_v3_large.image.interval.1|pct}} | {{test_results:models.base_mobilenet_v3_large.clip.balanced_accuracy|pct}} | {{test_results:final_minus_other.base_mobilenet_v3_large.difference|pp}} ({{test_results:final_minus_other.base_mobilenet_v3_large.interval.0|pp}} to {{test_results:final_minus_other.base_mobilenet_v3_large.interval.1|pp}}) | {{test_results:models.base_mobilenet_v3_large.ms_per_face|.0f}} ms |
| EfficientNet-B0 | {{test_results:models.base_efficientnet_b0.image.balanced_accuracy|pct}} | {{test_results:models.base_efficientnet_b0.image.interval.0|pct}} to {{test_results:models.base_efficientnet_b0.image.interval.1|pct}} | {{test_results:models.base_efficientnet_b0.clip.balanced_accuracy|pct}} | {{test_results:final_minus_other.base_efficientnet_b0.difference|pp}} ({{test_results:final_minus_other.base_efficientnet_b0.interval.0|pp}} to {{test_results:final_minus_other.base_efficientnet_b0.interval.1|pp}}) | {{test_results:models.base_efficientnet_b0.ms_per_face|.0f}} ms |
| **ResNet-18 (delivered)** | {{final:image.balanced_accuracy|pct}} | {{final:image.interval.0|pct}} to {{final:image.interval.1|pct}} | {{final:clip.balanced_accuracy|pct}} | – | {{test_results:models.base_resnet18.ms_per_face|.0f}} ms |

: Table @tab-compare. All models on the test actors. Differences in percentage points on the same resampled actors. Time on one processor core, without face detection.

![Figure @fig-compare. Left: balanced accuracy with 95% intervals. Right: accuracy against time; the area of a circle shows the number of weights.](figures/08_model_comparison.png){width=100%}

{{include part_text_compare.md}}

## Expressions and errors

| Expression | Precision | Recall | F1 | ROC-AUC | Recall of one human rater |
|---|---|---|---|---|---|
| Anger | {{final:image.per_class.anger.precision|pct}} | {{final:image.per_class.anger.recall|pct}} | {{final:image.per_class.anger.f1|pct}} | {{final:image.per_class.anger.auc|.2f}} | {{test_results:humans.recall.anger|pct}} |
| Disgust | {{final:image.per_class.disgust.precision|pct}} | {{final:image.per_class.disgust.recall|pct}} | {{final:image.per_class.disgust.f1|pct}} | {{final:image.per_class.disgust.auc|.2f}} | {{test_results:humans.recall.disgust|pct}} |
| Fear | {{final:image.per_class.fear.precision|pct}} | {{final:image.per_class.fear.recall|pct}} | {{final:image.per_class.fear.f1|pct}} | {{final:image.per_class.fear.auc|.2f}} | {{test_results:humans.recall.fear|pct}} |
| Happy | {{final:image.per_class.happy.precision|pct}} | {{final:image.per_class.happy.recall|pct}} | {{final:image.per_class.happy.f1|pct}} | {{final:image.per_class.happy.auc|.2f}} | {{test_results:humans.recall.happy|pct}} |
| Neutral | {{final:image.per_class.neutral.precision|pct}} | {{final:image.per_class.neutral.recall|pct}} | {{final:image.per_class.neutral.f1|pct}} | {{final:image.per_class.neutral.auc|.2f}} | {{test_results:humans.recall.neutral|pct}} |
| Sad | {{final:image.per_class.sad.precision|pct}} | {{final:image.per_class.sad.recall|pct}} | {{final:image.per_class.sad.f1|pct}} | {{final:image.per_class.sad.auc|.2f}} | {{test_results:humans.recall.sad|pct}} |

: Table @tab-classes. Scores per expression, one image. The raters saw the whole silent clip.

![Figure @fig-confusion. Answers for the test clips in percent of each row. Left: the delivered model with five images per clip. Right: single human raters who saw the clip without sound.](figures/09_confusion_model_and_humans.png){width=100%}

![Figure @fig-roc. ROC curves of the delivered model, one expression against the rest.](figures/10_roc.png){width=60%}

{{include part_text_errors.md}}

## People and side experiments

![Figure @fig-side. Side experiments on the test set. The leaky split has its own test clips and is wrong on purpose. The two rows with a hidden half of the face are exploratory.](figures/11_side_experiments.png){width=80%}

{{include part_text_side.md}}

## Groups of people

![Figure @fig-groups. Balanced accuracy by group with 95% intervals over actors.](figures/12_groups.png){width=80%}

{{include part_text_groups.md}}

## Where the model looks

![Figure @fig-cam. Grad-CAM for correct answers on test actors. Warm colours mark areas that raise the score of the chosen expression.](figures/13_grad_cam.png){width=100%}

![Figure @fig-errors. Wrong answers given with the highest certainty.](figures/14_confident_errors.png){width=100%}

{{include part_text_cam.md}}

{{include part_discussion.md}}
