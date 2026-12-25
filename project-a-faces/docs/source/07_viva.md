---
title: "Viva Questions with Model Answers"
subtitle: "Facial Emotional Expression Classification from Face Images"
---

Learn the ideas, not the sentences. An examiner will ask "why?" after every answer.

# The problem

**1. Does your system recognise emotions?**
No. It recognises which expression an actor was asked to show. People can feel something without showing it, and show something without feeling it. A large review of the evidence concludes that a facial movement alone does not reveal an emotion reliably.

**2. Why only six classes?**
CREMA-D contains these six: anger, disgust, fear, happy, neutral and sad. Surprise is missing from the dataset, so the model cannot give that answer.

**3. What would a random guess score?**
One in six, 16.7%, when every class counts equally.

# Data

**4. Why CREMA-D and not FER-2013?**
A fair test needs people that the model has never seen. FER-2013 does not say who is in each image, so nobody can check this. CREMA-D names the actor of every clip, is openly available, and includes the judgements of people who saw the same clips.

**5. How did you split the data?**
By actor: 59 for training, 14 for validation, 18 for the test. No actor is in two sets. The shares of men and women and of the race groups are similar in the three sets.

**6. What is data leakage? Show it in your project.**
Leakage means that information from the test data reaches the training. Here it would happen if clips of one actor were in both sets. We trained one model with such a wrong split on purpose. It scored {{test_results:models.side_leaky.image.balanced_accuracy|pct}}, against {{final:image.balanced_accuracy|pct}} for the honest split. The model did not become better; the test became easier.

**7. Why five frames, and why the middle one?**
One frame may show a blink or a speech sound. The middle frame gives the main score because the task is "one image". The average over five frames is reported separately.

**8. Is the dataset balanced?**
Almost. Neutral has about 15% fewer clips. The loss gives each class a weight, and the main score is the mean of the six recalls.

# Method

**9. Why align the faces?**
Then the eyes are always at the same place. The network does not have to learn head tilt, distance and position, and more of the small dataset is left for learning expressions.

**10. What is transfer learning, and why does it help?**
The network starts with weights learned on ImageNet, about 1.3 million photographs of objects. Its first layers already find edges and textures. Without this start the same network reached {{test_results:models.side_scratch.image.balanced_accuracy|pct}}.

**11. Explain a residual block.**
It computes y = F(x) + x. The block learns only a correction to its input. The gradient also flows through the addition, so deep networks can be trained.

**12. Why is MobileNetV3 so cheap?**
It replaces an ordinary convolution by one filter per channel followed by a 1 × 1 convolution. With 3 × 3 filters this needs about one eighth to one ninth of the operations.

**13. Which loss did you use?**
Cross-entropy with class weights and label smoothing of 0.1. Smoothing stops the network from becoming certain about faces that even people find ambiguous.

**14. What is the difference between Adam and AdamW?**
AdamW shrinks the weights directly in each step. In Adam with an L2 penalty the shrinking is divided by the same factor as the gradient, so it is uneven.

**15. How did you choose the settings?**
On the validation actors only: first the network, then the learning rate, then the weight decay. Then the recipe was frozen.

**16. How do you know the network did not overfit?**
It did, to some degree: training accuracy is higher than validation accuracy (see the training curves). We limited it with augmentation, dropout, weight decay and by keeping the best validation epoch. The test actors measure what remains.

**17. Why no Vision Transformer?**
It is strong after training on very large image collections. We have fewer than 5,000 training clips and no graphics card. A result from an unfit setting would say little about the method.

# Results

**18. What is your main result?**
{{final:image.balanced_accuracy|pct}} balanced accuracy on 18 unseen actors, with a 95% interval from {{final:image.interval.0|pct}} to {{final:image.interval.1|pct}}. Chance is 16.7%.

**19. Why does the interval come from actors and not from images?**
The {{final:image.clips|,}} test images come from only 18 people, and images of one person are alike. If we treated them as independent, the interval would be too narrow.

**20. How do people compare?**
A single rater named the intended expression of the same clips in {{test_results:humans.single_rater|pct}} of the cases. The model with five frames reached {{final:clip.balanced_accuracy|pct}}. The comparison is not perfect: the model was trained on the intended labels of this dataset, people were not. It does not show that the model understands faces better than people do.

**21. Which expressions are confused?**
Sad is the hardest: the model finds {{final:image.per_class.sad.recall|pct}} of the sad images and mostly says neutral or fear for the rest. Human raters find {{test_results:humans.recall.sad|pct}} and also say neutral most often. Happy ({{final:image.per_class.happy.recall|pct}}) and disgust ({{final:image.per_class.disgust.recall|pct}}) are recognised best.

**22. What does Grad-CAM show?**
Image areas that raise the score of the chosen class in the last convolution layer. The map is coarse. It can reveal an obvious error, such as looking at the background, but it does not prove that the reasoning is right.

**23. Is your model fair?**
No, we must not say so. It scores {{test_results:groups.sex: Female.balanced_accuracy|pct}} for women and {{test_results:groups.sex: Male.balanced_accuracy|pct}} for men, a difference of {{women_minus_men:difference|pp}} points ({{women_minus_men:interval.0|pp}} to {{women_minus_men:interval.1|pp}}). The human raters show nearly the same gap, so the women in this sample may have acted more clearly. We cannot prove which explanation is right. The other groups are too small for a judgement.

# Critical questions

**24. Would it work on my photograph?**
Probably worse. The model learned from adult actors in one studio, who exaggerate more than people do in daily life. We did not test it on other data, so we give no number.

**25. Others report much higher accuracy. Why is yours lower?**
Check three things in the other work: were the test people unknown, which classes were used, and were the images selected for clear expressions? CREMA-D is hard, as the human score shows.

**26. What would you do differently?**
Use several datasets, more test people, and the full distribution of the human votes as the training target.

**27. Where could this technology do harm?**
In job interviews, schools, policing or medicine, if someone treats the output as a fact about a person's feelings. The European Union prohibits emotion inference at work and in education, except for medical or safety reasons.

**28. Which part did you make yourselves, and which part comes from others?**
Answer honestly. From others: the dataset, the MTCNN face detector, the network architectures and their ImageNet weights, and the libraries. The code and the first report were made with an AI assistant. Explain what you checked, changed and understood.
