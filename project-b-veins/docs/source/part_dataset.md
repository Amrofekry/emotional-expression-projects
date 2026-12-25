## The dataset the question needs

**BADAWI-AGC** (Cairo University) contains 200 people. Each has seven NIR videos of the fisted hand, one minute long at 60 frames per second, tied to seven facial expressions: anger, contempt, disgust, fear, joy, sadness and surprise [1]. It is shared by Prof. Ahmed Badawi on request, for non-profit research. **It was not available for this project, and no other hand-vein video with emotion labels was found.**

Five points should be asked when requesting it, because the paper does not state them:

1. Were the expressions posed or caused by an event, and who confirmed them?
2. Was the order of the seven expressions the same for every person?
3. Were hand temperature and rest time controlled?
4. How were the videos compressed?
5. How many people have all seven videos? The published item counts leave only about 73 of 8,245 items for the emotion videos, so the number needs an explanation.

## Open data used instead

| Dataset | Real content | Used for | Access and licence |
|---|---|---|---|
| Dorsal hand veins, Bogotá [2] | Database 1: 1,104 NIR images, 138 people. Database 2: 678 images, 113 people. Both hands | Links 1 and 3 | Open repository without a stated licence. Images are not passed on |
| CASE [3] | 30 people, eight films of four types, with a blue screen between films; pulse, ECG, skin temperature at 1,000 samples per second | Links 2 and 3 | Open repository. The article is under CC BY 4.0; the repository states no separate licence |

: Table @tab-open. Open datasets used. All files were downloaded, opened and counted.

WESAD [4] was considered and not used: 15 people, and only a few different orders of the conditions.

**Annotation.** In CASE the label is the *type of film*: amusing, boring, relaxing or scary. It says what was shown, not what each person felt. The films came in a different order for each person (Figure @fig-order).

![Figure @fig-order. The order of the eight films in CASE [3] for each person.](figures/05_film_order.png){width=95%}

**Difference from the target.** CASE has emotional films, not facial expressions. A pulse sensor on the skin replaces the camera. Film types are not the seven expressions. The results show what a pulse can tell about emotional conditions in new people; they do not give an accuracy for hand-vein video.

## Simulated data

Real vein images were animated with real pulse waves to make videos for Link 3. These videos are **simulated** and every figure and table says so. They answer one question only: if the pulse is in the picture at a given strength, does the pipeline find it?
