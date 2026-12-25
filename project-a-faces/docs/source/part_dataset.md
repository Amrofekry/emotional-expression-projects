## CREMA-D

Actors spoke twelve neutral sentences while showing one of six expressions: anger, disgust, fear, happy, neutral or sad. For one sentence, each expression was given at low, medium and high strength. The recordings show head and shoulders in front of a green screen, at 480 × 360 pixels and about 30 frames per second. The collection is described by Keutmann et al. [2].

The dataset has two kinds of label. The **intended** label is the expression the actor was asked to show; it is the target in this project. The **perceived** labels are the answers of crowd raters, about ten per clip for the silent video. The authors report that raters named the intended expression in 58.2% of silent-video judgements [1]; a direct count of all votes in the published file gives 56.9%.

| Item | Value |
|---|---|
| Clips used | 7,438 (four clips listed as damaged by the authors were removed) |
| Actors | 91: 48 male, 43 female, age 20 to 74 |
| Frames per clip used | 5, at 10%, 30%, 50%, 70% and 90% of the length |
| Clips where the face was found in all five frames | 7,437 of 7,438 |
| Clips per expression | anger 1,271; disgust 1,270; fear 1,271; happy 1,271; neutral 1,086; sad 1,269 |
| Licence | Open Database License; contents under the Database Contents License |

: Table @tab-crema. CREMA-D as used here. Counts were computed from the downloaded files.

## Split

| Set | Actors | Female / male | Clips | Use |
|---|---|---|---|---|
| Training | 59 | 28 / 31 | 4,826 | Fit the weights |
| Validation | 14 | 6 / 8 | 1,148 | Choose model and settings |
| Test | 18 | 9 / 9 | 1,464 | One final score |

: Table @tab-split. The split by actor. Sex and race shares are similar in the three sets (Figure @fig-split).

![Figure @fig-split. Clips per expression, and sex and race of the actors in each set.](figures/03_data_split.png){width=100%}

![Figure @fig-samples. Middle frames of training clips after alignment. Rows: four actors. Columns: the expression they were asked to show. Images from CREMA-D [1].](figures/02_samples.png){width=85%}
