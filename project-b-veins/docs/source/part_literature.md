## What a near-infrared hand image shows

Blood in the veins absorbs near-infrared (NIR) light more than the tissue around it, so the veins on the back of the hand look dark in an NIR image. The layout of these veins differs from person to person. A whole field, vascular biometrics, uses it to recognise people [5]. Early work compared branching points and line ends of the veins [6]; later work trained convolutional networks [7]. Wilches-Bernal et al. published the open image set that is used here [2].

This is the first warning for an emotion study. The strongest information in the image is **who the person is**. It is anatomy, and it is the same whatever the person feels or shows.

## What changes over time

**Pulse.** Each heart beat changes the light that skin returns. Contact sensors have used this effect for decades [8]. Cameras can record it from a distance in daylight [10–12] and in NIR light [13]. It has been measured on both sides of the hand; on the back of the hand the signal is weaker than on the palm [14]. Two studies recorded a pulse together with hand-vein images, to tell a living hand from a copy [15, 16]. The physical origin is still discussed: Kamshilin et al. argue that arteries press on the tissue above them, so that even light which hardly enters the skin carries the pulse [9].

**Vein width.** Veins are not fixed tubes. Nerve signals of the sympathetic system narrow the dorsal hand veins [24], and their width follows body temperature closely enough to estimate it [25]. The response of skin vessels to mental stress also depends on the surrounding temperature [26]. Vein width is therefore a possible emotion signal, and at the same time an obvious thermometer.

## Emotion, expression and the body

Kreibig reviewed 134 studies and found that emotions often come with changes in heart rate, skin conductance and blood vessels [19]. The largest meta-analysis reached a more careful conclusion: averages differ, but the changes within one emotion vary so much between studies and people that no emotion has a unique bodily "fingerprint" [20].

Does an **expression**, without an emotional event, change the body? Levenson et al. told people muscle by muscle how to move their face and measured different heart-rate patterns for different expressions [21]. A later meta-analysis found that facial movement affects felt emotion only a little on average [22]. The reverse inference, from an expression to a feeling, is not reliable either [23].

## Learning from video and pulse

For heart rate from video, networks that look at change between frames work well [18]. For classification of short signals or clips, common choices are convolutions over time, convolutions followed by a recurrent layer such as the GRU [32], and three-dimensional convolutions [33]. Video compression removes much of the pulse, even at settings that look perfect to the eye [17].

## How studies go wrong

If images of one person are in both the training and the test set, a model can reach a high score by recognising the person [34]. Leakage of this kind has been found in many fields [35]. With few people, a score above chance can also arise by luck, so a permutation test and wide, honest intervals are needed [36, 37].

## Research gap

Badawi et al. recorded the first dataset that links dorsal hand NIR video with facial expressions, and used it for gender classification. They name emotion detection as future work [1]. No published test of that idea was found. It is not known whether such video contains enough information, which recording errors could imitate a result, or how many people are needed. This project addresses these three questions with open data.
