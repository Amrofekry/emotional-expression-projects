---
title: "Literature Review"
subtitle: "Emotional Expression Classification Using Dorsal Hand Veins in NIR Videos"
---

# Scope

The review follows the signal: from the vein image, to the pulse, to emotion, to learning methods and their typical errors. Every reference was checked in the Crossref registry, or on arXiv or the publisher's page where no Crossref entry exists. For most papers the abstract and the registry record were read, not the full text; the full text was read for the key dataset paper [1].

# Review

{{include part_literature.md}}

# Summary of the evidence

{{include part_evidence.md}}

# Traditional methods and deep learning

| Approach | Strength | Weakness | Here |
|---|---|---|---|
| Pulse features with logistic regression | Works with few people; every number has a meaning | Limited to chosen features | Main model |
| Support vector machine, random forest | Non-linear relations | More settings, less clear | Comparison |
| Image CNN on single frames | Strong for person recognition | Sees anatomy, not change | Shown as a trap in Link 1 |
| CNN + GRU | Follows the signal in time | Needs more data | Tested |
| 3-D CNN | Learns movement and change together | Most weights of the networks tested | Tested |
| Video transformer | Strong with very large datasets | Far too little data here | Left out |
| Optical flow | Measures movement | Movement is the disturbance here | Left out |

{{include references.md}}
