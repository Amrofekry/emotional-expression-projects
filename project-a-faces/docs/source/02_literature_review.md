---
title: "Literature Review"
subtitle: "Facial Emotional Expression Classification from Face Images"
---

# Scope

This review covers four topics: what a facial expression can and cannot tell, how classifiers developed, which datasets exist, and how to test a classifier fairly. Every reference was checked in the Crossref registry, or on the publisher's or arXiv's page where no Crossref entry exists.

# Review

{{include part_literature.md}}

# Comparison of approaches

| Approach | Strength | Weakness | Here |
|---|---|---|---|
| HOG and linear classifier [15] | Fast, few settings, easy to explain | Fixed features | Baseline |
| CNN from random weights | Learns its features | Needs many images | Baseline |
| CNN with ImageNet weights [17–19] | Good with thousands of images | Weights learned on objects, not faces | Main models |
| Vision Transformer [20] | Strong with very large pretraining sets | Costly; weak fit for small data | Left out, with reason |
| Learning from vote distributions [8] | Respects ambiguity | Needs many votes per image | Future work |
| Video models | Use movement | More data and computing | Future work; five-frame average as a first step |

# Datasets

{{include part_candidates.md}}

{{include references.md}}
