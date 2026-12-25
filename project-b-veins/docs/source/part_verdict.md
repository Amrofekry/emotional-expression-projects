## Verdict for each link

| Link | Finding | Verdict by the rule fixed in advance |
|---|---|---|
| 1. Anatomy | The still image shows who the person is | Holds, as a warning |
| 2. Physiology | {{pulse_emotion:main_logistic.balanced_accuracy|pct}} instead of 25% for new people; order control passes | Holds, but the effect is weak |
| 3. Camera | {{learning:simulated_video_features.balanced_accuracy|pct}} with pulse features; networks at chance; controls pass | Holds only in simulation and only with pulse features |
| 4. Sample size | 200 people reveal a true accuracy of {{power:smallest_accuracy_with_80_percent_power.200|pct}} | BADAWI-AGC is large enough |

: Table @tab-verdict. A link holds if its interval excludes chance and its controls pass.
