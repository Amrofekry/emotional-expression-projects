---
title: "User Guide"
subtitle: "Emotional Expression Classification Using Dorsal Hand Veins in NIR Videos"
---

# What the program does

There are two programs.

- **Demo** (`app.py`): takes one NIR video of a hand and shows the vein map, the pulse wave and the heart rate. It names **no emotion**, because no evidence would justify that.
- **Study program** (`scripts/07_analyse_videos.py`): takes a whole collection of labelled videos and tests whether the expression can be told from the pulse in new people, with the controls that decide whether the answer can be believed.

# Install

You need Python 3.12 or newer and about 2 GB of free space. No graphics card is needed.

```
cd project-b-veins
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

The last command runs the tests. All of them should pass.

# Use the demo

```
python app.py
```

Open the address that appears, usually `http://127.0.0.1:7860`. Choose a video file and press **Analyse**. The video stays on your computer.

![Figure @fig-demo. The demo with a simulated video of a drawn hand.](figures/15_demo.png){width=90%}

If you have no hand video, make simulated ones (this needs the downloaded vein images and pulse recordings):

```
python scripts/01_download.py
python scripts/make_example.py
```

# Run the study on real videos

1. Put the videos in one folder.
2. Write a table, for example `videos/table.csv`:

```
path,person,expression,order
p001_joy.avi,p001,joy,1
p001_fear.avi,p001,fear,2
```

3. Start the program:

```
python scripts/07_analyse_videos.py videos/table.csv
```

To try this step with the simulated example videos:

```
python scripts/07_analyse_videos.py data/example/videos.csv
```

Their labels are drawn at random, so a correct analysis must find nothing.

# Read the result

| Line | Question | A believable result |
|---|---|---|
| `expression_from_pulse` | Can the expression be told in new people? | Interval above chance and p below 0.05 |
| `control_single_still_frame` | Does one frame give the same answer? | At chance. If not, position or lighting differs between expressions |
| `control_order_from_pulse` | Can the features tell *when* a video was recorded? | At chance, or a random order of expressions |

A score above chance with a failed control is **not** evidence for emotion. The files `results/videos/results.json` and `features.csv` hold all details.

# Good recordings

- At least 30 frames per second, 20 seconds or longer; one minute is better.
- Bright hand, dark background, hand resting on a support.
- Fixed exposure and gain. Automatic brightness removes the pulse.
- No strong compression. Use a lossless or nearly lossless format.

# Problems

| Message or problem | What to do |
|---|---|
| No hand found | The background must be darker than the hand |
| The pulse is too weak or the hand moved too much | Support the hand; fix the exposure; use less compression |
| A video is skipped | The reason is printed and stored in `features.csv` |
| Warning about the order | Record expressions in a different random order for each person |

# Not allowed

This is not a medical device. Do not use it to judge, hire, grade, monitor or diagnose anyone. Vein images identify people: store them encrypted and never publish them without consent.
