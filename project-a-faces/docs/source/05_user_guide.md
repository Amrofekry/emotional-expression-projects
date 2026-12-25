---
title: "User Guide"
subtitle: "Facial Emotional Expression Classification from Face Images"
---

# What the program does

It finds a face in a photograph and gives six probabilities: anger, disgust, fear, happy, neutral and sad. It names the expression a face **shows**. It cannot know what the person feels, and it is often wrong. Use it for teaching and research only.

# Install

You need Python 3.12 or newer and about 2 GB of free space. No graphics card is needed.

```
cd project-a-faces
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

Open the address that appears, usually `http://127.0.0.1:7860`. Choose a photo or take one with the webcam, then press **Classify**. The photo stays on your computer.

![Figure @fig-demo. The demo.](figures/15_demo.png){width=90%}

- **Expression shown**: the six probabilities.
- **What the model sees**: the face after alignment.
- **Where it looked**: areas that raised the score of the first answer (Grad-CAM). It is a rough guide, not a proof.

For several photos without the browser:

```
python scripts/predict.py photo1.jpg photo2.jpg
```

# Best conditions

One face, looking at the camera, both eyes visible, normal light. The model learned from adult actors in a studio. Expect more mistakes with children, side views, masks, sunglasses and spontaneous expressions.

# Problems

| Message or problem | What to do |
|---|---|
| No face was found | Move closer, look at the camera, add light |
| The model file is missing | Check that the folder `model/` contains `model.pt` and `history.json` |
| The address does not open | Another program may use the port. Start with `GRADIO_SERVER_PORT=7861 python app.py` |
| The webcam does not start | Allow the camera in the browser |

# Not allowed

Do not use the program to judge, hire, grade, monitor or diagnose anyone.
