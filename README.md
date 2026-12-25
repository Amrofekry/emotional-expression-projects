# Emotional Expression Projects

Two complete course projects, Spring 2027. Results at a glance: <https://emotion-expression-projects.vercel.app>.
**[Try both with your own camera](https://emotion-expression-projects.vercel.app/try.html)**, in the browser, without installing anything.

| | [Project A: faces](project-a-faces) | [Project B: dorsal hand veins](project-b-veins) |
|---|---|---|
| Question | Which of six expressions does a face show? | Can near-infrared video of the hand show an expression? |
| Kind of work | A trained and tested classifier | A feasibility study |
| Main result | 58.4% from one image of a new person (95% interval 54.5% to 62.3%; chance 16.7%; one human rater 59.2%) | **No accuracy for emotion from real hand-vein video**: the labelled videos were not available. A contact pulse sensor names the type of film in 38.3% (chance 25%) |
| Report | [PDF](project-a-faces/docs/04_report.pdf) | [PDF](project-b-veins/docs/04_report.pdf) |
| Slides | [PowerPoint](project-a-faces/docs/presentation.pptx) | [PowerPoint](project-b-veins/docs/presentation.pptx) |

Each project folder has its own README, tests, demo, trained models, user guide and viva questions.
[`website`](website) holds the pages and the camera version.
[COMPLETION_RECORD.pdf](COMPLETION_RECORD.pdf) lists where everything is, what was checked and what was not.

## Run it on your computer

You need Python 3.12 or newer and about 2 GB of free space. The ZIP of this repository is about 116 MB.

```
git clone https://github.com/Amrofekry/emotional-expression-projects.git
cd emotional-expression-projects/project-a-faces       # or project-b-veins
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                    # 13 tests in A, 21 in B
python app.py                                          # demo in the browser
```

The camera version on the website was tested with recorded and simulated video in place of a camera. It has not been
validated on real people with ordinary cameras.

## Use with care

The programs name what a person shows, not what a person feels. They must not be used to judge, hire, grade or monitor
people. In the report templates, the names, course and supervisor in square brackets are still to be filled in.

## Data and rights

- **CREMA-D** (faces): Cao et al. (2014), doi:10.1109/TAFFC.2014.2336244. This repository contains information from CREMA-D,
  which is made available under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/); its contents are
  under the [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/). Some figures show faces of its actors.
  The clips are not included. The authors ask users to fill in the form linked in
  [their repository](https://github.com/CheyneyComputerScience/CREMA-D).
- **Dorsal hand vein images**: Wilches-Bernal et al. (2020), arXiv:2012.05383. The source states no licence, so no image is
  included. The hands in the figures of this public copy are drawn.
- **CASE** (pulse): Sharma et al. (2019), doi:10.1038/s41597-019-0209-0. The recordings are not included.
- **MTCNN face detector**: facenet-pytorch, MIT licence, see `project-a-faces/fer/mtcnn/LICENSE.md`.
- No licence has been chosen yet for the code and texts of the projects.

Made with the help of Claude, an AI assistant by Anthropic.
