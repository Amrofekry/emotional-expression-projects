# Facial Emotional Expression Classification from Face Images

One face image in, six probabilities out: anger, disgust, fear, happy, neutral, sad. Trained and tested on
[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) with a strict split by actor. The model names the expression a
face **shows**; it cannot know what a person feels. For teaching and research only.

## Quick start

```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q            # tests
python app.py                  # demo in the browser
```

## Where things are

| Path | Content |
|---|---|
| `docs/` | Proposal, literature review, dataset, report, user guide, reproducibility, viva questions, slides |
| `face_expressions.ipynb` | Guided tour, already executed |
| `PROTOCOL.md` | Rules fixed before training |
| `fer/` | The package |
| `scripts/01` to `06`, `run_experiments.py` | The complete pipeline, in order |
| `model/` | The delivered model |
| `runs/`, `results/`, `figures/` | Training histories, result files, figures |

To repeat everything from the download to the report, follow `docs/06_reproducibility.pdf`.

## Credits

CREMA-D: Cao et al. (2014), doi:10.1109/TAFFC.2014.2336244, Open Database License. Face detector: MTCNN from
facenet-pytorch, MIT licence (`fer/mtcnn/`). First weights: torchvision, trained on ImageNet.
