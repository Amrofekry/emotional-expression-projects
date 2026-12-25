# Emotional Expression Classification Using Dorsal Hand Veins in NIR Videos

A **feasibility study**. The videos with expression labels (BADAWI-AGC, on request from their authors) were not available, so
this project reports **no accuracy for emotion from hand-vein video**. It tests each link of the idea with open data,
and it contains the finished program for the real videos.

## Quick start

```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                    # tests
python app.py                                          # demo in the browser
python scripts/07_analyse_videos.py videos/table.csv   # the study on your own labelled videos
```

## Where things are

| Path | Content |
|---|---|
| `docs/` | Proposal, literature review, dataset, report, user guide, reproducibility, viva questions, recording protocol with request letter, slides |
| `hand_veins.ipynb` | Guided tour, already executed |
| `PROTOCOL.md` | Rules fixed before the results |
| `veinemo/` | The package |
| `scripts/01` to `08`, `make_example.py` | The complete pipeline, in order |
| `results/`, `figures/`, `model/` | Result files, figures, trained models |

To repeat everything from the download to the report, follow `docs/06_reproducibility.pdf`.

## Credits

Vein images: Wilches-Bernal et al. (2020), arXiv:2012.05383. Pulse recordings: CASE, Sharma et al. (2019),
doi:10.1038/s41597-019-0209-0. Neither dataset is included here; `scripts/01_download.py` fetches them from their authors.
