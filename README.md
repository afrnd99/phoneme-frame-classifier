# Frame-level phone classification for German

Classifies every 10 ms frame of a German speech recording into broad phonetic classes
(vowel, plosive, fricative, nasal, approximant) or into 41 phonemes. Models are trained
on the PD2 corpus and evaluated on held-out speakers.

## Setup

```bash
pip install -e ".[dev]"
```

## Data

The [PD2 corpus](https://hdl.handle.net/11022/1009-0000-0001-D282-E) (BAS) is not
included. Download it in emuDB format, then extract features:

```bash
python -m phonclass.prepare --db-root path/to/PD2_emuDB --out data/pd2.npz
```

## Training

```bash
python -m phonclass.train --task broad --context 5 --out runs/broad_ctx5
```

Important options:

| option | meaning |
|---|---|
| `--task` | `broad`, `phoneme`, `vowel-consonant` or `fricative-plosive` |
| `--context` | number of neighbouring frames on each side used as input |
| `--include-pause` | add pause as a class (use this for models applied to real recordings) |
| `--class-weighted` | weight rare classes higher in the loss |
| `--fold` | which group of 4 speakers is the test set (0–3) |

Each run writes `model.pt`, `metrics.json` and `confusion.png` to its output folder.

To run all experiments and create the result tables in `results/`:

```bash
python -m phonclass.experiments
```

## Results

<!-- RESULTS -->
All numbers are on test speakers not seen during training. Full tables:
[`results/summary.md`](results/summary.md), all runs: [`results/runs.csv`](results/runs.csv).

Tasks (context ±5 frames, mean over 4 speaker folds):

| task | accuracy | macro-F1 | majority baseline |
|---|---|---|---|
| fricative vs. plosive | 0.942 | 0.941 | 0.541 |
| vowel vs. consonant | 0.893 | 0.890 | 0.573 |
| broad classes (5) | 0.839 | 0.776 | 0.427 |
| phonemes (41) | 0.638 | 0.597 | 0.103 |

Effect of context (broad classes, mean over 3 seeds):

| context frames | 0 | 2 | 5 | 10 |
|---|---|---|---|---|
| accuracy | 0.739 | 0.806 | 0.828 | 0.837 |
| macro-F1 | 0.620 | 0.724 | 0.760 | 0.779 |

Splitting frames at random instead of by speaker overestimates performance
(broad classes, context ±5: accuracy 0.888 vs. 0.828).

Class-weighted loss for the 41 phonemes raises balanced accuracy (0.520 → 0.551)
but lowers accuracy (0.593 → 0.554) and macro-F1 (0.541 → 0.518).

![Context effect](results/context_ablation.png)
![Confusion matrix, broad classes](results/confusion_broad.png)
<!-- /RESULTS -->

## Prediction

Command line:

```bash
python -m phonclass.predict runs/broad_ctx5/model.pt recording.wav --smooth 5
```

Python:

```python
from phonclass import Predictor

predictor = Predictor.load("runs/broad-pause_ctx5_fold0_seed0/model.pt")
for seg in predictor.predict("recording.wav", smooth=5):
    print(seg.start, seg.end, seg.label, seg.confidence)
```

## Tests

```bash
pytest
```
