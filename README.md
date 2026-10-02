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
*Experiments are still running.*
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
