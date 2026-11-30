# Analysis

The training and evaluation work behind the models in `app/models/`.

- `exploration/`: training scripts. `notereduction.py` trains the note-reduction LSTM. `notegenerationskb.py` and
  `notegenerationbvp.py` train the Shankarabharanam and Bhavapriya generation models. `testlstm.py` runs the grid search.
  `evaluate_thesis_protocol.py` runs the evaluation described below.
- `data/`: the training CSVs.
- `models/`: the grid-search winner, which is not loaded by the app.
- `results/`: evaluation output (`evaluation/`) and training logs (`training_logs/`).
- `archive/`: files kept for reference and not used by the scripts.

## Evaluation

Run from this folder:

```bash
python exploration/evaluate_thesis_protocol.py
```

The generation data is four long melodies (Shankarabharanam) and one (Bhavapriya), so the split is in time: the first
70% of each melody trains, the next 10% validates, and the last 20% tests, with an 8-window gap between blocks. Each
raga gets two candidate models, and the one with lower validation error is kept.

On held-out windows, sequences with at least 4 of 8 notes right were 2.0% for Shankarabharanam and 7.0% for
Bhavapriya. Results are in `results/evaluation/`.

The thesis reports 72% and 60% for this measure. The classification evaluation reached 100% on 22 test rows.
