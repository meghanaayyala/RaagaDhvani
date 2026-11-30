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
