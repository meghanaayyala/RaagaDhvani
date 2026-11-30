"""Evaluate the raga classifier and the note-generation models using the protocol described in the thesis.

Run from the repository root:  python exploration/evaluate_thesis_protocol.py

Generation
  * Input data: sliding windows of 8 notes -> the next 8 notes. Consecutive windows that overlap
    belong to the same melody, so the split is done by melody, not by row.
  * Two candidate architectures per raga: the grid-search winner (testlstm.py) and the architecture
    the app loads (notegenerationskb.py / notegenerationbvp.py). Each is trained on 80% of the
    training melodies and selected on the remaining 20% (validation MSE).
  * Test: 25 windows per raga from held-out melodies, drawn 20 times with different seeds. A sample
    counts as a match if at least 4 of its 8 predicted notes equal the expected notes. The 1-gram and
    2-gram accuracies check whether the first 1 or 2 predicted notes are correct.

Classification
  * 75/25 stratified split of the phrase rows in data/notesNumbersUPD.csv.
  * Reduction LSTM (notereduction.py architecture) trained on the 75%, applied to the 25%.
  * Two rules are scored: the rule on the LSTM-reduced notes (as described in the thesis) and on the
    raw notes (as the app does for detected audio notes).
"""
import ast
import csv
import os
import random
import warnings
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from tensorflow.keras.layers import LSTM, Dense, Embedding, Input, RepeatVector
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'evaluation'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

NOTE_NAMES = ['S', 'R1', 'R2', 'G2', 'G3', 'M1', 'M2', 'P', 'D1', 'D2', 'N2', 'N3']
SKB_NOTES = {'R2', 'G3', 'M1', 'D2', 'N3'}
BVP_NOTES = {'R1', 'G2', 'M2', 'D1', 'N2'}


def melody_groups(inputs, succeeding):
    """Consecutive windows of one melody overlap: input[i][1:] == input[i+1][:-1]."""
    groups, g = [0], 0
    for i in range(1, len(inputs)):
        if not np.array_equal(inputs[i - 1][1:], inputs[i][:-1]):
            g += 1
        groups.append(g)
    return np.array(groups)


def load_windows(path):
    rows = list(csv.DictReader(open(path)))
    X = np.array([ast.literal_eval(r['Input Sequence']) for r in rows], dtype=np.float32)
    Y = np.array([ast.literal_eval(r['Succeeding Sequence']) for r in rows], dtype=np.float32)
    return X, Y, melody_groups(X, Y)


def build(units, dense, act):
    return Sequential([LSTM(units, activation=act, input_shape=(1, 8)), Dense(dense, activation=act), Dense(8)])


CANDIDATES = {
    'grid_best (16 LSTM, 8 dense, tanh, 500 epochs)': dict(build=lambda: build(16, 8, 'tanh'), epochs=500),
    'app_model (50 LSTM, 8 dense, relu, 1000 epochs)': dict(build=lambda: build(50, 8, 'relu'), epochs=1000),
}


def train_candidate(spec, X, Y):
    model = spec['build']()
    model.compile(optimizer='adam', loss='mse')
    X3 = X.reshape((X.shape[0], 1, X.shape[1]))
    model.fit(X3, Y, epochs=spec['epochs'], batch_size=32, verbose=0)
    return model


def predict_rounded(model, X):
    return np.round(model.predict(X.reshape((X.shape[0], 1, X.shape[1])), verbose=0)).astype(int)


def temporal_split(groups, gap=8):
    """Per melody: first 70% train, next 10% validation, last 20% test. A gap of `gap` windows separates
    the blocks so overlapping windows cannot leak across a boundary."""
    train, val, test = [], [], []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        n = len(idx)
        a, b = int(0.7 * n), int(0.8 * n)
        train += list(idx[:max(a - gap, 0)])
        val += list(idx[a:max(b - gap, a)])
        test += list(idx[b:])
    return np.array(train), np.array(val), np.array(test)


def generation_eval(raga, path):
    X, Y, groups = load_windows(path)
    train_idx, val_idx, test_idx = temporal_split(groups)
    tr_X, tr_Y = X[train_idx], Y[train_idx]
    fit_idx = np.arange(len(train_idx))
    print(f'[{raga}] windows={len(X)} melodies={groups.max() + 1} train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}')

    selection, models = [], {}
    for name, spec in CANDIDATES.items():
        m = train_candidate(spec, tr_X, tr_Y)
        val_mse = float(np.mean((predict_rounded(m, X[val_idx]) - Y[val_idx]) ** 2))
        selection.append({'raga': raga, 'candidate': name, 'val_mse_rounded': round(val_mse, 4)})
        models[name] = m
        print(f'  {name}: validation MSE (rounded) = {val_mse:.3f}')
    best = min(selection, key=lambda r: r['val_mse_rounded'])
    best_name = best['candidate']
    for r in selection:
        r['selected'] = r['candidate'] == best_name

    test_X, test_Y = X[test_idx], Y[test_idx]
    test_pred = predict_rounded(models[best_name], test_X)
    matches = (test_pred == test_Y.astype(int)).sum(axis=1)
    full = {'full_test_windows': len(test_idx),
            'full_test_exact_match_4plus': float(np.mean(matches >= 4)),
            'full_test_1gram': float(np.mean(test_pred[:, 0] == test_Y[:, 0])),
            'full_test_2gram': float(np.mean((test_pred[:, :2] == test_Y[:, :2]).all(axis=1)))}

    draws = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(test_idx), size=min(25, len(test_idx)), replace=False)
        m = matches[pick]
        draws.append({'match_4plus': np.mean(m >= 4),
                      '1gram': np.mean(test_pred[pick, 0] == test_Y[pick, 0]),
                      '2gram': np.mean((test_pred[pick, :2] == test_Y[pick, :2]).all(axis=1))})
    summary = {k: (float(np.mean([d[k] for d in draws])), float(np.std([d[k] for d in draws]))) for k in draws[0]}
    print(f'  selected: {best_name}')
    for k, (mu, sd) in summary.items():
        print(f'    25-sample {k}: {mu * 100:.1f}% (sd {sd * 100:.1f})')
    print(f'    full held-out: 4+ match {full["full_test_exact_match_4plus"] * 100:.1f}%, '
          f'1-gram {full["full_test_1gram"] * 100:.1f}%, 2-gram {full["full_test_2gram"] * 100:.1f}%')
    result = {'raga': raga, 'selected_model': best_name, **{f'sample25_{k}_mean': round(mu, 4) for k, (mu, _) in summary.items()},
              **{f'sample25_{k}_sd': round(sd, 4) for k, (_, sd) in summary.items()}, **{k: round(v, 4) if isinstance(v, float) else v for k, v in full.items()}}
    return selection, result


def classify_rule(note_names):
    s = sum(n in SKB_NOTES for n in note_names)
    b = sum(n in BVP_NOTES for n in note_names)
    return 'Shankarabharanam' if s > b else ('Bhavapriya' if b > s else 'Unknown')


def classification_eval():
    rows = list(csv.DictReader(open(ROOT / 'data' / 'notesNumbersUPD.csv')))
    text = [ast.literal_eval(r['numerical_notes_text']) for r in rows]
    summary = [ast.literal_eval(r['numerical_notes_summary']) for r in rows]
    labels = np.array([r['raga'] for r in rows])
    idx = np.arange(len(rows))
    tr, te = train_test_split(idx, test_size=0.25, random_state=SEED, stratify=labels)

    max_text = max(len(s) for s in text)
    max_summary = max(len(s) for s in summary)
    X = pad_sequences(text, maxlen=max_text, padding='post')
    Y = pad_sequences(summary, maxlen=max_summary, padding='post')

    inp = Input(shape=(max_text,))
    emb = Embedding(input_dim=max_text, output_dim=128)(inp)
    enc = LSTM(64)(emb)
    rep = RepeatVector(max_summary)(enc)
    dec = LSTM(128, return_sequences=True)(rep)
    out = Dense(23, activation='softmax')(dec)
    red = Model(inputs=inp, outputs=out)
    red.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
    red.fit(X[tr], Y[tr], epochs=1000, verbose=0)

    reduced = [np.argmax(p, axis=1).tolist() for p in red.predict(X[te], verbose=0)]
    reduced_names = [[NOTE_NAMES[i] if i < len(NOTE_NAMES) else '?' for i in seq] for seq in reduced]
    raw_names = [[NOTE_NAMES[i] for i in seq if i < len(NOTE_NAMES)] for seq in [text[i] for i in te]]
    truth = labels[te]

    out_rows = []
    for name, pred_names in [('rule on LSTM-reduced notes', reduced_names), ('rule on raw notes', raw_names)]:
        pred = np.array([classify_rule(p) for p in pred_names])
        r = {'method': name, 'test_rows': len(te),
             'accuracy': round(accuracy_score(truth, pred), 4),
             'precision_macro': round(precision_score(truth, pred, average='macro', zero_division=0), 4),
             'recall_macro': round(recall_score(truth, pred, average='macro', zero_division=0), 4),
             'f1_macro': round(f1_score(truth, pred, average='macro', zero_division=0), 4)}
        out_rows.append(r)
        print(f"[classification] {name}: acc {r['accuracy'] * 100:.2f}%  P {r['precision_macro']:.3f}  R {r['recall_macro']:.3f}  F1 {r['f1_macro']:.3f}  (test rows {len(te)})")
    return out_rows


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    selections, gen_results = [], []
    for raga, path in [('Shankarabharanam', ROOT / 'data' / 'final_merged_numbers_skb.csv'),
                       ('Bhavapriya', ROOT / 'data' / 'FinalMergedNumberBVP.csv')]:
        sel, res = generation_eval(raga, path)
        selections += sel
        gen_results.append(res)
    write_csv(OUT / 'generation_model_selection.csv', selections)
    write_csv(OUT / 'generation_test_results.csv', gen_results)
    write_csv(OUT / 'classification_results.csv', classification_eval())
    print('written to', OUT)
