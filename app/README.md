# Raagadhvani 🎵

A Streamlit web app for Carnatic music. Upload a recording and the app detects its notes and names the raga
(Shankarabharanam or Bhavapriya). It then generates a continuation in that raga as a downloadable WAV file. A second
page, the Music Tutor, checks a played Sarali or Dhatu exercise note by note.

## Features

### Home

An introduction to Indian classical music, the swaras, and the ragas the app supports. Each raga has its scale image
and its characteristics.

### Classify & Generate

Upload a WAV file and the app runs these steps:

1. **Note detection.** The audio is split into segments at silences. The dominant frequency of each segment is matched
   to the nearest note in the swara table, which has octaves 0 to 8.
2. **Octave filter.** Only notes in octaves 4 and 5 are kept.
3. **Raga classification.** The detected notes are counted against the note sets for Shankarabharanam (R2, G3, M1, D2,
   N3) and Bhavapriya (R1, G2, M2, D1, N2). The raga with more matching notes is reported.
4. **Generation.** The detected notes are reduced to 8 notes by an LSTM. A second LSTM, trained for the raga, predicts
   the next 8 notes. The result is shown as text and as a WAV file that you can play or download.

![Classify your song](docs/screenshots/classify.png)

### Music Tutor

Two practice sections, Sarali Swaras and Dhatu Swaras. Each exercise shows its expected notes and a guide recording.
Upload your own WAV recording of the exercise.

The app detects the notes you played and compares them with the expected sequence. Each note is marked as correct or
wrong, with a progress bar. When every note matches, the app shows a success message.

![Music Tutor: partial match](docs/screenshots/tutor_partial.png)

![Music Tutor: all notes matched](docs/screenshots/tutor_matched.png)

## How it works

The app runs entirely in Python. Streamlit serves the pages, NumPy handles the audio, and three Keras LSTM models
produce the notes. The thesis describes the same pipeline in Figures 3.2 and 3.3.

### Classify & Generate

![Raaga identification using audio processing (thesis Fig. 3.2)](docs/figures/fig3_2_raaga_identification.png)

1. **Read the WAV file.** The samples are scaled to the range [-1, 1].
2. **Find silences.** The signal is scanned in windows of 2205 samples. A window whose sum of squared samples is below
   1600 counts as silence. Each stretch of sound between silences is one note segment.
3. **Find the pitch of each segment.** The segment is run through an FFT. The strongest bin gives the frequency,
   `bin * 44100 / segment_length`.
4. **Name the note.** That frequency is matched to the nearest entry in a table of 9 octaves of swaras, giving names
   such as `S_4` or `R2_5`. Only octaves 4 and 5 are kept.
5. **Classify the raga.** The notes are counted against two sets: Shankarabharanam (R2, G3, M1, D2, N3) and Bhavapriya
   (R1, G2, M2, D1, N2). The set with more notes wins. This step is rule-based.
6. **Reduce the notes.** The notes are encoded as integers 0 to 11. A sequence-to-sequence LSTM (encoder with 64 units,
   decoder with 128 units, softmax over 23 classes) turns them into an 8-note summary.
7. **Generate the continuation.** The 8 notes are re-encoded for the chosen raga. The raga's generation model (an LSTM with
   50 ReLU units, then two 8-unit dense layers) predicts the next 8 notes. The output is rounded to whole numbers and mapped back to notes.
8. **Render audio.** Each note becomes a 0.5-second sine tone at its frequency. The tones are joined and exported as a
   timestamped WAV file, which is shown on the page for playback and download.

![Architecture of the music composition generator (thesis Fig. 3.3)](docs/figures/fig3_3_composition_generator.png)

### Music Tutor

1. The uploaded recording goes through the same silence detection, FFT and note naming as step 1 to 4 above.
2. Consecutive repeats of a note are collapsed into one, so `S, S, R2` becomes `S, R2`.
3. Each detected note is compared with the expected note at the same position. Matches are shown in green and mismatches
   in red.
4. The progress bar shows matches divided by the number of expected notes. When every note matches, the page shows a
   success message.

The comparison is by position, so one missing or extra note shifts every note after it.

## Setup

Tested with Python 3.11 on macOS (Apple Silicon). The version pins in `requirements.txt` matter: NumPy 1.23.5 and
PyArrow 12.0.1 work together, and newer PyArrow needs NumPy 2.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the app

From the `app/` folder:

```bash
cd app
streamlit run ui/Home.py
```

Then open the local URL that Streamlit prints.

## Project layout

```
.
├── ui/
│   ├── Home.py                 entry point
│   ├── pages/
│   │   ├── Classify & Generate.py
│   │   ├── Music Tutor.py
│   │   └── srsrsrgm.wav        guide audio for the Dhatu exercises
│   └── assets/                 scale images and GIFs
├── models/
│   ├── notereductionlstmmodel.keras     reduces detected notes to 8 notes
│   ├── notegenerationlstmmodel.keras    Shankarabharanam generation
│   └── notegenerationlstmmodelbvp.keras Bhavapriya generation
├── data/
│   └── notesNumbersUPD.csv     phrase data used for input shape and padding
├── docs/
│   ├── Copy of Raaga Dhvani Thesis Report.pdf
│   └── screenshots/            images used in this README
└── requirements.txt
```

