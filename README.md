# Raagadhvani

Raagadhvani is a web app for Carnatic music. It listens to a recording, says which raga it is in, continues the
melody in that raga, and can check a student's practice against an exercise. The models behind it were trained on
short melodies from two ragas: Shankarabharanam and Bhavapriya. The work was done as a thesis project.

The repository has two folders:

- **`app/`** contains the Streamlit app. Start here if you want to run it or read how it works.
- **`analysis/`** contains the training and evaluation scripts, the datasets, and the results. It is a record of how the
  models were built and tested.

## The app (`app/`)

The app has three pages.

**Home** introduces Indian classical music and the swaras, and shows the main ragas with their scale images and
characteristics.

**Classify & Generate** takes a WAV recording and does the following:

1. Finds the notes in the recording. The signal is split at silences, and the pitch of each segment is matched to a
   swara in octaves 4 and 5.
2. Decides which raga the notes belong to, by counting them against the note sets of Shankarabharanam and Bhavapriya.
3. Reduces the notes to 8 with an LSTM, and predicts the next 8 notes with a raga-specific LSTM.
4. Turns the predicted notes into a WAV file, which you can play or download.

**Music Tutor** has two practice sections, Sarali Swaras and Dhatu Swaras. For each exercise, the page shows the
expected notes and a guide recording. You upload your own recording of the exercise. The page marks each note as correct
or wrong and shows a progress bar.


### Pictures - Raaga Classifier and Music Tutor
![Classify your song](app/docs/screenshots/classify.png)

![Music Tutor: partial match](app/docs/screenshots/tutor_partial.png)

![Music Tutor: all notes matched](app/docs/screenshots/tutor_matched.png)

The app's README (`app/README.md`) describes each step in more detail, with the thesis figures.

## Analysis (`analysis/`)

The analysis folder holds the work behind the models in `app/models/`:

- the scripts that train the note-reduction model and the two generation models,
- a grid search over LSTM sizes, activations, optimisers and epochs,
- an evaluation script that follows the thesis protocol, and its output.

In the evaluation, the generation models were far less accurate than the thesis reports, and the classification test
was too small to be meaningful. The analysis folder's README (`analysis/README.md`) gives the numbers and the reasons.

## Setup and running

```bash
cd app
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run ui/Home.py
```

The app was tested on Python 3.11 and macOS. The versions in `requirements.txt` matter: NumPy 1.23.5 and PyArrow 12.0.1
work together, and newer PyArrow needs NumPy 2.

## Thesis

The full report is in `app/docs/`.
