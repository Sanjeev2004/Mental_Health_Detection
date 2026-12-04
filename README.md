# Mental health text classifier

Portfolio project by Sanjeev Kumar, a 2026 computer science graduate, for SDE, AI/ML, and data roles.

The program reads a short English statement and assigns one of three labels: **Normal**, **Stress/Anxiety**, or **Depressed**. The labels are collapsed tags from public social-media datasets. They are not clinical diagnoses. A web demo, an HTTP API, and a command-line scorer all call the same prediction code.

## Problem

People post about mood, stress, and depression in public text. This project trains a small transformer to tell those three buckets apart, then serves the classifier so the pipeline can be inspected end to end: raw status strings, the label map, the split, training, evaluation, and inference.

## Dataset

### Training data (not in git)

Notebook `notebook/03_model_training_BERT.ipynb` trained the shipped model on a file it called `mental_health.csv` (`/content/mental_health.csv` in Colab). The printed columns were `Unnamed: 0`, `statement`, and `status`. The printed raw labels were:

`Anxiety`, `Normal`, `Depression`, `Suicidal`, `Stress`, `Bipolar`, `Personality disorder`

That label set is the public Kaggle dataset **Sentiment Analysis for Mental Health**:

https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health

Kaggle needs an account. After download, save the CSV as `data/raw/mental_health.csv` (gitignored) or pass another path. If the header is `Statement` or `Mental Health Status` instead of `statement` and `status`, the loader accepts those names. The notebook lowercased `status` and mapped only these strings:

| Raw status (any case) | 3-class label |
| --- | --- |
| normal, supportive, neutral | normal |
| anxiety, stress, anger | stress_anxiety |
| depression, suicidal | depressed |

`Bipolar` and `Personality disorder` are not in the map, so those rows were dropped. `supportive`, `neutral`, and `anger` are in the map but did not appear in the printed label list. Counts printed after the drop:

| 3-class label | Rows |
| --- | ---: |
| depressed | 26,056 |
| normal | 16,343 |
| stress_anxiety | 6,428 |
| **Total** | **48,827** |

The split printed in the notebook, stratified with `random_state=42`, holdout 30%, then that holdout cut in half:

| Split | Rows |
| --- | ---: |
| Train | 34,178 |
| Validation | 7,324 |
| Test | 7,325 |

### Files already in the repository

These CSVs are committed. They were **not** the training set for the DistilBERT classifier.

| Path | What it is |
| --- | --- |
| `data/raw/data_to_be_cleansed.csv` | Reddit-style posts with `text`, `title`, and `target`. Notebook 01 cleaned a 5,957-row load of this file down to 5,906 rows. |
| `data/processed/cleaned_reddit_data.csv` | Output of that NLTK cleaning (lowercase, stopwords, lemmatization). |
| `data/raw/go_emotions_dataset.csv` | GoEmotions-format multi-label emotions (`id`, `text`, `example_very_unclear`, 28 emotion columns). Official dataset: https://github.com/google-research/google-research/tree/master/goemotions |
| `data/processed/cleaned_data_nltk.csv` | A cleaned copy of that GoEmotions-format file. Notebook 02 plots it. |

`.gitignore` lists `data/`, so new files under `data/` stay untracked. The four CSVs above were committed before that rule and are still in history.

Notebook 04 expects a folder `bert_multilabel_model` and tries to score GoEmotions with a multi-label BERT. That folder is not in the repo, and the notebook has no saved metrics. It is a separate unfinished experiment.

## Approach

The shipped model is `distilbert-base-uncased` with a 3-way classification head (`DistilBertForSequenceClassification`, 6 layers, max length 128).

Training-time cleaning, now shared by the CLI, API, and Streamlit app:

1. Remove `http...` URLs (the pattern is case-sensitive).
2. Remove `@mentions` and `#hashtags`.
3. Collapse whitespace.

The cleaner does not lowercase, strip punctuation, or drop stopwords. Notebook 01's NLTK cleaner is a different pipeline and is not used at inference. An earlier version of the Streamlit app stripped every character outside `a-z` and did not match training. Inference now uses the training cleaner.

The notebook's `Trainer` settings were 3 epochs, learning rate `2e-5`, weight decay `0.01`, train batch 16, eval batch 32, and fp16 only when CUDA is available. It imported `CrossEntropyLoss` and never used it, so training used Trainer's default single-label loss. It did not set class weights. It built a validation split but did not set an evaluation strategy, so that split was not used to pick a checkpoint. `python -m mental_health.train` follows those choices. `--eval-each-epoch` is optional and was not part of the Colab run.

`TrainingArguments.seed` was left at the library default. This script sets `seed=42`, which is that default in Transformers 4.x. The data split passes `random_state=42` in both places. A new run on different hardware can still move the weights, especially under fp16.

## Pipeline

```mermaid
flowchart LR
  A["Kaggle CSV<br/>statement + status"] --> B["Map 7 statuses to 3 labels<br/>drop bipolar and personality disorder"]
  B --> C["Stratified split<br/>34178 / 7324 / 7325"]
  C --> D["Clean URLs, mentions, hashtags"]
  D --> E["distilbert-base-uncased<br/>max length 128"]
  E --> F["Trainer, 3 epochs<br/>default cross-entropy"]
  F --> G["Test accuracy and macro F1"]
  G --> H["Weights on Hugging Face<br/>or a local model.safetensors"]
  H --> I["CLI, Streamlit, or POST /predict"]
```

## Recorded test metrics

These numbers are the text printed by the test-set cell in `notebook/03_model_training_BERT.ipynb`. They are from that Colab run. This repository does not recompute them: the training CSV and the weight file are not in git. Do not treat a fresh training run as a failure if it lands near, rather than on, these figures.

| Metric | Printed value |
| --- | --- |
| Accuracy | 0.9490784982935153 |
| Macro F1 | 0.9288362609973534 |
| Test rows | 7,325 |

Per-class report printed by that cell (`precision`, `recall`, `f1-score`, `support`):

| Label | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| normal | 0.95 | 0.94 | 0.95 | 2,452 |
| stress_anxiety | 0.85 | 0.89 | 0.87 | 964 |
| depressed | 0.97 | 0.97 | 0.97 | 3,909 |

Support sums to 7,325. The depressed class is 3,909 / 7,325 of the test rows (about 0.534). That fraction is a majority-class reference computed from the printed support column, not a model the notebook trained. Accuracy sits above that reference, and macro F1 is the more informative score because `stress_anxiety` is the small class.

The same notebook printed one example. Input: `I feel completely hopeless and nothing will ever get better.` Output class: `depressed`, with scores normal `0.00016562170640099794`, stress_anxiety `0.0005602910532616079`, depressed `0.9992741942405701`.

Scoring that same sentence with the published weights `recklessme/mh_3class_distil_final` again returns `depressed`. The three probabilities differ from the notebook print by less than 0.000001, which is ordinary CPU float noise. That is one forward pass. It does not recompute the test accuracy or macro F1 above.

## Tech stack

- Python 3.10+ (Docker image and CI use 3.11)
- PyTorch 2.5.1 and Transformers 4.57.3 (the checkpoint config records 4.57.3)
- scikit-learn for the stratified split, accuracy, and macro F1
- pandas, Streamlit, FastAPI
- Weights: https://huggingface.co/recklessme/mh_3class_distil_final

The git tree contains the tokenizer (`vocab.txt`, `tokenizer.json`, `config.json`) under `models/base_model/mh_3class_distil_final/`. `model.safetensors` is about 255 MB and is gitignored. `models/base_model/config.json` is a leftover BERT config with `LABEL_0/1/2`. The app does not load it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Training also needs:

```bash
pip install -r requirements-train.txt
```

Notebook 01 needs NLTK data the first time you lemmatize (`punkt`, `wordnet`, `omw-1.4`, `stopwords`). The classifier does not need NLTK.

A CPU-only PyTorch wheel, when the default wheel is too large:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

## Predict

From the repository root. The first call downloads the Hugging Face weights if `model.safetensors` is not on disk.

```bash
python -m mental_health.cli --text "I have been sleeping badly and I cannot focus on work."
python -m mental_health.cli --file notes.txt --json
python -m mental_health.cli --model recklessme/mh_3class_distil_final --text "hello"
```

Streamlit, from the repository root:

```bash
streamlit run app/app.py
```

API:

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

`GET /` returns a short status payload. `POST /predict` takes `{"text": "..."}` and returns `label`, `label_id`, `confidence`, `probabilities`, `model`, and `cleaned_text`. `label` is `Normal`, `Stress/Anxiety`, or `Depressed`. Empty text is rejected. The optional second UI talks to that API:

```bash
# in another shell, after the API is up
MH_API_URL=http://localhost:8000 streamlit run frontend/streamlit_app.py
```

`run_streamlit.sh` / `run_streamlit.bat` and `run_api.sh` / `run_api.bat` wrap those commands.

Override the checkpoint with `MH_MODEL_PATH` (a directory that contains `model.safetensors` or `pytorch_model.bin`) or `HUGGING_FACE_MODEL_ID`. The default hub id is `recklessme/mh_3class_distil_final`. Upload scripts still default `HF_USERNAME` to `Sanjeev2004`; set that variable before uploading, and point `HUGGING_FACE_MODEL_ID` at the repo you actually published.

## Train and evaluate

```bash
python -m mental_health.train --data data/raw/mental_health.csv
python -m mental_health.evaluate --data data/raw/mental_health.csv --split test
```

`evaluate` prints accuracy, macro F1, and a classification report for the split it just scored. It also reprints the notebook's recorded test figures so the two runs are easy to tell apart. Weight files written into `models/` stay gitignored.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

CI (`.github/workflows/ci.yml`) runs that install and `pytest` on Python 3.11. The tests check the cleaner, the label map, the stratified split, metric arithmetic, the API and CLI contracts, and that the recorded figures above still match the notebook output. They do not download weights and they do not claim a new accuracy.

## Ethics and limitations

- This is a student demo for learning and portfolios. It is not a medical device, not a diagnosis, and not a tool for hiring, insurance, moderation, or crisis triage.
- Training labels are social-media status tags. A tag such as `Depression` means the source dataset marked the post that way. It does not mean a clinician diagnosed the writer.
- Suicidal statements were merged into `depressed`. The model cannot flag a crisis as its own class, and a high `depressed` score is not a risk assessment.
- Bipolar and personality-disorder rows were discarded. The model has nothing to say about those categories.
- The classes are unbalanced (about 53% depressed after the map). Training did not use class weights. `stress_anxiety` is the weak class in the printed report (F1 0.87).
- The split is random and stratified. The notebook does not drop duplicate text or group posts by user, so similar lines from the same person can land in train and test. The reported scores can look stronger than performance on new communities.
- The text is English and informal. Other languages, clinical notes, and very long essays are outside what this checkpoint saw. Inputs are truncated to 128 tokens.
- The validation split was not used for model selection. There is no threshold tuning and no calibration study in the notebook.
- The UI copy is a fixed explanation of the label. It is not counseling.
- If you are in immediate danger, contact local emergency services. In the United States, call or text 988. The International Association for Suicide Prevention lists resources at https://www.iasp.info/suicidalthoughts/

## Project layout

```
app/app.py                     Streamlit demo
app/api.py                     FastAPI: GET / and POST /predict
mental_health/                 Cleaner, label map, split, train, evaluate, CLI
notebook/03_model_training_BERT.ipynb
                               The run that produced the metrics above
models/base_model/mh_3class_distil_final/
                               Tokenizer and config. Weights downloaded or trained locally.
tests/                         Unit tests, including a check against the notebook output
.github/workflows/ci.yml
```

## What you need to do

1. Download the Kaggle CSV if you want to train or recompute metrics. Put it at `data/raw/mental_health.csv` or pass `--data`. It is gitignored on purpose.
2. For inference, leave the hub id as `recklessme/mh_3class_distil_final`, or place `model.safetensors` in `models/base_model/mh_3class_distil_final/`. The tokenizer files already in git are not enough to score text.
3. If you upload weights yourself, set `HF_USERNAME` (the scripts default to `Sanjeev2004`) and set `HUGGING_FACE_MODEL_ID` to that repo. The running app does not read `Sanjeev2004` unless you set the variable.
4. Confirm you are comfortable keeping the committed Reddit and GoEmotions CSVs in a public repo, and add a license file if you want one. This tree does not add a license.
5. Notebook 04 still will not run until a `bert_multilabel_model` directory exists. That experiment is separate from the three-class model.

Older deploy notes (`STREAMLIT_CLOUD_DEPLOY.md`, `DEPLOYMENT_FIX.md`, `QUICK_UPLOAD_GUIDE.md`, `REMOVE_LARGE_FILES.md`) describe previous upload attempts. Prefer this README when they disagree.
