# Spam classifier baselines (steps 1 to 4): handoff notes

Project: *Does Synthetic Data Improve the Robustness of Fine-Tuned Spam Classifiers?*
This folder covers steps 1 to 4 of the proposal: data splits, three baseline models, tuning on the validation set, and clean test scores. Steps 5 to 8 (perturbation, augmentation, retraining, comparison) build on it.

## 1. What has been done

> **Note (v2, added later):** the counts below come from the original loader, which mis-parsed quotes (5,572 messages). The splits were later repaired in place: see `docs/AUDIT.md`, section 3. Train now has 3,620 messages; val and test sizes are unchanged.

**Data.** SMS Spam Collection file (`SMSSpamCollection`): 5,572 messages (4,825 ham, 747 spam, 13.4% spam). It has 403 exact duplicate messages, none with conflicting labels. We removed the duplicates before splitting, so no message can appear in two splits. That leaves 5,169 unique messages.

**Splits** (stratified, seed 42, made by `make_splits.py`):

| Split | Messages | Spam | Spam rate |
|---|---|---|---|
| train | 3,618 | 457 | 12.6% |
| val | 517 | 65 | 12.6% |
| test | 1,034 | 131 | 12.7% |

`splits/` also holds `train_10pct.csv`, `train_30pct.csv` and `train_100pct.csv` (stratified subsets of train for the three training-set sizes; the 100% file is identical to `train.csv`).

**Models and best settings** (chosen by spam F1 on the validation set):

| Model | Features | Best setting |
|---|---|---|
| Logistic regression | word TF-IDF, unigrams + bigrams | `C = 1000` |
| Linear SVM | word TF-IDF, unigrams + bigrams | `C = 1000` |
| DistilBERT (`distilbert-base-uncased`) | its own subword tokenizer, max length 128 | `lr = 2e-5`, `epochs = 2`, `batch_size = 16` |

**Clean test results** (test set scored once per model, spam is the positive class):

| Model | Precision | Recall | Spam F1 | False-positive rate | Train time |
|---|---|---|---|---|---|
| Logistic regression | 0.930 | 0.916 | 0.923 | 0.0100 | about 1 s |
| Linear SVM | 0.968 | 0.924 | 0.945 | 0.0044 | about 1 s |
| DistilBERT | 0.984 | 0.931 | 0.957 | 0.0022 | about 77 s on a Colab T4 GPU |

A second full run gave identical scores. Differences between models are small (a few messages on 131 spam), so avoid strong claims from a single run.

## 2. Files

| File | What it is |
|---|---|
| `make_splits.py` | Loads the dataset, removes duplicates, writes the splits. Already run. Do not re-split. |
| `common.py` | `load_splits()` and `evaluate_predictions()`. Every model is scored with this one function. |
| `logreg.py` | `train_logreg()`. Running the file tunes `C` on validation. |
| `svm.py` | `train_svm()`. Running the file tunes `C` on validation. |
| `distilbert.py` | `train_distilbert()` and `predict()`. Running the file tunes on validation (6 runs, needs a GPU). Keep the filename lowercase. |
| `final_test.py` | Trains each model with its best settings and scores it on the test set. Already run. |
| `*_tuning.json`, `clean_test_results.json` | Saved validation tuning results and the final clean test results. |

## 3. Using the training functions (step 6)

Put all `.py` files and the `splits/` folder in one place, and run from that folder.

```python
from common import load_splits, evaluate_predictions
from logreg import train_logreg
from svm import train_svm
from distilbert import train_distilbert, predict

train, val, test = load_splits()   # DataFrames with columns: label, text, y (1 = spam, 0 = ham)

# Classical models: texts and labels in, (model, seconds) out.
model, secs = train_logreg(train["text"], train["y"], C=1000)
scores = evaluate_predictions(test["y"], model.predict(test["text"]))

model, secs = train_svm(train["text"], train["y"], C=1000)

# DistilBERT: returns (model, tokenizer, seconds). Starts from the pretrained model every call.
model, tok, secs = train_distilbert(train["text"], train["y"], lr=2e-5, epochs=2, batch_size=16)
preds = predict(model, tok, list(test["text"]))
scores = evaluate_predictions(test["y"], preds)
```

For augmented training, pass the original plus synthetic texts and labels to the same functions. The TF-IDF vocabulary is refit inside `train_logreg` and `train_svm` on whatever texts you pass, so it never sees val or test.

`evaluate_predictions(y_true, y_pred)` returns spam precision, recall, F1, false-positive rate, accuracy and the confusion counts.

## 4. Rules to keep the results comparable

- Build synthetic training data from `train.csv` only. Generate perturbed test messages from `test.csv` only.
- Score every model, in every condition, with `evaluate_predictions`.
- Use the validation set for any new tuning. Do not tune on the test set.
- Judge models by spam F1, precision, recall and false-positive rate, not accuracy (about 87% of messages are ham).
- Use the same split files for every experiment. Do not re-split.
- Decide together whether to reuse the settings above for augmented runs or retune on validation. Either is fine if applied the same way to every condition.

## 5. Running DistilBERT (Colab)

DistilBERT needs a GPU. In Google Colab: set **Runtime, Change runtime type, T4 GPU**; upload the `.py` files and `splits.zip` with the upload button (folder drag-and-drop does not work); run `!unzip -o splits.zip`, then `!pip install -q transformers`, then the script. The pretrained model downloads automatically. Colab deletes uploaded files when the session ends, so download result files right away (`from google.colab import files; files.download('name.json')`).
