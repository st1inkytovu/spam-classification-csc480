# Does synthetic data improve the robustness of fine-tuned spam classifiers?

CSC580 final project: Muhammad Bilal and Hansen Pranata, University of Arizona.

We train word-TF-IDF logistic regression, word-TF-IDF linear SVM, character-n-gram
logistic regression and fine-tuned DistilBERT on 10%, 30% and 100% of the SMS Spam
Collection training split. Each is trained with no augmentation, a duplication control,
character-level perturbations, word-level EDA, or LLM-generated messages. Every model is
tested on the clean test set and on randomly perturbed copies of it (look-alike substitutions,
inserted spaces, typos). The report is `report/main.pdf`.

## Quick start

```bash
make setup     # venv + pinned dependencies + editable install + WordNet
make verify    # data checksums and leakage checks: must print OK
make test      # 68 unit and regression tests
make all-classical   # re-runs every classical experiment and the analysis (~5 min, CPU)
make distilbert      # DistilBERT runs (GPU: CUDA or Apple MPS; ~2 h on an Apple M5 laptop with 24 GB)
make analyze      # regenerates results/*.csv, figures/ and the report tables
```

Every step is also a subcommand: `python -m spamrobust --help`.

## Layout

```
src/spamrobust/
  config.py            every constant: paths, seeds, grids, hyperparameters  <- start here
  data.py              corpus loading, the fixed splits (step 1)
  metrics.py           the single evaluation function (spam = positive class)
  models/              linear.py (TF-IDF LR / SVM / char-LR), distilbert.py; fit() interface
  perturb.py           sub / space / typo perturbations (step 5)
  augment/             training conditions (step 6): __init__ (builder), eda.py,
                       llm_generate.py (Claude API generator), llm_pool.py (dedup + leakage filter)
  experiments/         tuning.py (steps 3-4), grid.py (step 7), severity.py
  analysis/            results.py (aggregation), stats.py (paired bootstrap, decomposition),
                       figures.py, tables.py, errors.py (step 8)
  integrity.py         sha256 manifest + leakage checks
  review.py            sample sheet for manual review of augmentations
  cli.py               `python -m spamrobust <command>`
tests/                 unit tests + regression test pinning results/runs.csv to the code
data/
  raw/                 SMSSpamCollection (UCI)
  splits/              fixed train/val/test + nested 10/30/100% training subsets (quote-repaired in v2)
  perturbed/           3 perturbation types x 3 independent copies of the test set
  llm/                 raw generations, cleaned pool, seeds, PROMPTS.md (provenance)
  MANIFEST.sha256      checksums of raw/, splits/, perturbed/, llm/
results/
  runs.csv             one row per model x size x condition x seed x test set (raw results)
  preds/*.npy          per-message predictions, shape (10 test sets, 1034), for paired tests
  tuning/              validation tuning results; Hansen's original Colab test scores
  summary.csv, bootstrap.csv, decomposition.csv, cross_perturbation.csv, severity.csv, error_*.{csv,md}
figures/               learning_curves, robustness_gap, cross_perturbation, severity (.pdf/.png)
review/                augmentation_review.csv (author), augmentation_review_agent.csv (AI), REVIEW_NOTES.md
report/                main.pdf (the final report; LaTeX sources not included), cited_numbers.py
docs/                  Hansen's hand-off notes for steps 1-4; AUDIT.md
```

## How to audit

1. `make verify test`: the data is unchanged and leak-free, and the stored results match the code.
2. Read `config.py`, then `augment/__init__.py` and `perturb.py`, which hold the experimental manipulation.
3. `experiments/grid.py` is the only place models are trained for the results. Every test set is scored by
   `metrics.evaluate_predictions`.
4. `analysis/` reads only `results/runs.csv` and `results/preds/`. `analysis/results.py` states the aggregation rule.
5. `docs/AUDIT.md` records the refactor-equivalence checks and the independent review.

## Protocol in one paragraph

The splits are fixed (seed 42, 70/10/20, deduplicated, stratified). Hyperparameters were tuned once on
validation and then held fixed for every condition. Synthetic data is built from training data only. Each
condition adds to the real subset and never replaces it, and all models get identical training sets.
Classical models are deterministic. DistilBERT runs on MPS are not bit-reproducible. Each
(model, size, condition) is trained with 3 seeds. Comparisons use a paired bootstrap over test messages
(10,000 resamples, 95% CI, Holm correction within each table).

## Reproducibility notes

- v2 fixed a CSV quoting bug in the loader and repaired the splits in place (`docs/AUDIT.md`, section 3). The
  pre-fix data and results are in `archive/v1_before_quote_fix/`.

- Classical results reproduce exactly. `tests/test_regression.py` re-trains three configurations and compares
  them prediction by prediction.
- DistilBERT on Apple MPS is not deterministic, so re-runs will differ slightly. Hansen's Colab (CUDA) run of
  the same configuration scored clean F1 0.957; our three MPS seeds (v2) scored 0.950-0.961. This is why every
  DistilBERT condition uses 3 seeds.
- The LLM pool in `data/llm/raw/` was produced by Claude Sonnet 5.5 with the prompts in `data/llm/PROMPTS.md`.
  Regenerating it produces different text; the cleaning step is deterministic.
