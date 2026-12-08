"""spamrobust: does synthetic data improve the robustness of spam classifiers?

Modules (read in this order to audit the study):
  config        every constant: paths, seeds, grids, hyperparameters
  data          corpus loading and the fixed splits (step 1)
  metrics       the one evaluation function (spam = positive class)
  models        TF-IDF LR / SVM / char-LR and DistilBERT behind one fit() interface
  perturb       test-time perturbations and char-level augmentation (step 5)
  augment       training conditions: none, dup, char*, eda, llm (step 6)
  experiments   tuning, final test, main grid, severity sweep (steps 3-4, 7)
  analysis      aggregation, paired bootstrap, tables, figures (step 8)
  integrity     data checksums and leakage checks
"""
__version__ = "1.0.0"
