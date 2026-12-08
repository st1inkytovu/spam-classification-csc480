"""Every constant of the study in one place: paths, seeds, grids, hyperparameters.

Nothing else in the package hard-codes a number that affects results. To audit an
experimental choice, read this file; to change one, change it here.
"""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]          # repository root (src layout)
DATA = ROOT / "data"
RAW_FILE = DATA / "raw" / "SMSSpamCollection"
RAW_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SPLITS = DATA / "splits"
PERTURBED = DATA / "perturbed"
LLM_DIR = DATA / "llm"
LLM_RAW = LLM_DIR / "raw"
LLM_POOL = LLM_DIR / "llm_pool.csv"
MANIFEST = DATA / "MANIFEST.sha256"

RESULTS = ROOT / "results"
RUNS_CSV = RESULTS / "runs.csv"
PREDS_DIR = RESULTS / "preds"
SEVERITY_CSV = RESULTS / "severity.csv"
TUNING_DIR = RESULTS / "tuning"
FIGURES = ROOT / "figures"
TABLES = ROOT / "report" / "tables"
REVIEW = ROOT / "review"

# ----------------------------------------------------------------------------- data splits (steps 1-4)
SPLIT_SEED = 42
VAL_FRAC = 0.10
TEST_FRAC = 0.20
TRAIN_SIZES = [10, 30, 100]                          # % of the training split

# ----------------------------------------------------------------------------- models
MODELS = ["logreg", "svm", "charlr", "distilbert"]
C_GRID = [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]
DISTILBERT_NAME = "distilbert-base-uncased"
DISTILBERT_MAX_LEN = 128
DISTILBERT_GRID = {"lr": [2e-5, 3e-5, 5e-5], "epochs": [2, 3], "batch_size": [16]}

# Chosen by spam F1 on the validation set (results/tuning/*.json); fixed for every condition.
BEST_PARAMS = {
    "logreg": {"C": 1000},
    "svm": {"C": 1000},
    "charlr": {"C": 100000},
    "distilbert": {"lr": 2e-5, "epochs": 2, "batch_size": 16},
}

# ----------------------------------------------------------------------------- perturbation (step 5)
PERTURB_RATE = 0.30          # fraction of eligible words edited per message
MIN_WORD_LEN = 3             # eligible words: alphabetic, >= 3 letters
PERTURB_KINDS = ["sub", "space", "typo"]
TEST_PERTURB_SEEDS = [1001, 1002, 1003]   # three independent perturbed copies of test
SEVERITY_RATES = [0.1, 0.3, 0.6, 1.0]
SEVERITY_SEED = 2001

# ----------------------------------------------------------------------------- augmentation (step 6)
CONDITIONS = ["none", "char", "eda", "llm"]           # main comparison
CROSS_CONDITIONS = ["char_sub", "char_space"]         # cross-perturbation analysis
CONTROL_CONDITIONS = ["dup"]                          # duplication control
ABLATION_CONDITIONS = ["char_spam"]                   # char aug. with only the spam copies perturbed
ALL_CONDITIONS = CONDITIONS + CROSS_CONDITIONS + CONTROL_CONDITIONS + ABLATION_CONDITIONS
TRAIN_SEEDS = [0, 1, 2]
EDA_ALPHA = 0.1
LLM_DEDUP_THRESHOLD = 0.8    # char 3-gram TF-IDF cosine


def augmentation_seed(size: int, seed: int) -> int:
    """RNG seed for building a training condition. Disjoint from the test seeds (1001-1003)."""
    return 10_000 * (TRAIN_SIZES.index(size) + 1) + seed


# ----------------------------------------------------------------------------- analysis (step 8)
N_BOOT = 10000
BOOT_SEED = 0
ALPHA = 0.05                 # family-wise level for Holm correction (per table)
NEAR_DUP_THRESHOLD = 0.8     # test message counted as near-duplicate of training (char 3-gram cosine)
