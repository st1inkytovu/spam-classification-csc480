# Audit log

## 1. Refactor equivalence (flat scripts → `spamrobust` package), 2026-12-06

The experiments were first run with flat scripts (`finalProject/`). The package reproduces them as follows:

| Check | Result |
|---|---|
| `data.make_splits` rebuilt from the raw corpus | 6/6 split files byte-identical to Hansen's originals |
| `perturb` test sets (3 kinds × 3 seeds) | 9/9 byte-identical |
| `llm-pool` cleaning of the raw generations | pool and removed-near-duplicates files byte-identical |
| `build_training_set`, 3 sizes × 7 conditions × 3 seeds | 63/63 identical (sha256 of CSV serialisation) |
| Full classical grid (3 models × 3 sizes × 7 conditions × 3 seeds = 189 runs) | 1,890/1,890 rows matched; 189/189 prediction files identical |
| Paired bootstrap, classical rows | 189/189 comparisons identical (max abs. difference 0) |
| Validation tuning, classical models | same best C for LR-word (1000), SVM-word (1000), LR-char (1e5) |

**Defect found and fixed.** `LinearSVC` was unseeded in the original `svm.py`. liblinear's dual solver
shuffles with NumPy's global RNG, so one re-run produced 1 differing prediction out of 1,954,260
(`svm|10|none|2`, perturbed copy `sub_s1002`, message 827). The package now sets `random_state=42`.
With it, all 189 classical prediction files equal the originals, so no reported number changed.

DistilBERT runs (51: 36 main grid, 6 cross-perturbation, 9 duplication control, plus the severity sweep) were
executed by the flat scripts on the GPU. Their inputs are covered by the checks above (identical training and
test sets, same model code and hyperparameters). They were brought in with `python -m spamrobust import-runs`,
which accepts only complete runs and re-scores every saved prediction array against the stored confusion
counts before copying it (51/51 verified). On Apple MPS they are not bit-reproducible; that variability is
reported through 3 seeds per condition.

## 2. Independent review, 2026-12-06

Three reviewers (separate Claude agents with fresh context, given the repository and the proposal but not
the authors' conclusions) audited (a) methodology and leakage, (b) code correctness line by line, and
(c) the numbers, recomputed from `runs.csv` and `preds/` with their own code. No reviewer found a
reported number that was wrong. Their scripts are kept in the session scratch space; findings and
resolutions are below.

### Verified by the reviewers
- 1,890/1,890 `runs.csv` rows are internally consistent; the `.npy` predictions reproduce every row's
  confusion counts; the row order matches `TEST_SET_ORDER`; every (model, size, condition) has exactly 3 seeds.
- `summary.csv` (315 rows), `bootstrap.csv` point estimates (189 rows), `decomposition.csv`,
  `cross_perturbation.csv` and 333 table cells match independent recomputation exactly.
- No exact text overlap between splits; vectorisers fit on training text only; tuning uses validation only;
  RNG streams for augmentation, test perturbation, severity and bootstrap are disjoint; perturbed test sets
  regenerate byte-identically.

### Findings and resolutions

| # | Finding (severity) | Resolution |
|---|---|---|
| R1 | 50 test messages (43 of 131 test spam) are near-duplicates of training messages (reformatted spam templates); exact dedup misses them (major) | Disclosed. Added `stats.near_duplicates` and a sensitivity analysis (`near_dup_sensitivity.csv`, report table): absolute F1 drops by 2-5 points without them, while only 7 of 72 classical augmentation deltas change sign, all of them under 0.3 points |
| R2 | LLM pool not produced by the documented script; generator jobs had file access (major) | Docstrings and PROMPTS.md corrected. Transcripts checked: no generator job read any split or the raw corpus, and none opened the seed files (`data/llm/generation_toolcalls.txt`). Possible pretraining memorisation is disclosed |
| R3 | "Manual review" had not been done by a person (major) | An independent AI reviewer (separate agent, blind to the authors' notes) judged all 160 rows (`review/augmentation_review_agent.csv`): 160/160 labels kept, 8 rows only partly readable. The author (M. Bilal) then reviewed the sheet and agreed with all 160 labels (160/160 agreement with the AI reviewer; kappa undefined because both answered yes on every row). Readability and notes come from the AI review only |
| R4 | Bootstrap CI conditional on trained models; 35/189 comparisons called significant with no multiplicity control; borderline CIs flip under Monte Carlo noise (major) | `N_BOOT` raised to 10,000. Added bootstrap p-values, Holm correction per table (bold = Holm-significant, * = unadjusted only) and per-seed deltas. The caveat is stated in the report |
| R5 | Char augmentation is tested in-distribution on sub/space; only typo is unseen (major) | The report treats typo as the generalisation test |
| R6 | `llm` sampler would dilute the spam rate if the pool were short of spam; divides by zero if rate = 1 (major, latent) | Fixed (both classes shrink together); tests added. Current training sets are unchanged (63/63 hashes identical) |
| R7 | Severity sweep missing from the package outputs; `analyze` skipped it silently (major) | Classical sweep re-run in the package (108/108 rows identical to the original); missing input now raises a warning |
| R8 | Raw corpus parsed with default CSV quoting: 3 messages merged into one training text, ~53 messages lost quote characters; all affected messages are ham (minor) | **Fixed in v2** (see section 3): the loader reads the file with quoting disabled, the existing splits were repaired in place, and every experiment was re-run |
| R9 | `sub` falls back to an inserted space for words without look-alike letters (1.6% of sub edits); some typo swaps are no-ops (minor) | Disclosed in `perturb.py` and the report. Test sets are frozen |
| R10 | Mixed units, a dropped ± on noisy cells, negative zero, fragile labels, hard-coded counts (minor) | Fixed in `tables.py`, `figures.py`, `errors.py`; test added for negative zero |
| R11 | Resume/aggregation would not notice incomplete or duplicated runs (minor) | `Results.load` now rejects any run without exactly 10 unique test-set rows; test added |
| R12 | Integrity check skipped `data/perturbed`, trusted the pool's own similarity column, ignored untracked files (minor) | All three fixed |
| R13 | Tests weaker than their names (minor) | Added: LLM-sampler edge cases, `.npy` row-order pin against `runs.csv`, incomplete-run rejection, Holm, bootstrap p |
| R14 | Hyperparameters tuned once on unaugmented 100% data; LR-char C at the grid edge (minor) | Disclosed as a limitation (conservative toward `none`) |


## 3. v2: quote fix (2026-12-07)

Finding R8 was fixed after the report draft, at the authors' request.

- **Cause.** `pd.read_csv` with default quoting treats a message that starts with `"` as a quoted field. 52 ham messages lost their quote characters, and one training text swallowed the next two raw lines (3 ham messages merged). The loader read 5,572 of 5,574 messages.
- **Fix.** `data.load_raw` now uses `quoting=csv.QUOTE_NONE` (5,574 messages, 5,171 unique). `data.repair_splits` (CLI `repair-splits`) corrected the existing split files **in place** rather than re-splitting, so every message stays in its split and Hansen's tuning still applies. Each damaged text was matched to the unique raw message equal to it after removing quotes; the merged row was replaced by its 3 raw messages. Changed rows: train 30 (train grows 3,618 -> 3,620), val 8, test 15, 10% subset 1, 30% subset 8. Spam is unaffected and the test label order is identical.
- **Downstream.** Perturbed test sets regenerated. LLM pool rebuilt: identical messages and removals (only the diagnostic `max_sim_real` column moved, by at most 0.013). Manifest rewritten; `verify` OK. All 189 classical runs, 51 DistilBERT runs and both severity sweeps re-run from scratch with the package; analysis and report regenerated.
- **Where the v2 runs ran.** Classical runs and the classical severity sweep on the M5 laptop. All 51 DistilBERT runs and the DistilBERT severity sweep on `vessel` (Apple M3 Ultra, MPS, same pinned Python 3.12 environment, data manifest verified there), then brought back with `import-runs`, which checked every prediction file against its stored counts (51/51). 21 partial DistilBERT runs from an interrupted local job were discarded, so all DistilBERT results come from one machine.
- **What changed.** Classical scores moved by at most 0.006 F1 (sub+space effects by at most 0.003) (they are deterministic, so this is the effect of the data fix). DistilBERT results moved more, because MPS training is not reproducible across runs and machines; some conclusions changed (duplication now hurts DistilBERT only at 10% data; char vs dup at 100% is no longer significant; sub-only training matches mixed edits). The report was rewritten from the v2 numbers (`report/cited_numbers.py` lists every cited number) and states this run-to-run variation as a limitation.
- **Ablation condition added (v2).** `char_spam` (config `ABLATION_CONDITIONS`): one copy of every message with only the spam copies perturbed and the ham copies duplicated, so it is size-matched to `char` and `dup`. Run for all classical models at every size and for DistilBERT at 100% (on `vessel`, imported with verification). It tests the report's claim that perturbing ham is what makes char augmentation work: DistilBERT's sub+space F1 falls to 0.649 with it.
- **Not redone.** Hyperparameter tuning (8 validation texts gained quote marks). The review sheet was drawn from the v1 training set; 2 of its 160 rows show a quote-stripped original. The augmentation methods are unchanged.
- **Archive.** The v1 data, results, figures, tables and report are kept in `archive/v1_before_quote_fix/`.
