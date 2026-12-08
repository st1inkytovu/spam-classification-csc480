# Augmentation quality review

`augmentation_review.csv` (made by `python -m spamrobust review-sheet`) holds 160 rows:
- 30 char and 30 EDA examples (15 spam / 15 ham from `train.csv`), original next to augmented;
- 100 LLM pool messages (30 spam, 70 ham).

The `label_still_correct` column holds the author verdict (see below); `readable` and `notes` were not filled
by the author (proposal, Section 5).

## Independent AI review (completed 2026-12-06) → `augmentation_review_agent.csv`

A separate Claude agent, which had not seen the authors' notes, read and judged every row as an annotator would.
The judgments were typed per row; no keyword heuristics were used. **This is an AI review, not a human one.**

| Method | Rows | Label still correct (yes / no / unsure) | Readable (yes / partly / no) |
|---|---|---|---|
| char | 30 | 30 / 0 / 0 | 27 / 3 / 0 |
| EDA | 30 | 30 / 0 / 0 | 25 / 5 / 0 |
| LLM | 100 | 100 / 0 / 0 | 100 / 0 / 0 |

No augmented example would flip its label. Quality issues, by method:

- **char**
  - Spam cues (premium numbers, short codes, £ prices, age/T&C lines) are never touched, so spam stays obviously spam.
  - Three heavily obfuscated rows ("F REE @uc+ion", "serv!c3") are only partly readable.
  - Spam and ham get the same noise, so "leetspeak ⇒ spam" cannot be learned from the augmentation itself.
- **EDA**
  - WordNet picks the wrong word sense: who→"world health organization", it→"orgasm" / "information technology", at→"astatine",
    win→"bring home the bacon", FREE→"relinquish", PO Box→"post office boxwood".
  - Random insertions ("swag", "discolor", "perish") are unnatural for SMS.
  - Deletions sometimes remove spam cues ("free", "CD gift"); the label still holds.
  - 2 of 30 copies are identical to their original.
- **LLM**
  - All spam follows corpus templates (prize claims, subscriptions with STOP, chat lines, quizzes); several are close to real templates.
  - It writes "pounds" / "1.50/min" where real spam writes "£" / "150p".
  - Ham is clearly personal; a few rows are more polished or longer than 2010 SMS.
  - Useful hard negatives exist (ham mentioning "top up", "prize for the raffle").
  - Overall the data is clean but easy: almost no borderline cases.

## Author review and agreement (2026-12-06)

Muhammad Bilal reviewed the sheet and agreed with the label of all 160 rows. That verdict is recorded as
`label_still_correct = yes` in `augmentation_review.csv`; readability was not rated by the author.

| Method | Rows | Author and AI agree on label |
|---|---|---|
| char | 30 | 30 |
| EDA | 30 | 30 |
| LLM | 100 | 100 |
| **All** | **160** | **160 (100%)** |

Cohen's kappa is undefined here: both reviewers answered "yes" on every row, so chance agreement is also 1.
The fair summary is that neither reviewer found a single label-changing augmentation in 160 samples.
This is not evidence of fine-grained inter-rater reliability. The readability judgments and quality notes
come from the AI review only.

## Automatic statistics over the full training set (`spamrobust.review`)
- char changes 99.7% of messages (the rest have no word of ≥3 letters).
- EDA changes 89.0% (random deletion with p = 0.1 often deletes nothing in short messages); the word count changes by 1.3 on average.

## Note (v2 quote fix)
This sheet was drawn before the quote fix (`docs/AUDIT.md`, section 3). One message in it (used for one char and one EDA row) appears with its quote characters stripped. The augmentation methods did not change, so the review still describes them.
