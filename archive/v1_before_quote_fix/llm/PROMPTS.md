# LLM-generated training data: provenance

**Pipeline.** `spamrobust.augment.llm_generate` (`python -m spamrobust llm-generate`) is the reusable generator: the four jobs below, training-only seeds,
Claude API calls with JSON-schema output, and resumable JSONL output to `data/llm/<out-dir>/`.
Then run `python -m spamrobust llm-pool --raw-dir data/llm/<out-dir>` to clean the output and `python -m spamrobust review-sheet`
to draw a review sample. `python -m spamrobust llm-generate --dry-run` prints the exact prompts without calling the API.
The pool in `raw/` was produced with these jobs and prompts using `claude-sonnet-5-5`, run as agent jobs
rather than through the script. To regenerate with the script, pass `--model claude-sonnet-5-5`
(the default is `claude-opus-5-5`) and Anthropic credentials. Generated text will differ between runs.

**Generator.** Claude Sonnet 5.5 (Anthropic), run as four independent generation jobs on 2026-12-06.
Each job was given the requested label, a style description, and a file of real
seed messages from `splits/train_10pct.csv` (the smallest training subset, which is
contained in the 30% and 100% subsets, so no condition sees messages outside its own
training data). No validation or test message was shown to the generator.

| File | Label | Requested | Focus |
|---|---|---|---|
| `raw/spam_A.jsonl` | spam | 200 | prize/lottery, premium-rate services, ringtones, chat/dating, quizzes, vouchers, opt-out lines |
| `raw/ham_B.jsonl` | ham | 380 | casual chat between friends/partners, plans, short replies |
| `raw/ham_C.jsonl` | ham | 380 | logistics, family/work/school; includes ham with spam-like words (free, win, call, cash) |
| `raw/ham_D.jsonl` | ham | 380 | mix of voices: Singlish, UK casual, formal/polite, emotional, longer rambling messages |

Seed files: `seed_spam.txt` (25 real spam), `seed_ham.txt` (40 real ham), drawn with `random_state=1`.
Note: the spam job reported that it did not open the seed file and wrote from the
style description in the prompt alone.

## Prompt template (spam job; ham jobs analogous, with the focus line changed)

> You are the LLM data generator for a university ML course project studying whether synthetic training
> data makes SMS spam classifiers more robust. Your job: write 200 NEW synthetic SMS messages with label "spam".
> Style reference: read `seed_spam.txt` (25 real spam examples from the training set). The dataset is the UCI
> SMS Spam Collection (UK-centric, ~2010 era): prize/lottery claims, "call 09xxx", premium-rate text services
> ("Txt WIN to 8xxxx, 150p/msg"), ringtone/chat/dating subscriptions, mobile upgrade offers, quiz competitions,
> voucher/holiday offers, "urgent: contact us" messages, opt-out lines ("txt STOP"), £ amounts, SMS
> abbreviations (ur, 2, 4, txt), ALL CAPS fragments.
> Requirements: 200 distinct messages, varied across the subtypes above; vary length (roughly 60–160
> characters); do NOT copy or lightly edit the seed lines, and do NOT reproduce any message you remember from
> the real SMS Spam Collection; use clearly fake numbers; no real brand names or URLs; each must plausibly be
> spam; plain text, single line, no emoji. Output JSON Lines `{"text": ..., "label": "spam"}`.

Ham prompts additionally required: clearly legitimate personal messages (no ads, prize claims or
premium-rate numbers), a wide length range including many very short replies, and non-explicit content.

## Cleaning (`spamrobust.augment.llm_pool`)

| Step | Removed |
|---|---|
| Invalid JSON / empty | 0 |
| Exact duplicates within the pool (case/space-insensitive) | 3 |
| Near-duplicates of a real train/val/test message (char 3-gram TF-IDF cosine ≥ 0.8) | 4 (3 train, 1 test). See `removed_near_duplicates.csv`; all were very short replies such as "Ok", "No prob" |
| Near-duplicates within the pool | 5 |
| **Final pool** (`data/llm/llm_pool.csv`) | **1,328 messages: 200 spam, 1,128 ham** |

Median similarity of a kept message to its nearest real message is 0.32 (95th percentile 0.52), so the
pool is not a paraphrase of the dataset.

## Label-plausibility review

A random sample of 100 pool messages (30 spam, 70 ham; `random_state=7`; rows with method=llm in `review/augmentation_review.csv`) was read
in full. All 100 labels were plausible; none was removed.
Qualitative differences from the real data:
- LLM spam is more templated ("Text WORD to 8xxxx … N pounds per week … STOP to end"). It writes
  "pounds" where real spam usually has "£", and it lacks the garbled sender/footer strings and URLs common in real spam.
- LLM ham is more grammatical and less abbreviated than the real NUS/UK ham, despite the prompts.
- Ham job C deliberately includes legitimate messages that use spam-like words ("top up", "prize for the
  raffle", "transfer me 15 bucks"), which may help precision.
