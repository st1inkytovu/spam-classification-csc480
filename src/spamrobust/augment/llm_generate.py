"""LLM-generated training data (step 6): reusable generator using the Claude API.

Pipeline
  1. seeds    real examples sampled from the 10% training subset ONLY (it is nested
              in the 30%/100% subsets, so no condition sees data outside its own
              training set; validation/test are never shown to the model)
  2. generate one request per batch: requested label + style focus + a fresh
              random sample of seed messages + messages already produced by this
              job (so the model avoids repeating itself); the reply is constrained
              to a JSON schema {"messages": [str, ...]}
  3. write    data/llm/<out-dir>/<job>.jsonl, one {"text", "label"} per line
  4. clean    python -m spamrobust llm-pool --raw-dir data/llm/<out-dir>
              (dedup + near-duplicate filter against ALL real messages + pool)
  5. review   python -m spamrobust review-sheet, then read review/augmentation_review.csv

PROVENANCE OF THE POOL USED IN THE EXPERIMENTS (data/llm/raw/): it was NOT produced by this
script. It came from four Claude Sonnet 5.5 agent jobs (spam_A, ham_B, ham_C, ham_D) that were
given the same label, focus and rules, asked for the whole quota (200 or 380 messages) at once,
and pointed to seed files of training messages. The jobs did not open the seed files, so they
wrote from the style descriptions alone, and they did not read any split
(data/llm/generation_toolcalls.txt). This script is the reproducible version of that pipeline;
its output will differ from the pool.

Usage (through the CLI)
  python -m spamrobust llm-generate --dry-run                 # print the prompts, no API call
  python -m spamrobust llm-generate --out-dir raw_api         # needs Anthropic credentials
  python -m spamrobust llm-generate --jobs spam_A --batch 40
"""
import json
import os
import random

import pandas as pd

from .. import config

SEED_FILE = config.SPLITS / "train_10pct.csv"

JOBS = {
    "spam_A": dict(label="spam", n=200, focus=(
        "UK-style SMS spam from around 2010: prize/lottery claims, 'call 09xxx', premium-rate text "
        "services ('Txt WIN to 8xxxx, 150p/msg'), ringtone/chat/dating subscriptions, mobile upgrade "
        "offers, quiz competitions, voucher/holiday offers, 'urgent: contact us' messages, opt-out lines "
        "('txt STOP'), money amounts, SMS abbreviations (ur, 2, 4, txt), ALL CAPS fragments. "
        "Vary the subtype, tone and formatting; roughly 60-160 characters.")),
    "ham_B": dict(label="ham", n=380, focus=(
        "Casual chat between friends and partners: making plans, meeting up, joking, teasing, "
        "love/miss-you texts, short replies and acknowledgements, asking where someone is. About a "
        "third should be under 30 characters.")),
    "ham_C": dict(label="ham", n=380, focus=(
        "Everyday logistics and family/work/school: picking someone up, shopping, being late, lectures "
        "and exams, work shifts, bills, appointments, travel, passing on phone numbers, borrowing "
        "things or money. Deliberately include some legitimate messages that contain spam-like words "
        "in a personal context (free, win, call, prize at a quiz night, cash, offer, txt, prices).")),
    "ham_D": dict(label="ham", n=380, focus=(
        "A variety of voices: Singlish-flavoured student texts (lor, leh, lah, meh, dun, liao), UK casual "
        "texts (mate, innit, cheers, x), formal/polite messages (teacher, landlord, colleague), "
        "emotional ones (sorry, get well, condolences, good luck, birthday), and a few rambling "
        "personal messages up to 200 characters.")),
}

SYSTEM = (
    "You generate synthetic training data for a university research project on SMS spam filtering "
    "(UCI SMS Spam Collection style: UK and Singaporean texters, around 2010). Every message you "
    "write is fictional; phone numbers and short codes are made up and no real brands or URLs appear."
)

PROMPT = """Write {k} NEW SMS messages with label "{label}".

Focus for this batch: {focus}

Real {label} messages from the training data, for style only:
{seeds}

Rules:
- Each message must clearly deserve the label "{label}"{label_rule}.
- Do not copy or lightly edit the examples, and do not reproduce any message you remember from the
  real SMS Spam Collection. Invent new wording.
- Vary length, punctuation and abbreviations like real SMS. Plain text, one line each, no emoji.
- Do not repeat or paraphrase any of these messages already generated for this job:
{previous}"""

LABEL_RULE = {
    "spam": " (unsolicited commercial, prize, premium-rate or subscription message)",
    "ham": " (a legitimate personal message: no advertising, prize claims or premium-rate numbers)",
}

SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {"type": "string"}}},
    "required": ["messages"],
    "additionalProperties": False,
}


def build_prompt(job, k, rng, seeds, previous):
    spec = JOBS[job]
    pool = seeds[seeds["label"] == spec["label"]]["text"].tolist()
    sample = rng.sample(pool, min(len(pool), 25 if spec["label"] == "spam" else 40))
    prev = previous[-150:]
    return PROMPT.format(
        k=k, label=spec["label"], focus=spec["focus"], label_rule=LABEL_RULE[spec["label"]],
        seeds="\n".join(f"- {s}" for s in sample),
        previous="\n".join(f"- {p}" for p in prev) if prev else "- (none yet)",
    )


def call_claude(client, model, prompt):
    """One generation request; returns a list of message strings."""
    import anthropic

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "medium",
                           "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.BadRequestError as e:
        raise SystemExit(f"Bad request: {e.message}")
    except anthropic.AuthenticationError:
        raise SystemExit("No valid Anthropic credentials (run `ant auth login` or set ANTHROPIC_API_KEY).")
    except anthropic.RateLimitError:
        raise SystemExit("Rate limited after retries; rerun later (finished batches are kept).")
    except anthropic.APIConnectionError as e:
        raise SystemExit(f"Connection error: {e}")

    if response.stop_reason == "refusal":
        cat = response.stop_details.category if response.stop_details else None
        print(f"  request declined (category: {cat}); skipping batch")
        return []
    if response.stop_reason == "max_tokens":
        print("  reply hit max_tokens; skipping batch (lower --batch)")
        return []
    text = next(b.text for b in response.content if b.type == "text")
    return [m.strip().replace("\n", " ") for m in json.loads(text)["messages"] if m.strip()]


def generate(jobs=None, model="claude-opus-5-5", batch=50, out_dir="raw_api", seed=1, dry_run=False):
    """Generate the requested jobs into data/llm/<out_dir>/<job>.jsonl (resumable)."""
    jobs = jobs or list(JOBS)
    seeds = pd.read_csv(SEED_FILE)
    out_path = config.LLM_DIR / out_dir
    if out_dir == "raw" and not dry_run:
        raise SystemExit("Refusing to overwrite data/llm/raw (the pool used in the experiments).")
    client = None
    if not dry_run:
        import anthropic
        client = anthropic.Anthropic()
        os.makedirs(out_path, exist_ok=True)

    for job in jobs:
        spec = JOBS[job]
        rng = random.Random(f"{seed}-{job}")
        path = out_path / f"{job}.jsonl"
        done = []
        if os.path.exists(path):  # resume
            done = [json.loads(line)["text"] for line in open(path, encoding="utf-8")]
        print(f"{job}: {spec['label']}, target {spec['n']}, have {len(done)}")
        while len(done) < spec["n"]:
            k = min(batch, spec["n"] - len(done))
            prompt = build_prompt(job, k, rng, seeds, done)
            if dry_run:
                print("-" * 70 + "\n" + prompt + "\n" + "-" * 70)
                break
            new = call_claude(client, model, prompt)
            if not new:
                break
            seen = {d.lower() for d in done}
            new = [m for m in new if m.lower() not in seen][:k]
            with open(path, "a", encoding="utf-8") as f:
                for m in new:
                    f.write(json.dumps({"text": m, "label": spec["label"]}) + "\n")
            done += new
            print(f"  +{len(new)} (total {len(done)})")
    if not dry_run:
        print(f"\nNext: python -m spamrobust llm-pool --raw-dir {out_path}")
