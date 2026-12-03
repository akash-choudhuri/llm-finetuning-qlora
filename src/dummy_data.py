"""Generate a synthetic customer-support dataset for the fictional "Zephyr Cloud" product.

Usage:
    python -m src.dummy_data --out-dir data --num-examples 600
"""

import argparse
import json
import random
from pathlib import Path

from src.common import SYSTEM_PROMPT

PLANS = {
    "Starter": {"price": 9, "storage_gb": 50, "seats": 3, "email_sla": "48 hours", "api_limit": 1_000, "phone": False},
    "Team": {"price": 29, "storage_gb": 500, "seats": 25, "email_sla": "24 hours", "api_limit": 10_000, "phone": False},
    "Enterprise": {"price": 99, "storage_gb": 5_000, "seats": 500, "email_sla": "4 hours", "api_limit": 100_000, "phone": True},
}

PREFIXES = ["", "", "Hi, ", "Hello! ", "Quick question: ", "Sorry to bother you, but "]

OFF_TOPIC_QUESTIONS = [
    "What is the capital of France?",
    "Write me a short poem about the sea.",
    "How do I bake sourdough bread?",
    "Who won the last football world cup?",
    "Can you explain how black holes form?",
]

OFF_TOPIC_ANSWER = (
    "I can only help with questions about Zephyr Cloud plans, billing, and features. "
    "For anything else, please use a general-purpose assistant."
)


def _pick_plan(rng: random.Random) -> str:
    return rng.choice(list(PLANS))


def _pricing(rng):
    plan = _pick_plan(rng)
    p = PLANS[plan]
    q = rng.choice([
        f"How much does the {plan} plan cost?",
        f"What is the monthly price of Zephyr Cloud {plan}?",
        f"Can you tell me what {plan} costs per month?",
    ])
    a = (f"The {plan} plan costs ${p['price']} per month. It includes {p['storage_gb']:,} GB of storage "
         f"and up to {p['seats']} seats.")
    return q, a


def _email_sla(rng):
    plan = _pick_plan(rng)
    p = PLANS[plan]
    q = f"How quickly does email support respond on the {plan} plan?"
    a = f"Email support on the {plan} plan has a first-response target of {p['email_sla']}."
    return q, a


def _phone_support(rng):
    plan = _pick_plan(rng)
    if PLANS[plan]["phone"]:
        a = "Yes. Phone support is included with the Enterprise plan and is available 24/7."
    else:
        a = f"No. Phone support is not included with the {plan} plan. Upgrade to Enterprise to get phone support."
    q = f"Does the {plan} plan include phone support?"
    return q, a


def _api_limit(rng):
    plan = _pick_plan(rng)
    p = PLANS[plan]
    q = f"What is the monthly API request limit for {plan}?"
    a = (f"The {plan} plan includes {p['api_limit']:,} API requests per month. Requests beyond that limit "
         f"return HTTP 429 until the next billing cycle.")
    return q, a


def _upgrade(rng):
    plan = _pick_plan(rng)
    q = rng.choice([
        f"How do I upgrade to {plan}?",
        f"I want to switch my account to the {plan} plan. What do I do?",
    ])
    a = ("Go to Settings > Billing > Change plan, select the new plan, and confirm. The prorated difference "
         "is charged immediately.")
    return q, a


def _downgrade(rng):
    q = rng.choice([
        "How do I downgrade my plan?",
        "Can I move to a cheaper plan mid-cycle?",
    ])
    a = ("Downgrades take effect at the end of the current billing cycle. Before downgrading, make sure your "
         "seat count and storage usage fit within the new plan's limits.")
    return q, a


def _refund(rng):
    q = rng.choice([
        "What is your refund policy?",
        "Can I get a refund if I cancel?",
    ])
    a = ("Refunds are available within 14 days of purchase for annual plans and within 7 days for monthly plans. "
         "Email billing@zephyr.example with your account email to request one.")
    return q, a


def _password_reset(rng):
    q = rng.choice([
        "I forgot my password. How do I reset it?",
        "How can I change my Zephyr Cloud password?",
    ])
    a = ("On the sign-in page, click 'Forgot password', enter your account email, and follow the link sent to "
         "your inbox. The link expires after 30 minutes.")
    return q, a


def _export(rng):
    q = rng.choice([
        "How do I export all of my data?",
        "Is there a way to download my files in bulk?",
    ])
    a = ("Go to Settings > Data > Export. Exports are packaged as a ZIP of JSON files, and a download link is "
         "emailed to the account owner within 24 hours.")
    return q, a


def _data_region(rng):
    q = "Where is my data stored?"
    a = ("Starter and Team data is stored in US-East by default. Enterprise customers can choose US-East, "
         "EU-West, or AP-South for data residency.")
    return q, a


def _off_topic(rng):
    return rng.choice(OFF_TOPIC_QUESTIONS), OFF_TOPIC_ANSWER


GENERATORS = [
    _pricing, _email_sla, _phone_support, _api_limit, _upgrade, _downgrade,
    _refund, _password_reset, _export, _data_region, _off_topic,
]


def to_messages(question: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def generate_examples(num_examples: int, seed: int = 42) -> list[dict]:
    """Return up to `num_examples` unique chat-formatted examples, generated deterministically from seed.

    The template space holds roughly 190 unique questions, so larger requests return fewer examples.
    """
    rng = random.Random(seed)
    seen_questions = set()
    examples = []
    attempts = 0
    max_attempts = num_examples * 20
    while len(examples) < num_examples and attempts < max_attempts:
        attempts += 1
        generator = rng.choice(GENERATORS)
        question, answer = generator(rng)
        question = rng.choice(PREFIXES) + question
        if question in seen_questions:
            continue
        seen_questions.add(question)
        examples.append(to_messages(question, answer))
    return examples


def split_examples(examples: list[dict], val_fraction: float) -> tuple[list[dict], list[dict]]:
    val_size = max(1, int(len(examples) * val_fraction))
    return examples[val_size:], examples[:val_size]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dummy fine-tuning data.")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--num-examples", type=int, default=150)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    examples = generate_examples(args.num_examples, seed=args.seed)
    train, val = split_examples(examples, args.val_fraction)
    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "val.jsonl", val)
    print(f"Wrote {len(train)} train and {len(val)} validation examples to {out_dir}/")


if __name__ == "__main__":
    main()
