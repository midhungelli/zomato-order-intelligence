"""Prompt-engineered ticket triage (Part D task 1)."""
import json
import re

from app.llm import fill, generate, use_model

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

# deterministic stub: keyword rules, used only when the local model is unavailable
STUB_RULES = [
    ("payment_failure", ["deducted", "charged", "payment", "debited", "upi"]),
    ("account", ["otp", "log in", "login", "account", "phone number", "password"]),
    ("refund", ["refund", "money back", "return my money"]),
    ("wrong_item", ["wrong", "missing", "different dish", "not what i ordered"]),
    ("food_quality", ["cold", "stale", "smelled", "tasted", "hair", "spoiled", "quality"]),
    ("delivery_delay", ["late", "rider", "hour", "delivery time", "not reached"]),
]


def parse_label(raw):
    """Return the label if raw contains a JSON object {"category": <one of the six>}, else None (invalid output)."""
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    if not m:
        return None
    try:
        label = json.loads(m.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in LABELS else None


def classify_ticket(text, prompt):
    """Run the model on the filled prompt with greedy decoding; returns {"label", "valid", "raw"}."""
    if use_model():
        raw = generate(fill(prompt, ticket=text), max_new_tokens=20)
    else:
        low = text.lower()
        label = next((lab for lab, words in STUB_RULES if any(w in low for w in words)), "delivery_delay")
        raw = json.dumps({"category": label})
    label = parse_label(raw)
    return {"label": label, "valid": label is not None, "raw": raw}
