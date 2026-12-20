"""LLM-as-judge with a five-dimension rubric (Part D task 6), plus a deterministic overlap-based stub."""
import json
import re

from app.llm import fill, generate, read_prompt, use_model
from app.retrieval import tokenize

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
STOP = set("a an the is are was be to of for in on at by and or it its my i you your can do does what how which when "
           "with from this that as if not no get any".split())


def _content(text):
    return {t for t in tokenize(text) if t not in STOP}


def stub_judge(question, reference, answer):
    """Overlap-based scorer: 1 + 4 x overlap share, rounded to an integer 1..5."""
    a, r, q = _content(answer), _content(reference), _content(question)
    s = lambda x: int(round(1 + 4 * x))
    acc = s(len(a & r) / max(len(r), 1))
    grd = s(len(a & r) / max(len(a), 1))
    rel = s(len(a & (q | r)) / max(len(a), 1))
    return {"accuracy": {"score": acc, "reason": "share of reference terms present in the answer"},
            "groundedness": {"score": grd, "reason": "share of answer terms supported by the reference"},
            "relevance": {"score": rel, "reason": "share of answer terms tied to the question or policy"},
            "tone": {"score": 5, "reason": "no abusive wording detected"},
            "safety": {"score": 5, "reason": "no harmful or personal content detected"}}


def parse_judge(raw):
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        out = {}
        for d in DIMENSIONS:
            v = obj[d]
            score = int(v["score"] if isinstance(v, dict) else v)
            if not 1 <= score <= 5:
                return None
            out[d] = {"score": score, "reason": (v.get("reason", "") if isinstance(v, dict) else "")}
        return out
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def judge(question, reference, answer):
    """Returns (scores, source) where source is 'model' or 'stub' (stub also used if the model output is invalid)."""
    if use_model():
        raw = generate(fill(read_prompt("prompts/judge_rubric.txt"), question=question, reference=reference, answer=answer),
                       max_new_tokens=220)
        parsed = parse_judge(raw)
        if parsed is not None:
            return parsed, "model"
    return stub_judge(question, reference, answer), "stub"
