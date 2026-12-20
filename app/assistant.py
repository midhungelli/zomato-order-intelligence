"""Grounded policy answers with a similarity-threshold guardrail (Part D task 4)."""
import json
import os

from app.llm import fill, generate, read_prompt, use_model
from app.retrieval import RETRIEVERS, dense, get_text

REFUSAL = "I don't have information about that. Please contact support."
CONFIG_PATH = "models/support_config.json"   # written by scripts/partD_support_assistant.py
CONTEXT_DOCS = 3


def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            return json.load(f)
    return {"threshold": 0.35, "retriever": "hybrid+rerank"}


def answer(question, threshold=None, retriever=None):
    """Refuse without generating when the best dense cosine similarity is below the threshold;
    otherwise retrieve with the chosen retriever, build the augmented prompt and generate."""
    cfg = load_config()
    threshold = cfg["threshold"] if threshold is None else threshold
    retriever = cfg["retriever"] if retriever is None else retriever
    top_id, top_sim = dense(question, 1)[0]
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim}
    sources = [d for d, _ in RETRIEVERS[retriever](question)][:CONTEXT_DOCS]
    context = "\n".join(get_text(d) for d in sources)
    if use_model():
        text = generate(fill(read_prompt("prompts/rag_answer.txt"), context=context, question=question), max_new_tokens=96)
    else:  # deterministic stub: the top retrieved policy returned verbatim
        text = get_text(sources[0])
    return {"answer": text, "refused": False, "sources": sources, "top_similarity": top_sim}
