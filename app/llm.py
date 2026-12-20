"""Local language model (free, offline after a one-time download) with a deterministic stub fallback.

Model: Qwen2.5-0.5B-Instruct through Hugging Face transformers on CPU, greedy decoding (do_sample=False).
Set ASSISTANT_STUB=1 to force the deterministic stub (keyword triage, verbatim policy answers, overlap judge).
"""
import functools
import os

MODEL_ID = os.environ.get("ASSISTANT_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


def fill(template, **values):
    """Fill {placeholders} with plain replacement (templates contain literal JSON braces, so no str.format)."""
    for k, v in values.items():
        template = template.replace("{" + k + "}", str(v))
    return template


def read_prompt(path):
    with open(path) as f:
        return f.read()


@functools.lru_cache(maxsize=1)
def _load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    model.eval()
    return tok, model


@functools.lru_cache(maxsize=1)
def use_model():
    """True when the local model can be loaded and the stub is not forced."""
    if os.environ.get("ASSISTANT_STUB") == "1":
        return False
    try:
        _load()
        return True
    except Exception:  # no network for the first download, not enough memory, ...
        return False


def generate(prompt, max_new_tokens=64):
    """Greedy, deterministic generation for one user prompt."""
    import torch
    tok, model = _load()
    # transformers 5.x: apply_chat_template returns a BatchEncoding when return_dict=True -> pass as **inputs
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
