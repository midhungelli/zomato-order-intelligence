"""Retrieval over the help-centre corpus (Part D tasks 2 and 3).

Every document is indexed as the string "<doc_id>: <text>" for every retriever and for the guardrail,
because customers quote policy ids (for example "What does ZPOL-GC-04 say?").
"""
import functools
import json
import re

import numpy as np

CORPUS_PATH = "data/help_center.json"
CHROMA_DIR = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"      # 384-dimensional, free, runs locally
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"       # free cross-encoder, runs locally
TOP_K = 10
RRF_K = 60


@functools.lru_cache(maxsize=1)
def load_docs():
    with open(CORPUS_PATH) as f:
        return json.load(f)


def indexed_string(doc):
    return f"{doc['doc_id']}: {doc['text']}"


@functools.lru_cache(maxsize=1)
def _by_id():
    return {d["doc_id"]: indexed_string(d) for d in load_docs()}


def doc_category(doc_id):
    """The two letters after ZPOL-, e.g. ZPOL-RF-01 -> RF."""
    return doc_id.split("-")[1]


@functools.lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts):
    """Normalised embeddings; the SAME model is used for documents and queries."""
    return np.asarray(embedder().encode(list(texts), normalize_embeddings=True), dtype=np.float32)


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ", "")):
    """Short recursive character splitter: split on the coarsest separator that keeps pieces <= chunk_size."""
    if len(text) <= chunk_size:
        return [text]
    sep, rest = separators[0], separators[1:]
    parts = text.split(sep) if sep else list(text)
    chunks, cur = [], ""
    for p in parts:
        cand = cur + (sep if cur else "") + p
        if len(cand) <= chunk_size:
            cur = cand
        else:
            if cur:
                chunks.append(cur)
            cur = p if len(p) <= chunk_size else ""
            if len(p) > chunk_size:
                chunks.extend(recursive_split(p, chunk_size, rest))
    if cur:
        chunks.append(cur)
    return chunks


def _client():
    import chromadb
    return chromadb.PersistentClient(path=CHROMA_DIR)


def build_index():
    """(Re)build the persisted Chroma collection with COSINE distance (Chroma's default is squared L2)."""
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    coll = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
    docs = load_docs()
    strings = [indexed_string(d) for d in docs]
    vecs = embed(strings)
    coll.add(ids=[d["doc_id"] for d in docs], documents=strings, embeddings=vecs.tolist(),
             metadatas=[{"category": doc_category(d["doc_id"])} for d in docs])
    collection.cache_clear()
    return coll, vecs


@functools.lru_cache(maxsize=1)
def collection():
    return _client().get_collection(COLLECTION, embedding_function=None)


def dense(query, k=TOP_K, where=None):
    """Dense retrieval: list of (doc_id, cosine similarity = 1 - cosine distance), best first."""
    res = collection().query(query_embeddings=embed([query]).tolist(), n_results=k, where=where)
    return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]


def tokenize(text):
    """Split on anything other than letters and digits, so ZPOL-GC-04 becomes zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


@functools.lru_cache(maxsize=1)
def _bm25():
    from rank_bm25 import BM25Okapi
    docs = load_docs()
    return BM25Okapi([tokenize(indexed_string(d)) for d in docs]), [d["doc_id"] for d in docs]


def bm25(query, k=TOP_K):
    """BM25 keyword retrieval; only documents with a positive score are returned."""
    model, ids = _bm25()
    scores = model.get_scores(tokenize(query))
    order = sorted(range(len(ids)), key=lambda j: (-scores[j], j))
    return [(ids[j], float(scores[j])) for j in order if scores[j] > 0][:k]


def hybrid(query, k=TOP_K):
    """Reciprocal rank fusion of the dense and BM25 top 10: score = 1/(60 + rank_dense) + 1/(60 + rank_bm25)."""
    fused = {}
    for ranking in (dense(query, TOP_K), bm25(query, TOP_K)):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda t: (-t[1], t[0]))[:k]


@functools.lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="cpu")


def rerank(query, k=TOP_K):
    """Hybrid top 10 re-ordered by the cross-encoder score."""
    cands = [d for d, _ in hybrid(query, TOP_K)]
    scores = reranker().predict([(query, _by_id()[d]) for d in cands])
    return sorted(zip(cands, map(float, scores)), key=lambda t: (-t[1], t[0]))[:k]


RETRIEVERS = {"dense": dense, "bm25": bm25, "hybrid": hybrid, "hybrid+rerank": rerank}


def get_text(doc_id):
    return _by_id()[doc_id]
