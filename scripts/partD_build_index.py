"""Part D task 2: build the persisted Chroma index of the help-centre corpus (cosine distance).

Run from the repository root:   PYTHONPATH=. python scripts/partD_build_index.py
The chroma_store/ folder is gitignored on purpose; this script rebuilds it. Prints the facts the report quotes
and writes them to reports/partD_index_facts.json for the Part D report script.
"""
import json

import numpy as np

from app.retrieval import (EMBED_MODEL, build_index, collection, dense, indexed_string, load_docs, recursive_split)


def main():
    docs = load_docs()
    coll, vecs = build_index()
    dim = vecs.shape[1]
    norms = np.linalg.norm(vecs, axis=1)
    assert dim == 384, f"unexpected embedding dimension {dim}"
    assert np.all(np.abs(norms - 1) < 1e-6), "embeddings are not unit length"
    space = collection().configuration.get("hnsw", {}).get("space") if hasattr(collection(), "configuration") else None
    assert space == "cosine", f"collection distance is {space}, expected cosine"

    longest_text = max(len(d["text"]) for d in docs)
    longest_indexed = max(len(indexed_string(d)) for d in docs)
    chunks_text = sum(len(recursive_split(d["text"], 300)) for d in docs)
    chunks_indexed = sum(len(recursive_split(indexed_string(d), 300)) for d in docs)
    assert chunks_text == len(docs) and chunks_indexed == len(docs)

    q ="money back for my order"
    filt = dense(q, k=5, where={"category": "RF"})
    count = collection().count()
    facts = {"embed_model": EMBED_MODEL, "dimension": int(dim), "max_norm_error": float(np.abs(norms - 1).max()),
             "distance": space, "documents": len(docs), "collection_count": int(count),
             "longest_text_chars": longest_text, "longest_indexed_chars": longest_indexed,
             "chunks_text": chunks_text, "chunks_indexed": chunks_indexed,
             "filtered_query": q, "filtered_where": {"category": "RF"},
             "filtered_results": [[d, round(s, 4)] for d, s in filt]}
    with open("reports/partD_index_facts.json", "w") as f:
        json.dump(facts, f, indent=2)
    print(f"collection '{coll.name}' count {count} | distance {space} | dim {dim} | max |norm-1| {facts['max_norm_error']:.1e}")
    print(f"longest policy text {longest_text} chars | longest indexed string {longest_indexed} chars | "
          f"chunks at size 300: {chunks_text} (text) / {chunks_indexed} (indexed) for {len(docs)} documents")
    print(f"metadata-filtered query {q!r} where category=RF -> {facts['filtered_results']}")


if __name__ == "__main__":
    main()
