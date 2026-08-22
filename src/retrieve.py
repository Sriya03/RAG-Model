import json

from rank_bm25 import BM25Okapi

from src.ingest import embed_batch, get_or_create_index


def embed_query(query: str) -> list[float]:
    return embed_batch([query])[0]

def bm25_search(bm25: BM25Okapi, chunks: list[dict], query: str, top_k: int = 5) -> list[dict]:
    scores = bm25.get_scores(query.lower().split())
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [chunks[i] for i in ranked_indices]

def vector_search(index, query: str, top_k: int = 5) -> list[dict]:
    query_vector = embed_query(query)
    results = index.query(vector=query_vector, top_k=top_k, include_metadata=True)
    return [
        {"score": match.score, **match.metadata}
        for match in results.matches
    ]


def hybrid_search(index, bm25, chunks, query: str, top_k: int = 5) -> list[dict]:
    vector_results = vector_search(index, query, top_k=top_k)
    keyword_results = bm25_search(bm25, chunks, query, top_k=top_k)

    scores = {}
    lookup = {}

    for rank, chunk in enumerate(vector_results):
        key = f"{chunk['filename']}::{chunk.get('chunk_id', '')}"
        scores[key] = scores.get(key, 0) + 1 / (60 + rank)
        lookup[key] = chunk

    for rank, chunk in enumerate(keyword_results):
        key = f"{chunk['filename']}::{chunk.get('chunk_id', '')}"
        scores[key] = scores.get(key, 0) + 1 / (60 + rank)
        lookup[key] = chunk
    top_keys = sorted(scores, key=lambda k: scores[k], reverse=True)[:top_k]
    return [lookup[key] for key in top_keys]


def load_chunk_corpus(path: str = "chunks.json") -> list[dict]:
    with open(path) as f:
        return json.load(f)

def build_bm25(chunks: list[dict]) -> BM25Okapi:
    tokenized = [chunk["text"].lower().split() for chunk in chunks]
    return BM25Okapi(tokenized)
if __name__=="__main__":
    chunks = load_chunk_corpus()
    bm25 = build_bm25(chunks)
    index = get_or_create_index()
    results = hybrid_search(index, bm25, chunks, "how do I reset SSO", top_k=5)
    for r in results:
        print(r["filename"], "-", r.get("section", ""), "-", r["text"][:80])