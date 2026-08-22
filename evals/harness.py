import json

from src.pipeline import answer_query
from src.retrieve import hybrid_search, load_chunk_corpus, build_bm25
from src.ingest import get_or_create_index
from openai import OpenAI


def load_test_set(path: str = "corpus/test_set.json") -> list[dict]:
    with open(path) as f:
        return json.load(f)["queries"]


def judge(query: str, answer: str, context: str, ground_truth: str) -> dict:
    client = OpenAI()
    prompt = f"""Rate this RAG answer, each score 0.0 to 1.0:
- faithfulness: is the answer fully supported by the context, with no invented claims?
- answer_relevance: does the answer address the question asked?

Question: {query}
Context: {context}
Ground truth answer: {ground_truth}
Generated answer: {answer}

Respond in JSON: {{"faithfulness": ..., "answer_relevance": ...}}"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def context_precision(retrieved: list[dict], expected_sources: list[str]) -> float:
    retrieved_files = {r["filename"] for r in retrieved}
    if not retrieved_files:
        return 0.0
    matches = retrieved_files & set(expected_sources)
    return len(matches) / len(retrieved_files)


def run_eval():
    test_set = load_test_set()
    chunks = load_chunk_corpus()
    bm25 = build_bm25(chunks)
    index = get_or_create_index()

    results = []
    for item in test_set:
        query = item["query"]
        retrieved = hybrid_search(index, bm25, chunks, query, top_k=5)
        context = "\n\n".join(r["text"] for r in retrieved)
        answer = answer_query(query, index, bm25, chunks)

        scores = judge(query, answer["answer"], context, item["ground_truth_answer"])
        precision = context_precision(retrieved, item["expected_sources"])

        results.append({
            "id": item["id"],
            "query": query,
            "answer": answer["answer"],
            "confidence": answer["confidence"],
            "context_precision": precision,
            **scores,
        })
    return results
