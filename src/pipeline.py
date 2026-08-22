from dotenv import load_dotenv

from src.generate import generate_answer
from src.ingest import get_or_create_index
from src.retrieve import build_bm25, hybrid_search, load_chunk_corpus

load_dotenv()
def answer_query(query: str, index, bm25, chunks, top_k: int = 5) -> dict:
    retrieved = hybrid_search(index, bm25, chunks, query, top_k=top_k)
    return generate_answer(query, retrieved)


if __name__ == "__main__":
    chunks = load_chunk_corpus()
    bm25 = build_bm25(chunks)
    index = get_or_create_index()

    result = answer_query("how do I force SSO", index, bm25, chunks)
    print(result)