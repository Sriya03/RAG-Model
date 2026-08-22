import json

from openai import OpenAI


def build_prompt(query: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Source: {c['filename']} - {c.get('section', '')}]\n{c['text']}"
        for c in chunks
    )
    return f"""You are a support assistant. Answer the question using ONLY the context below.
If the context does not contain enough information to answer confidently, say so explicitly rather than guessing.

Context:
{context}

Question: {query}

Respond in JSON with exactly these fields:
- "answer": your answer as a string
- "sources": a list of the filenames you actually used
- "confidence": "high", "medium", or "low", based on how directly the context supports your answer
"""

def generate_answer(query: str, chunks: list[dict]) -> dict:
    client = OpenAI()
    prompt = build_prompt(query, chunks)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    if content is None:
        return {"answer": "The model returned no response.", "sources": [], "confidence": "low"}
    return json.loads(content)