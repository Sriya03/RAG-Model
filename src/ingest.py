import os
from pathlib import Path

import pytesseract
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from pdf2image import convert_from_path
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader

load_dotenv() 

CORPUS = Path("corpus")
MIN_PDF_TEXT_CHARS = 50
import json


def save_chunks(docs: list[dict], path: str = "chunks.json") -> None:
    all_chunks = flatten_chunks(docs)
    with open(path, "w") as f:
        json.dump(all_chunks, f)

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def read_html(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup.find_all("style"):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def extract_pdf_text(path: Path) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def ocr_pdf(path: Path) -> str:

    return "\n".join(
        pytesseract.image_to_string(image) for image in convert_from_path(path)
    ).strip()


def load_pdf(path: Path) -> str:
    text = extract_pdf_text(path)
    if len(text) < MIN_PDF_TEXT_CHARS:
        return ocr_pdf(path)
    return text


def as_document(path: Path, text: str) -> dict:
    return {"filename": str(path.relative_to(CORPUS)), "text": text}


def load_from(folder: Path, pattern: str, loader) -> list[dict]:
    return [as_document(path, loader(path)) for path in sorted(folder.rglob(pattern))]


def load_data() -> list[dict]:
    return [
        *load_from(CORPUS / "tickets", "*.html", read_html),
        *load_from(CORPUS / "product-docs", "*.md", read_text),
        *load_from(CORPUS / "runbooks", "*.pdf", load_pdf),
    ]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

def chunk_ticket(text: str) -> list[dict]:
    return chunks_from_section({}, [text])



def chunks_from_section(headers: dict, body: list[str]) -> list[dict]:
    combined_text = "\n".join(headers.values()) + "\n" + "\n".join(body)
    header_path = " > ".join(headers.values())  # e.g. "Getting Started > Installation"
    if len(combined_text) > CHUNK_SIZE:
        return [
            {"text": combined_text[i:i + CHUNK_SIZE], "section": header_path}
            for i in range(0, len(combined_text), CHUNK_SIZE - CHUNK_OVERLAP)
        ]
    return [{"text": combined_text, "section": header_path}]


def chunk_markdown(text: str) -> list[dict]:
    current_headers = {}
    current_body = []
    chunks = []
    for line in text.split("\n"):
        if line.startswith("#"):
            stripped = line.lstrip("#")
            no_of_hashes = len(line) - len(stripped)
            header_text = stripped.strip()
            if current_body:
                chunks.extend(chunks_from_section(current_headers, current_body))
            current_headers[no_of_hashes] = header_text
            for key in list(current_headers.keys()):
                if key > no_of_hashes:
                    del current_headers[key]
            current_body = []
        else:
            current_body.append(line)
    if current_body:
        chunks.extend(chunks_from_section(current_headers, current_body))
    return chunks

def chunk_pdf(text: str) -> list[dict]:
    return chunks_from_section({}, [text])

def chunk_documents(docs: list[dict]) -> list[dict]:
    for doc in docs:
        if doc["filename"].endswith(".html"):
            doc["chunks"] = chunk_ticket(doc["text"])
        elif doc["filename"].endswith(".md"):
            doc["chunks"] = chunk_markdown(doc["text"])
        elif doc["filename"].endswith(".pdf"):
            doc["chunks"] = chunk_pdf(doc["text"])
        for chunk_id, chunk in enumerate(doc["chunks"]):
            chunk["chunk_id"] = chunk_id
            chunk["filename"] = doc["filename"]
    return docs

def flatten_chunks(docs: list[dict]) -> list[dict]:
    return [chunk for doc in docs for chunk in doc["chunks"]]


def embed_batch(texts: list[str]) -> list[list[float]]:
    client = OpenAI()
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [d.embedding for d in response.data]


def embed_chunks(docs: list[dict]) -> list[dict]:
    all_chunks = flatten_chunks(docs)
    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = embed_batch(texts)
    for chunk, embedding in zip(all_chunks, embeddings):
        chunk["embedding"] = embedding
    return docs

INDEX_NAME = "rag-checkpoint"

def get_or_create_index():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
        pc.create_index(
            name=INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(INDEX_NAME)

def upsert_chunks(index, docs: list[dict], batch_size: int = 100) -> None:
    all_chunks = flatten_chunks(docs)
    vectors = [
        {
            "id": f"{chunk['filename']}::{chunk['chunk_id']}",
            "values": chunk["embedding"],
            "metadata": {"filename": chunk["filename"], "text": chunk["text"], "section": chunk.get("section", "")},
        }
        for chunk in all_chunks
    ]
    for i in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[i:i + batch_size])
if __name__ == "__main__":
    docs = load_data()
    docs = chunk_documents(docs)
    save_chunks(docs)
    docs = embed_chunks(docs)
    index = get_or_create_index()
    upsert_chunks(index, docs)