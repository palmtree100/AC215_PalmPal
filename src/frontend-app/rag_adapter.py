
"""PalmPal Text RAG adapter using ChromaDB and Gemini."""

import os
from functools import lru_cache

import chromadb
from google import genai
from google.genai import types


CHROMADB_HOST = os.getenv("CHROMADB_HOST", "llm-rag-chromadb")
# CHROMADB_PORT = int(os.getenv("CHROMADB_PORT", "8000"))
CHROMADB_PORT = int(os.getenv("CHROMADB_PORT", "8005"))

GCP_PROJECT = os.getenv("GCP_PROJECT")
GCP_LOCATION = os.getenv("GCP_LOCATION", "global")

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATIVE_MODEL = "gemini-3.1-flash-lite"
EMBEDDING_DIMENSION = 256

COLLECTION_NAME = os.getenv(
    "RAG_COLLECTION",
    "char-split-collection"
)


@lru_cache(maxsize=1)
def get_llm_client():
    if not GCP_PROJECT:
        raise RuntimeError("GCP_PROJECT is not configured.")

    return genai.Client(
        vertexai=True,
        project=GCP_PROJECT,
        location=GCP_LOCATION
    )


@lru_cache(maxsize=1)
def get_chroma_collection():
    client = chromadb.HttpClient(
        host=CHROMADB_HOST,
        port=CHROMADB_PORT
    )

    return client.get_collection(name=COLLECTION_NAME)


def generate_query_embedding(question):
    client = get_llm_client()

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSION
        )
    )

    return response.embeddings[0].values


def ask_rag(question):
    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    collection = get_chroma_collection()
    embedding = generate_query_embedding(question)

    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(10, collection.count()),
        include=["documents", "metadatas"]
    )

    documents = results.get("documents", [[]])[0]

    if not documents:
        return {
            "answer": "I couldn't find relevant information in the palm knowledge base.",
            "sources": [],
            "mock": False
        }

    context = "\n\n".join(documents)

    prompt = f"""
You are PalmPal, an educational assistant about palm trees.

Answer the user's question using only the retrieved context.
If the context is insufficient, clearly say so.
Do not invent facts.

Retrieved context:
{context}

User question:
{question}
"""

    response = get_llm_client().models.generate_content(
        model=GENERATIVE_MODEL,
        contents=prompt
    )

    metadata = results.get("metadatas") or [[]]
    sources = [
        item.get("source")
        for item in metadata[0]
        if item and item.get("source")
    ]

    return {
        "answer": response.text or "No response generated.",
        "sources": list(dict.fromkeys(sources)),
        "mock": False
    }
