import os
import argparse
import pandas as pd
import json
import time
import glob
import hashlib
import chromadb
import mimetypes

# Vertex AI
from google import genai
from google.genai import types

# Langchain
from langchain.text_splitter import CharacterTextSplitter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from semantic_splitter import SemanticChunker

# Setup
GCP_PROJECT = os.environ["GCP_PROJECT"]
GCP_LOCATION = "global"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 256
GENERATIVE_MODEL = "gemini-3.1-flash-lite"
# INPUT_FOLDER = "input-datasets"
# OUTPUT_FOLDER = "outputs"
INPUT_FOLDER = "inputs_palm_info"
OUTPUT_FOLDER = "outputs_palm_info"
INPUT_IMAGES_FOLDER = "inputs_palm_images"
OUTPUT_IMAGES_FOLDER = "outputs_palm_images"
CHROMADB_HOST = "llm-rag-chromadb"
CHROMADB_PORT = 8000
COLLECTION_NAME = "images-collection"
DEFAULT_QUERY = "What palm trees are shown, and what can you tell me about them?"
IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")

#############################################################################
#                       Initialize the LLM Client                           #
llm_client = genai.Client(
    vertexai=True, project=GCP_PROJECT, location=GCP_LOCATION)
#############################################################################

# Initialize the GenerativeModel with specific system instructions
SYSTEM_INSTRUCTION = """
Answer using the retrieved images and their filenames as visual context. Be
concise, distinguish visible details from uncertain identification, and say
when the images do not provide enough information.
"""


def image_files():
    files = []
    for pattern in IMAGE_EXTENSIONS:
        files.extend(glob.glob(os.path.join(INPUT_IMAGES_FOLDER, pattern)))
    return sorted(set(files))


def image_part(image_path):
    mime_type = mimetypes.guess_type(image_path)[0]
    if mime_type not in ("image/jpeg", "image/png"):
        raise ValueError(f"Unsupported image type: {image_path}")
    with open(image_path, "rb") as image_file:
        return types.Part.from_bytes(data=image_file.read(), mime_type=mime_type)


def generate_image_embedding(image_path, label):
    response = llm_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[f"title: {label}", image_part(image_path)],
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSION
        ),
    )
    return response.embeddings[0].values


def generate_query_embedding(query):
    response = llm_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=f"task: search result | query: {query}",
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSION
        ),
    )
    return response.embeddings[0].values


def chunk():
#     os.makedirs(INPUT_IMAGES_FOLDER, exist_ok=True)
#     files = image_files()
#     if not files:
#         raise FileNotFoundError(
#             f"No JPEG or PNG images found in '{INPUT_IMAGES_FOLDER}'."
#         )
#
#     manifest_path = os.path.join(INPUT_IMAGES_FOLDER, "chunks-images.jsonl")
#     with open(manifest_path, "w", encoding="utf-8") as manifest:
#         for image_path in files:
#             manifest.write(json.dumps({
#                 "image": os.path.abspath(image_path),
#                 "label": os.path.basename(image_path),
#             }) + "\n")
#     print(f"Recorded {len(files)} images in {manifest_path}")
    print("\n chunking is manually done for now \n")


def embed():
    manifest_path = os.path.join(INPUT_IMAGES_FOLDER, "chunks-images.jsonl")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Image manifest not found: {manifest_path}. Run --chunk first."
        )

    os.makedirs(OUTPUT_IMAGES_FOLDER, exist_ok=True)
    embeddings = []
    with open(manifest_path, "r", encoding="utf-8") as manifest:
        for line in manifest:
            image = json.loads(line)
            image["embedding"] = generate_image_embedding(
                image["image"], image["label"]
            )
            embeddings.append(image)
            print(f"Embedded {image['label']}")

    embeddings_path = os.path.join(OUTPUT_IMAGES_FOLDER, "embeddings-images.jsonl")
    with open(embeddings_path, "w", encoding="utf-8") as output:
        for image in embeddings:
            output.write(json.dumps(image) + "\n")
    print(f"Saved {len(embeddings)} embeddings in {embeddings_path}")


def load():
    embeddings_path = os.path.join(OUTPUT_IMAGES_FOLDER, "embeddings-images.jsonl")
    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(
            f"Image embeddings not found: {embeddings_path}. Run --embed first."
        )

    client = chromadb.HttpClient(host=CHROMADB_HOST, port=CHROMADB_PORT)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    existing_ids = collection.get()["ids"]
    if existing_ids:
        collection.delete(ids=existing_ids)

    ids = []
    documents = []
    metadatas = []
    vectors = []
    with open(embeddings_path, "r", encoding="utf-8") as input_file:
        for line in input_file:
            image = json.loads(line)
            ids.append(hashlib.sha256(image["image"].encode()).hexdigest())
            documents.append(image["label"])
            metadatas.append({
                "image_path": image["image"],
                "label": image["label"],
            })
            vectors.append(image["embedding"])

    if not ids:
        raise ValueError(f"No image embeddings found in {embeddings_path}.")

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors,
    )
    print(f"Loaded {len(ids)} images into '{COLLECTION_NAME}'")


def get_collection():
    client = chromadb.HttpClient(host=CHROMADB_HOST, port=CHROMADB_PORT)
    return client.get_collection(name=COLLECTION_NAME)


def retrieve(query, collection):
    return collection.query(
        query_embeddings=[generate_query_embedding(query)],
        n_results=10,
        include=["documents", "metadatas", "distances"],
    )


def query(prompt=DEFAULT_QUERY):
    results = retrieve(prompt, get_collection())
    print("Query:", prompt)
    print(json.dumps(results, indent=2))


def answer(prompt, collection):
    results = retrieve(prompt, collection)
    matches = results["metadatas"][0]
    if not matches:
        print("No matching images were found.")
        return

    contents = [
        f"Question: {prompt}\nRetrieved images (filenames): "
        + ", ".join(item["label"] for item in matches)
    ]
    for item in matches:
        contents.append(image_part(item["image_path"]))

    response = llm_client.models.generate_content(
        model=GENERATIVE_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION
        ),
    )
    print("LLM Response:", response.text)


def chat(prompt=DEFAULT_QUERY):
    answer(prompt, get_collection())


def chatting():
    collection = get_collection()
    while True:
        prompt = input("Question (type 'exit' to quit): ").strip()
        if prompt.lower() == "exit":
            break
        if prompt:
            answer(prompt, collection)


def get():
    results = get_collection().get(limit=10, include=["documents", "metadatas"])
    print(json.dumps(results, indent=2))


def main(args):
    print("CLI Arguments:", args)
    if args.chunk:
        chunk()
    if args.embed:
        embed()
    if args.load:
        load()
    if args.query:
        query(args.prompt)
    if args.chat:
        chat(args.prompt)
    if args.chatting:
        chatting()
    if args.get:
        get()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Image search and RAG CLI")
    parser.add_argument("--chunk", action="store_true", help="Find input images")
    parser.add_argument("--embed", action="store_true", help="Embed input images")
    parser.add_argument("--load", action="store_true", help="Load vectors into ChromaDB")
    parser.add_argument("--query", action="store_true", help="Search images in ChromaDB")
    parser.add_argument("--chat", action="store_true", help="Answer a question using matching images")
    parser.add_argument("--chatting", action="store_true", help="Ask questions until you type exit")
    parser.add_argument("--get", action="store_true", help="List images stored in ChromaDB")
    parser.add_argument("--prompt", default=DEFAULT_QUERY, help="Text query or question")

    main(parser.parse_args())
