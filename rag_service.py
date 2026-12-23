
from pathlib import Path
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer


# Project paths
BASE_DIR = Path(__file__).resolve().parent

CHROMA_DIR = BASE_DIR / "knowledge_base" / "chroma_db"

COLLECTION_NAME = "fixmycampus_knowledge"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_embedding_model():
    """
    Load the embedding model once and reuse it.
    """
    print("Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        local_files_only=True
    )

    print("Embedding model loaded!")

    return model


@lru_cache(maxsize=1)
def get_chroma_collection():
    """
    Connect to the existing persistent ChromaDB collection.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("ChromaDB collection connected!")
    print("Total stored documents:", collection.count())

    return collection


def retrieve_knowledge(query: str, top_k: int = 3):
    """
    Convert the question into an embedding
    and retrieve the most relevant knowledge chunks.
    """

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    model = load_embedding_model()
    collection = get_chroma_collection()

    # Convert student question into a vector
    query_embedding = model.encode(
        query.strip(),
        normalize_embeddings=True
    )

    # Avoid requesting more results than stored documents
    number_of_results = min(top_k, collection.count())

    # Search ChromaDB
    search_results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=number_of_results,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    documents = search_results["documents"][0]
    metadatas = search_results["metadatas"][0]
    distances = search_results["distances"][0]
    ids = search_results["ids"][0]

    for chunk_id, document, metadata, distance in zip(
        ids, documents, metadatas, distances
    ):

        similarity = 1 - distance

        retrieved_chunks.append({
            "id": chunk_id,
            "chunk_id": metadata.get("chunk_id", chunk_id),
            "source": metadata.get(
                "source",
                "Unknown"
            ),
            "content": document,
            "similarity": round(similarity, 4),
            "distance": round(distance, 4)
        })

    # Prepare context for the LLM
    context_parts = []

    for chunk in retrieved_chunks:
        context_parts.append(
            f"[Source: {chunk['source']} | "
            f"Chunk: {chunk['chunk_id']}]\n"
            f"{chunk['content']}"
        )

    context = "\n\n".join(context_parts)

    return {
        "query": query,
        "total_results": len(retrieved_chunks),
        "results": retrieved_chunks,
        "context": context
    }
