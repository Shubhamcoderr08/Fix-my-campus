
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. FILE PATHS AND MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CHUNKS_FILE = (
    BASE_DIR / "knowledge_base" / "chunks_preview.json"
)

OUTPUT_FILE = (
    BASE_DIR / "knowledge_base" / "embeddings_preview.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. LOAD GENERATED CHUNKS
# --------------------------------------------------

def load_chunks():

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            "chunks_preview.json not found. "
            "Run test_document_chunking.py first."
        )

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks available.")

    print("\n========== CHUNK INFORMATION ==========")
    print("Total chunks:", len(chunks))

    return chunks


# --------------------------------------------------
# 3. LOAD EMBEDDING MODEL
# --------------------------------------------------

def load_embedding_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Model loaded successfully!")

    return model


# --------------------------------------------------
# 4. GENERATE EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(model, chunks):

    texts = [chunk["content"] for chunk in chunks]

    print("\nGenerating embeddings...")

    vectors = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print("\n========== EMBEDDING INFORMATION ==========")
    print("Total vectors:", len(vectors))
    print("Vector dimensions:", vectors.shape[1])

    return vectors


# --------------------------------------------------
# 5. INSPECT EMBEDDING
# --------------------------------------------------

def inspect_embeddings(chunks, vectors):

    print("\n========== SAMPLE EMBEDDING ==========")

    print("Chunk ID:", chunks[0]["chunk_id"])
    print("Original text:")
    print(chunks[0]["content"])

    print("\nGenerated vector (first 10 values):")
    print(vectors[0][:10])

    print("\nVector length:", len(vectors[0]))


# --------------------------------------------------
# 6. TEST SEMANTIC SIMILARITY
# --------------------------------------------------

def test_similarity(model, chunks, vectors):

    query = "My classroom fan is not working."

    print("\n========== SEMANTIC SEARCH TEST ==========")
    print("Student question:", query)

    query_vector = model.encode(
        query,
        normalize_embeddings=True
    )

    # Normalized vectors allow dot product to calculate
    # cosine similarity.

    similarities = np.dot(vectors, query_vector)

    ranked_indices = np.argsort(similarities)[::-1]

    print("\nTop 3 matching chunks:\n")

    for rank, index in enumerate(ranked_indices[:3], start=1):

        print(f"Rank: {rank}")
        print("Chunk ID:", chunks[index]["chunk_id"])
        print("Similarity:", round(float(similarities[index]), 4))
        print("Content:")
        print(chunks[index]["content"])
        print("-" * 60)


# --------------------------------------------------
# 7. SAVE EMBEDDINGS
# --------------------------------------------------

def save_embeddings(chunks, vectors):

    embedding_records = []

    for chunk, vector in zip(chunks, vectors):

        embedding_records.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "content": chunk["content"],
            "embedding": vector.tolist()
        })

    output_data = {
        "model": MODEL_NAME,
        "dimensions": int(vectors.shape[1]),
        "total_embeddings": len(embedding_records),
        "records": embedding_records
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            output_data,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n========== OUTPUT ==========")
    print("Embeddings saved successfully!")
    print("File:", OUTPUT_FILE)


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    chunks = load_chunks()

    model = load_embedding_model()

    vectors = generate_embeddings(model, chunks)

    inspect_embeddings(chunks, vectors)

    test_similarity(model, chunks, vectors)

    save_embeddings(chunks, vectors)

    print("\nEmbedding generation completed successfully!")
