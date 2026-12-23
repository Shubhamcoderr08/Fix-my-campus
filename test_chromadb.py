
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. FILE PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

EMBEDDINGS_FILE = KNOWLEDGE_DIR / "embeddings_preview.json"

CHROMA_DIR = KNOWLEDGE_DIR / "chroma_db"

COLLECTION_NAME = "fixmycampus_knowledge"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. LOAD PREVIOUSLY GENERATED EMBEDDINGS
# --------------------------------------------------

def load_embeddings():

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            "embeddings_preview.json not found. "
            "Run test_embeddings.py first."
        )

    with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    records = data["records"]

    if not records:
        raise ValueError("No embedding records found.")

    print("\n========== LOADED EMBEDDINGS ==========")
    print("Total records:", len(records))
    print("Dimensions:", data["dimensions"])

    return records


# --------------------------------------------------
# 3. INITIALIZE CHROMADB
# --------------------------------------------------

def initialize_chromadb():

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print("\nChromaDB initialized successfully!")

    return client, collection


# --------------------------------------------------
# 4. STORE DOCUMENTS AND EMBEDDINGS
# --------------------------------------------------

def store_embeddings(collection, records):

    ids = [
        str(record["chunk_id"])
        for record in records
    ]

    documents = [
        record["content"]
        for record in records
    ]

    embeddings = [
        record["embedding"]
        for record in records
    ]

    metadatas = [
        {
            "source": record["source"],
            "chunk_id": record["chunk_id"]
        }
        for record in records
    ]

    # Remove old records before rebuilding this test collection.
    # This prevents outdated chunks remaining after a document change.

    existing = collection.get()

    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("\n========== DATABASE STORAGE ==========")
    print("Documents stored:", collection.count())


# --------------------------------------------------
# 5. LOAD EMBEDDING MODEL
# --------------------------------------------------

def load_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded!")

    return model


# --------------------------------------------------
# 6. SEARCH RELEVANT INFORMATION
# --------------------------------------------------

def search_knowledge(collection, model, query):

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    print("\n========== SEARCH RESULTS ==========")
    print("Student question:", query)

    for index in range(len(results["ids"][0])):

        document = results["documents"][0][index]

        metadata = results["metadatas"][0][index]

        distance = results["distances"][0][index]

        similarity = 1 - distance

        print(f"\nRank: {index + 1}")
        print("Chunk ID:", metadata["chunk_id"])
        print("Source:", metadata["source"])
        print("Cosine distance:", round(distance, 4))
        print("Cosine similarity:", round(similarity, 4))
        print("Retrieved content:")
        print(document)

        print("-" * 60)


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    records = load_embeddings()

    client, collection = initialize_chromadb()

    store_embeddings(collection, records)

    model = load_model()

    test_questions = [
    "My classroom fan is broken.",
    "What complaint category should I select for a Wi-Fi connectivity problem?",
    "How can I check the official complaint resolution timeline?"
]
    for question in test_questions:
        search_knowledge(
            collection,
            model,
            question
        )

    print("\nRAG vector database test completed!")
