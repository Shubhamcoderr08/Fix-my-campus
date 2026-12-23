
import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# 1. DEFINE FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_FILE = (
    BASE_DIR / "knowledge_base" / "fixmycampus_knowledge.md"
)

OUTPUT_FILE = (
    BASE_DIR / "knowledge_base" / "chunks_preview.json"
)


# --------------------------------------------------
# 2. LOAD MARKDOWN DOCUMENT
# --------------------------------------------------

def load_document():

    if not KNOWLEDGE_FILE.exists():
        raise FileNotFoundError(
            f"Knowledge file not found: {KNOWLEDGE_FILE}"
        )

    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as file:
        content = file.read()

    if not content.strip():
        raise ValueError("Knowledge file is empty.")

    print("\n========== DOCUMENT INFORMATION ==========")
    print("File:", KNOWLEDGE_FILE.name)
    print("Total characters:", len(content))
    print("Total words:", len(content.split()))

    return content


# --------------------------------------------------
# 3. SPLIT DOCUMENT INTO CHUNKS
# --------------------------------------------------

def split_document(content):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=[
            "\n## ",
            "\n### ",
            "\n\n",
            "\n",
            " ",
            ""
        ],
        keep_separator="start",
        length_function=len
    )

    chunks = text_splitter.split_text(content)

    return chunks


# --------------------------------------------------
# 4. DISPLAY AND PREPARE CHUNKS
# --------------------------------------------------

def inspect_chunks(chunks):

    print("\n========== CHUNKING RESULTS ==========")
    print("Total chunks generated:", len(chunks))

    chunk_data = []

    for index, chunk in enumerate(chunks, start=1):

        print(f"\n{'=' * 50}")
        print(f"CHUNK {index}")
        print(f"{'=' * 50}")

        print("Characters:", len(chunk))
        print("\nContent:\n")
        print(chunk)

        chunk_data.append({
            "chunk_id": index,
            "source": KNOWLEDGE_FILE.name,
            "content": chunk
        })

    return chunk_data


# --------------------------------------------------
# 5. SAVE CHUNKS FOR INSPECTION
# --------------------------------------------------

def save_chunks(chunk_data):

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunk_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== OUTPUT ==========")
    print("Chunks saved successfully!")
    print("Output file:", OUTPUT_FILE)


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    document = load_document()

    chunks = split_document(document)

    chunk_data = inspect_chunks(chunks)

    save_chunks(chunk_data)

    print("\nDocument processing completed successfully!")
