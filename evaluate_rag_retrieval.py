
import json
from pathlib import Path

from rag_service import retrieve_knowledge


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR
    / "knowledge_base"
    / "rag_evaluation_dataset.json"
)

TOP_K = 3


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_query(test_case):
    question = test_case["question"]
    expected_groups = test_case["expected_groups"]

    result = retrieve_knowledge(
        query=question,
        top_k=TOP_K
    )

    retrieved_chunks = result.get("results", [])

    combined_context = " ".join(
        chunk.get("content", "")
        for chunk in retrieved_chunks
    ).lower()

    matched_groups = 0
    missing_groups = []

    for group in expected_groups:
        matched = any(
            term.lower() in combined_context
            for term in group
        )

        if matched:
            matched_groups += 1
        else:
            missing_groups.append(group)

    total_groups = len(expected_groups)

    coverage = (
        matched_groups / total_groups
        if total_groups > 0
        else 0
    )

    hit = coverage == 1.0

    return {
        "id": test_case["id"],
        "question": question,
        "hit": hit,
        "coverage": coverage,
        "retrieved_chunks": retrieved_chunks,
        "missing_groups": missing_groups
    }


def main():
    dataset = load_dataset()

    total_queries = len(dataset)
    successful_queries = 0
    total_coverage = 0

    print("\n========== RAG RETRIEVAL EVALUATION ==========")
    print("Total test questions:", total_queries)
    print("Top K:", TOP_K)

    results = []

    for test_case in dataset:
        evaluation = evaluate_query(test_case)
        results.append(evaluation)

        if evaluation["hit"]:
            successful_queries += 1

        total_coverage += evaluation["coverage"]

        status = "PASS" if evaluation["hit"] else "FAIL"

        print("\n----------------------------------------")
        print(f"Question ID: {evaluation['id']}")
        print("Question:", evaluation["question"])
        print("Result:", status)
        print(
            "Keyword coverage:",
            f"{evaluation['coverage'] * 100:.2f}%"
        )

        for chunk in evaluation["retrieved_chunks"]:
            print(
                f"Retrieved chunk: {chunk.get('chunk_id')} | "
                f"Similarity: {chunk.get('similarity', 0):.4f}"
            )

        if evaluation["missing_groups"]:
            print(
                "Missing expected terms:",
                evaluation["missing_groups"]
            )

    hit_at_3 = (
        successful_queries / total_queries
        if total_queries > 0
        else 0
    )

    average_coverage = (
        total_coverage / total_queries
        if total_queries > 0
        else 0
    )

    print("\n========== FINAL EVALUATION ==========")
    print("Total questions:", total_queries)
    print("Successful retrievals:", successful_queries)
    print("Failed retrievals:", total_queries - successful_queries)
    print(f"Hit@3: {hit_at_3 * 100:.2f}%")
    print(f"Average keyword coverage: {average_coverage * 100:.2f}%")

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
