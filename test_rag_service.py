
from rag_service import retrieve_knowledge


test_questions = [
    "My classroom fan is broken. Which category should I select?",

    "I cannot connect to the campus Wi-Fi. What should I do?",

    "How many days does it take to resolve a complaint?",

    "What are the available complaint statuses?"
]


for question in test_questions:

    print("\n" + "=" * 60)
    print("STUDENT QUESTION:")
    print(question)

    result = retrieve_knowledge(
        query=question,
        top_k=3
    )

    print("\nTOTAL RESULTS:", result["total_results"])

    print("\n========== RETRIEVED KNOWLEDGE ==========")

    for item in result["results"]:

        print("\nChunk ID:", item["chunk_id"])
        print("Similarity:", item["similarity"])
        print("Source:", item["source"])

        print("\nContent:")
        print(item["content"])

    print("\n========== CONTEXT FOR GROQ ==========")
    print(result["context"])

print("\nRAG SERVICE TEST COMPLETED!")
