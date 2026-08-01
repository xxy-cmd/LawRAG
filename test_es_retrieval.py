"""
LawRAG Retriever Test
Test ES retrieval with multiple rewritten queries
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import warnings
warnings.filterwarnings('ignore')

from elasticsearch import Elasticsearch

es_client = Elasticsearch("http://localhost:9200")

def test_es_retrieval():
    print("="*50)
    print("Testing ES Retrieval with Query Rewriting")
    print("="*50)

    # Simulate rewritten questions
    rewritten_questions = [
        "离婚时财产如何分割",
        "离婚财产分配的原则是什么",
        "夫妻离婚财产怎么划分"
    ]

    all_docs = []

    for q in rewritten_questions:
        try:
            response = es_client.search(
                index="legal_docs",
                query={"match": {"content": q}},
                size=10
            )
            docs = [hit["_source"]["content"] for hit in response["hits"]["hits"]]
            print(f"\nQuery: '{q}' -> {len(docs)} results")
            all_docs.extend(docs)
        except Exception as e:
            print(f"Error for query '{q}': {e}")

    # Deduplicate
    unique_docs = list(dict.fromkeys(all_docs))
    print(f"\nTotal: {len(all_docs)} -> {len(unique_docs)} (after dedup)")

    if unique_docs:
        print("\nSample Results:")
        for i, doc in enumerate(unique_docs[:3], 1):
            print(f"{i}. {doc[:100]}...")

    print("\n" + "="*50)
    print("Test Complete!")
    print("="*50)

if __name__ == "__main__":
    test_es_retrieval()
