from elasticsearch import Elasticsearch

es = Elasticsearch("http://localhost:9200")

query = "离婚财产分配"
response = es.search(
    index="legal_docs",
    query={"match": {"content": query}},
    size=5
)

print(f"--- 搜索关键词: {query} ---")
for i, hit in enumerate(response['hits']['hits']):
    print(f"结果 {i+1} (得分: {hit['_score']:.2f}):")
    print(f"{hit['_source']['content'][:150]}...\n")