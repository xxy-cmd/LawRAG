from elasticsearch import Elasticsearch

# 连接 ES
es = Elasticsearch("http://localhost:9200")

def check_es():
    index_name = "legal_docs"
    
    # 1. 检查索引是否存在
    if not es.indices.exists(index=index_name):
        print(f"❌ 错误：索引 '{index_name}' 不存在！请先运行 ingest_to_es.py")
        return

    # 2. 获取文档总数
    res = es.count(index=index_name)
    count = res['count']
    print(f"✅ 成功：索引 '{index_name}' 存在。")
    print(f"📊 当前文档总数: {count}")

    # 3. 随机抽取 1 条数据看看格式
    if count > 0:
        sample = es.search(index=index_name, size=1)
        source = sample['hits']['hits'][0]['_source']
        print("\n--- 数据样例 ---")
        print(f"内容摘要: {source.get('content', '')[:100]}...")
    else:
        print("⚠️ 警告：索引是空的，里面没有数据。")

if __name__ == "__main__":
    check_es()