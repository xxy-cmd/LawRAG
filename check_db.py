from storage.neo4j_client import Neo4jClient

client = Neo4jClient(uri="bolt://localhost:7687", user="neo4j", password="Xxyzpl520xxy")

# 1. 查看所有标签及其数量
print("--- 标签分布 ---")
labels = client.query("CALL db.labels() YIELD label RETURN label")
for l in labels:
    name = l['label']
    count = client.query(f"MATCH (n:`{name}`) RETURN count(n) as c")[0]['c']
    print(f"标签 [{name}]: {count} 个节点")

# 2. 全局搜索“离婚”这个词在哪些属性里
print("\n--- 关键词搜索 ---")
keyword = "离婚"
# 搜索前5个包含关键词的节点，看看到底是什么属性
search = client.query(f"""
    MATCH (n) 
    WHERE any(prop IN keys(n) WHERE toString(n[prop]) CONTAINS '{keyword}') 
    RETURN labels(n) as labels, keys(n) as props, n LIMIT 5
""")

if not search:
    print(f"❌ 警告：在 23091 个节点中，没有任何属性包含 '{keyword}'！")
else:
    for i, res in enumerate(search):
        print(f"匹配项 {i+1}: 标签={res['labels']}, 属性={res['props']}")
        # 打印内容摘要
        content = str(res['n'])
        print(f"   内容片段: {content[:100]}...")