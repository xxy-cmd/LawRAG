from storage.neo4j_client import Neo4jClient

c = Neo4jClient(uri='bolt://127.0.0.1:7687', user='neo4j', password='Xxyzpl520xxy')

# 测试第一个查询
cypher = "MATCH (l:法律)-[r:规定|包含|涉及|设定]->(t:条款) WHERE l.名称 CONTAINS '个人所得税' RETURN t.内容 LIMIT 5"

print("=== 执行查询 ===")
print(f"Cypher: {cypher}")
print()

try:
    result = c.query(cypher)
    print(f"结果数量: {len(result)}")
    print("结果:")
    for r in result:
        print(r)
except Exception as e:
    print(f"错误: {e}")
