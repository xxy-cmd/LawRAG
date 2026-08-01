
from storage.neo4j_client import Neo4jClient
client = Neo4jClient(uri='bolt://127.0.0.1:7687', user='neo4j', password='Xxyzpl520xxy')

# 1. 检查条款总数
result = client.query('MATCH (n:条款) RETURN count(n)')
print(f"条款总数: {result[0]['count(n)']}")

# 2. 检查法律概念数量
result = client.query('MATCH (n:法律概念) RETURN count(n)')
print(f'法律概念总数: {result[0]["count(n)"]}')

# 3. 检查条款-概念关系
result = client.query('MATCH (t:条款)-[r]-(c:法律概念) RETURN count(r)')
print(f'条款-概念关系数: {result[0]["count(r)"]}')

# 4. 查看常见法律概念
result = client.query('MATCH (c:法律概念) RETURN c.名称 LIMIT 20')
print('常见法律概念:', [r['c.名称'] for r in result])
