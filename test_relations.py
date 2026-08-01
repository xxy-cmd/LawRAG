from storage.neo4j_client import Neo4jClient

c = Neo4jClient(uri='bolt://127.0.0.1:7687', user='neo4j', password='Xxyzpl520xxy')

# 查法律和条款之间的所有关系类型
r = c.query('''
MATCH (l:法律)-[r]->(t:条款)
WHERE l.名称 CONTAINS "个人所得税"
RETURN DISTINCT type(r) as 关系类型, count(*) as 数量
''')
print('个人所得税法律与条款的关系类型:')
for i in r:
    print(i)
