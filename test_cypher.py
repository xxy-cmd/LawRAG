from core.llm import call_llm
from storage.neo4j_client import Neo4jClient

# 测试 cypher_writer 的逻辑
neo4j_client = Neo4jClient(
    uri="bolt://127.0.0.1:7687",
    user="neo4j",
    password="Xxyzpl520xxy",
)

question = "个人所得税怎么交"
schema = neo4j_client.get_schema()

# 格式化 schema
schema_str = f"""labels: {schema['labels'][:10]}

实际关系（必须使用这些）:
{chr(10).join(schema['actual_relations'][:20])}"""

CRPHER_WRITER_PROMPT = '''
你是一个Neo4j图数据查询专家，根据用户问题生成Cypher查询语句。

##Neo4j 数据库结构(Schema)
{schema_info}
##用户问题
{question}

##要求
1.只返回查询语句，不要其他解释
2. 使用中文标签名（如：法律、条款）
3. **重要**：必须使用下方的"实际关系"来编写查询，不要随意猜测关系类型！
4. 如果无法查询，直接返回 "无法查询"
##输出格式：

'''

prompt = CRPHER_WRITER_PROMPT.replace("{schema_info}", schema_str).replace("{question}", question)

print("=== CypherWriter 测试 ===")
print(f"问题: {question}")
print(f"Schema: {schema_str}")
print()
print("LLM 返回的 Cypher:")
cypher = call_llm(question, prompt)
print(cypher)
