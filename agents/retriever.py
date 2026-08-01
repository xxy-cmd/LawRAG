from graph.state import AgentState
from storage.neo4j_client import Neo4jClient
from elasticsearch import Elasticsearch

# ------ 1. 初始化客户端 ---------
# 修正：确保 Neo4j 连接信息正确
neo4j_client = Neo4jClient(
    uri="bolt://127.0.0.1:7687",
    user="neo4j",
    password="Xxyzpl520xxy",
)

# 修正：初始化 Elasticsearch 客户端
# 确保你之前运行的 Docker 容器在 9200 端口
es_client = Elasticsearch("http://localhost:9200")

# ------ 2. 格式化工具函数 ---------
def format_neo4j_response(raw_results):
    """
    将 Neo4j 的原始列表数据转换为字符串列表。
    """
    formatted = []
    for rec in raw_results:
        # rec 通常是一个字典，例如 {'t': {'内容': '...', '编号': '...'}}
        for k, v in rec.items():
            if isinstance(v, dict):
                # 将字典中的所有属性拼接成一个长字符串
                item_str = " ".join([f"{prop_key}: {prop_value}" for prop_key, prop_value in v.items()])
                formatted.append(item_str)
            elif isinstance(v, str):
                formatted.append(v)
    return formatted

# ------ 3. 粗排节点逻辑 ---------
def retriever_node(state: AgentState) -> AgentState:
    '''
    粗排节点：
    同时从 Neo4j (图路径) 和 Elasticsearch (全文搜索路径) 获取候选法条。
    支持查询改写：用多个改写后的问题分别检索，扩大召回率。
    '''
    print("\n" + "="*30)
    print("进入 retriever_node (粗排阶段)")
    print("="*30)
    
    user_question = state["user_question"]
    cypher = state.get("cypher_query", "")
    # 获取查询改写后的多个问题变体
    rewritten_questions = state.get("rewritten_questions", [user_question])

    all_candidates = []
    
    # --- 步骤 1: Neo4j 图检索 (精准结构化) ---
    graph_docs = []
    if cypher and cypher != "无法查询" and "MATCH" in cypher.upper():
        try:
            raw_results = neo4j_client.query(cypher)
            graph_docs = format_neo4j_response(raw_results)
            all_candidates.extend(graph_docs)
            print(f"[OK] Neo4j Graph Retrieval Success: {len(graph_docs)} results")
        except Exception as e:
            print(f"[ERROR] Neo4j Query Failed: {e}")
    else:
        print("[INFO] Skipping Neo4j Retrieval (Invalid Cypher)")

    # --- 步骤 2: Elasticsearch 关键词检索 (召回率保障) ---
    # 使用查询改写的多个变体分别检索，扩大召回范围
    es_docs = []
    for q in rewritten_questions:
        try:
            response = es_client.search(
                index="legal_docs",
                query={"match": {"content": q}},
                size=10  # 每个变体召回 10 条
            )
            docs = [hit["_source"]["content"] for hit in response["hits"]["hits"]]
            es_docs.extend(docs)
            print(f"[OK] ES Retrieval '{q}': {len(docs)} results")
        except Exception as e:
            print(f"[ERROR] Elasticsearch Query Failed: {e}")
    
    # 去重后合并
    unique_es_docs = list(dict.fromkeys(es_docs))
    all_candidates.extend(unique_es_docs)
    print(f"[OK] Elasticsearch Retrieval Success: {len(unique_es_docs)} results (after dedup)")
        
    # --- 步骤 3: 汇总与去重 ---
    unique_candidates = list(dict.fromkeys(all_candidates))
    
    print(f"[STATS] Retrieval Summary: {len(all_candidates)} -> {len(unique_candidates)} (after dedup)")
    print("="*30 + "\n")
    
    return {
        "graph_results": graph_docs,     # 保留原始图检索结果
        "all_candidates": unique_candidates, # 传递给精排节点 (reranker_node)
        "messages": state.get("messages", [])  # 保留消息历史
    }