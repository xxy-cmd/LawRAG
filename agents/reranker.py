# agents/reranker.py

from graph.state import AgentState

from sentence_transformers import CrossEncoder

# --- 初始化模型 (在全局，避免重复加载) ---
# 使用 bge-reranker-v2-m3，效果好且支持长文本
print("正在加载 Reranker 模型...")
reranker = CrossEncoder('BAAI/bge-reranker-v2-m3',max_length=512) 
print("Reranker 模型加载完成。")

def reranker_node(state: AgentState, top_k: int = 5) -> AgentState:
    """
    精排节点：使用 Cross-Encoder 模型对粗排结果进行重新排序。
    """
    print("--- 进入 reranker_node (精排) ---")
    user_question = state["user_question"]
    candidates = state.get("all_candidates", [])
    
    if not candidates:
        print("没有候选文档，跳过精排。")
        return {
            "reranked_results": [],
            "messages": state.get("messages", [])  # 保留消息历史
        }
    
    # 1. 构建 (query, doc) 对
    pairs = [[user_question, doc] for doc in candidates]
    
    # 2. 计算相关性分数
    print(f"正在为 {len(pairs)} 个候选文档计算精排分数...")
    scores = reranker.predict(pairs)
    
    # 3. 排序并选择 Top-K
    scored_docs = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    
    reranked_results = [doc for score, doc in scored_docs[:top_k]]
    
    print(f"精排后筛选出 Top-{top_k} 结果。")
    # 打印查看效果
    for i, (score, doc) in enumerate(scored_docs[:top_k]):
        print(f"  Top {i+1} (Score: {score:.4f}): {doc[:100]}...")

    return {
        "reranked_results": reranked_results,
        "messages": state.get("messages", [])  # 保留消息历史
    }