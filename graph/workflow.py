# graph/workflow.py

from langgraph.graph import StateGraph, END
from graph.state import AgentState
# 导入所有节点
from agents import (
    router_node,
    cypher_writer_node,
    retriever_node,  # 替换了旧的 executor_node
    reranker_node,   # 新增精排
    solver_node,
    critic_node
)

def create_workflow():
    # 1. 创建图
    workflow = StateGraph(AgentState)
    
    # 2. 添加节点
    workflow.add_node("router", router_node)
    workflow.add_node("cypher_writer", cypher_writer_node)
    workflow.add_node("retriever", retriever_node) # 粗排：图+ES
    workflow.add_node("reranker", reranker_node)   # 精排：CrossEncoder
    workflow.add_node("solver", solver_node)
    workflow.add_node("critic", critic_node)
    
    # 3. 设置入口
    workflow.set_entry_point("router")
    
    # 4. 定义边（核心逻辑）
    
    # Router 决定是法律查询还是闲聊
    workflow.add_conditional_edges(
        "router",
        route_by_type,
        {
            "legal_query": "cypher_writer",
            "simple_chat": "solver"
        }
    )
    
    # 法律查询的主线管道：生成Cypher -> 混合检索 -> 精确排序 -> 生成回答
    workflow.add_edge("cypher_writer", "retriever")
    workflow.add_edge("retriever", "reranker")
    workflow.add_edge("reranker", "solver")
    
    # 生成后进入审查
    workflow.add_edge("solver", "critic")

    # Critic 分支：判断是否需要重试或结束
    workflow.add_conditional_edges(
        "critic",
        check_quality,
        {
            "retry": "cypher_writer", # 如果幻觉严重，重新生成查询
            "finish": END
        }
    )
    
    return workflow.compile()

# --- 辅助函数 ---

def route_by_type(state: AgentState):
    """根据路由节点的判断选择分支"""
    return state.get("workflow_stage", "simple_chat")

def check_quality(state: AgentState):
    """Critic 的条件判断：幻觉检查或重试次数限制"""
    workflow_stage = state.get("workflow_stage", "")
    
    # 如果是简单对话或者已经成功完成
    if workflow_stage == "simple_chat" or workflow_stage == "finished":
        return "finish"
    
    # 检查重试次数，防止无限循环（最多重试2次）
    if state.get("retry_count", 0) >= 2:
        print("达到最大重试次数，强制结束。")
        return "finish"
    
    # 如果处于 retry 阶段
    if workflow_stage == "retry":
        print("检测到幻觉或结果不满意，触发重试流程...")
        return "retry"
        
    return "finish"