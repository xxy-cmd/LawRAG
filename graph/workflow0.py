from langgraph.graph import StateGraph,END
from graph.state import AgentState
from agents import (
    router_node,
    cypher_writer_node,
    executor_node,
    solver_node,
    critic_node
)
def create_workflow():
    #1.创建图
    workflow=StateGraph(AgentState)
    #2.添加节点
    workflow.add_node("router",router_node)
    workflow.add_node("cypher_writer",cypher_writer_node)
    workflow.add_node("executor",executor_node)
    workflow.add_node("solver",solver_node)
    workflow.add_node("critic",critic_node)
    #3设置入口
    workflow.set_entry_point("router")
    #4.定义边
    workflow.add_conditional_edges(
        "router",
        route_by_type,
        {
            "legal_query":"cypher_writer",
            "simple_chat":"solver"
        }
    )
    workflow.add_edge("cypher_writer","executor")
    workflow.add_edge("executor","solver")
    workflow.add_edge("solver","critic")

    #Critic分支
    workflow.add_conditional_edges(
        "critic",
        check_quality,
        {
            "retry":"cypher_writer",
            "finish":END
        }
    )
    return workflow.compile()
def route_by_type(state):
    return state.get("workflow_stage", "simple_chat")

def check_quality(state):
    """Critic 的条件判断"""
    workflow_stage = state.get("workflow_stage", "")
    
    # simple_chat模式下，不需要retry，直接结束
    if workflow_stage == "simple_chat":
        return "finish"
    
    # legal_query模式下，检查retry次数
    if state.get("retry_count", 0) >= 3:
        return "finish"
    if workflow_stage == "finished":
        return "finish"
    return "retry"