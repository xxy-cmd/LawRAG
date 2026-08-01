from graph.state import AgentState
from core.llm import call_llm
import json

CRITIC_PROMPT = """
你是法律审查员。

## 查询到的法条
{legal_content}

## AI 的回答
{ai_answer}

## 检查
回答中提到的条款是否在法条中存在？
是否存在胡编乱造的内容？

返回 JSON：
{{
    "is_hallucination": true/false,
    "reason": "说明"
}}
"""

def critic_node(state: AgentState) -> AgentState:
    print(f"进入 {__name__}, workflow_stage={state.get('workflow_stage')}")
    legal_content = "\n".join(state.get("graph_results", []))
    ai_answer = state.get("ai_answer", "")
    
    prompt = CRITIC_PROMPT.format(
        legal_content=legal_content,
        ai_answer=ai_answer
    )
    
    result = call_llm(prompt)
    
    try:
        result_json = json.loads(result)
        is_hallucination = result_json.get("is_hallucination", True)
    except:
        is_hallucination = True
        result_json = {"reason": "解析失败"}
    
    if is_hallucination:
        return {
            "legal_critique": "不通过：" + result_json.get("reason", ""),
            "workflow_stage": "retry",
            "retry_count": state.get("retry_count", 0) + 1
        }
    else:
        return {
            "legal_critique": "通过",
            "workflow_stage": "finished"
        }
