from graph.state import AgentState
from core.llm import call_llm

def router_node(state:AgentState)->AgentState:
    input_question=state["user_question"]
    DECIDE_NODES_PROMPTS = """
        你是一个路由分类器。请判断以下用户问题的意图：
        问题："{user_question}"

        分类规则：
        1. 如果问题涉及以下任何内容，请输出 "legal_query"：
           - 法律、法规、规章、政策文件
           - 税务、财务、会计问题（如个人所得税、企业税、增值税等）
           - 合同、协议、起诉、维权
           - 行政处罚、行政许可
           - 任何需要查询法律法规的问题
           - 法律咨询、案件分析

        2. 如果是以下类型的问题，请输出 "simple_chat"：
           - 日常打招呼、寒暄、问候
           - 问天气、问时间
           - 纯粹的个人情感问题（如"我心情不好"）
           - 关于系统/AI本身的元问题：
             * "你叫什么名字"
             * "你会做什么"
             * "你是什么"
             * "怎么使用你"
           - 关于对话历史的元问题：
             * "我之前问过你什么问题"
             * "刚才我说的是什么"
             * "你还记得吗"
             * "你记得我之前的问题吗"

        只需输出分类结果，不要输出多余字符。
        """
    prompt=DECIDE_NODES_PROMPTS.replace("user_question",input_question)
        
        # 假设你有一个调用 LLM 的函数
    response = call_llm(prompt) # 这里替换成你实际调用的 API
        
    if "legal_query" in response:
        stage="legal_query"
    else:
        stage="simple_chat"
    return {
        "workflow_stage": stage,
        "messages": state.get("messages", [])  # 保留消息历史
    }