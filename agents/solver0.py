from graph.state import AgentState
from core.llm import call_llm
from langchain_core.messages import AIMessage




def solver_node(state:AgentState)->AgentState:
    memory_tool = state.get("memory_tool")

    SOLVER_PROMPT = """
    你是一个专业的法律顾问。根据以下法律条款，回答用户的问题。
    ##对话历史
    {history}
    ## 用户问题
    {question}

    ## 查询到的法律条款
    {legal_content}

    ## 相关记忆
    {memory}

    ## 要求
    1. 必须基于提供的法律条款回答，不要自由发挥
    2. 如果法律条款与问题无关，请说明"未找到相关规定"
    3. 回答要条理清晰，引用具体条款编号
    4. 使用通俗易懂的语言解释法律条文
    """
    print(f"进入 {__name__}, workflow_stage={state.get('workflow_stage')}")
    
    # 获取对话历史
    history = state.get("messages", [])
    history_text = ""
    for msg in history[-5:]:
        history_text += f"{msg.type}:{msg.content[:100]}...\n"

    user_question = state["user_question"]
    graph_results = "\n".join(state.get("graph_results", []))
    
    # 搜索相关记忆
    memory_context = ""
    if memory_tool:
        try:
            # 搜索语义记忆
            print(f"开始检索语义记忆,查询: {state['user_question'][:30]}...")
            semantic_results = memory_tool.execute(
                "search",
                query=state["user_question"],
                memory_type="semantic",
                limit=3
            )
            print(f"语义记忆结果: {semantic_results[:100]}...")

            # 搜索情景记忆
            print(f"开始检索情景记忆,查询: {state['user_question'][:30]}...")
            episodic_results = memory_tool.execute(
                "search", 
                query=state["user_question"],
                memory_type="episodic", 
                limit=3
            )
            print(f"情景记忆结果: {episodic_results[:100]}...")

            # 合并记忆上下文
            memory_context = f"语义记忆:\n{semantic_results}\n\n情景记忆:\n{episodic_results}"
        except Exception as e:
            print(f"记忆检索异常: {e}")
            import traceback
            traceback.print_exc()
    
    prompt = SOLVER_PROMPT.replace("{history}", history_text) \
        .replace("{question}", user_question) \
        .replace("{legal_content}", graph_results) \
        .replace("{memory}", memory_context)
    
    print(f"graph_results: {graph_results}")
    response = call_llm(user_question, prompt)
    
    # 保存当前对话到情景记忆（仅在第一次生成时保存，避免retry时重复保存）
    workflow_stage = state.get("workflow_stage", "")
    retry_count = state.get("retry_count", 0)
    
    if memory_tool and retry_count == 0:
        try:
            print(f"开始保存记忆,内容: {state['user_question'][:50]}...")
            save_result = memory_tool.execute(
                "add",
                content=f"用户问题: {state['user_question']}\n\nAI回答: {response}",
                memory_type="episodic",
                importance=0.7,
                metadata={
                "legal_refs": state.get("relevant_laws", []),
                "cases": state.get("similar_cases", [])
            }
        )
            print(f"记忆保存结果: {save_result}")
        except Exception as e:
            print(f"记忆保存异常: {e}")
            import traceback
            traceback.print_exc()
    elif memory_tool and retry_count > 0:
        print(f"[跳过] 检测到retry (count={retry_count})，跳过记忆保存")
    
    messages = state.get("messages")
    messages.append(AIMessage(content=response))
    
    return {
        "messages": messages,
        "ai_answer": response
    }