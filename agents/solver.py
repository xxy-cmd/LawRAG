# agents/solver.py 完整重写版
# 方案A：记忆系统专注"历史经验"
from graph.state import AgentState
from core.llm import call_llm
from langchain_core.messages import AIMessage

def solver_node(state: AgentState) -> AgentState:
    memory_tool = state.get("memory_tool")

    SOLVER_PROMPT = """
你是一个专业的法律顾问。根据以下提供的法律条款，回答用户的问题。

## 对话历史
{history}

## 用户问题
{question}

## 查询到的法律条款
{legal_content}

## 相关记忆（历史经验）
{memory}

## 回答要求
1. 必须优先基于"查询到的法律条款"回答，不要自由发挥。
2. 如果提供的法律条款内容为空或显示"未找到"，请直接回答：'抱歉，我的法律库中目前没有关于此问题的相关法条，无法给出专业建议。'
3. 必须引用具体的法律名称和条款编号。
4. 如果相关记忆中包含有用的经验/模式/关联知识，可以作为补充参考。
"""

    SIMPLE_CHAT_PROMPT = """
你是一个友好的法律顾问助手。请回答用户的问题。

## 对话历史
{history}

## 用户问题
{question}

## 相关记忆
{memory}

## 回答要求
1. 回答要简洁、友好。
2. 如果用户问"我之前问过你什么问题"，请根据对话历史和记忆来回答。
3. 如果用户问的是法律问题，请建议用户重新表述为法律查询。
"""

    # ========== 方案A：记忆检索流程 ==========
    # 步骤1：先查 Memory（历史经验）
    # 步骤2：Memory 命中 → 作为补充上下文
    # 步骤3：Memory 未命中 → 完全依赖 RAG 法律文档
    # 步骤4：回答后，将有价值的模式存入 SemanticMemory（非法律原文）

    print(f"\n--- 进入 solver_node ---")
    
    user_question = state.get("user_question", "")
    reranked_list = state.get("reranked_results", [])
    all_candidates = state.get("all_candidates", [])
    workflow_stage = state.get("workflow_stage", "")

    # 处理对话历史
    messages = state.get("messages", [])
    if messages:
        history_lines = []
        for msg in messages[-5:]:  # 只取最近5条
            if hasattr(msg, 'content') and msg.content:
                content = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
                history_lines.append(content)
        history_text = "\n---\n".join(history_lines) if history_lines else "无对话历史"
    else:
        history_text = "无对话历史"
    
    # ========== 步骤1 & 2：查 Memory（只查历史经验） ==========
    memory_context = "无相关历史经验"
    memory_hits = []
    
    if memory_tool:
        try:
            # 只查 SemanticMemory（历史经验）和 EpisodicMemory（对话历史）
            # 不查 WorkingMemory（太临时）
            results = memory_tool.memory_manager.retrieve_memories(
                query=user_question,
                limit=5,  # 限制数量
                memory_types=["semantic", "episodic"],
                min_importance=0.3  # 过滤低质量记忆
            )
            memory_hits = results
            if results:
                memory_context = "\n".join([
                    f"- {r.content[:150]}..."
                    for r in results
                ])
                print(f"[Memory] Found {len(results)} related memories (history/experience)")
        except Exception as e:
            print(f"failed to search memory error:{str(e)}")
    
    # ========== 步骤3 & 4：处理 RAG 结果 ==========
    rag_context = ""
    if workflow_stage == "simple_chat":
        prompt = SIMPLE_CHAT_PROMPT.replace("{history}", history_text) \
                                   .replace("{question}", user_question) \
                                   .replace("{memory}", memory_context)
    else:
        # legal_query 使用完整 prompt
        if reranked_list:
            rag_context = "\n\n".join(reranked_list)
            print(f"✅ Solver 获得精排数据，长度: {len(rag_context)}")
        elif all_candidates:
            rag_context = "\n\n".join(all_candidates)
            print(f"ℹ️ Solver 获得粗排数据，共 {len(all_candidates)} 条")
        else:
            rag_context = "未找到相关法律条款内容"
            print("⚠️ Solver 未获得任何参考资料")
        
        prompt = SOLVER_PROMPT.replace("{history}", history_text) \
                              .replace("{question}", user_question) \
                              .replace("{legal_content}", rag_context) \
                              .replace("{memory}", memory_context)
    
    print(f"DEBUG: Prompt 预览 (前200字): {prompt[:200]}")

    response = call_llm(user_question, prompt)
    
    # ========== 步骤5：保存对话到 EpisodicMemory（对话历史） ==========
    if memory_tool and state.get("ai_answer"):
        try:
            memory_tool.add_episodic(
                content=f"用户问：{user_question}\nAI答:{state['ai_answer'][:300]}",
                importance=0.5
            )
        except Exception as e:
            print(f"[Memory] Save to episodic failed:{e}")
    
    # ========== 步骤6：提取有价值的模式存入 SemanticMemory（非法律原文） ==========
    if memory_tool and workflow_stage != "simple_chat" and rag_context and rag_context != "未找到相关法律条款内容":
        try:
            # 调用 LLM 提取经验模式
            pattern = _extract_experience_pattern(user_question, rag_context, memory_hits)
            if pattern:
                # 使用 skip_filter=True 绕过自动过滤（因为我们已经自己判断过了）
                result = memory_tool.memory_manager.add_memory(
                    content=pattern,
                    memory_type="semantic",
                    importance=0.7,
                    skip_filter=True  # 我们自己判断这是经验模式，不是法律原文
                )
                if result[0] != "FILTERED":
                    print(f"[Memory] 经验模式已保存: {pattern[:50]}...")
                else:
                    print(f"[Memory] 模式被过滤: {result[1]}")
        except Exception as e:
            print(f"[Memory] Save experience pattern failed:{e}")
    
    # 正确更新 messages（累加而非覆盖）
    messages = state.get("messages", [])
    messages.append(AIMessage(content=response))
    
    return {
        "messages": messages,
        "ai_answer": response,
        "workflow_stage": "finished"
    }


def _extract_experience_pattern(question: str, rag_context: str, memory_hits: list) -> str:
    """
    从 RAG 结果中提取"历史经验模式"而非"法律原文"
    
    Returns:
        经验模式字符串，或空字符串（表示不值得存储）
    """
    EXTRACT_PROMPT = """
你是一个法律知识整理专家。请从以下问答中提取"经验模式"而非"法律原文"。

## 用户问题
{question}

## 检索到的法律条款
{legal_content}

## 已有记忆
{existing_memories}

## 提取要求
1. **不要**复述法律条款原文
2. **只提取**以下类型的经验：
   - 常见问题模式（如：用户常问XX问题，可关联YY法律）
   - 法律关联知识（如：XX法律和YY法律在ZZ情况下会同时适用）
   - 计算公式/流程步骤（如：经济补偿金 = N个月工资）
   - 用户偏好/注意点
   - 跨文档关联

3. 输出格式：简短的总结句子，50字以内
4. 如果没有有价值的经验模式，输出"无"

## 示例
输入：用户问"离婚时财产怎么分"，检索到婚姻法条款
输出：离婚财产分割需先区分个人财产和共同财产

输入：用户问"试用期有多长"，检索到劳动合同法条款
输出：试用期最长6个月，试用期工资不得低于正式工资80%
"""

    from core.llm import call_llm
    
    existing = "\n".join([f"- {r.content[:80]}..." for r in memory_hits[:3]]) or "无"
    
    prompt = EXTRACT_PROMPT.format(
        question=question,
        legal_content=rag_context[:500],  # 限制长度
        existing_memories=existing
    )
    
    try:
        result = call_llm(question, prompt)
        result = result.strip()
        
        # 如果返回"无"或空白，不存储
        if result == "无" or not result:
            return ""
        
        # 如果结果太像法律原文，不存储
        if _is_too_legal(result):
            print(f"[PatternFilter] 结果太像法律原文，过滤: {result[:50]}...")
            return ""
        
        return result
    except Exception as e:
        print(f"[PatternExtraction] Failed: {e}")
        return ""


def _is_too_legal(text: str) -> bool:
    """判断文本是否太像法律原文"""
    import re
    
    # 法条引用模式
    article_pattern = r'第[一二三四五六七八九十百千\d]+条'
    if re.search(article_pattern, text):
        return True
    
    # 太长的原文引用
    if len(text) > 200:
        return True
    
    # 包含法律名称开头
    law_starts = ["根据", "依照", "按照", "依据", "为了"]
    for start in law_starts:
        if text.startswith(start):
            return True
    
    return False