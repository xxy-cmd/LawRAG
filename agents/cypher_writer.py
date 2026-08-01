import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from graph.state import AgentState
from core.llm import call_llm
from storage.neo4j_client import Neo4jClient
from typing import Dict

neo4j_client = Neo4jClient(
    uri="bolt://127.0.0.1:7687",
    user="neo4j",
    password="Xxyzpl520xxy",
)

# ==================== 多类型 Few-Shot 示例 ====================
FEW_SHOT_EXAMPLES = """
## 示例

### 示例1：单跳查询（按法律名称检索条款）
用户问题：什么是增值税？
Cypher查询：MATCH (l:法律)-[r:包含]->(t:条款) WHERE l.名称 CONTAINS "增值税" RETURN t.内容 LIMIT 5

### 示例2：多跳查询（从关键词找到法律再找到条款）
用户问题：关于个人所得税，有什么免税政策？
Cypher查询：MATCH (k)-[:涉及]->(t:条款)<-[:包含]-(l:法律) WHERE l.名称 CONTAINS "个人所得税" OR k.名称 CONTAINS "免税" RETURN l.名称, t.编号, t.内容 LIMIT 10

### 示例3：聚合查询（统计某部法律的条款数量）
用户问题：民法典一共有多少条？
Cypher查询：MATCH (l:法律)-[r:包含]->(t:条款) WHERE l.名称 CONTAINS "民法典" RETURN count(t) AS 条款总数

### 示例4：多实体关联查询
用户问题：企业和增值税之间有什么关系？
Cypher查询：MATCH (a)-[r1]->(b) WHERE (a.名称 CONTAINS "企业" OR b.名称 CONTAINS "企业") AND (a.名称 CONTAINS "增值税" OR b.名称 CONTAINS "增值税") RETURN a, type(r1) AS 关系, b LIMIT 15

### 示例5：按条款内容模糊搜索
用户问题：有没有关于"房屋租赁"的相关条款？
Cypher查询：MATCH (t:条款) WHERE t.内容 CONTAINS "房屋租赁" RETURN t.名称, t.内容 LIMIT 5
"""

#===================== 查询改写 Query改写 =====================
QUERY_REWRITING_PROMPT='''
你是一个查询改写专家。请你根据用户的问题，生成3个语义相似的问题。输出格式为一个字典
用户输入的问题：{0}
要求：
1.只输出完整的自然语言表达，不要输出其他内容
2.每个问题至少包含3个汉字
3.不要生成单字、无意义符号（如：“？”、“的”等）
4.直接输出3行，每行一个问题，不要JSON格式
'''



# ==================== Cypher 生成 Prompt ====================
CYPHER_WRITER_PROMPT = '''
你是一个 Neo4j 专家。请根据用户的问题，生成一条精准的 Cypher 查询语句。

## 数据库真实结构（禁止编造）：
1. 核心标签：(t:条款)
2. 核心属性：
   - t.名称: 包含法律全名和条号（如："中华人民共和国安全生产法第一条"）
   - t.内容: 条文的具体文字内容
   - t.编号: 条文的数字编号（如："一"、"二"）

## 生成规则：
1. **优先搜索标签 (t:条款)**，不要使用 (:法律) 标签或任何关系（如 -[:包含]->），因为它们不存在。
2. 使用 `CONTAINS` 进行模糊匹配。
3. 始终返回 `t.内容`。
4. 始终加上 `LIMIT 5`。

## 示例：
问：安全生产法第一条是什么？
答：MATCH (t:条款) WHERE t.名称 CONTAINS "安全生产法" AND t.名称 CONTAINS "第一条" RETURN t.内容 LIMIT 1

问：离婚财产怎么分配？
答：MATCH (t:条款) WHERE t.内容 CONTAINS "离婚" AND t.内容 CONTAINS "财产" RETURN t.内容 LIMIT 5

## 用户问题：
{question}

请只输出 Cypher 语句，不要任何解释。
'''


def _clean_cypher_output(raw: str) -> str:
    """从LLM输出中提取纯Cypher语句，去除可能的markdown包装和乱码"""
    text = raw.strip()
    # 去除 ```cypher ... ``` 或 ``` ... ``` 包裹
    if text.startswith("```"):
        lines = text.split("\n")
        # 去掉首行 ```cypher 或 ```
        lines = lines[1:]
        # 去掉末行 ```
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    text = text.strip()
    
    # 修复乱码节点标签：如 (tt条款") -> (t:条款)
    import re
    text = re.sub(r'\((\w+)条款"\)', r'(t:条款)', text)
    text = re.sub(r'\((?:t|tt)(\w+)"\)', r'(t:条款)', text)
    # 修复其他可能的乱码：(名称 -> (名称
    text = re.sub(r'\(\"([^"]+)\"(\w+)\)', r'(t:条款)', text)
    
    return text

def rewrited_node(user_input:str)->Dict[str,list[str]]:
    rewrite_prompt=QUERY_REWRITING_PROMPT.format(user_input)
    print("[Rewrite Query]调用LLM进行查询改写")
    ans=[]
    ans=call_llm(user_input,rewrite_prompt)
    print(f"先调用一下生成，看看改写成啥样{ans}")
    #需要对返回的字符串做解析，按行分割->去重->过滤短的字符串
    res=ans.strip().split('\n')
    res=[q.strip() for q in res if len(q.strip())>=5]
    res=list(dict.fromkeys(res))  #保持顺序
    
    return {
        "original_question":user_input,
        "rewritten_questions":res
    }
def generate_cypher_for_question(question:str, original_question: str = None)->str:
    '''给一个问题生成子图查询
    输入: "离婚时抚养权归谁"
    输出: "MATCH (t:条款) WHERE t.内容 CONTAINS '离婚' AND t.内容 CONTAINS '抚养权' RETURN t.内容 LIMIT 5"'''
    print(f"[CypherWrite] 生成一个查询相关的子图结构...")
    # 如果没有传入原始问题，默认使用当前问题
    source_query = original_question if original_question else question
    schema_str = neo4j_client.get_relevant_subgraph(question, original_query=source_query)
    print(f"[CypherWriter] 子图结构:\n{schema_str[:300]}...")

    prompt = CYPHER_WRITER_PROMPT.format(
        schema_info=schema_str,
        few_shot_examples=FEW_SHOT_EXAMPLES,
        question=str(question)
    )

    print("[CypherWriter] 调用LLM生成Cypher...")
    cypher = call_llm(question, prompt)
    cypher = _clean_cypher_output(cypher)
    return cypher
def cypher_writer_node(state: AgentState) -> AgentState:
    input_question = state["user_question"]
    # 查询改写
    rewriters = rewrited_node(input_question)
    all_cyphers = []
    for rewritten_q in rewriters["rewritten_questions"]:
        # 传入改写后的问题和原始问题，让 get_relevant_subgraph 从原始问题提取关键词
        cypher = generate_cypher_for_question(rewritten_q, original_question=input_question)
        all_cyphers.append(cypher)
    #合并cypher
    final_cypher=merge_cyphers(all_cyphers)
    # ---- 优化：Cypher 自纠错（EXPLAIN 验证语法）----
    if final_cypher and final_cypher != "无法查询":
        is_valid = neo4j_client.explain_cypher(cypher)
        if not is_valid:
            print(f"[CypherWriter] Cypher语法校验失败，尝试自纠错...")
            # 将错误信息反馈给LLM重新生成
            retry_prompt =  f"""
## 上次生成的Cypher有语法错误，请修正：
错误的查询：{cypher}
请重新生成一条语法正确的Cypher查询语句。只返回查询语句。
"""
            final_cypher = call_llm(input_question, retry_prompt)
            final_cypher = _clean_cypher_output(final_cypher)

            # 二次校验
            if final_cypher and final_cypher != "无法查询":
                is_valid = neo4j_client.explain_cypher(cypher)
                if not is_valid:
                    print(f"[CypherWriter] 二次校验仍然失败，标记为无法查询")
                    final_cypher = "无法查询"

    print(f"[CypherWriter] 最终Cypher: {final_cypher}")
    return {
        "user_question": input_question,  # 保留原始问题
        "cypher_query": final_cypher,
        "retry_count": state.get("retry_count", 0) + 1,
        "rewritten_questions": rewriters["rewritten_questions"],  # 传递改写后的问题给下游
        "messages": state.get("messages", [])  # 保留消息历史
    }
    
def merge_cyphers(all_cyphers:Dict[str,list[str]]):
    if len(all_cyphers)==1:
        return all_cyphers[0]
    merged=" UNION ".join(all_cyphers)
    print(f"所有的cypher:{all_cyphers}")
    print(f"cypher类型:{[type(c) for c in all_cyphers]}")
    return merged



    
if __name__=="__main__":
    user_question=input("请输入问题：")
    ans=rewrited_node(user_question)
    print(ans)
    state={
        "user_question":user_question,
        "retry_count":0
    }
    final_state=cypher_writer_node(state)
    print("\n=========最终========")
    print(final_state["cypher_query"])