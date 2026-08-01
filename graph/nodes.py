from state import AgentState
from core.llm import call_llm
from typing import Optional
from storage.neo4j_client import Neo4jClient
import json

neo4j_client=Neo4jClient(
        uri="neo4j:127.0.0.1",
        user="neo4j",
        password="Xxyzpl520xxy",
        )
def router_decide(input_question:str)->str:
    DECIDE_NODES_PROMPTS = """
        你是一个路由分类器。请判断以下用户问题的意图：
        问题："{user_question}"
        
        分类规则：
        1. 如果问题涉及法律、法规、合同、起诉、维权等法律相关内容，请输出 "legal_query"。
        2. 如果是日常打招呼、闲聊、问天气或非法律专业问题，请输出 "simple_chat"。
        
        只需输出分类结果，不要输出多余字符。
        """
    prompt=DECIDE_NODES_PROMPTS.replace("user_question",input_question)
        
        # 假设你有一个调用 LLM 的函数
    response = call_llm(input_question,prompt) # 这里替换成你实际调用的 API
        
    if "legal_query" in response:
        return "legal_query"
    else:
        return "simple_chat"
        
def cypherwriter(schema_info:Optional[List],input_question:str)->str:
    CRPHER_WRITER_PROMPT='''
    你是一个Neo4j图数据查询专家，根据用户问题生成Cypher查询语句。
    ##Neo4j 数据库结构(Schema)
    {schema_info}
    ##用户问题
    {question}

    ##要求
    1.只返回查询语句，不要其他解释
    2. 使用中文标签名（如：法律、条款）
    3. 如果无法查询，直接返回 "无法查询"
    ##输出格式：

    '''
    
    schema=neo4j_client.get_schema()

    prompt=CRPHER_WRITER_PROMPT.replace("{schema_info}",schema).replace("{question}",{input_question})

    cypher=call_llm(input_question,prompt)
    return{"cypher_query":cypher}


def executor(state):
    '''在Neo4j种之星查寻'''
    cypher=state.get("cypher_query","")
    if not cypher or cypher=="无法查询":
        return{
            "graph_results":[],
            "error_message":"无效的查询语句",
            "workingflow_stage":"error"
        }
    try:
        raw_results=neo4j_client.query(cypher)
        formatted=format_response(raw_results)
        return{
            "graph_results":formatted,
            "workingflow_stage":"success"
        }
    except Exception as e:
        return{
            "graph_results": [],
            "error_message": f"查询执行失败: {str(e)}",
            "workflow_stage": "error"
        }
def format_response(raw_results):
    '''将'''
    formatted=[]
    for rec in raw_results:
        for k,v in rec.items():
            if isinstance(v,dict):
                for prop_key,prop_value in v.items():
                    formatted.append(f"{prop_key}: {prop_value}")
        formatted.append("----")
    return "\n".join(formatted)

def solver_node(user_question:str,graph_results):
    SOLVER_PROMPT = """
    你是一个专业的法律顾问。根据以下法律条款，回答用户的问题。

    ## 用户问题
    {question}

    ## 查询到的法律条款
    {legal_content}

    ## 要求
    1. 必须基于提供的法律条款回答，不要自由发挥
    2. 如果法律条款与问题无关，请说明"未找到相关规定"
    3. 回答要条理清晰，引用具体条款编号
    4. 使用通俗易懂的语言解释法律条文
    """
    prompt=SOLVER_PROMPT.replace("{question}",user_question).replace("legal_content",graph_results)
    response = call_llm(user_question,prompt)
    messages={

    }

def critic_node(state):
    CRITIC_PROMPT = """
    你是一个法律合规审查员。检查 AI 的回答是否基于真实法律条款，是否存在幻觉（胡编乱造）。

    ## 查询到的法律条款
    {legal_content}

    ## AI 的回答
    {ai_answer}

    ## 审查标准
    1. 检查回答中提到的法律名称是否在条款中存在
    2. 检查回答中引用的条款编号是否真实存在
    3. 检查回答中的具体内容是否与条款相符
    4. 如果 AI 说"未找到相关规定"，则检查是否合理

    ## 输出格式（JSON）
    {{
    "is_hallucination": true/false,
    "reason": "详细说明",
    "cited_items": ["列出的引用内容"],
    "verified_items": ["已验证的内容"]
    }}
"""
    legal_content="\n".join(state.get("graph_results", []))
    ai_answer=state.get("ai_answer","")
    prompt=CRITIC_PROMPT.replace("{legal_content}",legal_content).replace("ai_answer",ai_answer)
    response=call_llm(prompt)
    result_json=json.loads(response)

    







