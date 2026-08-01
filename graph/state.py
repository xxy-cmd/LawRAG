from typing import Annotated,List,TypedDict,Any
from langchain_core.messages import BaseMessage
class AgentState(TypedDict):
    '''工作记忆：当前对话状态
    所有节点共享这个状态'''
    memory_tool: Any  # 记忆工具引用
    messages:Annotated[List[BaseMessage],"对话历史"]
    #核心数据流通字段
    user_question:str #用户问题
    cypher_query:str  #生成的cypher查询
    graph_results:List[str]  #Neo4j的查询结果
    legal_critique:str     #审查意见

    #程序记忆：控制流程用的，就是看看现在到了什么地步
    retry_count:int  #重复次数
    workflow_stage:str   #当前阶段标识

    #语义记忆引用
    relevant_laws:List[str]  #相关法律引用
    similar_cases:List[str]  #相似案例
    ai_answer:str
    #---新增字段---
    all_candidates:List[str]  #粗排召回的所有候选文档
    reranked_results:List[str]  #精排后的最终文档
    

    
