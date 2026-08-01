from graph.state import AgentState
from core.llm import call_llm
from storage.neo4j_client import Neo4jClient
neo4j_client=Neo4jClient(
    uri="bolt://127.0.0.1:7687",  ###要改改！！！！！！！！！！！！
        user="neo4j",
        password="Xxyzpl520xxy",
)
def executor_node(state:AgentState):
    '''在Neo4j种之星查寻'''
    print(f"进入 {__name__}, workflow_stage={state.get('workflow_stage')}")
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
            "workflow_stage":"success"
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