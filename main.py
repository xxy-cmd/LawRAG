from graph.workflow import create_workflow
from memory.tool import MemoryTool
from memory.config import MemoryConfig
def main():
    app=create_workflow()
    messages=[]  #初始化对话历史（必须放在循环外部！）
    print("对话系统启动，输入退出结束对话")
    # 初始化记忆工具
    memory_config = MemoryConfig(
        user_id="law_user",
        db_path="./memory_data"
    )

    memory_tool = MemoryTool(
        user_id="law_user",
        memory_config=memory_config,
        memory_types=["working", "episodic", "semantic"]
    )

    while True:
        user_input=input("\n用户输入:")
        if user_input in ["退出","exit"]:
            print("再见")
            break
        # 初始状态
        initial_state={
            "messages": messages,  # 使用外部累积的 messages
            "memory_tool": memory_tool,
            
            "user_question":user_input,
            "cypher_query":"" ,
            "graph_results":[],  #Neo4j的查询结果
            "legal_critique":"", #审查意见

            #程序记忆：控制流程用的，就是看看现在到了什么地步
            "retry_count":0,  #重复次数
            "workflow_stage":"",   #当前阶段标识

            #语义记忆引用
            "relevant_laws":[],  #相关法律引用
            "similar_cases":[],  #相似案例
            "ai_answer":""

        }
        result=app.invoke(initial_state)
        print("\n"+"="*50)
        print("回答:")
        print(result["ai_answer"])
        # 更新 messages 以便下一轮对话使用
        messages = result["messages"]

if __name__=="__main__":
    main()