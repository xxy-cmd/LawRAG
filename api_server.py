# api_server.py
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from graph.workflow import create_workflow  # 确保路径正确
from langchain_core.messages import HumanMessage
import uuid
# 模拟一个内存数据库存储每个 session 的历史
sessions_db = {}
app = FastAPI(title="LawRAG 法律咨询 API")

# 1. 初始化工作流
workflow = create_workflow()

# 2. 定义请求体格式
class ChatRequest(BaseModel):
    question: str
    session_id: str = "default_user"

@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        session_id = request.session_id
    
    # 获取该用户之前的历史消息，如果没有则为空列表
        if session_id not in sessions_db:
            sessions_db[session_id] = []

        # 初始化状态
        initial_state = {
            "user_question": request.question,
            "messages": [],
            "retry_count": 0,
            "workflow_stage": "start",
            "memory_tool":
            workflow.get_node("solver").func.__globals__.get("memory_tool")

        }
        
        # 执行 LangGraph 工作流
        # 注意：这里会依次走过 router -> retriever -> reranker -> solver
        result = workflow.invoke(initial_state)
        # 【关键】更新该 session 的历史记录，存回内存
        sessions_db[session_id] = result.get("messages", [])

        # 返回 AI 的最终回答
        return {
            "answer": result.get("ai_answer", "抱歉，我无法生成回答。"),
            "source_count": len(result.get("reranked_results", [])),
            "stage": result.get("workflow_stage")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)