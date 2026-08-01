"""
LawRAG 系统评估适配器
让你的系统可以被 evaluate_rag.py 调用

使用方法：
1. 把这个文件放到 LawRAG 项目根目录
2. 在 evaluate_rag.py 中改成：from your_rag_adapter import LawRAGSystem"""
import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


# 把项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from graph.workflow import create_workflow
from memory.tool import MemoryTool
from memory.config import MemoryConfig


class LawRAGSystem:
    """
    LawRAG 系统包装类
    统一接口，方便评估脚本调用
    """
    
    def __init__(self):
        print("初始化 LawRAG 系统...")
        
        # 1. 创建工作流
        self.app = create_workflow()
        
        # 2. 初始化记忆工具
        memory_config = MemoryConfig(
            user_id="eval_user",
            db_path="./memory_data"
        )
        self.memory_tool = MemoryTool(
            user_id="eval_user",
            memory_config=memory_config,
            memory_types=["working", "episodic", "semantic"]
        )
        
        print("LawRAG 系统初始化完成 ✅")
    
    def query(self, user_question: str) -> dict:
        """
        统一的查询接口
        
        参数：
            user_question: 用户问题
            
        返回：
            dict: {
                "answer": str,      # 生成的答案
                "contexts": list,   # 使用的上下文/文档
                "stages": dict      # 各阶段信息（可选）
            }
        """
        
        # 构建初始状态
        initial_state = {
            "messages": [],
            "memory_tool": self.memory_tool,
            "user_question": user_question,
            "cypher_query": "",
            "graph_results": [],
            "legal_critique": "",
            "retry_count": 0,
            "workflow_stage": "",
            "relevant_laws": [],
            "similar_cases": [],
            "ai_answer": ""
        }
        
        # 执行工作流
        result = self.app.invoke(initial_state)
        
        # 统一返回格式
        return {
            "answer": result.get("ai_answer", ""),
            "contexts": result.get("reranked_results", []),  # 精排后的文档
            "all_candidates": result.get("all_candidates", []),  # 粗排候选
            "graph_results": result.get("graph_results", []),  # 图检索结果
            "workflow_stage": result.get("workflow_stage", ""),
        }
    
    def batch_query(self, questions: list) -> list:
        """
        批量查询（方便评估）
        
        参数：
            questions: 问题列表
            
        返回：
            list: 每个问题的回答结果
        """
        results = []
        for i, question in enumerate(questions):
            print(f"\n[{i+1}/{len(questions)}] 评估: {question[:50]}...")
            try:
                result = self.query(question)
                results.append(result)
            except Exception as e:
                print(f"❌ 查询失败: {e}")
                results.append({
                    "answer": "",
                    "error": str(e)
                })
        return results


