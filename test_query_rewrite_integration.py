"""
LawRAG 完整流程测试脚本
测试查询改写 + Cypher 生成 + 检索集成
"""
# 屏蔽 HuggingFace 网络请求（必须在导入前设置）
import os
os.environ['HF_HUB_OFFLINE'] = '1'

import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 直接导入模块，避免触发 agents.__init__.py 中的 reranker 导入
import importlib
cypher_writer = importlib.import_module('agents.cypher_writer')
retriever = importlib.import_module('agents.retriever')

cypher_writer_node = cypher_writer.cypher_writer_node
rewrited_node = cypher_writer.rewrited_node
retriever_node = retriever.retriever_node

def test_full_flow():
    print("="*60)
    print("LawRAG Complete Flow Test")
    print("="*60)
    
    # 测试问题
    user_question = "离婚财产怎么分配"
    
    print(f"\nUser Question: {user_question}")
    
    # 步骤1: 查询改写
    print("\n" + "="*40)
    print("Step 1: Query Rewriting")
    print("="*40)
    rewrite_result = rewrited_node(user_question)
    print(f"Rewrite Result: {rewrite_result}")
    
    # 步骤2: Cypher 生成
    print("\n" + "="*40)
    print("Step 2: Cypher Generation")
    print("="*40)
    state = {
        "user_question": user_question,
        "retry_count": 0
    }
    cypher_state = cypher_writer_node(state)
    print(f"Generated Cypher: {cypher_state['cypher_query']}")
    print(f"Rewritten Questions: {cypher_state.get('rewritten_questions', [])}")
    
    # 步骤3: 检索
    print("\n" + "="*40)
    print("Step 3: Hybrid Retrieval (Neo4j + ES)")
    print("="*40)
    retriever_state = retriever_node(cypher_state)
    print(f"Recall Count: {len(retriever_state['all_candidates'])}")
    print(f"Graph Results: {len(retriever_state['graph_results'])}")
    
    # 显示结果
    if retriever_state['all_candidates']:
        print("\nTop 3 Recall Results:")
        for i, doc in enumerate(retriever_state['all_candidates'][:3], 1):
            print(f"  {i}. {doc[:100]}...")
    
    print("\n" + "="*60)
    print("Test Complete!")
    print("="*60)

if __name__ == "__main__":
    test_full_flow()
