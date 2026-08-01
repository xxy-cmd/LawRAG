
import json
import time
from typing import List, Dict

from your_rag_adapter import LawRAGSystem
class RAGEvaluator:
    """RAG 系统评估器"""
    
    def __init__(self, rag_system: LawRAGSystem):
        self.rag = rag_system
        
    def evaluate_single(self, query: str, ground_truth: dict) -> dict:
        """评估单个问题"""
        
        # 1. 调用 RAG 系统回答问题
        start_time = time.time()
        result = self.rag.query(query)
        response_time = time.time() - start_time
        
        # 2. 计算各项指标
        metrics = {
            # 基本信息
            "question": query,
            "answer": result["answer"],
            "response_time": round(response_time, 2),
            
            # 检索指标
            "retrieved_docs_count": len(result.get("contexts", [])),
            "relevant_docs_retrieved": self._check_relevant_docs(
                result.get("contexts", []),
                ground_truth.get("relevant_doc_ids", [])
            ),
            
            # 引用指标
            "citations_found": self._extract_citations(result["answer"]),
            "expected_citations": ground_truth.get("relevant_articles", []),
            "citation_match_rate": self._calculate_citation_match(
                result["answer"],
                ground_truth.get("relevant_articles", [])
            ),
            
            # 答案质量（简单匹配）
            "answer_contains_key_points": self._check_key_points(
                result["answer"],
                ground_truth.get("key_points", [])
            )
        }
        
        return metrics
    
    def _check_relevant_docs(self, retrieved: List, relevant: List) -> int:
        """检查检索到了多少相关文档"""
        return len(set(retrieved) & set(relevant))
    
    def _extract_citations(self, answer: str) -> List[str]:
        """从答案中提取法律引用"""
        import re
        # 匹配法条引用，如"民法典第1084条"
        pattern = r'[《《]?[\u4e00-\u9fa5]{2,20}[》]?[\u7b2c]?[\u4e00-\u9fa5\d]+[条章节款]'
        return re.findall(pattern, answer)
    
    def _calculate_citation_match(self, answer: str, expected: List[str]) -> float:
        """计算引用匹配率"""
        found = self._extract_citations(answer)
        if not expected:
            return 1.0
        matches = sum(1 for exp in expected if any(exp in f for f in found))
        return matches / len(expected)
    
    def _check_key_points(self, answer: str, key_points: List[str]) -> int:
        """检查答案包含多少个关键点"""
        count = sum(1 for point in key_points if point in answer)
        return count
    
    def evaluate_all(self, test_queries: List[dict], ground_truth: List[dict]) -> dict:
        """评估所有问题"""
        
        results = []
        for query_data in test_queries:
            # 找到对应的标准答案
            truth = next(
                (t for t in ground_truth if t["id"] == query_data["id"]),
                {}
            )
            
            # 评估
            result = self.evaluate_single(query_data["question"], truth)
            result["category"] = query_data.get("category", "unknown")
            result["difficulty"] = query_data.get("difficulty", "unknown")
            results.append(result)
        
        # 计算汇总指标
        summary = self._calculate_summary(results)
        
        return {
            "detailed_results": results,
            "summary": summary
        }
    
    def _calculate_summary(self, results: List[dict]) -> dict:
        """计算汇总指标"""
        
        total = len(results)
        if total == 0:
            return {}
        
        return {
            "total_questions": total,
            
            # 平均响应时间
            "avg_response_time": round(
                sum(r["response_time"] for r in results) / total, 2
            ),
            
            # 检索召回率（检索到相关文档的比例）
            "retrieval_recall": round(
                sum(r["relevant_docs_retrieved"] for r in results) / 
                sum(len(r.get("expected_citations", [])) for r in results), 2
            ) if results else 0,
            
            # 引用准确率
            "avg_citation_match": round(
                sum(r["citation_match_rate"] for r in results) / total, 2
            ),
            
            # 关键点覆盖率
            "avg_key_points_coverage": round(
                sum(r["answer_contains_key_points"] for r in results) / 
                sum(len(r.get("expected_citations", [])) for r in results), 2
            ) if results else 0,
        }


def main():
    """主函数"""
    
    # 1. 加载测试数据
    with open("test_queries.json", "r", encoding="utf-8") as f:
        test_queries = json.load(f)
    
    with open("ground_truth.json", "r", encoding="utf-8") as f:
        ground_truth = json.load(f)
    
    # 2. 初始化你的 RAG 系统
    rag_system = LawRAGSystem()  # 替换为你的系统初始化
    
    # 3. 创建评估器
    evaluator = RAGEvaluator(rag_system)
    
    # 4. 运行评估
    print("=" * 50)
    print("开始评估 LawRAG 系统...")
    print("=" * 50)
    
    evaluation_result = evaluator.evaluate_all(test_queries, ground_truth)
    
    # 5. 输出结果
    print("\n📊 评估结果汇总：")
    print("-" * 50)
    
    summary = evaluation_result["summary"]
    print(f"总测试问题数：{summary['total_questions']}")
    print(f"平均响应时间：{summary['avg_response_time']} 秒")
    print(f"检索召回率：{summary['retrieval_recall']*100}%")
    print(f"引用准确率：{summary['avg_citation_match']*100}%")
    print(f"关键点覆盖率：{summary['avg_key_points_coverage']*100}%")
    
    # 6. 保存详细结果
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_result, f, ensure_ascii=False, indent=2)
    
    print("\n✅ 详细结果已保存到 evaluation_results.json")


if __name__ == "__main__":
    main()