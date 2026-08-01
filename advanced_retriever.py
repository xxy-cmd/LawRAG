"""
LawRAG 检索系统优化
- 混合检索（Hybrid Search）
- Query 改写
- 自适应检索

使用方法：
1. 直接替换现有的 retriever.py
2. 或导入 AdvancedRetriever 类使用
"""

import re
import json
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict

# ============================================================
# 1. BM25 检索器
# ============================================================

class BM25:
    """
    轻量级 BM25 实现
    用于稀疏向量检索（关键词匹配）
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids = []
        self.doc_lengths = []
        self.avgdl = 0
        self.doc_freqs = {}  # term -> doc frequency
        self.idf = {}        # term -> IDF score
        self.corpus = []     # list of tokenized docs
    
    def _tokenize(self, text: str) -> List[str]:
        """简单中文分词（按字符 + 停用词过滤）"""
        # 简单分词：按标点和空格分割，再按字符 n-gram
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
        tokens = text.split()
        
        # 简单 n-gram 处理
        result = []
        for token in tokens:
            if token.isdigit() or len(token) <= 2:
                result.append(token)
            else:
                # 提取连续中文字符作为词
                chinese_chars = re.findall(r'[\u4e00-\u9fa5]+', token)
                for chars in chinese_chars:
                    # 2-gram
                    for i in range(len(chars) - 1):
                        result.append(chars[i:i+2])
                    # 3-gram
                    for i in range(len(chars) - 2):
                        result.append(chars[i:i+3])
        
        return result
    
    def fit(self, documents: List[Dict]) -> None:
        """
        构建 BM25 索引
        
        Args:
            documents: [{"id": "xxx", "content": "文本", ...}, ...]
        """
        self.corpus = []
        self.doc_ids = []
        self.doc_lengths = []
        self.doc_freqs = defaultdict(int)
        
        for doc in documents:
            self.doc_ids.append(doc.get("id", str(len(self.corpus))))
            tokens = self._tokenize(doc["content"])
            self.corpus.append(tokens)
            self.doc_lengths.append(len(tokens))
            
            # 统计文档频率
            for term in set(tokens):
                self.doc_freqs[term] += 1
        
        # 计算平均文档长度
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0
        
        # 计算 IDF
        N = len(self.corpus)
        for term, df in self.doc_freqs.items():
            self.idf[term] = np.log((N - df + 0.5) / (df + 0.5) + 1)
    
    def search(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        """
        搜索
        
        Returns:
            [(doc_id, score), ...]
        """
        query_tokens = self._tokenize(query)
        
        scores = []
        for i, doc_tokens in enumerate(self.corpus):
            score = self._calc_bm25(query_tokens, doc_tokens, self.doc_lengths[i])
            scores.append((self.doc_ids[i], score))
        
        # 按分数排序
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]
    
    def _calc_bm25(self, query_tokens: List[str], doc_tokens: List[str], doc_len: int) -> float:
        """计算单个文档的 BM25 分数"""
        score = 0.0
        doc_tf = defaultdict(int)
        
        for term in doc_tokens:
            doc_tf[term] += 1
        
        for term in query_tokens:
            if term not in self.idf:
                continue
            
            tf = doc_tf.get(term, 0)
            if tf == 0:
                continue
            
            idf = self.idf[term]
            
            # BM25 公式
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
            
            score += idf * (numerator / denominator)
        
        return score


# ============================================================
# 2. Query 改写器
# ============================================================

class LegalQueryRewriter:
    """
    法律查询理解与改写
    """
    
    def __init__(self, llm=None):
        self.llm = llm
        
        # 法律术语同义词映射
        self.legal_synonyms = {
            "离婚": ["解除婚姻关系", "终止婚姻关系"],
            "抚养权": ["子女抚养权", "监护权归属", "孩子归谁"],
            "违约金": ["违约赔偿", "违约金条款"],
            "借款": ["借贷", "借钱", "贷款"],
            "赔偿": ["赔付", "补偿", "补偿金"],
            "合同": ["协议", "合约"],
            "工伤": ["工作中受伤", "职业伤害"],
            "交通事故": ["车祸", "交通事故事故"],
            "遗产": ["财产继承", "身后财产"],
            "抚养费": ["子女抚养费", "赡养费"],
            "探望权": ["探视权", "见面权"],
            "出轨": ["婚外情", "重婚"],
            "债务": ["欠款", "负债"],
        }
        
        # 查询类型关键词
        self.query_type_patterns = {
            "statute_lookup": ["第", "条", "规定", "条款", "法条", "条文"],
            "case_search": ["案例", "判例", "判", "判决", "案例分析"],
            "legal_advice": ["能否", "可以吗", "可以吗", "应该怎么办", "怎么处理"],
            "calculation": ["多少", "计算", "怎么算", "金额", "数额"],
            "procedure": ["流程", "步骤", "程序", "怎么走", "手续"],
        }
    
    def rewrite(self, query: str) -> List[str]:
        """
        生成多个改写版本
        
        Returns:
            [原查询, 改写1, 改写2, ...]
        """
        rewrites = [query]
        
        # 1. 同义词扩展
        for term, synonyms in self.legal_synonyms.items():
            if term in query:
                for syn in synonyms:
                    new_query = query.replace(term, syn)
                    if new_query not in rewrites:
                        rewrites.append(new_query)
        
        # 2. 反向同义词（口语化）
        for term, synonyms in self.legal_synonyms.items():
            for syn in synonyms:
                if syn in query:
                    new_query = query.replace(syn, term)
                    if new_query not in rewrites:
                        rewrites.append(new_query)
        
        # 3. 添加关键词前缀（增加召回）
        prefixes = ["法律规定", "根据法律", "按照法律"]
        for prefix in prefixes:
            if not query.startswith(prefix):
                rewrites.append(f"{prefix}{query}")
        
        return list(set(rewrites))[:5]  # 最多5个改写
    
    def route_query(self, query: str) -> str:
        """
        查询类型路由
        
        Returns:
            query_type: "statute_lookup" | "case_search" | "legal_advice" | "calculation" | "procedure" | "general"
        """
        for qtype, patterns in self.query_type_patterns.items():
            if any(p in query for p in patterns):
                return qtype
        
        return "general"
    
    def analyze_complexity(self, query: str) -> str:
        """
        分析查询复杂度
        
        Returns:
            complexity: "simple" | "moderate" | "complex"
        """
        # 复杂度指标
        has_negation = any(w in query for w in ["不", "没", "非", "无"])
        has_condition = any(w in query for w in ["如果", "假如", "假设", "情况", "条件下"])
        has_comparison = any(w in query for w in ["和", "与", "或者", "还是", "哪个"])
        query_length = len(query)
        
        # 简单查询
        if query_length < 10 and not has_negation and not has_condition:
            return "simple"
        
        # 复杂查询
        if (has_negation and has_condition) or query_length > 25 or has_comparison:
            return "complex"
        
        return "moderate"


# ============================================================
# 3. 法律规则检索器
# ============================================================

class LegalRuleSearcher:
    """
    法律规则检索器
    基于规则的法律术语加权
    """
    
    def __init__(self):
        # 法律关键词权重
        self.legal_term_weights = {
            # 法规名称
            "民法典": 2.0,
            "刑法": 2.0,
            "劳动合同法": 2.0,
            "婚姻法": 2.0,
            "司法解释": 1.5,
            
            # 重要条款
            "第": 1.5,
            "条": 1.5,
            "款": 1.3,
            "项": 1.3,
            
            # 重要法律概念
            "应当": 1.5,
            "必须": 1.5,
            "可以": 1.2,
            "不得": 1.5,
            "禁止": 1.5,
            "责任": 1.3,
            "赔偿": 1.3,
            "构成": 1.2,
        }
        
        # 时间敏感词
        self.temporal_terms = ["现行", "最新", "生效", "有效", "废止"]
    
    def search(self, query: str, candidates: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        """
        基于规则检索
        
        Returns:
            [(doc_id, score), ...]
        """
        scores = []
        
        for i, doc in enumerate(candidates):
            score = self._calculate_rule_score(query, doc)
            scores.append((str(i), score))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
    
    def _calculate_rule_score(self, query: str, doc: str) -> float:
        """计算规则分数"""
        score = 1.0
        
        # 1. 查询词在文档中的出现次数
        for term in self.legal_term_weights:
            if term in doc:
                score *= self.legal_term_weights[term]
                # 查询词也匹配
                if term in query:
                    score *= 1.5
        
        # 2. 时间权重
        for term in self.temporal_terms:
            if term in query and term in doc:
                score *= 1.2
        
        # 3. 精确匹配加分
        if query in doc:
            score *= 2.0
        
        # 4. 位置权重（出现在开头）
        for term in ["第", "根据", "依照"]:
            if doc.startswith(term):
                score *= 1.1
        
        return score


# ============================================================
# 4. 混合检索器
# ============================================================

class HybridLegalRetriever:
    """
    法律领域混合检索器
    
    结合三种检索策略：
    1. BM25 稀疏检索（关键词匹配）
    2. Elasticsearch 稠密检索（语义相似）
    3. 规则检索（法律术语加权）
    """
    
    def __init__(
        self,
        es_client=None,
        bm25_corpus: List[Dict] = None,
        reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    ):
        self.es_client = es_client
        
        # BM25 索引
        self.bm25 = BM25()
        if bm25_corpus:
            self.bm25.fit(bm25_corpus)
        
        # 规则检索器
        self.rule_searcher = LegalRuleSearcher()
        
        # Query 改写器
        self.query_rewriter = LegalQueryRewriter()
        
        # 重排序模型（延迟加载）
        self._reranker = None
        self._reranker_model_name = reranker_model_name
        
        # 可调整权重
        self.weights = {
            "dense": 0.4,      # ES 向量检索
            "sparse": 0.3,     # BM25 关键词检索
            "rule": 0.2,       # 规则检索
            "rerank": 0.1,     # 重排序权重
        }
    
    @property
    def reranker(self):
        """延迟加载重排序模型"""
        if self._reranker is None:
            print(f"Loading reranker model: {self._reranker_model_name}...")
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(
                self._reranker_model_name,
                max_length=512
            )
            print("Reranker model loaded.")
        return self._reranker
    
    def retrieve(
        self,
        query: str,
        index_name: str = "legal_docs",
        top_k: int = 10,
        use_rewrite: bool = True,
        use_rerank: bool = True
    ) -> Dict[str, Any]:
        """
        混合检索
        
        Args:
            query: 查询文本
            index_name: ES 索引名
            top_k: 返回数量
            use_rewrite: 是否使用 Query 改写
            use_rerank: 是否使用重排序
        
        Returns:
            {
                "results": [{"id": "", "content": "", "score": 0.0}, ...],
                "query_type": "general",
                "complexity": "moderate",
                "rewrites": [改写列表],
                "stage": "hybrid"
            }
        """
        # 1. Query 分析
        query_type = self.query_rewriter.route_query(query)
        complexity = self.query_rewriter.analyze_complexity(query)
        
        # 2. Query 改写
        rewrites = [query]
        if use_rewrite:
            rewrites = self.query_rewriter.rewrite(query)
        
        all_scores = defaultdict(float)
        all_docs = {}  # doc_id -> {"content": ..., "score": ...}
        
        # 3. 多路召回
        for q in rewrites:
            # BM25 检索
            bm25_results = self.bm25.search(q, k=top_k)
            for doc_id, score in bm25_results:
                all_scores[doc_id] += score * self.weights["sparse"]
                # 存储文档内容
                if doc_id not in all_docs:
                    # 尝试从 BM25 corpus 获取
                    for doc in self.bm25.corpus:
                        if doc.get("id") == doc_id:
                            all_docs[doc_id] = {"content": doc.get("content", ""), "score": 0}
                            break
            
            # ES 检索
            if self.es_client:
                try:
                    es_results = self._es_search(q, index_name, top_k)
                    for hit in es_results:
                        doc_id = hit["id"]
                        all_scores[doc_id] += hit["score"] * self.weights["dense"]
                        all_docs[doc_id] = {"content": hit["content"], "score": hit["score"]}
                except Exception as e:
                    print(f"ES search error: {e}")
        
        # 规则检索
        candidates = list(all_docs.values())
        rule_results = self.rule_searcher.search(query, candidates, top_k)
        for doc_id, score in rule_results:
            all_scores[doc_id] += score * self.weights["rule"]
        
        # 4. 分数归一化与排序
        if all_scores:
            max_score = max(all_scores.values())
            if max_score > 0:
                for doc_id in all_scores:
                    all_scores[doc_id] /= max_score
        
        sorted_results = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 5. 重排序
        if use_rerank and sorted_results:
            top_candidates = [
                all_docs.get(doc_id, {"content": ""}) 
                for doc_id, _ in sorted_results[:top_k*2]
                if doc_id in all_docs
            ]
            
            if top_candidates:
                reranked = self._rerank(query, top_candidates, top_k)
                final_results = reranked
            else:
                final_results = [
                    {"id": doc_id, "content": all_docs.get(doc_id, {}).get("content", ""), "score": score}
                    for doc_id, score in sorted_results[:top_k]
                ]
        else:
            final_results = [
                {"id": doc_id, "content": all_docs.get(doc_id, {}).get("content", ""), "score": score}
                for doc_id, score in sorted_results[:top_k]
            ]
        
        return {
            "results": final_results,
            "query_type": query_type,
            "complexity": complexity,
            "rewrites": rewrites,
            "stage": "hybrid"
        }
    
    def _es_search(self, query: str, index: str, size: int) -> List[Dict]:
        """ES 搜索"""
        if not self.es_client:
            return []
        
        response = self.es_client.search(
            index=index,
            query={"match": {"content": query}},
            size=size
        )
        
        return [
            {
                "id": hit["_id"],
                "content": hit["_source"].get("content", ""),
                "score": hit["_score"]
            }
            for hit in response["hits"]["hits"]
        ]
    
    def _rerank(self, query: str, candidates: List[Dict], top_k: int) -> List[Dict]:
        """使用 CrossEncoder 重排序"""
        if not candidates:
            return []
        
        pairs = [(query, doc["content"]) for doc in candidates]
        scores = self.reranker.predict(pairs)
        
        # 组合原始分数和重排分数
        for i, doc in enumerate(candidates):
            doc["score"] = scores[i]
            doc["rerank_score"] = float(scores[i])
        
        # 按重排分数排序
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        return candidates[:top_k]


# ============================================================
# 5. 自适应检索器
# ============================================================

class AdaptiveLegalRetriever:
    """
    自适应法律检索器
    
    根据查询复杂度动态调整检索策略
    """
    
    def __init__(self, hybrid_retriever: HybridLegalRetriever = None):
        self.hybrid_retriever = hybrid_retriever or HybridLegalRetriever()
        self.query_rewriter = LegalQueryRewriter()
    
    def retrieve(
        self,
        query: str,
        index_name: str = "legal_docs",
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        自适应检索
        """
        complexity = self.query_rewriter.analyze_complexity(query)
        query_type = self.query_rewriter.route_query(query)
        
        if complexity == "simple":
            # 简单查询：单次检索 + 轻量重排
            result = self.hybrid_retriever.retrieve(
                query, index_name, top_k, 
                use_rewrite=False,  # 不需要改写
                use_rerank=True
            )
            result["strategy"] = "single_stage"
            
        elif complexity == "moderate":
            # 中等查询：标准混合检索
            result = self.hybrid_retriever.retrieve(
                query, index_name, top_k,
                use_rewrite=True,
                use_rerank=True
            )
            result["strategy"] = "hybrid"
            
        else:  # complex
            # 复杂查询：多路召回 + 迭代优化
            result = self._multi_stage_retrieve(query, index_name, top_k)
        
        result["complexity"] = complexity
        result["query_type"] = query_type
        
        return result
    
    def _multi_stage_retrieve(
        self,
        query: str,
        index: str,
        top_k: int
    ) -> Dict[str, Any]:
        """
        多阶段检索（复杂查询）
        """
        # 阶段1：广泛召回
        stage1_results = self.hybrid_retriever.retrieve(
            query, index, top_k * 3,
            use_rewrite=True,
            use_rerank=False  # 暂不重排
        )
        
        # 阶段2：从召回结果提取关键概念
        key_concepts = self._extract_key_concepts(query, stage1_results["results"])
        
        # 阶段3：基于关键概念二次检索
        expanded_results = stage1_results["results"]
        for concept in key_concepts[:2]:  # 最多用2个概念扩展
            expanded_query = f"{query} {concept}"
            expanded = self.hybrid_retriever.retrieve(
                expanded_query, index, top_k,
                use_rewrite=False,
                use_rerank=False
            )
            expanded_results.extend(expanded["results"])
        
        # 去重
        seen = set()
        unique_results = []
        for r in expanded_results:
            if r["id"] not in seen:
                seen.add(r["id"])
                unique_results.append(r)
        
        # 最终重排
        final_results = self.hybrid_retriever._rerank(query, unique_results, top_k)
        
        return {
            "results": final_results,
            "key_concepts": key_concepts,
            "strategy": "multi_stage"
        }
    
    def _extract_key_concepts(self, query: str, results: List[Dict]) -> List[str]:
        """从检索结果中提取关键概念"""
        # 简单实现：提取法律术语
        legal_terms = []
        
        for result in results[:5]:  # 只看前5个结果
            content = result.get("content", "")
            
            # 提取法条引用
            article_patterns = [
                r'[\u4e00-\u9fa5]{2,10}?\u6cd5[\u5171\u89c4]?\u6761',
                r'\u7b2c[\u4e00-\u9fa5\d]+\u6761',
            ]
            
            for pattern in article_patterns:
                matches = re.findall(pattern, content)
                legal_terms.extend(matches)
        
        return list(set(legal_terms))[:5]


# ============================================================
# 便捷函数
# ============================================================

def create_retriever(es_client=None) -> AdaptiveLegalRetriever:
    """
    创建自适应检索器
    
    Example:
        from elasticsearch import Elasticsearch
        from your_retriever import create_retriever
        
        es = Elasticsearch("http://localhost:9200")
        retriever = create_retriever(es)
        
        result = retriever.retrieve("离婚时孩子抚养权怎么判？")
        print(result["results"])
    """
    hybrid = HybridLegalRetriever(es_client=es_client)
    return AdaptiveLegalRetriever(hybrid_retriever=hybrid)


# ============================================================
# 测试代码
# ============================================================

if __name__ == "__main__":
    # 测试 Query 改写
    rewriter = LegalQueryRewriter()
    
    test_queries = [
        "离婚时孩子归谁？",
        "民间借贷利率超过多少算高利贷？",
        "如果老公出轨，我可以要求赔偿吗？",
    ]
    
    print("=" * 60)
    print("Query 改写测试")
    print("=" * 60)
    
    for q in test_queries:
        print(f"\n原始查询: {q}")
        print(f"查询类型: {rewriter.route_query(q)}")
        print(f"复杂度: {rewriter.analyze_complexity(q)}")
        print(f"改写版本: {rewriter.rewrite(q)}")
    
    print("\n" + "=" * 60)
    print("检索器创建成功！")
    print("=" * 60)
