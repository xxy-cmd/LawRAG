from .config import MemoryConfig
from .item import MemoryItem
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, Filter, FieldCondition, MatchValue, PointStruct
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import re
import json

# ==================== LLM 实体提取 ====================
_NER_PROMPT = """你是法律领域命名实体识别专家。请从以下文本中提取所有法律相关实体。

文本：
{text}

请严格按以下JSON格式输出：
[
  {{"name": "实体名称", "type": "实体类型"}},
  ...
]

实体类型包括：
- 法律名称（如：民法典、个人所得税法、劳动合同法）
- 条文编号（如：第一条、第28条）
- 法律主体（如：纳税人、用人单位、劳动者、行政机关）
- 法律概念（如：增值税、免税、起诉、仲裁）
- 机构组织（如：人民法院、税务局、仲裁委员会）
- 时间日期（如：2024年1月1日、30日内）
- 金额数字（如：5000元、3%、年薪）
- 其他（无法归入以上类别的法律相关实体）

只输出JSON数组，不要其他文字。"""


def _extract_entities_by_llm(content: str) -> List[Dict]:
    """用 LLM 从文本中提取法律领域实体"""
    try:
        from core.llm import call_llm
        prompt = _NER_PROMPT.format(text=content[:500])  # 截断避免超长
        result = call_llm(prompt, None)
        # 清理输出，提取JSON
        result = result.strip()
        
        # 去除 markdown 代码块
        if result.startswith("```"):
            lines = result.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            result = "\n".join(lines)
        result = result.strip()
        
        # 尝试提取 JSON 部分
        json_text = result
        if "[" in result:
            json_text = result[result.index("["):]
        if "]" in json_text:
            json_text = json_text[:json_text.rindex("]")+1]
        
        if json_text.startswith("["):
            entities = json.loads(json_text)
            # 验证格式
            valid = []
            for e in entities:
                if isinstance(e, dict) and "name" in e and "type" in e:
                    valid.append({"name": e["name"], "type": e["type"]})
            if valid:
                return valid
    except json.JSONDecodeError as e:
        print(f"[NER] JSON解析失败，回退到规则提取: {e}")
    except Exception as e:
        print(f"[NER] LLM实体提取失败，回退到规则提取: {e}")
    return []


def _extract_entities_by_rules(content: str) -> List[Dict]:
    """基于正则的规则实体提取（作为 LLM 的回退方案）"""
    entities = []

    # 法律名称模式
    law_patterns = [
        r'[\u4e00-\u9fa5]{2,}(?:法|条例|规定|办法|实施细则|司法解释)',
    ]
    for pattern in law_patterns:
        matches = re.findall(pattern, content)
        for m in matches:
            if len(m) >= 2:
                entities.append({"type": "法律名称", "name": m})

    # 条文编号模式
    article_pattern = r'第[\d一二三四五六七八九十百千]+条'
    for m in re.findall(article_pattern, content):
        entities.append({"type": "条文编号", "name": m})

    # 机构名称模式
    org_pattern = r'[\u4e00-\u9fa5]{2,}(?:人民法院|检察院|税务局|公安局|仲裁委员会|政府部门)'
    for m in re.findall(org_pattern, content):
        entities.append({"type": "机构组织", "name": m})

    # 常见法律主体
    subject_keywords = [
        "纳税人", "用人单位", "劳动者", "消费者", "经营者",
        "原告", "被告", "申请人", "被申请人", "行政机关",
        "公民", "法人", "合伙人", "监护人", "继承人",
    ]
    for kw in subject_keywords:
        if kw in content:
            entities.append({"type": "法律主体", "name": kw})

    # 常见法律概念（扩展原有硬编码列表）
    concept_keywords = [
        "法律", "条款", "规定", "条例", "司法解释",
        "增值税", "个人所得税", "企业所得税", "免税", "减税",
        "起诉", "上诉", "仲裁", "调解", "诉讼",
        "合同", "协议", "违约", "赔偿", "补偿",
        "行政处罚", "行政许可", "行政强制",
        "有期徒刑", "拘役", "罚金", "没收",
        "知识产权", "专利", "商标", "著作权",
        "房屋租赁", "买卖", "赠与", "继承",
    ]
    for kw in concept_keywords:
        if kw in content:
            entities.append({"type": "法律概念", "name": kw})

    return entities


class SemanticMemory:
    def __init__(self, config: MemoryConfig):
        # 1. 向量模型
        self.embedding_model = SentenceTransformer(config.embedding_model)

        # 2. Qdrant 向量库
        self.vector_store = QdrantClient(path=config.db_path + "/semantic")

        # 添加这一行: 确保collection存在
        self._ensure_collection()

        # 3. Neo4j 图数据库
        self.graph_db = GraphDatabase.driver(
            "bolt://localhost:7687",
            auth=("neo4j", "Xxyzpl520xxy")
        )

        # 4. 实体提取方式: "llm" 优先用LLM, 失败回退 "rules"
        self.entity_extraction_mode = "llm"

    def _ensure_collection(self):
        """确保Qdrant collection存在"""
        try:
            collections = self.vector_store.get_collections()
            collection_names = [c.name for c in collections.collections]

            if "semantic" not in collection_names:
                from qdrant_client.models import Distance, VectorParams
                self.vector_store.create_collection(
                    collection_name="semantic",
                    vectors_config=VectorParams(
                        size=self.embedding_model.get_sentence_embedding_dimension(),
                        distance=Distance.COSINE
                    )
                )
                print(f"✅ Semantic collection创建成功")
        except Exception as e:
            print(f"Warning: Failed to ensure semantic collection: {e}")
    def add(self, memory_item: MemoryItem) -> str:
        # 步骤1：生成向量
        vector = self.embedding_model.encode(memory_item.content)

        # 步骤2：存入 Qdrant - 使用PointStruct
        point = PointStruct(
            id=memory_item.id,
            vector=vector.tolist(),
            payload={"content": memory_item.content}
        )
        self.vector_store.upsert(
            collection_name="semantic",
            points=[point]
        )
        
        # 步骤3：提取实体和关系
        entities = self._extract_entities(memory_item.content)
        
        # 步骤4：存入 Neo4j
        self._save_to_graph(memory_item.id, memory_item.content, entities)
        
        return memory_item.id
    def _extract_entities(self, content: str) -> List[Dict]:
        """提取实体 - LLM优先，失败回退到正则规则

        策略：先尝试用 LLM 做精准的法律领域 NER，如果失败则用正则规则兜底。
        """
        # 优先使用 LLM 提取
        if self.entity_extraction_mode == "llm":
            entities = _extract_entities_by_llm(content)
            if entities:
                return entities
            # LLM 失败，回退到规则
            print("[NER] LLM提取无结果，回退到规则提取")

        # 回退：基于正则的规则提取
        return _extract_entities_by_rules(content)
    def _save_to_graph(self, item_id: str, content: str, entities: List[Dict]):
        """存入 Neo4j"""
        with self.graph_db.session() as session:
            # 创建记忆节点
            session.run("""
                CREATE (m:Memory {
                    id: $id,
                    content: $content,
                    timestamp: datetime()
                })
            """, id=item_id, content=content)
            
            # 创建实体节点并建立关系
            for entity in entities:
                session.run("""
                    MERGE (e:Entity {name: $name, type: $type})
                    WITH e
                    MATCH (m:Memory {id: $id})
                    CREATE (m)-[:RELATES_TO]->(e)
                """, name=entity["name"], type=entity["type"], id=item_id)
    def retrieve(self, query: str, limit: int = 5) -> List[Tuple[float, MemoryItem]]:
        """检索语义记忆

        Args:
            query: 查询文本
            limit: 返回数量限制

        Returns:
            带评分的记忆列表 [(score, MemoryItem), ...]
        """
        # 步骤1：向量检索
        query_vector = self.embedding_model.encode(query)
        vector_results = self.vector_store.query_points(
            collection_name="semantic",
            query=query_vector.tolist(),  # 直接传递向量列表
            limit=limit * 2
        ).points

        # 步骤1.5：提取查询实体（供评分函数使用）
        query_entities_raw = self._extract_entities(query)
        query_entity_names = [e["name"] for e in query_entities_raw]

        # 步骤2：图检索（查询相关实体）
        graph_results = self._graph_search(query)

        # 步骤3：合并结果并评分
        items = []
        all_ids = set()

        for hit in vector_results:
            score = self._calculate_semantic_score(hit, source="vector", query_entities=query_entity_names)
            item = self._load_from_qdrant(hit.id)
            if item:
                item.score = score
                items.append((score, item))
                all_ids.add(hit.id)

        # 补充图检索结果
        for item in graph_results:
            if item.id not in all_ids:
                score = self._calculate_semantic_score(item, source="graph", query_entities=query_entity_names)
                item.score = score
                items.append((score, item))

        # 步骤4：排序返回
        items.sort(key=lambda x: x[0], reverse=True)
        return items[:limit]

    def _graph_search(self, query: str) -> List[MemoryItem]:
        """从 Neo4j 图数据库搜索

        优化：支持模糊匹配实体名称（CONTAINS），而非精确匹配，
        同时将实体名称长度>=2的中文片段都尝试匹配。
        """
        results = []
        try:
            # 提取查询中的实体
            entities = self._extract_entities(query)

            # 同时从查询文本中提取中文片段作为补充搜索词
            query_fragments = re.findall(r'[\u4e00-\u9fa5]{2,}', query)

            # 合并去重：优先用提取到的实体名，再补充查询片段
            search_names = list({e["name"] for e in entities})
            for frag in query_fragments:
                if frag not in search_names:
                    search_names.append(frag)

            if not search_names:
                return results

            seen_ids = set()
            with self.graph_db.session() as session:
                for name in search_names:
                    # 使用 CONTAINS 模糊匹配，提高召回率
                    records = session.run("""
                        MATCH (m:Memory)-[:RELATES_TO]->(e:Entity)
                        WHERE e.name CONTAINS $name
                        RETURN m.id as id, m.content as content
                        LIMIT 5
                    """, name=name)

                    for record in records:
                        if record["id"] not in seen_ids:
                            seen_ids.add(record["id"])
                            item = MemoryItem(
                                id=record["id"],
                                content=record["content"],
                                memory_type="semantic"
                            )
                            results.append(item)
        except Exception as e:
            print(f"[GraphSearch] 图检索异常: {e}")
        return results

    def _load_from_qdrant(self, memory_id: str) -> MemoryItem:
        """从Qdrant加载记忆

        Args:
            memory_id: 记忆ID

        Returns:
            记忆项,不存在则返回None
        """
        try:
            # 使用query_points方法精确查询,用ID作为query参数
            results = self.vector_store.query_points(
                collection_name="semantic",
                query=memory_id,  # 直接使用ID作为query
                limit=1
            ).points

            if results:
                point = results[0]
                payload = point.payload
                return MemoryItem(
                    id=memory_id,
                    content=payload.get("content", ""),
                    memory_type="semantic",
                    importance=payload.get("importance", 0.5)
                )
        except Exception as e:
            print(f"从Qdrant加载记忆失败: {e}")

        return None

    def _calculate_graph_distance(self, entity_name: str) -> float:
        """计算给定实体在图中的关联度

        通过统计该实体的直接关系数量来衡量其在图中的"中心度"。
        关系越多 → 与其他记忆的关联越紧密 → 图关联度越高。

        Args:
            entity_name: 实体名称

        Returns:
            0.0~1.0 的图关联度分数
        """
        try:
            with self.graph_db.session() as session:
                # 统计该实体节点的关系总数（入度+出度）
                result = session.run("""
                    MATCH (e:Entity {name: $name})-[r]-()
                    RETURN count(r) AS rel_count
                """, name=entity_name)
                record = result.single()
                if record and record["rel_count"] > 0:
                    # 用对数缩放，避免关系数过多的实体分数过高
                    # 1条关系→0.5, 3条→0.75, 10条→0.92, 30条→1.0
                    import math
                    rel_count = record["rel_count"]
                    graph_score = min(1.0, 0.5 + 0.5 * math.log2(max(1, rel_count)) / math.log2(30))
                    return graph_score
        except Exception:
            pass
        return 0.3  # 默认值（略低于0.5，表示关联度未知）

    def _calculate_semantic_score(self, item, source: str, query_entities: List[str] = None) -> float:
        """语义记忆评分公式（优化版）

        评分 = (向量相似度 × 0.7 + 图关联度 × 0.3) × 重要性权重

        优化点：
        - 图关联度不再固定为0.5，而是通过实体在图中的关系密度真实计算
        - 支持传入查询实体列表，用于计算更精准的关联度
        """
        if source == "vector":
            vector_score = item.score
            importance = item.payload.get("importance", 0.5)
            # 对于向量检索结果，尝试从 payload 获取关联实体来计算图关联度
            graph_score = 0.3  # 默认较低，因为没有直接的图关联
            if query_entities:
                # 取查询实体中图关联度最高的作为代表
                best_gs = 0.3
                for ent in query_entities:
                    gs = self._calculate_graph_distance(ent)
                    if gs > best_gs:
                        best_gs = gs
                graph_score = best_gs
        else:  # source == "graph"
            vector_score = 0.5  # 图检索结果没有向量相似度，给默认值
            importance = item.importance if hasattr(item, 'importance') else 0.5
            # 对于图检索结果，根据查询实体计算关联度
            graph_score = 0.5
            if query_entities:
                best_gs = 0.5
                for ent in query_entities:
                    gs = self._calculate_graph_distance(ent)
                    if gs > best_gs:
                        best_gs = gs
                graph_score = best_gs

        importance_weight = 0.5 + importance * 0.5

        final_score = (vector_score * 0.7 + graph_score * 0.3) * importance_weight

        return final_score
    def update(self, memory_id: str, content: Optional[str] = None, importance: Optional[float] = None) -> bool:
        """更新语义记忆

        Args:
            memory_id: 记忆ID
            content: 新内容(可选)
            importance: 新重要性(可选)

        Returns:
            是否成功更新
        """
        # 步骤1: 参数验证
        if content is None and importance is None:
            return False

        try:
            # 步骤2: 如果更新了content,需要重新处理
            if content is not None:
                # 步骤2.1: 重新生成向量并更新Qdrant
                new_vector = self.embedding_model.encode(content)

                # 删除旧记录
                self.vector_store.delete(
                    collection_name="semantic",
                    points_selector=[memory_id]
                )

                # 插入新记录
                current_importance = importance if importance is not None else self._get_importance_from_qdrant(memory_id)

                self.vector_store.upsert(
                    collection_name="semantic",
                    points=[{
                        "id": memory_id,
                        "vector": new_vector.tolist(),
                        "payload": {
                            "content": content,
                            "importance": current_importance
                        }
                    }]
                )

                # 步骤2.2: 更新Neo4j - 先删除旧关系
                with self.graph_db.session() as session:
                    # 删除记忆节点的所有关系
                    session.run("""
                        MATCH (m:Memory {id: $id})-[r:RELATES_TO]->(e:Entity)
                        DELETE r
                    """, id=memory_id)

                    # 更新记忆节点的content
                    session.run("""
                        MATCH (m:Memory {id: $id})
                        SET m.content = $content
                    """, id=memory_id, content=content)

                    # 重新提取实体
                    entities = self._extract_entities(content)

                    # 创建新的关系
                    for entity in entities:
                        session.run("""
                            MERGE (e:Entity {name: $name, type: $type})
                            WITH e
                            MATCH (m:Memory {id: $id})
                            CREATE (m)-[:RELATES_TO]->(e)
                        """, name=entity["name"], type=entity["type"], id=memory_id)

            # 步骤3: 如果只更新importance,使用payload update
            elif importance is not None:
                self.vector_store.set_payload(
                    collection_name="semantic",
                    payload={"importance": importance},
                    points=[memory_id]
                )

            return True

        except Exception as e:
            print(f"更新语义记忆失败: {e}")
            return False

    def remove(self, memory_ids: List[str]) -> int:
        """删除语义记忆(从Qdrant和Neo4j删除)

        Args:
            memory_ids: 记忆ID列表

        Returns:
            成功删除的数量
        """
        if not memory_ids:
            return 0

        try:
            # 步骤1: 从Qdrant删除
            self.vector_store.delete(
                collection_name="semantic",
                points_selector=memory_ids
            )

            # 步骤2: 从Neo4j删除(使用DETACH DELETE删除节点及其关系)
            with self.graph_db.session() as session:
                for memory_id in memory_ids:
                    session.run(
                        "MATCH (m:Memory {id: $id}) DETACH DELETE m",
                        id=memory_id
                    )

            return len(memory_ids)

        except Exception as e:
            print(f"删除语义记忆失败: {e}")
            return 0

    def _get_importance_from_qdrant(self, memory_id: str) -> float:
        """从Qdrant获取importance

        Args:
            memory_id: 记忆ID

        Returns:
            importance值
        """
        try:
            # 使用ID作为query精确查询
            results = self.vector_store.query_points(
                collection_name="semantic",
                query=memory_id,  # 直接使用ID作为query
                limit=1
            ).points
            if results:
                return results[0].payload.get("importance", 0.5)
        except Exception:
            pass

        return 0.5  # 默认值
