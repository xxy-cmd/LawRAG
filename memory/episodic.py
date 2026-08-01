from .config import MemoryConfig
from .item import MemoryItem
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from typing import List, Tuple, Optional
from datetime import datetime
import sqlite3
import json

class EpisodicMemory:
    def __init__(self, config: MemoryConfig):
        # 1. 初始化向量化模型
        self.embedding_model = SentenceTransformer(config.embedding_model)
        
        # 2. 初始化 Qdrant 向量数据库
        self.vector_store = QdrantClient(path=config.db_path + "/episodic")
        # 创建 collection（如果不存在）
        self._ensure_collection()
        
        # 3. 初始化 SQLite
        self.db_path = f"{config.db_path}/episodic.db"
        self._init_sqlite()

    def _ensure_collection(self):
        """确保 Qdrant collection 存在"""
        try:
            collections = self.vector_store.get_collections()
            collection_names = [c.name for c in collections.collections]
            if "episodic" not in collection_names:
                from qdrant_client.models import Distance, VectorParams
                self.vector_store.create_collection(
                    collection_name="episodic",
                    vectors_config=VectorParams(
                        size=self.embedding_model.get_sentence_embedding_dimension(),
                        distance=Distance.COSINE
                    )
                )
        except Exception:
            pass

    def _init_sqlite(self):
        """创建 SQLite 表"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                memory_type TEXT DEFAULT 'episodic',
                importance REAL DEFAULT 0.5,
                timestamp TEXT NOT NULL,
                session_id TEXT,
                metadata TEXT,
                vector_id TEXT
            )
        """)
        conn.commit()
        conn.close()

    def add(self, memory_item: MemoryItem) -> str:
        # 步骤1：生成向量嵌入
        vector = self.embedding_model.encode(memory_item.content)

        # 步骤2：存入 Qdrant - 使用PointStruct
        point = PointStruct(
            id=memory_item.id,
            vector=vector.tolist(),
            payload={
                "content": memory_item.content,
                "importance": memory_item.importance,
                "timestamp": memory_item.timestamp.isoformat()
            }
        )
        self.vector_store.upsert(
            collection_name="episodic",
            points=[point]
        )
        
        # 步骤3：存入 SQLite
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO episodes (id, content, memory_type, importance, timestamp, session_id, metadata, vector_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            memory_item.id,
            memory_item.content,
            memory_item.memory_type,
            memory_item.importance,
            memory_item.timestamp.isoformat(),
            memory_item.session_id,
            json.dumps(memory_item.metadata),
            memory_item.id
        ))
        conn.commit()
        conn.close()
        
        return memory_item.id
    def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[Tuple[float, MemoryItem]]:
        """检索情景记忆

        Args:
            query: 查询文本
            limit: 返回数量限制

        Returns:
            带评分的记忆列表 [(score, MemoryItem), ...]
        """
        # 步骤1：查询向量
        query_vector = self.embedding_model.encode(query)

        # 步骤2：向量搜索
        results = self.vector_store.query_points(
            collection_name="episodic",
            query=query_vector.tolist(),  # 直接传递向量列表
            limit=limit * 2  # 多取一些，后续排序
        ).points

        # 步骤3：从 SQLite 获取完整信息，并计算评分
        items = []
        for hit in results:
            score = self._calculate_episode_score(hit)
            item = self._load_from_sqlite(hit.id)
            if item:
                item.score = score
                items.append((score, item))

        # 步骤4：评分排序
        items.sort(key=lambda x: x[0], reverse=True)
        return items[:limit]

    def _load_from_sqlite(self, memory_id: str) -> MemoryItem:
        """从 SQLite 加载记忆"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM episodes WHERE id = ?", (memory_id,))
            row = cursor.fetchone()
            conn.close()
            
            if row:
                return MemoryItem(
                    id=row[0],
                    content=row[1],
                    memory_type=row[2],
                    importance=row[3],
                    timestamp=datetime.fromisoformat(row[4]),
                    session_id=row[5],
                    metadata=json.loads(row[6]) if row[6] else {}
                )
        except Exception:
            pass
        return None

    def _calculate_episode_score(self, hit) -> float:
        """情景记忆评分公式
        
        评分 = (向量相似度 × 0.8 + 时间近因性 × 0.2) × 重要性权重
        """
        # 向量相似度（Qdrant 返回的 score 已经是余弦相似度）
        vector_score = hit.score
        
        # 时间近因性（越新越好）
        timestamp = datetime.fromisoformat(hit.payload["timestamp"])
        days_old = (datetime.now() - timestamp).days
        recency = max(0.1, 1.0 - days_old / 365)  # 一年后接近0
        
        # 重要性权重
        importance = hit.payload.get("importance", 0.5)
        importance_weight = 0.5 + importance * 0.5  # 0.5~1.0
        
        # 最终评分
        final_score = (vector_score * 0.8 + recency * 0.2) * importance_weight
        
        return final_score
    
    def update(self, memory_id: str, content: Optional[str] = None, importance: Optional[float] = None) -> bool:
        """更新情景记忆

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
            # 步骤2: 先更新SQLite(元数据)
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # 构建更新SQL
            update_fields = []
            update_values = []

            if content is not None:
                update_fields.append("content = ?")
                update_values.append(content)

            if importance is not None:
                update_fields.append("importance = ?")
                update_values.append(importance)

            update_values.append(memory_id)

            sql = f"UPDATE episodes SET {', '.join(update_fields)} WHERE id = ?"
            cursor.execute(sql, update_values)
            conn.commit()

            # 检查是否更新了记录
            if cursor.rowcount == 0:
                conn.close()
                return False  # 记录不存在

            conn.close()

            # 步骤3: 更新Qdrant
            if content is not None:
                # 内容改变,需要重新生成向量
                new_vector = self.embedding_model.encode(content)

                # 更新Qdrant:删除旧记录,插入新记录
                self.vector_store.delete(
                    collection_name="episodic",
                    points_selector=[memory_id]
                )

                self.vector_store.upsert(
                    collection_name="episodic",
                    points=[{
                        "id": memory_id,
                        "vector": new_vector.tolist(),
                        "payload": {
                            "content": content,
                            "importance": importance if importance is not None else self._get_importance_from_sqlite(memory_id),
                            "timestamp": datetime.now().isoformat()
                        }
                    }]
                )
            else:
                # 只更新importance,使用payload update
                self.vector_store.set_payload(
                    collection_name="episodic",
                    payload={"importance": importance},
                    points=[memory_id]
                )

            return True

        except Exception as e:
            print(f"更新情景记忆失败: {e}")
            return False

    def remove(self, memory_ids: List[str]) -> int:
        """删除情景记忆(从Qdrant和SQLite删除)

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
                collection_name="episodic",
                points_selector=memory_ids
            )

            # 步骤2: 从SQLite删除
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # 构建IN子句的占位符
            placeholders = ','.join(['?'] * len(memory_ids))
            cursor.execute(
                f"DELETE FROM episodes WHERE id IN ({placeholders})",
                memory_ids
            )

            deleted_count = cursor.rowcount
            conn.commit()
            conn.close()

            return deleted_count

        except Exception as e:
            print(f"删除情景记忆失败: {e}")
            return 0

    def _get_importance_from_sqlite(self, memory_id: str) -> float:
        """从SQLite获取importance
        
        Args:
            memory_id: 记忆ID
            
        Returns:
            importance值
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT importance FROM episodes WHERE id = ?", (memory_id,))
            row = cursor.fetchone()
            conn.close()
            
            if row:
                return row[0]
        except Exception:
            pass
        
        return 0.5  # 默认值
