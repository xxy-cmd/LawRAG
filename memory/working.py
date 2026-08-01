from .config import MemoryConfig
from .item import MemoryItem
from typing import List, Tuple
from datetime import datetime, timedelta
from typing import Optional

class WorkingMemory:
    def __init__(self, config: MemoryConfig):
        self.max_capacity = config.working_capacity
        self.max_age_minutes = config.working_ttl
        self.memories = []
    
    def add(self, memory_item: MemoryItem) -> str:
        """添加工作记忆"""
        #1.步骤一：检查容量
        if len(self.memories)>=self.max_capacity:
            self._remove_lowest_priority()
        # 步骤2：TTL检查，清理过期记忆
        self._expire_old_memories()
        #3:添加新的记忆
        self.memories.append(memory_item)
        return memory_item.id

    
    def retrieve(self, query: str, limit: int = 5) -> List[Tuple[float, MemoryItem]]:
        """检索工作记忆

        Args:
            query: 查询文本
            limit: 返回数量限制

        Returns:
            带评分的记忆列表 [(score, MemoryItem), ...]
        """
        # 步骤1：先过期清理
        self._expire_old_memories()
        # 步骤2：计算每条记忆的评分
        # 评分公式：(相似度 × 时间衰减) × (0.8 + 重要性×0.4)
        scored = []
        for item in self.memories:
            score = self._calculate_score(item, query)
            item.score = score  # 设置score字段
            scored.append((score, item))

        # 步骤3：排序返回top-k
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:limit]



    
    def _expire_old_memories(self):
        """过期清理"""
        now = datetime.now()
        cutoff = now - timedelta(minutes=self.max_age_minutes)
        self.memories = [
            m for m in self.memories
            if m.timestamp > cutoff
        ]

    def _calculate_score(self, item: MemoryItem, query: str) -> float:
        """WorkingMemory 评分公式"""
        
        # 时间衰减因子（越老分数越低）
        age_minutes = (datetime.now() - item.timestamp).total_seconds() / 60
        time_decay = max(0.1, 1.0 - age_minutes / self.max_age_minutes)
        
        # 关键词匹配度（简单实现）
        query_words = set(query.lower().split())
        content_words = set(item.content.lower().split())
        similarity = len(query_words & content_words) / max(len(query_words), 1)
        
        # 重要性权重：0.8 + importance × 0.4
        importance_weight = 0.8 + item.importance * 0.4
        
        # 最终评分
        score = (similarity * time_decay) * importance_weight
        
        return score

    def _remove_lowest_priority(self):
        """删除最低优先级的记忆"""
        if not self.memories:
            return
        # 按重要性排序，删除最低的
        self.memories.sort(key=lambda x: x.importance)
        self.memories.pop(0)

    def update(self, memory_id: str, content: Optional[str] = None, importance: Optional[float] = None) -> bool:
        """更新工作记忆

        Args:
            memory_id: 记忆ID
            content: 新内容(可选)
            importance: 新重要性(可选)

        Returns:
            是否成功更新
        """
        # 参数验证
        if content is None and importance is None:
            return False  # 没有需要更新的内容

        # 查找目标记忆项
        for item in self.memories:
            if item.id == memory_id:
                # 更新内容
                if content is not None:
                    item.content = content

                # 更新重要性
                if importance is not None:
                    item.importance = importance

                return True  # 更新成功

        return False  # 未找到对应ID

    def remove(self, memory_ids: List[str]) -> int:
        """删除工作记忆

        Args:
            memory_ids: 记忆ID列表

        Returns:
            成功删除的数量
        """
        if not memory_ids:
            return 0

        original_len = len(self.memories)
        self.memories = [m for m in self.memories if m.id not in memory_ids]
        return original_len - len(self.memories)


