from .config import MemoryConfig
from .item import MemoryItem
from .content_filter import content_filter
from typing import Optional, List, Dict, Tuple
from datetime import datetime, timedelta
import os
from .working import WorkingMemory
from .episodic import EpisodicMemory
from .semantic import SemanticMemory
import json
class MemoryManager:
    def __init__(
        self,
        config:Optional[MemoryConfig]=None,
        user_id: str = "default"
    ):
        self.config=config or MemoryConfig()
        self.user_id = user_id
        
        
        self.working_memory=WorkingMemory(config)
        self.episodic_memory=EpisodicMemory(config)
        self.semantic_memory=SemanticMemory(config)
        #添加的
        self.stores={
            "working":self.working_memory,
            "episodic":self.episodic_memory,
            "semantic":self.semantic_memory
        }
        # 确保存储目录存在
        os.makedirs(self.config.db_path, exist_ok=True)
    
    
    def add_memory(
            self,
            content:str, 
            memory_type:str="working", 
            importance:float=0.5,
            metadata:Optional[Dict]=None,
            session_id:Optional[str]=None,
            auto_classify:bool=False,
            skip_filter:bool=False
        ) -> Tuple[str, str]:
        """添加记忆到对应类型（方案A：过滤法律原文）
         
        Args:
            content: 记忆内容
            memory_type: 记忆类型
            importance: 重要性 (0.0-1.0)
            metadata: 额外元数据
            session_id: 会话ID
            auto_classify: 是否自动分类
            skip_filter: 是否跳过过滤器（用于测试或明确需要存储法律原文的情况）
            
        Returns:
            (记忆ID, 原因说明) - 如果被过滤则返回 ("FILTERED", 原因说明)
         
        """
        if auto_classify:
            memory_type=self._auto_classify(content)
        
        # ========== 方案A：语义记忆过滤法律原文 ==========
        if not skip_filter and memory_type == "semantic":
            should_store, reason = content_filter.should_store_in_memory(content, memory_type)
            if not should_store:
                print(f"[MemoryFilter] 已过滤法律原文: {reason}")
                return ("FILTERED", reason)
            
            # 记录过滤分析结果到 metadata
            filter_result = content_filter.filter(content)
            metadata = metadata or {}
            metadata["filter_analysis"] = {
                "is_legal_content": filter_result.is_legal_content,
                "is_experience": filter_result.is_experience,
                "confidence": filter_result.confidence,
                "reasons": filter_result.reasons
            }
        
        # 创建记忆项
        memory_item=MemoryItem(
            content=content,
            memory_type=memory_type,
            importance=importance,
            metadata=metadata or {},
            session_id=session_id
        )
        
        # 根据类型调用具体的存储类
        store=self.stores.get(memory_type)
        if not store:
            raise ValueError(f"不支持的记忆类型{memory_type}")
        
        memory_id = store.add(memory_item)
        return (memory_id, "added")
    
    def retrieve_memories(
        self,
        query: str,
        limit: int = 5,
        memory_types: Optional[List[str]] = None,
        min_importance: float = 0.5
    ) -> List[MemoryItem]:

        """检索记忆
        Args:
            query: 查询文本
            limit: 返回数量限制
            memory_types: 搜索的记忆类型列表
            min_importance: 最小重要性

        Returns:
            记忆列表(已按评分排序)

        """
        if memory_types is None:
            memory_types = list(self.stores.keys())

        # 收集所有带评分的结果
        scored_results = []

        for memory_type in memory_types:
            # 根据类型调用具体的存储类
            store = self.stores.get(memory_type)
            if not store:
                continue

            try:
                # 从存储类检索(返回带评分的结果)
                items = store.retrieve(query, limit * 2)  # 多取一些用于过滤

                # 过滤低重要性记忆
                filtered_items = [
                    (score, item) for score, item in items
                    if item.importance >= min_importance
                ]

                scored_results.extend(filtered_items)
            except Exception as e:
                # 记录错误但不中断其他类型的检索
                print(f"检索{memory_type}记忆时出错: {e}")
                continue

        # 按评分排序(降序)
        scored_results.sort(key=lambda x: x[0], reverse=True)

        # 返回Top-K记忆项(不含评分)
        return [item for score, item in scored_results[:limit]]        

           

    def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        importance: Optional[float] = None
    ) -> bool:
        """更新记忆
        
        Args:
            memory_id: 记忆ID
            content: 新内容(可选)
            importance: 新重要性(可选)
            
        Returns:
            是否成功更新
            
        Raises:
            ValueError: 参数无效
        """
        if not memory_id:
            raise ValueError("memory_id不能为空")
        
        if content is None and importance is None:
            raise ValueError("至少需要提供content或importance中的一个参数")
        
        # 尝试在所有存储类中更新
        for memory_type, store in self.stores.items():
            try:
                success = store.update(memory_id, content, importance)
                if success:
                    return True
            except Exception as e:
                # 继续尝试下一个存储类
                continue
        
        return False
    
    def remove_memories(self, memory_ids: List[str]) -> int:
        """
        删除记忆
        
        Args:
            memory_ids: 记忆ID列表
            
        Returns:
            删除数量
        """
        if not memory_ids:
            return 0
        total_removed = 0
        for store in self.stores.values():
            try:
                removed = store.remove(memory_ids)
                total_removed += removed
            except Exception as e:
                print(f"删除记忆时出错: {e}")
                continue
        
        return total_removed
    
    def clear_all(self, memory_type: Optional[str] = None):
        """
        清空记忆

        Args:
            memory_type: 指定类型，None表示清空所有
        """
        if memory_type:
            store = self.stores.get(memory_type)
            if store:
                if hasattr(store, 'clear'):
                    store.clear()
                else:
                    print(f"{memory_type}存储类不支持clear方法")
        else:
            for store in self.stores.values():
                if hasattr(store, 'clear'):
                    store.clear()
                else:
                    print(f"{store}不支持clear方法")
    # ==================== 高级操作 ====================
    
    def forget_memories(
        self,
        strategy: str = "importance_based",
        threshold: float = 0.1,
        max_age_days: int = 30,
        memory_type: Optional[str] = None
    ) -> int:
        """
        遗忘记忆

        Args:
            strategy: 策略 (importance_based / time_based / capacity_based)
            threshold: 阈值
            max_age_days: 最大天数
            memory_type: 指定类型

        Returns:
            遗忘数量
        """
        if memory_type:
            stores = {memory_type: self.stores.get(memory_type)}
        else:
            stores = self.stores

        total_forgotten = 0

        for mtype, store in stores.items():
            if not store:
                continue

            try:
                if strategy == "importance_based":
                    # 基于重要性遗忘
                    forgotten = self._forget_by_importance(store, threshold)
                elif strategy == "time_based":
                    # 基于时间遗忘
                    forgotten = self._forget_by_time(store, max_age_days)
                elif strategy == "capacity_based":
                    # 基于容量遗忘
                    capacity = self.config.working_capacity if mtype == "working" else \
                                self.config.episodic_capacity if mtype == "episodic" else \
                                self.config.semantic_capacity
                    forgotten = self._forget_by_capacity(store, capacity)
                else:
                    print(f"未知的遗忘策略: {strategy}")
                    continue

                total_forgotten += forgotten
            except Exception as e:
                print(f"执行{strategy}策略遗忘{mtype}记忆时出错: {e}")
                continue

        return total_forgotten
        
        
    def consolidate_memories(
        self,
        from_type: str = "working",
        to_type: str = "episodic",
        importance_threshold: float = 0.7
    ) -> int:
        """
        整合记忆：将短期记忆转为长期记忆

        Args:
            from_type: 源类型
            to_type: 目标类型
            importance_threshold: 重要性阈值

        Returns:
            整合数量
        """
        # 防止同类型整合
        if from_type == to_type:
            return 0

        source_store = self.stores.get(from_type)
        target_store = self.stores.get(to_type)

        if not source_store or not target_store:
            raise ValueError(f"不支持的类型: {from_type} 或 {to_type}")

        consolidated = 0

        try:
            # 获取源类型的所有记忆
            if hasattr(source_store, 'get_all'):
                all_items = source_store.get_all()
            else:
                # 如果没有get_all方法,通过检索获取
                all_items = [item for score, item in source_store.retrieve("", limit=10000)]

            # 先复制列表,避免遍历时修改
            source_items = list(all_items)

            # 筛选高重要性记忆
            high_importance_ids = []

            for item in source_items:
                if item.importance >= importance_threshold:
                    # 创建新记忆项
                    new_item = MemoryItem(
                        content=item.content,
                        memory_type=to_type,
                        importance=item.importance,
                        metadata={**item.metadata, "consolidated_from": from_type},
                        session_id=item.session_id
                    )
                    target_store.add(new_item)
                    high_importance_ids.append(item.id)
                    consolidated += 1

            # 从源存储删除已整合的记忆
            if high_importance_ids:
                source_store.remove(high_importance_ids)

        except Exception as e:
            print(f"整合记忆时出错: {e}")
            raise

        return consolidated
    
    # ==================== 查询操作 ====================
    
    def get_summary(self, memory_type: Optional[str] = None) -> str:
        """获取记忆摘要
        
        Args:
            memory_type: 指定类型,None表示全部
            
        Returns:
            摘要字符串
        """
        if memory_type:
            store = self.stores.get(memory_type)
            if not store:
                return f"{memory_type}: 不支持"
            
            count = self._get_store_count(store)
            type_labels = {
                "working": "工作记忆",
                "episodic": "情景记忆",
                "semantic": "语义记忆"
            }
            label = type_labels.get(memory_type, memory_type)
            return f"{label}: {count} 条"
        
        # 返回所有类型的摘要
        lines = []
        type_labels = {
            "working": "工作记忆",
            "episodic": "情景记忆",
            "semantic": "语义记忆"
        }
        
        for mtype, store in self.stores.items():
            count = self._get_store_count(store)
            label = type_labels.get(mtype, mtype)
            lines.append(f"{label}: {count} 条")
        
        return "\n".join(lines)
    
    
    def get_stats(self) -> Dict[str, int]:
        """获取统计信息
        
        Returns:
            各类型记忆的数量统计
        """
        stats = {}
        type_labels = {
            "working": "工作记忆",
            "episodic": "情景记忆",
            "semantic": "语义记忆"
        }
        
        for mtype, store in self.stores.items():
            count = self._get_store_count(store)
            label = type_labels.get(mtype, mtype)
            stats[label] = count
        
        return stats
    
    
    def get_memory_by_id(self, memory_id: str) -> Optional[MemoryItem]:
        """根据ID获取记忆
        
        Args:
            memory_id: 记忆ID
            
        Returns:
            记忆项,不存在则返回None
        """
        # 在所有存储类中查找
        for store in self.stores.values():
            try:
                # 需要各存储类实现get_by_id()方法
                if hasattr(store, 'get_by_id'):
                    item = store.get_by_id(memory_id)
                    if item:
                        return item
            except Exception:
                continue
        
        return None
    
    
    # ==================== 持久化 ====================
    
    def save_to_file(self, filepath: str):
        """保存到文件(仅保存工作记忆)
        
        Args:
            filepath: 文件路径
            
        Note:
            情景记忆和语义记忆已持久化到数据库,此方法主要用于备份工作记忆
        """
        import json
        
        # 只保存工作记忆
        if hasattr(self.working_memory, 'get_all'):
            working_items = self.working_memory.get_all()
        else:
            working_items = [item for score, item in self.working_memory.retrieve("", limit=10000)]
        
        data = {
            "working": [item.to_dict() for item in working_items]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    
    def load_from_file(self, filepath: str):
        """从文件加载(仅加载工作记忆)
        
        Args:
            filepath: 文件路径
            
        Note:
            此方法主要用于恢复工作记忆备份
        """
        import json
        
        if not os.path.exists(filepath):
            print(f"文件不存在: {filepath}")
            return
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 加载工作记忆
        working_items_data = data.get("working", [])
        for item_data in working_items_data:
            item = MemoryItem.from_dict(item_data)
            self.working_memory.add(item)
    
    
    # ==================== 内部方法 ====================
    
    def _auto_classify(self, content: str) -> str:
        """自动分类记忆
        
        Args:
            content: 记忆内容
            
        Returns:
            记忆类型
        """
        content_lower = content.lower()
        
        # 关键词匹配规则
        if any(kw in content_lower for kw in ["用户问", "回答", "对话", "聊天"]):
            return "episodic"
        elif any(kw in content_lower for kw in ["法律", "条款", "规定", "知识", "规则"]):
            return "semantic"
        elif any(kw in content_lower for kw in ["文件", "图片", "上传", "附件"]):
            # 如果实现了PerceptualMemory,可以返回"perceptual"
            return "working"  # 暂时作为工作记忆处理
        
        return "working"
    
    
    def _is_relevant(self, query: str, content: str) -> bool:
        """判断是否相关(简单实现,仅用于备选方案)
        
        Args:
            query: 查询文本
            content: 记忆内容
            
        Returns:
            是否相关
        """
        query_words = set(query.lower().split())
        content_words = set(content.lower().split())
        return bool(query_words & content_words)
    
    
    def _calculate_score(self, item: MemoryItem, query: str) -> float:
        """计算相关性得分(简单实现,仅用于备选方案)
        
        Args:
            item: 记忆项
            query: 查询文本
            
        Returns:
            评分(0.0-1.0)
        """
        # 基础得分
        base_score = item.importance
        
        # 关键词匹配得分
        query_words = set(query.lower().split())
        content_words = set(item.content.lower().split())
        match_ratio = len(query_words & content_words) / max(len(query_words), 1)
        
        # 时间衰减
        age_hours = (datetime.now() - item.timestamp).total_seconds() / 3600
        time_factor = max(0.5, 1.0 - age_hours / 1000)
        
        return base_score * (0.5 + match_ratio * 0.5) * time_factor
    
    
    def _get_store_count(self, store) -> int:
        """获取存储中的记忆数量
        
        Args:
            store: 存储对象
            
        Returns:
            记忆数量
        """
        try:
            if hasattr(store, 'count'):
                return store.count()
            elif hasattr(store, 'get_all'):
                return len(store.get_all())
            else:
                # 通过检索获取
                results = store.retrieve("", limit=10000)
                return len(results)
        except Exception as e:
            print(f"获取存储数量时出错: {e}")
            return 0
    
    
    # ==================== 遗忘策略辅助方法 ====================
    
    def _forget_by_importance(self, store, threshold: float) -> int:
        """基于重要性遗忘
        
        Args:
            store: 存储对象
            threshold: 重要性阈值,低于此值的记忆会被遗忘
            
        Returns:
            遗忘数量
        """
        if hasattr(store, 'get_all'):
            all_items = store.get_all()
        else:
            all_items = [item for score, item in store.retrieve("", limit=10000)]
        
        # 找出低重要性记忆
        low_importance_ids = [
            item.id for item in all_items
            if item.importance < threshold
        ]
        
        if low_importance_ids:
            return store.remove(low_importance_ids)
        
        return 0
    
    
    def _forget_by_time(self, store, max_age_days: int) -> int:
        """基于时间遗忘
        
        Args:
            store: 存储对象
            max_age_days: 最大天数,超过此天数的记忆会被遗忘
            
        Returns:
            遗忘数量
        """
        if hasattr(store, 'get_all'):
            all_items = store.get_all()
        else:
            all_items = [item for score, item in store.retrieve("", limit=10000)]
        
        cutoff = datetime.now() - timedelta(days=max_age_days)
        
        # 找出过期记忆
        expired_ids = [
            item.id for item in all_items
            if item.timestamp < cutoff
        ]
        
        if expired_ids:
            return store.remove(expired_ids)
        
        return 0
    
    
    def _forget_by_capacity(self, store, capacity: int) -> int:
        """基于容量遗忘(保留高重要性)
        
        Args:
            store: 存储对象
            capacity: 目标容量
            
        Returns:
            遗忘数量
        """
        if hasattr(store, 'get_all'):
            all_items = store.get_all()
        else:
            all_items = [item for score, item in store.retrieve("", limit=10000)]
        
        current_count = len(all_items)
        if current_count <= capacity:
            return 0
        
        # 按重要性排序,删除最低的
        all_items.sort(key=lambda x: x.importance)
        to_remove = all_items[:current_count - capacity]
        to_remove_ids = [item.id for item in to_remove]
        
        if to_remove_ids:
            return store.remove(to_remove_ids)
        
        return 0