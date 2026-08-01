# memory/tool.py

from typing import List, Dict, Optional, Union
from datetime import datetime
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from .config import MemoryConfig
from .memorymanager import MemoryManager
from .item import MemoryItem


# ==================== Tool 输入模型 ====================

class AddMemoryInput(BaseModel):
    """添加记忆的输入参数"""
    content: str = Field(description="记忆内容")
    memory_type: str = Field(
        default="working",
        description="记忆类型: working / episodic / semantic / perceptual"
    )
    importance: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="重要性分数 (0.0-1.0)"
    )
    metadata: Optional[Dict] = Field(
        default=None,
        description="额外元数据"
    )


class SearchMemoryInput(BaseModel):
    """搜索记忆的输入参数"""
    query: str = Field(description="查询文本")
    limit: int = Field(default=5, ge=1, le=20, description="返回数量")
    memory_type: Optional[str] = Field(
        default=None,
        description="指定记忆类型"
    )
    memory_types: Optional[List[str]] = Field(
        default=None,
        description="多个记忆类型列表"
    )
    min_importance: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="最小重要性"
    )


class ForgetMemoryInput(BaseModel):
    """遗忘记忆的输入参数"""
    strategy: str = Field(
        default="importance_based",
        description="策略: importance_based / time_based / capacity_based"
    )
    threshold: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="阈值"
    )
    max_age_days: int = Field(
        default=30,
        ge=1,
        description="最大天数"
    )
    memory_type: Optional[str] = Field(
        default=None,
        description="指定记忆类型"
    )


class ConsolidateMemoryInput(BaseModel):
    """整合记忆的输入参数"""
    from_type: str = Field(
        default="working",
        description="源记忆类型"
    )
    to_type: str = Field(
        default="episodic",
        description="目标记忆类型"
    )
    importance_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="重要性阈值"
    )


class UpdateMemoryInput(BaseModel):
    """更新记忆的输入参数"""
    memory_id: str = Field(description="记忆ID")
    content: Optional[str] = Field(default=None, description="新内容")
    importance: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="新重要性"
    )


class RemoveMemoryInput(BaseModel):
    """删除记忆的输入参数"""
    memory_ids: List[str] = Field(description="记忆ID列表")


# ==================== MemoryTool 实现 ====================

class MemoryTool(BaseTool):
    """
    记忆工具 - LangChain Tool 实现
    
    为 Agent 提供统一的记忆操作接口
    
    支持的操作：
    - add: 添加记忆
    - search: 搜索记忆
    - forget: 遗忘记忆
    - consolidate: 整合记忆
    - update: 更新记忆
    - remove: 删除记忆
    - summary: 获取摘要
    - stats: 获取统计
    - clear_all: 清空记忆
    """
    
    name: str = "memory"
    """Tool 名称"""
    
    description: str = """
    记忆工具 - 存储和检索对话历史、知识和经验。
    
    支持的操作：
    - add: 添加记忆 (参数: content, memory_type, importance, metadata)
    - search: 搜索记忆 (参数: query, limit, memory_type, min_importance)
    - forget: 遗忘记忆 (参数: strategy, threshold, max_age_days)
    - consolidate: 整合记忆 (参数: from_type, to_type, importance_threshold)
    - update: 更新记忆 (参数: memory_id, content, importance)
    - remove: 删除记忆 (参数: memory_ids)
    - summary: 获取记忆摘要
    - stats: 获取统计信息
    - clear_all: 清空记忆 (参数: memory_type)
    """
    """Tool 描述"""
    
    args_schema: type[BaseModel] = Field(
        default=SearchMemoryInput,
        description="输入参数模式"
    )
    """输入参数模式"""
    
    # 内部管理器
    memory_manager: MemoryManager = Field(default=None, exclude=True)
    """记忆管理器"""
    
    current_session_id: Optional[str] = Field(default=None, exclude=True)
    """当前会话ID"""
    
    enabled_types: List[str] = Field(default=["working", "episodic", "semantic"], exclude=True)
    """启用的记忆类型"""
    
    def __init__(
        self,
        user_id: str = "default_user",
        memory_config: Optional[MemoryConfig] = None,
        memory_types: Optional[List[str]] = None,
        **kwargs
    ):
        """
        初始化 MemoryTool
        
        Args:
            user_id: 用户ID
            memory_config: 记忆配置
            memory_types: 启用的记忆类型
        """
        # 设置名称和描述
        kwargs["name"] = kwargs.get("name", "memory")
        kwargs["description"] = kwargs.get(
            "description",
            "记忆工具 - 存储和检索对话历史、知识和经验"
        )
        
        super().__init__(**kwargs)
        
        # 初始化配置
        memory_config = memory_config or MemoryConfig()
        memory_config.user_id = user_id
        
        # 初始化管理器
        config_dict = {
            "working_capacity": memory_config.working_capacity,
            "episodic_capacity": memory_config.episodic_capacity,
            "semantic_capacity": memory_config.semantic_capacity,
            "working_ttl": memory_config.working_ttl,
            "db_path": memory_config.db_path
        }
        
        self.memory_manager = MemoryManager(
            config=memory_config,
            user_id=user_id
        )
        
        # 启用的记忆类型
        object.__setattr__(self, 'enabled_types', memory_types or ["working", "episodic", "semantic"])
        
        # 当前会话ID
        self.current_session_id = None
    
    def execute(self, action: str, **kwargs) -> str:
        """
        执行记忆操作（对外接口）
        
        Args:
            action: 操作名称 (add/search/forget/consolidate/update/remove/summary/stats/clear_all)
            **kwargs: 操作参数
            
        Returns:
            操作结果字符串
        """
        return self._run(action, **kwargs)
    
    def _run(
        self,
        action: str,
        **kwargs
    ) -> str:
        """
        执行记忆操作
        
        这是 LangChain BaseTool 的核心方法
        
        Args:
            action: 操作名称
            **kwargs: 操作参数
            
        Returns:
            操作结果字符串
        """
        # 确保会话ID存在
        if self.current_session_id is None:
            self.current_session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 分发到具体操作
        if action == "add":
            return self._add_memory(**kwargs)
        elif action == "search":
            return self._search_memory(**kwargs)
        elif action == "forget":
            return self._forget(**kwargs)
        elif action == "consolidate":
            return self._consolidate(**kwargs)
        elif action == "update":
            return self._update_memory(**kwargs)
        elif action == "remove":
            return self._remove_memory(**kwargs)
        elif action == "summary":
            return self._get_summary(**kwargs)
        elif action == "stats":
            return self._get_stats(**kwargs)
        elif action == "clear_all":
            return self._clear_all(**kwargs)
        else:
            return f"❌ 未知操作: {action}"
    
    # ==================== 具体操作实现 ====================
    
    def _add_memory(self, **kwargs) -> str:
        """添加记忆"""
        content = kwargs.get("content", "")
        memory_type = kwargs.get("memory_type", "working")
        importance = kwargs.get("importance", 0.5)
        skip_filter = kwargs.get("skip_filter", False)
        
        # 元数据
        metadata = kwargs.get("metadata", {})
        metadata.update({
            "session_id": self.current_session_id,
            "timestamp": datetime.now().isoformat()
        })
        
        try:
            print(f"[DEBUG] 准备调用memory_manager.add_memory, memory_type={memory_type}")
            # 方案A：add_memory 返回 (memory_id, reason) 元组
            result = self.memory_manager.add_memory(
                content=content,
                memory_type=memory_type,
                importance=importance,
                metadata=metadata,
                session_id=self.current_session_id,
                skip_filter=skip_filter
            )
            
            memory_id, reason = result[0], result[1]
            print(f"[DEBUG] add_memory返回值: id={memory_id}, reason={reason}")

            # 检查是否被过滤
            if memory_id == "FILTERED":
                return f"🚫 记忆已过滤 [{memory_type}]\n原因: {reason}\n内容: {content[:50]}..."

            type_labels = {
                "working": "工作记忆",
                "episodic": "情景记忆",
                "semantic": "语义记忆",
                "perceptual": "感知记忆"
            }
            label = type_labels.get(memory_type, memory_type)

            return f"✅ 记忆已添加 [{label}] (ID: {str(memory_id)[:8]}...)\n内容: {content[:50]}..."

        except Exception as e:
            import traceback
            error_detail = traceback.format_exc()
            print(f"[ERROR] 添加记忆异常详情:\n{error_detail}")
            return f"❌ 添加记忆失败: {str(e)}"
    
    def _search_memory(self, **kwargs) -> str:
        """搜索记忆"""
        query = kwargs.get("query", "")
        limit = kwargs.get("limit", 5)
        memory_type = kwargs.get("memory_type")
        memory_types = kwargs.get("memory_types")
        min_importance = kwargs.get("min_importance", 0.1)

        # 参数标准化
        if memory_type and not memory_types:
            memory_types = [memory_type]

        try:
            print(f"[DEBUG] 开始搜索记忆: query='{query[:30]}...', limit={limit}, memory_type={memory_type}")
            results = self.memory_manager.retrieve_memories(
                query=query,
                limit=limit,
                memory_types=memory_types,
                min_importance=min_importance
            )
            print(f"[DEBUG] 检索到 {len(results)} 条记忆")

            if not results:
                return f"🔍 未找到与 '{query}' 相关的记忆"

            # 格式化结果
            lines = [f"🔍 找到 {len(results)} 条相关记忆:"]

            type_labels = {
                "working": "工作记忆",
                "episodic": "情景记忆",
                "semantic": "语义记忆",
                "perceptual": "感知记忆"
            }

            for i, memory in enumerate(results, 1):
                label = type_labels.get(memory.memory_type, memory.memory_type)
                # 显示完整内容，如果内容很长则显示更多字符
                preview = memory.content[:200] + "..." if len(memory.content) > 200 else memory.content

                lines.append(
                    f"{i}. [{label}] {preview}"
                )
                lines.append(f"   重要性: {memory.importance:.2f} | 时间: {memory.timestamp.strftime('%Y-%m-%d %H:%M')}")
                # 如果有score属性，显示相似度分数
                if hasattr(memory, 'score'):
                    lines.append(f"   相似度: {memory.score:.3f}")

            return "\n".join(lines)

        except Exception as e:
            import traceback
            error_detail = traceback.format_exc()
            print(f"[ERROR] 搜索记忆异常详情:\n{error_detail}")
            return f"❌ 搜索记忆失败: {str(e)}"
    
    def _forget(self, **kwargs) -> str:
        """遗忘记忆"""
        strategy = kwargs.get("strategy", "importance_based")
        threshold = kwargs.get("threshold", 0.1)
        max_age_days = kwargs.get("max_age_days", 30)
        memory_type = kwargs.get("memory_type")
        
        try:
            count = self.memory_manager.forget_memories(
                strategy=strategy,
                threshold=threshold,
                max_age_days=max_age_days,
                memory_type=memory_type
            )
            
            strategy_labels = {
                "importance_based": "基于重要性",
                "time_based": "基于时间",
                "capacity_based": "基于容量"
            }
            label = strategy_labels.get(strategy, strategy)
            
            return f"🧹 已遗忘 {count} 条记忆（策略: {label}）"
            
        except Exception as e:
            return f"❌ 遗忘记忆失败: {str(e)}"
    
    def _consolidate(self, **kwargs) -> str:
        """整合记忆"""
        from_type = kwargs.get("from_type", "working")
        to_type = kwargs.get("to_type", "episodic")
        importance_threshold = kwargs.get("importance_threshold", 0.7)
        
        try:
            count = self.memory_manager.consolidate_memories(
                from_type=from_type,
                to_type=to_type,
                importance_threshold=importance_threshold
            )
            
            type_labels = {
                "working": "工作记忆",
                "episodic": "情景记忆",
                "semantic": "语义记忆",
                "perceptual": "感知记忆"
            }
            
            from_label = type_labels.get(from_type, from_type)
            to_label = type_labels.get(to_type, to_type)
            
            return f"🔄 已整合 {count} 条记忆（{from_label} → {to_label}，阈值={importance_threshold}）"
            
        except Exception as e:
            return f"❌ 整合记忆失败: {str(e)}"
    
    def _update_memory(self, **kwargs) -> str:
        """更新记忆"""
        memory_id = kwargs.get("memory_id")
        content = kwargs.get("content")
        importance = kwargs.get("importance")
        
        if not memory_id:
            return "❌ 需要提供 memory_id"
        
        try:
            success = self.memory_manager.update_memory(
                memory_id=memory_id,
                content=content,
                importance=importance
            )
            
            if success:
                return f"✅ 记忆已更新 (ID: {memory_id[:8]}...)"
            else:
                return f"❌ 未找到记忆 (ID: {memory_id[:8]}...)"
                
        except Exception as e:
            return f"❌ 更新记忆失败: {str(e)}"
    
    def _remove_memory(self, **kwargs) -> str:
        """删除记忆"""
        memory_ids = kwargs.get("memory_ids", [])
        
        if not memory_ids:
            return "❌ 需要提供 memory_ids"
        
        try:
            count = self.memory_manager.remove_memories(memory_ids)
            return f"🗑️ 已删除 {count} 条记忆"
            
        except Exception as e:
            return f"❌ 删除记忆失败: {str(e)}"
    
    def _get_summary(self, **kwargs) -> str:
        """获取摘要"""
        memory_type = kwargs.get("memory_type")
        
        try:
            summary = self.memory_manager.get_summary(memory_type)
            return f"📊 记忆摘要:\n{summary}"
            
        except Exception as e:
            return f"❌ 获取摘要失败: {str(e)}"
    
    def _get_stats(self, **kwargs) -> str:
        """获取统计"""
        try:
            stats = self.memory_manager.get_stats()
            
            lines = ["📊 记忆统计:"]
            for mtype, count in stats.items():
                type_labels = {
                    "working": "工作记忆",
                    "episodic": "情景记忆",
                    "semantic": "语义记忆",
                    "perceptual": "感知记忆"
                }
                label = type_labels.get(mtype, mtype)
                lines.append(f"  - {label}: {count} 条")
            
            return "\n".join(lines)
            
        except Exception as e:
            return f"❌ 获取统计失败: {str(e)}"
    
    def _clear_all(self, **kwargs) -> str:
        """清空记忆"""
        memory_type = kwargs.get("memory_type")
        
        try:
            self.memory_manager.clear_all(memory_type)
            
            if memory_type:
                return f"✅ 已清空 {memory_type} 记忆"
            else:
                return "✅ 已清空所有记忆"
                
        except Exception as e:
            return f"❌ 清空记忆失败: {str(e)}"
    
    # ==================== 便捷方法 ====================
    
    def add_working(self, content: str, importance: float = 0.5) -> str:
        """快捷添加工作记忆"""
        return self._run("add", content=content, memory_type="working", importance=importance)
    
    def add_episodic(self, content: str, importance: float = 0.7, **metadata) -> str:
        """快捷添加情景记忆"""
        return self._run("add", content=content, memory_type="episodic", importance=importance, metadata=metadata)
    
    def add_semantic(self, content: str, importance: float = 0.9, **metadata) -> str:
        """快捷添加语义记忆"""
        return self._run("add", content=content, memory_type="semantic", importance=importance, metadata=metadata)
    
    def search_all(self, query: str, limit: int = 5) -> str:
        """快捷搜索所有记忆"""
        return self._run("search", query=query, limit=limit)
    
    def get_stats_formatted(self) -> str:
        """获取格式化统计"""
        return self._run("stats")
