from dataclasses import dataclass, field
from typing import Optional
@dataclass
class MemoryConfig:
     # ==================== 通用配置 ====================
    
    user_id: str = "default_user"
    """用户ID"""
    
    # ==================== 工作记忆配置 ====================
    
    working_capacity: int = 50
    """工作记忆容量（最大条数）"""
    
    working_ttl: int = 60
    """工作记忆TTL（分钟），超过后自动过期"""
    
    # ==================== 情景记忆配置 ====================
    
    episodic_capacity: int = 1000
    """情景记忆容量"""
    
    episodic_ttl: Optional[int] = None
    """情景记忆TTL（None表示永久）"""
    
    # ==================== 语义记忆配置 ====================
    
    semantic_capacity: int = 5000
    """语义记忆容量"""
    
    semantic_ttl: Optional[int] = None
    """语义记忆TTL"""
    
    # ==================== 向量存储配置 ====================
    
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    """嵌入模型名称 - 中文法律文本专用，1024维"""
    
    vector_dim: int = 1024
    """向量维度 - 与 bge-large-zh-v1.5 对齐"""
    
    # ==================== 存储路径 ====================
    
    db_path: str = "./memory_data"
    """数据库存储路径"""
    
    def __post_init__(self):
        """初始化后处理"""
        import os
        os.makedirs(self.db_path, exist_ok=True)