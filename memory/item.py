from datetime import datetime
from dataclasses import dataclass,field
from typing import Optional,Dict,Any
import uuid
@dataclass
class MemoryItem:
    """记忆项"""
    id:str=field(default_factory=lambda: str(uuid.uuid4()))
    content:str=""
    memory_type:str="working"
    importance:float=0.5
    timestamp:datetime=field(default_factory=datetime.now)
    metadata:Dict[str,Any]=field(default_factory=dict)
    """额外元数据"""
    session_id:Optional[str]=None
    score:float=0.0  # 检索评分

    def to_dict(self)->dict:
        """转换为字典"""
        return{
            "id":self.id,
            "content":self.content,
            "memory_type":self.memory_type,
            "importance":self.importance,
            "timestamp":self.timestamp,
            "metadata":self.metadata,
            "session_id":self.session_id,
            "score":self.score
        }
    @classmethod
    def from_dict(cls,data:dict)-> "MemoryItem":
        """从字典创建"""
        item=cls(
            id=data.get("id",str(uuid.uuid4())),
            content=data.get("content",""),
             memory_type=data.get("memory_type", "working"),
            importance=data.get("importance", 0.5),
            metadata=data.get("metadata", {}),
            session_id=data.get("session_id")
        )
        if "timestamp" in data:
            if isinstance(data["timestamp"],str):
                item.timestamp=datetime.fromisoformat(data["timestamp"])
            elif isinstance(data["timestamp"], datetime):
                item.timestamp=data["timestamp"]
            else:
                item.timestamp=datetime.now()

        # 处理score字段
        if "score" in data:
            item.score = data.get("score", 0.0)

        return item