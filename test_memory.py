"""
测试Memory系统是否正常工作
"""

from memory.tool import MemoryTool
from memory.config import MemoryConfig

# 初始化记忆工具
memory_config = MemoryConfig(
    user_id="test_user",
    db_path="./memory_data"
)

memory_tool = MemoryTool(
    user_id="test_user",
    memory_config=memory_config,
    memory_types=["working", "episodic", "semantic"]
)

print("=== 测试Memory系统 ===\n")

# 1. 添加记忆
print("1. 添加记忆...")
result1 = memory_tool._add_memory(
    content="昨天有人拿刀砍我，我反手打伤了他",
    memory_type="episodic",
    importance=0.8
)
print(f"   {result1}\n")

result2 = memory_tool._add_memory(
    content="正当防卫和故意伤害的区别",
    memory_type="semantic",
    importance=0.9
)
print(f"   {result2}\n")

result3 = memory_tool._add_memory(
    content="用户询问昨天发生了什么",
    memory_type="working",
    importance=0.6
)
print(f"   {result3}\n")

# 2. 搜索记忆
print("2. 搜索记忆...")
result4 = memory_tool._search_memory(
    query="昨天发生了什么",
    limit=5
)
print(f"   {result4}\n")

# 3. 获取统计
print("3. 获取统计...")
result5 = memory_tool._get_stats()
print(f"   {result5}\n")

print("=== 测试完成 ===")
