# 测试Memory系统
# 运行: python test_memory_stats.py

import sys
sys.path.insert(0, '.')

from memory.tool import MemoryTool

# 初始化MemoryTool
print("初始化MemoryTool...")
memory_tool = MemoryTool(user_id="test_user")

# 1. 添加一些测试记忆
print("\n=== 添加测试记忆 ===")
result1 = memory_tool.execute(
    "add",
    content="用户问题: 昨天有人拿刀砍我，我反手打伤了他，导致了他右手骨折，我这样犯法吗\n\nAI回答: 根据中国刑法第二十条，这属于正当防卫...",
    memory_type="episodic",
    importance=0.8,
    metadata={"scenario": "正当防卫"}
)
print(result1)

result2 = memory_tool.execute(
    "add",
    content="用户问题: 你还记得我昨天干了什么吗\n\nAI回答: 记得，您昨天提到了有人拿刀砍您的情况...",
    memory_type="episodic",
    importance=0.7,
    metadata={"scenario": "对话"}
)
print(result2)

# 2. 查看记忆统计
print("\n=== 记忆统计 ===")
stats = memory_tool.execute("stats")
print(stats)

# 3. 搜索记忆
print("\n=== 搜索记忆 ===")
search_result = memory_tool.execute(
    "search",
    query="昨天打人",
    memory_type="episodic",
    limit=5
)
print(search_result)

print("\n✅ 测试完成!")
