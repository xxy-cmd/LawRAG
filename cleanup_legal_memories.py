"""
清理脚本 - 清理已存入的法律原文记忆

使用方法：
    python cleanup_legal_memories.py [--dry-run] [--confirm]

参数：
    --dry-run: 只显示将要删除的记忆，不实际删除
    --confirm: 确认删除（不带此参数会先预览）

示例：
    # 预览将要删除的内容
    python cleanup_legal_memories.py

    # 确认删除
    python cleanup_legal_memories.py --confirm
"""

import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from memory.memorymanager import MemoryManager
from memory.content_filter import content_filter
import argparse


def analyze_memories(memory_manager: MemoryManager) -> dict:
    """分析所有记忆，返回分类统计"""
    
    stats = {
        "total": 0,
        "legal_content": [],
        "experience": [],
        "uncertain": [],
    }
    
    # 分析每种记忆类型
    for memory_type in ["semantic", "episodic", "working"]:
        store = memory_manager.stores.get(memory_type)
        if not store:
            continue
        
        try:
            # 获取所有记忆
            if hasattr(store, 'get_all'):
                items = store.get_all()
            else:
                items = [item for score, item in store.retrieve("", limit=100000)]
            
            for item in items:
                stats["total"] += 1
                
                result = content_filter.filter(item.content)
                
                entry = {
                    "id": item.id,
                    "type": memory_type,
                    "content": item.content[:100] + "..." if len(item.content) > 100 else item.content,
                    "confidence": result.confidence,
                    "reasons": result.reasons,
                    "importance": item.importance,
                    "timestamp": item.timestamp,
                }
                
                if result.is_legal_content and result.confidence > 0.6:
                    stats["legal_content"].append(entry)
                elif result.is_experience and result.confidence > 0.5:
                    stats["experience"].append(entry)
                else:
                    stats["uncertain"].append(entry)
                    
        except Exception as e:
            print(f"[Error] 分析 {memory_type} 时出错: {e}")
    
    return stats


def cleanup_semantic_memories(memory_manager: MemoryManager, dry_run: bool = True) -> dict:
    """清理语义记忆中的法律原文"""
    
    result = {
        "analyzed": 0,
        "to_delete": 0,
        "deleted": 0,
        "kept": 0,
    }
    
    store = memory_manager.stores.get("semantic")
    if not store:
        print("[Error] SemanticMemory store not found")
        return result
    
    try:
        # 获取所有语义记忆
        if hasattr(store, 'get_all'):
            items = store.get_all()
        else:
            items = [item for score, item in store.retrieve("", limit=100000)]
        
        result["analyzed"] = len(items)
        
        # 找出需要删除的
        to_delete_ids = []
        keep_ids = []
        
        for item in items:
            should_store, reason = content_filter.should_store_in_memory(item.content, "semantic")
            
            if not should_store:
                to_delete_ids.append(item.id)
                result["to_delete"] += 1
                print(f"  [DELETE] {item.id[:8]}... | {item.content[:60]}...")
                print(f"           原因: {reason}")
            else:
                keep_ids.append(item.id)
                result["kept"] += 1
        
        # 确认删除
        if not dry_run and to_delete_ids:
            deleted_count = store.remove(to_delete_ids)
            result["deleted"] = deleted_count
            print(f"\n✅ 已删除 {deleted_count} 条法律原文记忆")
        
        return result
        
    except Exception as e:
        print(f"[Error] 清理语义记忆时出错: {e}")
        return result


def main():
    parser = argparse.ArgumentParser(description="清理已存入的法律原文记忆")
    parser.add_argument("--dry-run", action="store_true", help="只显示不删除")
    parser.add_argument("--confirm", action="store_true", help="确认删除")
    args = parser.parse_args()
    
    print("=" * 60)
    print("LawRAG 记忆系统清理工具")
    print("=" * 60)
    print()
    
    # 初始化 MemoryManager
    print("[1/3] 初始化 MemoryManager...")
    try:
        from memory.config import MemoryConfig
        config = MemoryConfig()
        config.db_path = "./memory_data"
        memory_manager = MemoryManager(config=config)
        print("      初始化成功")
    except Exception as e:
        print(f"      初始化失败: {e}")
        return
    
    # 分析现有记忆
    print("\n[2/3] 分析现有记忆...")
    stats = analyze_memories(memory_manager)
    
    print(f"\n📊 记忆统计:")
    print(f"   总计: {stats['total']} 条")
    print(f"   ├─ 法律原文: {len(stats['legal_content'])} 条 [将删除]")
    print(f"   ├─ 历史经验: {len(stats['experience'])} 条 [保留]")
    print(f"   └─ 未分类: {len(stats['uncertain'])} 条 [保留]")
    
    # 显示将被删除的
    if stats['legal_content']:
        print(f"\n🔴 将被删除的法律原文记忆 ({len(stats['legal_content'])} 条):")
        for item in stats['legal_content'][:10]:  # 只显示前10条
            print(f"   [{item['type']}] {item['content']}")
            print(f"           置信度: {item['confidence']:.2f}, 原因: {item['reasons'][:2]}")
        if len(stats['legal_content']) > 10:
            print(f"   ... 还有 {len(stats['legal_content']) - 10} 条")
    
    # 执行清理
    if args.dry_run:
        print("\n[DRY RUN] 这是预览，不会删除任何数据")
        print("         使用 --confirm 参数实际删除")
    else:
        print("\n[3/3] 执行清理...")
        cleanup_result = cleanup_semantic_memories(memory_manager, dry_run=not args.confirm)
        
        if not args.confirm:
            print("\n[取消] 未执行删除")
            print("       使用 --confirm 参数确认删除")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
