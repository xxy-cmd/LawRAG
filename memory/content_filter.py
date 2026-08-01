"""
内容过滤器 - 区分"法律原文"和"历史经验"

职责：
- 法律原文：来自法律文档的法条内容，应存入 RAG，不存入 Memory
- 历史经验：用户偏好、常见问题模式、跨文档关联知识，应存入 Memory

动态加载：
- 法律名称列表自动从 data/ 目录读取
- 无需手动维护法律名称
"""

import re
import os
from typing import List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class FilterResult:
    """过滤结果"""
    is_legal_content: bool  # 是否是法律原文
    is_experience: bool     # 是否是历史经验
    confidence: float       # 判断置信度 0.0-1.0
    reasons: List[str]      # 判断理由


class ContentFilter:
    """内容过滤器（动态加载法律名称）"""

    # 法律文档目录（可配置）
    DATA_DIR: str = "data"

    # 法条引用模式
    ARTICLE_PATTERNS = [
        r'第[一二三四五六七八九十百千\d]+条',           # 第X条
        r'第[一二三四五六七八九十百千\d]+款',           # 第X款
        r'第[一二三四五六七八九十百千\d]+项',           # 第X项
        r'第[一二三四五六七八九十百]+章',               # 第X章
        r'第[一二三四五六七八九十百]+节',               # 第X节
        r'第[一二三四五六七八九十百]+编',               # 第X编
    ]

    # 法律原文特征词
    LEGAL_ORIGIN_WORDS = [
        "根据", "依照", "按照", "依据",
        "为了", "为", "制定",
        "本法", "该法", "此法",
        "下列", "有下列情形之一",
        "情节严重", "情节较轻", "造成严重后果",
        "处以", "判处", "判处有期徒刑",
        "应当", "必须", "不得", "禁止",
        "处以罚款", "处以拘役", "没收违法所得",
    ]

    # 历史经验特征词
    EXPERIENCE_WORDS = [
        # 用户偏好
        "用户问过", "用户关心", "用户偏好",
        "通常会问", "经常问", "常见问题",
        # 模式总结
        "这类问题通常", "这种情况下", "根据经验",
        "总结一下", "规律是", "模式是",
        # 跨文档关联
        "关联到", "涉及到", "需要结合",
        "可以参考", "参照", "比照",
        # 计算/流程
        "计算方式", "计算公式", "流程是",
        "步骤如下", "通常按", "一般按",
    ]

    # 来源标记
    SOURCE_MARKERS = [
        "来源：", "摘自：", "引自：",
        "出处：", "出自：", "引用：",
        "【", "】",
    ]

    def __init__(self, data_dir: Optional[str] = None):
        """
        初始化内容过滤器
        
        Args:
            data_dir: 法律文档目录，默认使用项目下的 data/ 目录
        """
        # 编译正则表达式
        self._article_patterns = [
            re.compile(p) for p in self.ARTICLE_PATTERNS
        ]
        
        # 动态加载法律名称
        if data_dir:
            self.DATA_DIR = data_dir
        self._law_names: List[str] = []
        self._load_law_names()
    
    def _load_law_names(self):
        """从 data_dir 目录动态加载法律名称"""
        self._law_names = []
        
        if not os.path.exists(self.DATA_DIR):
            # 尝试相对路径
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_path = os.path.join(project_root, "data")
            if os.path.exists(data_path):
                self.DATA_DIR = data_path
            else:
                print(f"[ContentFilter] 警告：未找到法律文档目录: {self.DATA_DIR}")
                return
        
        # 扫描所有 .txt 文件
        txt_files = []
        try:
            for filename in os.listdir(self.DATA_DIR):
                if filename.endswith(".txt"):
                    # 去掉 .txt 扩展名
                    law_name = filename.replace(".txt", "")
                    txt_files.append(law_name)
        except Exception as e:
            print(f"[ContentFilter] 加载法律文件失败: {e}")
            return
        
        self._law_names = txt_files
        print(f"[ContentFilter] 已加载 {len(self._law_names)} 部法律: {txt_files[:5]}...")
        if len(txt_files) > 5:
            print(f"[ContentFilter] ... 还有 {len(txt_files) - 5} 部")
    
    @property
    def LAW_NAMES(self) -> List[str]:
        """动态获取法律名称列表"""
        if not self._law_names:
            self._load_law_names()
        return self._law_names
    
    def reload(self):
        """重新加载法律名称（当法律文档有更新时调用）"""
        self._load_law_names()

    def filter(self, content: str) -> FilterResult:
        """
        判断内容是"法律原文"还是"历史经验"

        Returns:
            FilterResult
        """
        reasons = []
        legal_score = 0.0
        experience_score = 0.0

        # 1. 检查是否包含法律名称（高权重）- 动态列表
        for law_name in self.LAW_NAMES:
            if law_name in content:
                legal_score += 0.4
                reasons.append(f"包含法律名称：{law_name}")

        # 2. 检查法条引用（高权重）
        article_count = 0
        for pattern in self._article_patterns:
            matches = pattern.findall(content)
            article_count += len(matches)
        if article_count > 0:
            legal_score += min(0.4, article_count * 0.1)
            reasons.append(f"包含法条引用：{article_count}处")

        # 3. 检查法律原文特征词
        for word in self.LEGAL_ORIGIN_WORDS:
            if word in content:
                legal_score += 0.05
                break

        # 4. 检查来源标记（表明是引用）
        for marker in self.SOURCE_MARKERS:
            if marker in content:
                legal_score += 0.2
                reasons.append("包含来源标记")
                break

        # 5. 检查历史经验特征词
        for word in self.EXPERIENCE_WORDS:
            if word in content:
                experience_score += 0.15
                reasons.append(f"包含经验特征词：{word}")
                break

        # 6. 内容长度分析（法律原文通常较长）
        if len(content) > 500:
            legal_score += 0.1
        elif len(content) < 100:
            experience_score += 0.1

        # 7. 模式匹配：Q&A 格式倾向于经验
        if "问：" in content and "答：" in content:
            experience_score += 0.2
            reasons.append("Q&A格式")
        if "用户问：" in content or "AI答：" in content:
            experience_score += 0.3
            reasons.append("对话格式")

        # 计算置信度
        total_score = legal_score + experience_score
        if total_score == 0:
            confidence = 0.5  # 无法判断
        else:
            confidence = min(1.0, total_score)

        # 最终判断
        is_legal = legal_score > experience_score
        is_experience = experience_score > legal_score

        return FilterResult(
            is_legal_content=is_legal,
            is_experience=is_experience,
            confidence=confidence,
            reasons=reasons
        )

    def should_store_in_memory(self, content: str, memory_type: str = "semantic") -> Tuple[bool, str]:
        """
        判断内容是否应该存入 Memory

        Args:
            content: 内容
            memory_type: 记忆类型

        Returns:
            (should_store, reason)
        """
        result = self.filter(content)

        # 情景记忆：什么都可以存（对话历史）
        if memory_type == "episodic":
            return True, "episodic允许存储任何内容"

        # 工作记忆：什么都可以存（临时上下文）
        if memory_type == "working":
            return True, "working允许存储任何内容"

        # 语义记忆：只存经验，不存法律原文
        if memory_type == "semantic":
            if result.is_legal_content and result.confidence > 0.6:
                return False, f"法律原文不应存入语义记忆(confidence={result.confidence:.2f})"
            return True, f"通过过滤(confidence={result.confidence:.2f})"

        return True, "默认允许"


# 全局实例（延迟初始化）
_content_filter: Optional[ContentFilter] = None

def get_content_filter() -> ContentFilter:
    """获取全局 ContentFilter 实例（单例）"""
    global _content_filter
    if _content_filter is None:
        _content_filter = ContentFilter()
    return _content_filter

# 为了兼容，保留 content_filter 引用
content_filter = get_content_filter()
