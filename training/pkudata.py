import json
import os
import re

def extract_articles(law_file):
    """从法律文件提取条款"""
    with open(law_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 按"第XX条"分割
    pattern = r'(第[一二三四五六七八九十百千零\d]+条)'
    parts = re.split(pattern, content)
    
    articles = []
    for i in range(1, len(parts), 2):
        article_title = parts[i]
        article_content = parts[i+1] if i+1 < len(parts) else ""
        
        # 清理内容
        article_content = article_content.strip()
        article_content = re.sub(r'\s+', ' ', article_content)
        
        if len(article_content) > 30:
            articles.append({
                "title": article_title,
                "content": article_content[:800]
            })
    return articles

# 处理所有法律文件
all_data = []
data_dir = 'F:/LawRAG/data'

print("正在处理法律文件...")
for filename in sorted(os.listdir(data_dir)):
    if filename.endswith('.txt'):
        law_name = filename.replace('.txt', '')
        filepath = os.path.join(data_dir, filename)
        
        articles = extract_articles(filepath)
        print(f"  {law_name}: {len(articles)} 条")
        
        # 生成训练数据
        for art in articles[:30]:  # 每部法律最多取30条
            all_data.append({
                "instruction": f"请解释{art['title']}：{art['content'][:150]}",
                "input": "",
                "output": f"根据{law_name}{art['title']}规定：{art['content']}"
            })

# 保存
output_file = 'F:/LawRAG/training/law_train.jsonl'
with open(output_file, 'w', encoding='utf-8') as f:
    for item in all_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f"\n✅ 共生成 {len(all_data)} 条训练数据")
print(f"✅ 保存到: {output_file}")
