from core.llm import call_llm

question = '个人所得税怎么交'

prompt = f'''
你是一个路由分类器。请判断以下用户问题的意图：
问题："{question}"

分类规则：
1. 如果问题涉及以下任何内容，请输出 "legal_query"：
   - 法律、法规、规章、政策文件
   - 税务、财务、会计问题（如个人所得税、企业税、增值税等）
   - 合同、协议、起诉、维权
   - 行政处罚、行政许可
   - 任何需要查询法律法规的问题

2. 如果是日常打招呼、闲聊、问天气或纯粹的个人情感问题，请输出 "simple_chat"。

只需输出分类结果，不要输出多余字符。
'''

print('=== Router 测试 ===')
print(f'问题: {question}')
print(f'LLM 返回: ', end='')
result = call_llm(prompt)
print(repr(result))
