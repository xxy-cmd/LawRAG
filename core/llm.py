from openai import OpenAI
from config import settings

#初始化客户端
client=OpenAI(
    api_key=settings.llm_api_key,
    base_url=settings.llm_api_base
)

def call_llm(input_question:str,system_prompt:str=None)->str:
    '''
    调用大模型
    参数：
    -input_question:用户问题输入
    -system_prompt:系统提示词
    返回：
    llm的回答文本
    '''
    messages=[]
    if system_prompt:
        messages.append({"role":"system","content":system_prompt})
    messages.append({"role":"user","content":input_question})
    response=client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=0.1,
        timeout=60
    )
    return response.choices[0].message.content