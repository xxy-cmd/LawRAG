from llm import call_llm
from typing import List
SYSTEM_PROMPT="""
你是一个全能助手，你可以通过以下步骤解决问题：
Thought:分析当前问题，思考需要什么信息或采取什么行动。
Action:你要执行的动作，

##重要提醒
1.每次回应都要包含Thought和Action两个部分。
2. 如果已经得到答案，Action 请务必写为 Final Answer，并将答案写在 Action Input 中。


##当前任务
**Question:**{question}

##执行历史
{history}

现在开始你的推理和行动
"""

class ReActAgent:
    def __init__(
            self,
            name:str,
            system_prompt:str,
            llm_client,
            max_step:int=5,
            current_history:List[str]=[]):
        
        self.name=name
        self.system_prompt=system_prompt
        self.llm=llm_client
        self.max_step=max_step
        self.current_history=current_history
        print(f"{self.name}初始化完成，最大步数:{self.max_step}")


    def ReActRun(self,input_task:str,**kwargs)->str:
        '''基于ReAct策略的调用'''
        self.current_history=[]
        current_step=0
        print(f"\n{self.name}开始处理问题：{input_task}")
        while current_step<self.max_step:
            current_step+=1
            history_all="\n".join(self.current_history)
            print(f"\n=====第{current_step}步=====")
            #构造提示词
            prompt=SYSTEM_PROMPT.replace("{question}",input_task).replace("{history}",history_all)
            #调用LLM
            messages=[{"role":"user","content":prompt}]
            response_raw=self.llm.call_llm(input_task,prompt)
            #解析输出
            thought,action,action_input=parse_output(response_raw)
            print(f"Thought:{thought}")
            print(f"Action:{action} ({action_input})")
            #4.判断终止条件
            if action=="Final Answer":
                print(f"任务已经完成·")
                return action_input
            #5执行·
            print(f"Observation:{obervation}")

            step_record=f"Thought:{thought}\nAction:{action}"
            self.current_history.append(step_record)
        return "已经达到最大步数，未能给出最终答案"


    def parse_output(self,generate_text:str):
        try:
            import re
            # 使用正则提取各部分内容
            thought = re.search(r"Thought:\s*(.*)", text)
            action = re.search(r"Action:\s*(.*)", text)
            action_input = re.search(r"Action Input:\s*(.*)", text)

            thought_val = thought.group(1).strip() if thought else ""
            action_val = action.group(1).strip() if action else ""
            input_val = action_input.group(1).strip() if action_input else ""
            
            return thought_val, action_val, input_val
        except Exception as e:
            return f"解析错误: {e}", "Error", ""

