import json
def extract_articles(law_file):
    with open(law_file,'r')
with open ('law_train.json','w',encoding='utf-8') as f:
    for s in train_data:
        f.write(json.dumps(s,ensure_ascii=False)+'\n')
print(f"生成了{len(train_data)}条训练数据")