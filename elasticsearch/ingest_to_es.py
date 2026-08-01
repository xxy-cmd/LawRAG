from elasticsearch import Elasticsearch
import json
import os
from elasticsearch.helpers import bulk
from tqdm import tqdm

def load_from_structures_json(folder_path:str)->list:
    '''从一个包含结构化法律json文件夹加载数据
    每一个json文件代表一部法律，里面包含所有法条'''

    documents=[]
    #1.打开目标文件夹，遍历里面的所有json文件
    json_files=[a for a in os.listdir(folder_path) if a.endswith(".json")]
    for file_name in tqdm(json_files,desc="处理json文件"):
        file_path=os.path.join(folder_path,file_name)

        try:
            with open(file_path,'r',encoding='utf-8') as f:
                law_data=json.load(f)
            law_name=law_data.get("name","未知法律")
            articles=law_data.get("articles",[])

            for art in articles:
                a_num=art.get("number")
                a_content=art.get("content")

                if not (a_num and a_content):
                    continue
                #创建唯一的id
                doc_id=f"{law_name}-{a_num}"
                #创建用于搜索的完整内容
                full_content=f"《{law_name}》{a_num}:{a_content}"
                documents.append({"id":doc_id,"content":full_content})
        except json.JSONDecodeError:
            print(f"\n警告：文件 '{file_name}' 不是有效的 JSON，已跳过。")
        except Exception as e:
            print(f"\n处理文件 '{file_name}' 时出错: {e}")

    print(f"加载完成，共从 {len(json_files)} 个文件解析出 {len(documents)} 条法条。")
    return documents
def ingest_data(documents:list,es_client:Elasticsearch,index_name="legal_docs"):
    '''将文档批量灌输到Elasticsearch'''
    if es_client.indices.exists(index=index_name):
        print(f"警告：索引 '{index_name}' 已存在。如果你想重新灌输，请先在 Kibana 或用代码删除它。")

    if not es_client.indices.exists(index=index_name):
        print(f"正在创建索引 '{index_name}'...")
        es_client.indices.create(index=index_name)
        print("索引创建成功。")

    # 准备批量操作的数据
    actions = []
    for doc in documents:
        action = {
            "_index": index_name,
            "_id": doc["id"],
            "_source": {"content": doc["content"]}
        }
        actions.append(action)
    
    # 执行批量灌输
    print(f"准备批量灌输 {len(actions)} 条法条...")
    try:
        success, failed = bulk(es_client, actions, raise_on_error=False)
        print(f"灌输完成！成功: {success}, 失败: {len(failed)}")
        if failed:
            print("失败详情:", failed)
    except Exception as e:
        print(f"批量灌输时发生错误: {e}")

# ==============================================================================
# 步骤 3: 执行脚本
# ==============================================================================

if __name__ == "__main__":
    # --- 指定你的 JSON 数据源文件夹 ---
    JSON_DATA_FOLDER = r"F:\LawRAG\data\data_json"

    if not os.path.isdir(JSON_DATA_FOLDER):
        print(f"错误：数据文件夹 '{JSON_DATA_FOLDER}' 不存在或不是一个目录。")
        print("请按照说明创建文件夹并放入你的 .json 文件。")
    else:
        # 连接到 Elasticsearch (确保 Docker 容器正在运行)
        try:
            es = Elasticsearch(
                ["http://127.0.0.1:9200"]
                
                )
           
        # 检查是否连通
            if not es.ping():
                # 可能是启动慢，等一下
                print("等待服务启动，请稍后...")
                import time
                time.sleep(10)
                if not es.ping():
                    raise ConnectionError("依然无法连接到 127.0.0.1:9200，请检查浏览器是否能打开该地址。")
            
            print("✅ 成功连接到 Elasticsearch (7.17)!")
            # 加载数据
            legal_documents = load_from_structures_json(JSON_DATA_FOLDER)
            
            # 打印一两条看看格式对不对
            if legal_documents:
                print("\n将要灌输的数据格式示例:")
                print(legal_documents[0])
                print(legal_documents[1])
                print("-" * 20)
            
                # 执行灌输
                ingest_data(legal_documents, es, index_name="legal_docs")

        except Exception as e:
            print(f"脚本执行出错: {e}")