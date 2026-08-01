"""
创建 Elasticsearch legal_docs 索引
运行：python setup_elasticsearch_index.py
"""

from elasticsearch import Elasticsearch
import json
import os

def create_legal_docs_index():
    """创建法律文档索引"""
    
    # 连接 ES
    es = Elasticsearch("http://localhost:9200")
    
    # 检查连接
    if not es.ping():
        print("[ERROR] Cannot connect to Elasticsearch")
        return
    
    print("[OK] Connect to Elasticsearch success")
    
    # 删除已存在的索引（可选）
    if es.indices.exists(index="legal_docs"):
        print("[INFO] Delete existing legal_docs index...")
        es.indices.delete(index="legal_docs")
    
    # 创建索引配置
    index_config = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "analyzer": {
                    "chinese_analyzer": {
                        "type": "standard",
                        "stopwords": "_none_"
                    }
                }
            }
        },
        "mappings": {
            "properties": {
                "content": {
                    "type": "text",
                    "analyzer": "standard"
                },
                "law_name": {
                    "type": "keyword"
                },
                "article": {
                    "type": "keyword"
                },
                "category": {
                    "type": "keyword"
                }
            }
        }
    }
    
    # 创建索引
    es.indices.create(index="legal_docs", body=index_config)
    print("[OK] legal_docs index created")
    
    return es


def import_sample_data(es):
    """导入示例法律数据"""
    
    # 读取已有的法律数据（如果有）
    data_dir = "./data"
    
    sample_docs = [
        # 婚姻家庭
        {
            "content": "未成年人的父母离婚时，应当妥善处理未成年子女的抚养、教育、探望、财产等事宜，听取有表达意愿能力未成年人的意见。不得以抢夺、藏匿未成年子女等方式争夺抚养权。未成年人的父母离婚后，不直接抚养未成年子女的一方应当依照协议、人民法院判决或者调解协议确定的数额和支付方式支付抚养费。",
            "law_name": "民法典",
            "article": "第1084条",
            "category": "婚姻家庭"
        },
        {
            "content": "离婚后，子女由一方直接抚养的，另一方应当负担部分或者全部抚养费。负担费用的多少和期限的长短，由双方协议；协议不成的，由人民法院判决。",
            "law_name": "民法典",
            "article": "第1085条",
            "category": "婚姻家庭"
        },
        # 精神损害赔偿
        {
            "content": "侵害自然人人身权益造成严重精神损害的，被侵权人有权请求精神损害赔偿。因故意或者重大过失侵害自然人具有人身意义的特定物造成严重精神损害的，被侵权人有权请求精神损害赔偿。",
            "law_name": "民法典",
            "article": "第1183条",
            "category": "侵权责任"
        },
        {
            "content": "因当事人一方的违约行为，损害对方人格权并造成严重精神损害，受损害方选择请求其承担违约责任的，不影响受损害方请求精神损害赔偿。",
            "law_name": "民法典",
            "article": "第996条",
            "category": "侵权责任"
        },
        # 民间借贷
        {
            "content": "出借人请求借款人按照合同约定利率支付利息的，人民法院应予支持，但是双方约定的利率超过合同成立时一年期贷款市场报价利率四倍的除外。",
            "law_name": "民间借贷司法解释",
            "article": "第25条",
            "category": "合同纠纷"
        },
        {
            "content": "借款人未按照约定的期限返还借款的，应当按照约定或者国家有关规定支付逾期利息。",
            "law_name": "民法典",
            "article": "第676条",
            "category": "合同纠纷"
        },
        # 劳动合同
        {
            "content": "建立劳动关系，应当订立书面劳动合同。已建立劳动关系，未同时订立书面劳动合同的，应当自用工之日起一个月内订立书面劳动合同。",
            "law_name": "劳动合同法",
            "article": "第10条",
            "category": "劳动纠纷"
        },
        {
            "content": "用人单位应当与劳动者订立书面劳动合同，并保存劳动合同文本备查。劳动合同文本应当载明用人单位的名称、住所和法定代表人或者主要负责人，劳动者的姓名、住址和居民身份证或者其他有效身份证件号码，以及劳动合同期限、工作内容和工作地点、工作时间和休息休假、劳动报酬、社会保险、劳动保护和劳动条件等内容。",
            "law_name": "劳动合同法",
            "article": "第17条",
            "category": "劳动纠纷"
        },
        # 房屋买卖
        {
            "content": "出卖人应当履行向买受人交付标的物或者交付提取标的物的单证，并转移标的物所有权的义务。",
            "law_name": "民法典",
            "article": "第598条",
            "category": "房产纠纷"
        },
        {
            "content": "商品房买卖合同订立后，出卖人未告知买受人又将该房屋抵押给第三人，导致合同目的不能实现的，买受人可以请求解除合同、返还已付购房款及利息、赔偿损失，并可以请求出卖人承担不超过已付购房款一倍的赔偿责任。",
            "law_name": "商品房买卖合同司法解释",
            "article": "第8条",
            "category": "房产纠纷"
        },
        # 劳动仲裁
        {
            "content": "劳动争议申请仲裁的时效期间为一年。仲裁时效期间从当事人知道或者应当知道其权利被侵害之日起计算。劳动关系存续期间因拖欠劳动报酬发生争议的，劳动者申请仲裁不受仲裁时效期间的限制。",
            "law_name": "劳动争议调解仲裁法",
            "article": "第27条",
            "category": "劳动纠纷"
        },
        {
            "content": "劳动争议仲裁委员会收到仲裁申请后，应当在五日内决定是否受理。对劳动争议仲裁委员会不予受理或者逾期未作出决定的，申请人可以就该劳动争议事项向人民法院提起诉讼。",
            "law_name": "劳动争议调解仲裁法",
            "article": "第29条",
            "category": "劳动纠纷"
        },
        # 交通事故
        {
            "content": "机动车发生交通事故造成损害的，依照道路交通安全法律和本法的有关规定承担赔偿责任。",
            "law_name": "民法典",
            "article": "第1208条",
            "category": "侵权责任"
        },
        {
            "content": "机动车与非机动车驾驶人、行人之间发生交通事故，非机动车驾驶人、行人没有过错的，由机动车一方承担赔偿责任；有证据证明非机动车驾驶人、行人有过错的，根据过错程度适当减轻机动车一方的赔偿责任。",
            "law_name": "道路交通安全法",
            "article": "第76条",
            "category": "侵权责任"
        },
        # 遗嘱继承
        {
            "content": "自然人可以依照本法规定立遗嘱处分个人财产，并可以指定遗嘱执行人。自然人可以立遗嘱将个人财产指定由法定继承人中的一人或者数人继承。自然人可以立遗嘱将个人财产赠与国家、集体或者法定继承人以外的组织、个人。",
            "law_name": "民法典",
            "article": "第1133条",
            "category": "继承"
        },
        {
            "content": "公证遗嘱由遗嘱人经公证机构办理。打印遗嘱应当有两个以上见证人在场见证，遗嘱人和见证人应当在遗嘱每一页签名，注明年、月、日。以录音录像形式立的遗嘱，应当有两个以上见证人在场见证，遗嘱人和见证人应当在录音录像中记录其姓名或者肖像，以及年、月、日。",
            "law_name": "民法典",
            "article": "第1139条",
            "category": "继承"
        },
        # 消费维权
        {
            "content": "经营者提供的商品或者服务不符合质量要求的，消费者可以依照国家规定、当事人约定退货，或者要求经营者履行更换、修理等义务。没有国家规定和当事人约定的，消费者可以自收到商品之日起七日内退货。",
            "law_name": "消费者权益保护法",
            "article": "第24条",
            "category": "消费维权"
        },
        {
            "content": "经营者采用网络、电视、电话、邮购等方式销售商品，消费者有权自收到商品之日起七日内退货，且无需说明理由，但下列商品除外：（一）消费者定作的；（二）鲜活易腐的；（三）在线下载或者消费者拆封的音像制品、计算机软件等数字化商品。",
            "law_name": "消费者权益保护法",
            "article": "第25条",
            "category": "消费维权"
        },
        # 工伤认定
        {
            "content": "职工因工作原因受到事故伤害或者患职业病，且经工伤认定的，享受工伤保险待遇。职工所在单位应当自事故伤害发生之日或者被诊断、鉴定为职业病之日起30日内，向统筹地区社会保险行政部门提出工伤认定申请。",
            "law_name": "工伤保险条例",
            "article": "第17条",
            "category": "劳动纠纷"
        },
        {
            "content": "在工作时间和工作场所内，因工作原因受到事故伤害的，应当认定为工伤。在工作时间和工作场所内，因履行工作职责受到暴力等意外伤害的，应当认定为工伤。",
            "law_name": "工伤保险条例",
            "article": "第14条",
            "category": "劳动纠纷"
        },
        # 醉驾
        {
            "content": "在道路上驾驶机动车，有下列情形之一的，处拘役，并处罚金：（一）追逐竞驶，情节恶劣的；（二）醉酒驾驶机动车的。醉酒驾驶机动车的，由公安机关交通管理部门约束至酒醒，吊销机动车驾驶证，依法追究刑事责任，五年内不得重新取得机动车驾驶证。",
            "law_name": "刑法",
            "article": "第133条之一",
            "category": "刑事"
        }
    ]
    
    # 批量导入
    for i, doc in enumerate(sample_docs):
        es.index(index="legal_docs", id=i+1, document=doc)
    
    # 刷新索引
    es.indices.refresh(index="legal_docs")
    
    print(f"[OK] Import {len(sample_docs)} legal documents")


def main():
    # 创建索引
    es = create_legal_docs_index()
    
    if es:
        # 导入数据
        import_sample_data(es)
        
        # 验证
        count = es.count(index="legal_docs")
        print(f"\n[INFO] Index has {count['count']} documents")
        
        # 测试搜索
        result = es.search(index="legal_docs", query={"match": {"content": "离婚抚养权"}}, size=2)
        print(f"\n[TEST] Search '离婚抚养权':")
        for hit in result["hits"]["hits"]:
            print(f"  - {hit['_source']['law_name']} {hit['_source']['article']}")


if __name__ == "__main__":
    main()
