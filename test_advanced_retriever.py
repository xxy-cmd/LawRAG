"""
测试高级检索器（简化版）
运行: python test_advanced_retriever.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from advanced_retriever import LegalQueryRewriter, LegalRuleSearcher, BM25

def test_query_rewriter():
    """测试 Query 改写器"""
    print("\n" + "=" * 60)
    print("1. Query 改写测试")
    print("=" * 60)
    
    rewriter = LegalQueryRewriter()
    
    test_queries = [
        "离婚时孩子归谁？",
        "民间借贷利率超过多少算高利贷？",
        "老公出轨了可以要求赔偿吗？",
        "劳动仲裁需要什么材料？",
        "什么情况下可以要求精神损害赔偿？",
    ]
    
    for q in test_queries:
        print(f"\n[查询] {q}")
        print(f"  类型: {rewriter.route_query(q)}")
        print(f"  复杂度: {rewriter.analyze_complexity(q)}")
        rewrites = rewriter.rewrite(q)
        print(f"  改写: {rewrites}")


def test_bm25():
    """测试 BM25 检索"""
    print("\n" + "=" * 60)
    print("2. BM25 检索测试")
    print("=" * 60)
    
    # 准备文档（21条法律文档）
    docs = [
        {"id": "1", "content": "未成年人的父母离婚时，应当妥善处理未成年子女的抚养、教育、探望、财产等事宜。不得以抢夺、藏匿未成年子女等方式争夺抚养权。"},
        {"id": "2", "content": "离婚后，子女由一方直接抚养的，另一方应当负担部分或者全部抚养费。"},
        {"id": "3", "content": "侵害自然人人身权益造成严重精神损害的，被侵权人有权请求精神损害赔偿。"},
        {"id": "4", "content": "因当事人一方的违约行为，损害对方人格权并造成严重精神损害，受损害方请求其承担违约责任的，不影响受损害方请求精神损害赔偿。"},
        {"id": "5", "content": "出借人请求借款人按照合同约定利率支付利息的，人民法院应予支持，但是双方约定的利率超过合同成立时一年期贷款市场报价利率四倍的除外。"},
        {"id": "6", "content": "借款人未按照约定的期限返还借款的，应当按照约定或者国家有关规定支付逾期利息。"},
        {"id": "7", "content": "建立劳动关系，应当订立书面劳动合同。已建立劳动关系，未同时订立书面劳动合同的，应当自用工之日起一个月内订立书面劳动合同。"},
        {"id": "8", "content": "用人单位应当与劳动者订立书面劳动合同，并保存劳动合同文本备查。"},
        {"id": "9", "content": "出卖人应当履行向买受人交付标的物或者交付提取标的物的单证，并转移标的物所有权的义务。"},
        {"id": "10", "content": "商品房买卖合同订立后，出卖人未告知买受人又将该房屋抵押给第三人，导致合同目的不能实现的，买受人可以请求解除合同。"},
        {"id": "11", "content": "劳动争议申请仲裁的时效期间为一年。仲裁时效期间从当事人知道或者应当知道其权利被侵害之日起计算。"},
        {"id": "12", "content": "机动车发生交通事故造成损害的，依照道路交通安全法律和本法的有关规定承担赔偿责任。"},
        {"id": "13", "content": "机动车与非机动车驾驶人、行人之间发生交通事故，非机动车驾驶人、行人没有过错的，由机动车一方承担赔偿责任。"},
        {"id": "14", "content": "自然人可以依照本法规定立遗嘱处分个人财产，并可以指定遗嘱执行人。"},
        {"id": "15", "content": "公证遗嘱由遗嘱人经公证机构办理。打印遗嘱应当有两个以上见证人在场见证。"},
        {"id": "16", "content": "经营者提供的商品或者服务不符合质量要求的，消费者可以依照国家规定、当事人约定退货。"},
        {"id": "17", "content": "经营者采用网络、电视、电话、邮购等方式销售商品，消费者有权自收到商品之日起七日内退货。"},
        {"id": "18", "content": "职工因工作原因受到事故伤害或者患职业病，且经工伤认定的，享受工伤保险待遇。"},
        {"id": "19", "content": "在工作时间和工作场所内，因工作原因受到事故伤害的，应当认定为工伤。"},
        {"id": "20", "content": "在道路上驾驶机动车，醉酒驾驶机动车的，由公安机关交通管理部门约束至酒醒，吊销机动车驾驶证。"},
        {"id": "21", "content": "在道路上驾驶机动车，有下列情形之一的，处拘役，并处罚金：（一）追逐竞驶，情节恶劣的；（二）醉酒驾驶机动车的。"},
    ]
    
    # 构建 BM25 索引
    bm25 = BM25()
    bm25.fit(docs)
    
    # 测试查询
    test_queries = [
        "离婚 抚养",
        "精神损害赔偿",
        "民间借贷 利息",
        "劳动合同",
        "醉驾 处罚",
    ]
    
    for query in test_queries:
        results = bm25.search(query, k=3)
        print(f"\n[查询] {query}")
        for doc_id, score in results:
            doc = next(d for d in docs if d["id"] == doc_id)
            content = doc['content'][:60]
            print(f"  [{score:.4f}] {content}...")


def test_rule_searcher():
    """测试规则检索器"""
    print("\n" + "=" * 60)
    print("3. 规则检索测试")
    print("=" * 60)
    
    rule_searcher = LegalRuleSearcher()
    
    query = "离婚 抚养权"
    candidates = [
        "未成年人的父母离婚时，应当妥善处理未成年子女的抚养问题。",
        "侵害自然人人身权益造成严重精神损害的，被侵权人有权请求精神损害赔偿。",
        "建立劳动关系，应当订立书面劳动合同。",
    ]
    
    results = rule_searcher.search(query, candidates, top_k=3)
    
    print(f"\n[查询] {query}")
    print("结果:")
    for doc_id, score in results:
        print(f"  [{score:.4f}] {candidates[int(doc_id)][:50]}...")


def main():
    print("=" * 60)
    print("LawRAG 高级检索器测试")
    print("=" * 60)
    
    test_query_rewriter()
    test_bm25()
    test_rule_searcher()
    
    print("\n" + "=" * 60)
    print("所有测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
