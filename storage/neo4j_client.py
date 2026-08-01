from neo4j import GraphDatabase
from typing import List,Dict,Any,Optional
import os
class Neo4jClient:
    '''Neo4j 数据库客户端
    负责连接、查询、插入等操作'''
    def __init__(self,uri:str=None,user:str=None,password:str=None):
        '''初始化连接
        参数：
        -uri:Neo4j链接地址，默认 neo4j://localhost:7687
        -user:用户名，默认neo4j
        -password:密码
        '''
        #可以从环境中获取
        self.uri=uri or os.getenv("NEO4J_URI","neo4j://localhost:7687")
        self.user=user or os.getenv("NEO4J_USER","neo4j")
        self.password=password or os.getenv("NEO4J_PASSWORD","neo4j")

        self.driver=None
        self._connect()

    def _connect(self):
        '''建立连接'''
        try:
            self.driver=GraphDatabase.driver(
                self.uri,
                auth=(self.user,self.password)
            )
            #测试连接
            self.driver.verify_connectivity()
            print(f"Neo4j连接成功:{self.uri}")
        except Exception as e:
            print(f"连接失败：{e}")
            raise
    
    def close(self):
        '''关闭连接'''
        if self.driver:
            self.driver.close()
            print(f"Neo4j 连接已经关闭")

    def query(self,cypher:str,parameters:Dict=None)->List[Dict]:
        '''
        执行查询语句
        参数：
        -cypher:Cypher查询语句
        -parameters:查询参数（可选）

        返回：
        -查询结果列表
        
        示例：
        >>> client.query("MATCH(n:Law) RETURN n.name LIMIT 5")
        '''
        with self.driver.session(database="neo4j") as session:
            result=session.run(cypher,parameters)
            return [record.data() for record in result]
        
    def query_single(self,cypher:str,parameters:Dict=None)->Optional[Dict]:
        '''
        查询单条记录
        返回第一条结果，如果没有就返回None
        '''
        with self.driver.session(database="neo4j") as session:
            result=session.run(cypher,parameters)
            record=result.single()
            return record.data() if record else None
        
    #插入方法
    def create_node(self,label:str,properties:Dict)->Dict:
        '''
        创建单个节点
        参数：
        -label :节点标签
        -properyities:节点属性字典
        返回：创建的节点数据
        示例
        >>>client.create_node("Law",{"name":"民法典","effective_date":"2021-01-01"})

        '''
        cypher=f"""
        CREATE (n:{label} $props)
        RETURN n
        """
        with self.driver.session(database="neo4j") as session:
            result=session.run(cypher,props=properties)
            return result.single()["n"]
    def create_nodes_batch(self,label:str,propertities_list:List[Dict])->int:
        '''批量创建节点
        参数：
        -label:节点标签
        -propertities_list:属性列表
        返回：
        -创建的节点数量
        '''
        cypher=f"""
        UNWIND $props_list AS props
        CREATE (n:{label})
        SET n=props
        RETURN count(n) AS count
        """
        with self.driver.session(database="neo4j") as session:
            result=session.run(cypher,props_list=propertities_list)
            return result.single()["count"]
    #2.4关系创建
    def create_relationship(
            self,
            from_label:str,
            from_key:str,
            from_value:Any,
            to_label:str,
            to_key:str,
            to_value:Any,
            rel_type:str,
            rel_propertities:Dict=None
    )->bool:
        '''
        创建两个节点之间的关系
        参数：
            from_label:起始节点标签
            from_key:起始节点匹配键
            from_value:起始节点匹配值
            to_label:目标节点标签
            to_key:目标节点匹配键
            to_value:目标节点匹配值
            rel_type:关系类型
            rel_propertities:关系属性
            示例：
            >>>client.create_relationship(
            "Law","name","民法典",
            "Article","number","第一条",
            "HAS_ARTICLE")
        
        '''
        cypher=f"""
        MATCH(a:{from_label} {{{from_key}:$from_value}})
        MATCH(b:{to_label} {{{to_key}:$to_value}})
        CREATE (a)-[r:{rel_type} $rel_props]->(b)
        RETURN r
        """
        with self.driver.session(database="neo4j") as session:
            result=session.run(cypher,
                               from_vslue=from_value,
                               to_value=to_value,
                               rel_props=rel_propertities or {})
            return result.single() is not None
    def create_relationships_batch(self,relationshipd:List[Dict])->int:
        '''批量创建关系
        
        relationships 格式
        [           
        {
        "from_label":"Law",
        "from_key":"name",
        "from_value":"民法典",
        "to_label":Article"",
        "to_key":"number",
        "to_value":"第一条",
        "rel_type":"HAS_ARTICLE"
        }]
        '''
        cypher=f"""
        UNWIND $rels AS rel
        MATCH (a {rel.from_key: rel.from_value})
        MATCH (b {rel.to_key: rel.to_value})
        CREATE (a)-[r:rel.rel_type]->(b)
        RETURN count(r) AS count
        """
        with self.session(database="neo4j") as session:
            result=session.run(
                cypher,rels=relationshipd
            )
            return result.single()["count"]
        
    #2.5工具方法
    def get_schema(self)->Dict:
        '''获取数据库Schema的信息
        用于构造CypherWriter节点了解图结构'''
        #获取所有节点的标签
        labels_query="CALL db.labels() YIELD label RETURN label"
        labels=self.query(labels_query)

        #获取所有关系类型
        relationshiptype_query="CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
        relationshiptype=self.query(relationshiptype_query)

        actual_relations_query="""
        
        MATCH (a)-[r]->(b)
        RETURN DISTINCT labels(a)[0] as start_label, type(r) as rel_type, labels(b)[0] as end_label
        LIMIT 30
        """
        actual_relations = self.query(actual_relations_query)
        relations_str = []
        for r in actual_relations:
            relations_str.append(f"{r['start_label']} --[{r['rel_type']}]--> {r['end_label']}")

        
        return {
            "labels":[l["label"] for l in labels],
            "relationships":[r["relationshipType"] for r in relationshiptype],
            "actual_relations":relations_str
        }

    def get_relevant_subgraph(self, query_text: str, max_hops: int = 2, max_nodes: int = 50, original_query: str = None) -> str:
        '''获取与查询文本相关的子图结构

        思路：先用关键词在图中匹配相关节点，再把这些节点周围的子图
        扩展出来作为结构化 context，替代固定截断的全局 schema。

        Args:
            query_text: 当前查询文本（可能是改写后的句子）
            max_hops: 从匹配节点向外扩展的最大跳数，默认2
            max_nodes: 子图最大节点数，默认50
            original_query: 原始用户问题，用于提取更精准的关键词

        Returns:
            格式化的子图结构字符串，供 LLM 生成 Cypher
        '''
        import re

        # 优先从原始问题提取关键词，避免从改写后的长句提取
        source_text = original_query if original_query else query_text
        
        # 尝试使用 jieba 分词
        stop_words = {
            '怎么', '如何', '什么', '吗', '呢', '吧', '啊', '的', '了', '和', '与', '或', '及', '以及',
            '在', '于', '从', '到', '对', '对于', '关于', '通过', '根据', '按照', '为了', '因为',
            '所以', '但是', '然而', '如果', '虽然', '即使', '只要', '只有', '除非', '无论', '不管',
            '是否', '可以', '能够', '应该', '需要', '必须', '应当',
            '想要', '需要', '要求', '进行', '开展', '实施', '执行',
            '办理', '申请', '申报', '登记', '注册', '获取', '取得', '得到',
            '这个', '那个', '哪些', '哪个', '这里', '那里', '这么', '那么', '这样', '那样',
            '怎样', '如此', '其', '其他', '其它', '本人', '自己', '大家', '人们', '我们', '你们',
            '他们', '她们', '它们', '有人', '没人', '某人', '所有人', '任何人', '有些人', '有的人',
            '有的', '每', '各', '某', '另', '其余',
            '上', '下', '前', '后', '左', '右', '里', '外', '内', '中', '间', '旁', '边', '侧',
            '时候', '以后', '以前', '之前', '之后', '以来', '期间',
            '一下', '一些', '一点', '一样', '一起', '一共', '一直', '一定',
        }
        
        # 保留名词(n)、动词(v)、形容词(an)、习用语(ng)等有意义的词
        meaningful_flags = {'n', 'v', 'an', 'ng', 'nr', 'ns', 'nt', 'nz', 'vn'}
        
        keywords = []
        
        # 尝试导入 jieba
        use_jieba = False
        try:
            import jieba
            import jieba.posseg as pseg
            use_jieba = True
        except ImportError:
            pass
        
        if use_jieba:
            try:
                jieba.setLogLevel(jieba.logging.INFO)
                words_with_flag = list(pseg.cut(source_text))
                
                for word, flag in words_with_flag:
                    # 过滤：长度>=2，不是停用词，词性有意义
                    if len(word) >= 2 and word not in stop_words and flag in meaningful_flags:
                        keywords.append(word)
                
                # 如果 jieba 提取结果太少，补充提取人名、专有名词
                for word, flag in words_with_flag:
                    if len(word) >= 2 and word not in stop_words and word not in keywords:
                        if flag in {'nr', 'ns', 'nt', 'nz'}:  # 人名、地名、机构名、其他专名
                            keywords.append(word)
            except Exception as e:
                use_jieba = False
                print(f"[Debug] jieba 分词失败: {e}")
        
        # 如果 jieba 不可用或失败，使用正则提取
        if not use_jieba or not keywords:
            keywords = re.findall(r'[\u4e00-\u9fa5]{2,6}', source_text)
            keywords = [kw for kw in keywords if kw not in stop_words and len(kw) >= 2]
            if not use_jieba:
                print(f"[Debug] jieba 未安装，使用正则提取，关键词: {keywords}")

        if not keywords:
            # 没有提取到中文关键词，回退到全局 schema
            schema = self.get_schema()
            labels_str = ", ".join(schema["labels"][:10])
            rels_str = "\n".join(schema["actual_relations"][:20])
            return f"节点标签: [{labels_str}]\n实际关系:\n{rels_str}"

        subgraph_relations = []

        for kw in keywords:
            # 在所有节点属性中搜索包含该关键词的节点
            match_query = """
                MATCH (n)
                WHERE any(prop IN keys(n) WHERE toString(n[prop]) CONTAINS $kw)
                WITH n LIMIT 5
                CALL apoc.path.subgraphAll(n, {maxLevel: $hops, maxNodes: $max_nodes, relationshipFilter: '', labelFilter: ''})
                YIELD rels
                UNWIND rels AS r
                WITH DISTINCT r
                RETURN DISTINCT labels(startNode(r))[0] AS start_label,
                       type(r) AS rel_type,
                       labels(endNode(r))[0] AS end_label
                LIMIT 30
            """
            try:
                results = self.query(match_query, {"kw": kw, "hops": max_hops, "max_nodes": max_nodes})
                print(f"[Debug] 关键词 '{kw}'查询结果数：{len(results)}")
                for r in results:
                    line = f"{r['start_label']} --[{r['rel_type']}]--> {r['end_label']}"
                    if line not in subgraph_relations:
                        subgraph_relations.append(line)
            except Exception as e:
                # APOC 插件不可用时，回退到简单模式匹配
                # 直接使用已提取的 keywords（短词），不再重新提取
                print(f"[Cypher Write] 查询APOC不可用,{e},回退到简单匹配模式")
                for kw_part in keywords:
                    fallback_query = """
                        MATCH (a)-[r]->(b)
                        WHERE a.内容 CONTAINS $kw OR a.名称 CONTAINS $kw
                        OR b.内容 CONTAINS $kw OR b.名称 CONTAINS $kw
                        RETURN DISTINCT labels(a)[0] AS start_label,
                            type(r) AS rel_type,
                            labels(b)[0] AS end_label
                        LIMIT 20
                    """
                    try:
                        results = self.query(fallback_query, {"kw": kw_part})
                        print(f"[Debug] kw='{kw_part}', 结果数: {len(results)}")
                        for r in results:
                            line = f"{r['start_label']} --[{r['rel_type']}]--> {r['end_label']}"
                            if line not in subgraph_relations:
                                subgraph_relations.append(line)
                    except Exception as e2:
                        print(f"子图查询失败: {e2}")

        if not subgraph_relations:
            # 没找到任何相关关系，回退到全局 schema
            print(f"[Debug] subgraph_relations 为空，检查一下查询")
            schema = self.get_schema()
            labels_str = ", ".join(schema["labels"][:10])
            rels_str = "\n".join(schema["actual_relations"][:20])
            return f"节点标签: [{labels_str}]\n实际关系:\n{rels_str}"

        # 去重
        subgraph_relations = list(dict.fromkeys(subgraph_relations))

        # 同时获取涉及到的节点标签
        all_labels = set()
        for rel in subgraph_relations:
            parts = rel.split(" --[")
            all_labels.add(parts[0].strip())
            end = parts[1].split("]--> ")[1].strip()
            all_labels.add(end)

        labels_str = ", ".join(all_labels)
        rels_str = "\n".join(subgraph_relations)

        return f"节点标签: [{labels_str}]\n与查询相关的实际关系:\n{rels_str}"

    def explain_cypher(self, cypher: str) -> bool:
        '''校验 Cypher 查询语法是否合法

        使用 EXPLAIN 命令（不会真正执行查询），仅验证语法正确性。

        Args:
            cypher: Cypher 查询语句

        Returns:
            True 表示语法合法，False 表示有错误
        '''
        try:
            explain_query = f"EXPLAIN {cypher}"
            with self.driver.session(database="neo4j") as session:
                session.run(explain_query)
            return True
        except Exception as e:
            print(f"Cypher Validation Failed: {e}")
            return False
    def clear_all(self):
        with self.driver.session(database="neo4j")as session:
            session.run("MATCH (n) DETACJ DELETE n")
            print("已经清空所有数据")
   