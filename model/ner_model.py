import random
import torch
from torch import nn
import os
import pickle

from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset,DataLoader
from transformers import BertModel,BertTokenizer
from tqdm import tqdm
from seqeval.metrics import f1_score
import ahocorasick
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

cache_model = 'best_roberta_rnn_model_ent_aug'
'''
整个可以分成5大板块：数据处理层，数据增强层，深度学习模型层，规则与后处理层，推理整合层


'''
#首先是数据处理层，有get_data函数，Nerdataset类，build_tag2idx

def get_data(path,max_len=None):
    '''负责读取标准的BIO标注格式数据，将数据切分成句子列表和标签列表'''
    all_text,all_tag = [],[]
    with open(path,'r',encoding='utf8') as f:
        all_data = f.read().split('\n')

    sen,tag = [],[]  #将数据切分成句子和标签
    for data in all_data:
        data = data.split(' ')
        if(len(data)!=2):
            if len(sen)>2:
                all_text.append(sen)
                all_tag.append(tag)
            sen, tag = [], []
            continue
        te,ta = data
        sen.append(te)
        tag.append(ta)
    if max_len is not None:
        return all_text[:max_len], all_tag[:max_len]
    return all_text,all_tag

'''第四部分：规则与后处理层'''

class rule_find:
    def __init__(self):
        #定义系统支持的八类医疗实体及其ID映射
        self.idx2type = idx2type = ["食物", "药品商", "治疗方法", "药品","检查项目","疾病","疾病症状","科目"]
        self.type2idx = type2idx = {"食物": 0, "药品商": 1, "治疗方法": 2, "药品": 3,"检查项目":4,"疾病":5,"疾病症状":6,"科目":7}
        #为每一类实体初始化一台AC自动机
        self.ahos = [ahocorasick.Automaton() for i in range(len(self.type2idx))]
        #循环读取每一类对应的词典文件
        for type in idx2type:
            with open(os.path.join('data','ent_aug',f'{type}.txt'),encoding='utf-8') as f:
                all_en = f.read().split('\n')
            for en in all_en:
                en = en.split(' ')[0]
                if len(en)>=2:#过滤单字词
                    #向对应的AC机中添加词条
                    self.ahos[type2idx[type]].add_word(en,en)
        #将所有的自动机状态机化
        for i in range(len(self.ahos)):
            self.ahos[i].make_automaton()

    def find(self,sen):
        rule_result = []#最终匹配到的实体结果
        mp = {}#记录已经被占用的字符位置
        all_res = []#存放所有匹配到的候选实体
        all_ty = []#存放对应候选实体的类型
        #遍历8个自动机，在输入的句子sen中查找
        for i in range(len(self.ahos)):
            #iter()返回所有的匹配项，格式为（结束下标，匹配到的词）
            now = list(self.ahos[i].iter(sen))
            all_res.extend(now)
            for j in range(len(now)):
                all_ty.append(self.idx2type[i])
        #冲突解决，长词优先
        if len(all_res) != 0:
            #所有匹配到的词按长短顺序排列
            all_res = sorted(all_res, key=lambda x: len(x[1]), reverse=True)
            for i,res in enumerate(all_res):
                #根据结束下标和词的长度，反推开始下标
                be = res[0] - len(res[1]) + 1
                ed = res[0]
                #如果开始或者结束位置被占用，则跳过（保证实体不重叠）
                if be in mp or ed in mp:
                    continue
                #加入结果列表
                rule_result.append((be, ed, all_ty[i], res[1]))
                #标记该范围内的字符已经被占用
                for t in range(be, ed + 1):
                    mp[t] = 1
        return rule_result


#找出tag(label)中的所有实体及其下表，为实体动态替换/随机掩码策略/实体动态拼接做准备
def find_entities(tag):
    result = []#[(2,3,'药品'),(7,10,'药品商')]#结果格式【（起始下标，结束下标，类型）】
    label_len = len(tag)
    i = 0
    while(i<label_len):
        if(tag[i][0]=='B'):#如果遇到B则实体开始
            type = tag[i].strip('B-')#提取实体类型
            j=i+1
            while(j<label_len and tag[j][0]=='I'):
                j += 1
            result.append((i,j-1,type))
            i=j
        else:
            i = i + 1
    return result


class tfidf_alignment():#实体归一化/语义对齐
    def __init__(self):
        eneities_path = os.path.join('data', 'ent_aug')
        files = os.listdir(eneities_path)
        files = [docu for docu in files if '.py' not in docu]

        self.tag_2_embs = {}#存储每一种类型的标准实体向量库
        self.tag_2_tfidf_model = {}#储存每一种类型的TF-IDF模型
        self.tag_2_entity = {}#储存每种类型的标准实体名称列表
        for ty in files:
            with open(os.path.join(eneities_path, ty), 'r', encoding='utf-8') as f:
                entities = f.read().split('\n')
                #过滤有效词条
                entities = [ent for ent in entities if len(ent.split(' ')[0]) <= 15 and len(ent.split(' ')[0]) >= 1]
                en_name = [ent.split(' ')[0] for ent in entities]
                ty = ty.strip('.txt')
                #初始化TF-IDF向量器
                self.tag_2_entity[ty] = en_name
                tfidf_model = TfidfVectorizer(analyzer="char")
                embs = tfidf_model.fit_transform(en_name).toarray()
                self.tag_2_embs[ty] = embs
                self.tag_2_tfidf_model[ty] = tfidf_model
    def align(self,ent_list):
        new_result = {}
        for s,e,cls,ent in ent_list:
            #将识别出来的实体ent转化为TF-IDF向量
            ent_emb = self.tag_2_tfidf_model[cls].transform([ent])
            #计算该向量与词库中所有词的”余弦相似度“
            sim_score = cosine_similarity(ent_emb, self.tag_2_embs[cls])
            #找到分最高的词
            max_idx = sim_score[0].argmax()
            max_score = sim_score[0][max_idx]
            #设定阈值做归一化
            if max_score >= 0.5:
                new_result[cls]= self.tag_2_entity[cls][max_idx]
        return new_result

#第二部分是数据增强层，包括了这个Entity_Extend类之中
class Entity_Extend:
    def __init__(self):
        eneities_path = os.path.join('data','ent')#初始化，加载外部实体词典
        files = os.listdir(eneities_path)#列初始化，加载外部实体词典
        files = [docu for docu in files if '.py' not in docu]#过滤掉非文本文件

        self.type2entity = {}#存储不同类型的实体
        self.type2weight = {}#存储权重，用于随机抽样，目前全是1
        for type in files:
            with open(os.path.join(eneities_path,type),'r',encoding='utf-8') as f:
                entities = f.read().split('\n')
                #过滤掉长度太大或者空的词
                en_name = [ent for ent in entities if len(ent.split(' ')[0])<=15 and len(ent.split(' ')[0])>=1]
                en_weight = [1]*len(en_name)
                type = type.strip('.txt')
                self.type2entity[type] = en_name
                self.type2weight[type] = en_weight
    def no_work(self,te,tag,type):
        '''策略0，不做任何处理，保持原样'''
        return te,tag

    # 1. 实体替换
    def entity_replace(self,te,ta,type):
        '''作用：将句子中的感冒，随机替换成词典里面的肺炎'''
        #从词典里面随机选择一个相同类型的实体
        choice_ent = random.choices(self.type2entity[type],weights=self.type2weight[type],k=1)[0]#随机选择类和权重
        #重新生成一个对应的BIO标签
        ta = ["B-"+type] + ["I-"+type]*(len(choice_ent)-1)
        return list(choice_ent),ta

    # 2. 实体掩盖
    def entity_mask(self,te,ta,type):
        '''作用：随机删除实体里面的一个字，模拟用户的错误输入或者简称'''
        if(len(te)<=3):#太短了就不删
            return te,ta
        elif(len(te)<=5):#长度为3-5就删除一个字
            te.pop(random.randint(0,len(te)-1))
        else:#长度大于5，就删除两个字
            te.pop(random.randint(0, len(te) - 1))
            te.pop(random.randint(0, len(te) - 1))
        #重新生成缩短的BIO标签
        ta = ["B-" + type] + ["I-" + type] * (len(te) - 1)
        return te,ta

    # 3. 实体拼接
    def entity_union(self,te,ta,type):
        words = ['和','与','以及']#随机选择一个连接词
        wor = random.choice(words)
        #从词典中随机抽取一个同类型的实体
        choice_ent = random.choices(self.type2entity[type],weights=self.type2weight[type],k=1)[0]
        #拼接文本：原实体+连接词+新实体
        te = te+list(wor)+list(choice_ent)
        #拼接标签
        ta = ta+['O']*len(wor)+["B-"+type] + ["I-"+type]*(len(choice_ent)-1)
        return te,ta
    def entities_extend(self,text,tag,ents):
        #这个是这个类的核心决策部分
        #决策池，包括以上所有数据增强的策略
        cho = [self.no_work,self.entity_union,self.entity_mask,self.entity_replace,self.no_work]
        new_text = text.copy()
        new_tag = tag.copy()
        #核心变量：sign（偏移量/标号偏移）
        #如果实体变换后长度不变，例如，感冒变成感冒，那么这个sign=0，如果变长了就要往后移动
        sign = 0
        for ent in ents:
            p = random.choice(cho)
            #ent[0]实体开始下标，ent[1]实体结束下标，ent[2]实体类型
            te,ta = p(text[ent[0]:ent[1]+1],tag[ent[0]:ent[1]+1],ent[2])
            new_text[ent[0] + sign:ent[1] + 1 + sign], new_tag[ent[0] + sign:ent[1] + 1 + sign] = te,ta
            sign += len(te)-(ent[1]-ent[0]+1)#更新偏移量

        return new_text, new_tag




class Nerdataset(Dataset):
    def __init__(self,all_text,all_label,tokenizer,max_len,tag2idx,is_dev=False,enhance_data=False,current_epoch=0):
        self.all_text = all_text#文本
        self.all_label = all_label#标签
        self.tokenizer = tokenizer#分词器
        self.max_len= max_len#最大句子序列长度
        self.tag2idx = tag2idx#标签到索引的映射表
        self.is_dev = is_dev#句子有没有被标签分开
        self.entity_extend = Entity_Extend()
        self.enhance_data = enhance_data
        self.current_epoch = current_epoch#当前轮数
    def __getitem__(self, x):
        text, label = self.all_text[x], self.all_label[x]
        text=''.join(text)#将所有句子拼接起来
        if self.is_dev:#如果输入的文本有被标签分开，那么最大长度就是
            max_len = min(len(self.all_text[x])+2,500)
        else:#如果没有被分开就会有以下几种策略
            # 几种策略
            if self.enhance_data and self.current_epoch>=7 and self.current_epoch%2==1:#如果需要数据增强或者训练的轮数太大了，并且是奇数伦
                text=''.join(text)
                ents = find_entities(label)#找出句子中包含哪些实体
                text,label = self.entity_extend.entities_extend(text,label,ents)#那么就启动这enties_extend实体扩展，具体是个什么东西一会儿看看
            max_len = self.max_len
        text, label =text[:max_len - 2], label[:max_len - 2]#截断处理，如果超出了max_len-2后面部分就不要了，-2是因为加了[CLS][SEQ]这两个

        x_len = len(text)
        assert len(text)==len(label)#断言句子和标签要一一对应
        text_idx = self.tokenizer.encode(text,add_special_tokens=True)#使用BERT分词器将文本转化为token_ID
        label_idx = [self.tag2idx['<PAD>']] + [self.tag2idx[i] for i in label] + [self.tag2idx['<PAD>']]#标签的编号
        #因为分词器回自动加[cls][seq]所以标签为了对齐也需要加上
        text_idx +=[0]*(max_len-len(text_idx))
        #填充padding目的是为了让长度不足max_len
        label_idx +=[self.tag2idx['<PAD>']]*(max_len-len(label_idx))
        return torch.tensor(text_idx),torch.tensor(label_idx),x_len#返回的是一个张量
    def __len__(self):
        return len(self.all_text)




def build_tag2idx(all_tag):
    '''这个函数的作用是扫描一遍训练集所有的标签，给每一个唯一的标签分配一个唯一的数字 ID。
'''
    tag2idx = {'<PAD>':0}#这个'PAD'是填充符，将填充符设置为零
    for sen in all_tag:#遍历标签里面的每一行
        for tag in sen:#遍历每一行的每一个标签
            tag2idx[tag] = tag2idx.get(tag,len(tag2idx))#如果标签不在字典里面，就把他加进去，索引就是字典的长度
    return tag2idx#最后返回字典


'''第三部分，就是BERT模型部分'''

class Bert_Model(nn.Module):
    def __init__(self,model_name,hidden_size,tag_num,bi):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)#加载预训练的BERT模型
        self.gru = nn.RNN(input_size=1024,hidden_size=hidden_size,num_layers=2,batch_first=True,bidirectional=bi)#这个是基础神经网络
        #分类层
        if bi:
            #如果是双向的RNN，输出维度是hidden*2
            self.classifier = nn.Linear(hidden_size*2,tag_num)
        else:
            self.classifier = nn.Linear(hidden_size, tag_num)
        #定义损失函数：交叉熵，ignore_index=0,表示不计算<PAD>填充字符的损失
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    def forward(self,x,label=None):
        #自动生成Attention Mask:x>0的位置是True,x=0的位置是False
        bert_0,_ = self.bert(x,attention_mask=(x>0),return_dict=False)
        #将BERT词向量输入到RNN中，捕捉长距离的上下文信息
        gru_0,_ = self.gru(bert_0)
        #通过闲心曾计算每个字属于各个标签的概率（得分）
        pre = self.classifier(gru_0)
        #逻辑分支，是训练or推理！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！
        if label is not None:
            loss = self.loss_fn(pre.reshape(-1,pre.shape[-1]),label.reshape(-1))
            return loss
        else:
            return torch.argmax(pre,dim=-1).squeeze(0)

def merge(model_result_word,rule_result):
    result = model_result_word+rule_result#将模型预测的实体列表和规则匹配的实体列表合并成一个大列表

    result = sorted(result,key=lambda x:len(x[-1]),reverse=True)
    check_result = []
    mp = {}
    for res in result:
        if res[0] in mp or res[1] in mp:
            continue
        check_result.append(res)
        for i in range(res[0],res[1]+1):
            mp[i] = 1
    return check_result

def get_ner_result(model,tokenizer,sen,rule,tfidf_r,device,idx2tag):
    sen_to = tokenizer.encode(sen, add_special_tokens=True, return_tensors='pt').to(device)

    pre = model(sen_to).tolist()

    pre_tag = [idx2tag[i] for i in pre[1:-1]]
    model_result = find_entities(pre_tag)
    model_result_word = []
    for res in model_result:
        word = sen[res[0]:res[1] + 1]
        model_result_word.append((res[0], res[1], res[2], word))
    rule_result = rule.find(sen)

    merge_result = merge(model_result_word, rule_result)
    # print('模型结果',model_result_word)
    # print('规则结果',rule_result)
    tfidf_result = tfidf_r.align(merge_result)
    #print('整合结果', merge_result)
    #print('tfidf对齐结果', tfidf_result)
    return tfidf_result

if __name__ == "__main__":
    all_text,all_label = get_data(os.path.join('data','ner_data_aug.txt'))
    train_text, dev_text, train_label, dev_label = train_test_split(all_text, all_label, test_size = 0.02, random_state = 42)

    #加载太慢了，预处理一下
    if os.path.exists('tmp_data/tag2idx.npy'):
        with open('tmp_data/tag2idx.npy','rb') as f:
            tag2idx = pickle.load(f)
    else:
        tag2idx = build_tag2idx(all_label)
        with open('tmp_data/tag2idx.npy','wb') as f:
            pickle.dump(tag2idx,f)


    idx2tag = list(tag2idx)

    max_len = 50
    epoch = 30
    batch_size = 60
    hidden_size = 128
    bi = True
    model_name=r"F:/RAGQnASystem/model_pkg"#bert_base_chinese
    tokenizer = BertTokenizer.from_pretrained(model_name)
    lr =1e-5
    is_train=True

    device = torch.device('cuda:2') if torch.cuda.is_available()   else torch.device('cpu')

    train_dataset = Nerdataset(train_text,train_label,tokenizer,max_len,tag2idx,enhance_data=True)
    train_dataloader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)

    dev_dataset = Nerdataset(dev_text, dev_label, tokenizer, max_len, tag2idx,is_dev=True)
    dev_dataloader = DataLoader(dev_dataset, batch_size=1, shuffle=False)

    model = Bert_Model(model_name,hidden_size,len(tag2idx),bi)
    # if os.path.exists(f'model/best_roberta_gru_model_ent_aug.pt'):
    #     model.load_state_dict(torch.load('model/best_roberta_gru_model_ent_aug.pt'))
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(),lr = lr)
    bestf1 = -1
    
    if is_train:
        for e in range(epoch):
            train_dataset.current_epoch=e   #这一行是新添加的，为了解决传入的字符串错误
            loss_sum = 0
            ba = 0
            for x,y,batch_len in tqdm(train_dataloader):
                x = x.to(device)
                y = y.to(device)
                opt.zero_grad()
                loss = model(x,y)
                loss.backward()

                opt.step()
                loss_sum+=loss
                ba += 1
            all_pre = []
            all_label = []
            for x,y,batch_len in tqdm(dev_dataloader):
                assert len(x)==len(y)
                x = x.to(device)
                pre = model(x)
                pre = [idx2tag[i] for i in pre[1:batch_len+1]]
                all_pre.append(pre)

                label = [idx2tag[i] for i in y[0][1:batch_len+1]]
                all_label.append(label)
            f1 = f1_score(all_pre, all_label)
            if f1>bestf1:
                bestf1 = f1
                print(f'e={e},loss={loss_sum / ba:.5f} f1={f1:.5f} ---------------------->best')
                torch.save(model.state_dict(),f'model/{cache_model}.pt')
            else:print(f'e={e},loss={loss_sum/ba:.5f} f1={f1:.5f}')

    rule = rule_find()
    tfidf_r = tfidf_alignment()

    while(True):
        sen = input('请输入:')
        print(get_ner_result(model, tokenizer, sen, rule, tfidf_r,device,idx2tag))
