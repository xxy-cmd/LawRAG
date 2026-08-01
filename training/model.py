'''训练'''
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

#====================数据处理层=========================
def get_data(path,max_len=None):
    '''负责读取标准地BIO标注格式数据，将数据切分成句子列表和标签列表'''
    all_text,all_tag=[],[]
    with open(path,'r',encoding='utf-8') as f:
        all_data=f.read().split('\n')

    sen,tag=[],[]
    for data in all_data:
        data=data.split(' ')
        if (len(data)!=2):
            if len(sen)>2:
                all_text.append(sen)
                all_tag.append(tag)
            sen,tag=[],[]
            continue
        te,ta=data
        sen.append(te)
        tag.append(ta)
    if max_len is not None:
        return all_text[:max_len],all_tag[:max_len]
    return all_text,all_tag

