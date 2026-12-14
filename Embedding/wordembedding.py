from datasets import load_dataset
import torch
import re 
import config
import numpy as np 
from collections import Counter
def load_and_clean():
    data=load_dataset("Salesforce/wikitext","wikitext-103-raw-v1",split="train")
    sentence=[]
    for row in data:
        text=row["text"].strip()
        if not text or text.startswith("="):
           continue
        words=re.findall("r[a-z]+",text.lower())
        if len(words)>=3:
             sentence.append(words)
        if config.MAX_SENTENCES and len(sentence)>config.MAX_SENTENCES:
            break      
load_and_clean()
def build_vocab(sentence):
    word_count=Counter(word for sent in sentence for word in sent)
    word2id={"<UNK>":0}
    id2word={0:"<UNK>"}
    count=[1]
    for word,freq in word_count.items():
        if config.MIN_FREQ>=freq:
            idx=len(word2id)
            word2id[word]=idx
            id2word[idx]=word
            count.append(freq)
            encoded_sentences = [[word2id.get(w, 0) for w in sent] for sent in sentence ]

    return encoded_sentences, word2id, id2word, count    
