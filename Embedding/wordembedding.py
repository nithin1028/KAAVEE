from datasets import load_dataset
import torch
import re 
import config
import numpy as np 
from collections import Counter
from torch.utils.data import Dataset
def load_and_clean():
    data=load_dataset("Salesforce/wikitext","wikitext-103-raw-v1",split="train")
    sentence=[]
    for row in data:
        text=row["text"].strip()
        if not text or text.startswith("="):
           continue
        words=re.findall(r"[a-z]+",text.lower())
        if len(words)>=3:
             sentence.append(words)
        if config.MAX_SENTENCES and len(sentence)>config.MAX_SENTENCES:
            break 
    return sentence         
sentence=load_and_clean()
def build_vocab(sentence):
    word_count=Counter(word for sent in sentence for word in sent)
    word2id={"<UNK>":0}
    id2word={0:"<UNK>"}
    count=[1]
    for word,freq in word_count.items():
        if freq>=config.MIN_FREQ:
            idx=len(word2id)
            word2id[word]=idx
            id2word[idx]=word
            count.append(freq)
    encoded_sentences =[[word2id.get(w, 0) for w in sent] for sent in sentence ]

    return encoded_sentences, word2id, id2word, count
encoders_sentence,word2id,id2wors,count=build_vocab(sentence)
class SkipGramDataset(Dataset):
    def __init__(self,encoders_sentence,window_size=config.WINDOW_SIZE):
           self.pair=[]
           for sent in encoders_sentence:
                lenght =len(sent)
                for i,context_id in enumerate(sent):
                    if context_id==0:
                        continue
                    start=max(0,i-window_size)
                    end=min(lenght,i+window_size+1)
                    for j in range(start,end):
                        if i !=j and sent[j]!=0:
                            self.pair.append((context_id,sent[j]))
    def __len__(self):
        return len(self.pair)
    def __getitem__(self,idx):
        center,context=self.pair[idx]
        return torch.tensor(center,dtype=torch.long),torch.tensor(context,dtype=torch.long)
    def negative_sampling_propability(self,counts):
            # Implements P_n(w) = f(w)^0.75 / sum(f(w_j)^0.75)
            freqs=torch.tensor(count,dtype=torch.float)
            freqs[0]=0.0
            problem=freqs**0.75
            return problem/problem.sum()
skip_gram=SkipGramDataset(encoders_sentence[:10],window_size=config.WINDOW_SIZE)
probability=skip_gram.negative_sampling_propability(count) 
print("Sum of all probabilities:", probability)   # Should be ~1.0
print("Index 0 (<UNK>) prob:", probability[0])           

                                        
                     