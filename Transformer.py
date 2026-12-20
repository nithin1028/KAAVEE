from fastapi import Query
import numpy as np 
import torch 
import config
checkpoint=torch.load("my_embedding.pt",weights_only=False)
pretrained_E=checkpoint["embedding"].detach().cpu().numpy().astype(np.float64)
word2id=checkpoint["word2id"]
id2word=checkpoint["id2word"]
V,D=pretrained_E.shape
print(f"Loaded my_embeddings.pt -> Vocab: {V}, Embed Dim: {D}")
np.savez("my_embedding.npz",embedding=pretrained_E)
text = """
the king ruled the kingdom with wisdom and power
the queen ruled the castle with grace and love
the king and the queen lived in the royal castle
the prince walked in the garden near the river
the knight rode a horse to the old castle
the river flowed beside the green forest and the village
the people loved the wise king and the kind queen
the young prince wanted to be a brave knight
"""
word=text.strip()
data=np.array([word2id.get(w,0) for w in word],dtype=np.int64)

def init_mat(row,col,scale=0.1):
    return np.random.randn(row,col)*scale
params={
        "E_tok":pretrained_E.copy(),
        "E_pos":init_mat(config.CONTEXT_WINOW_SIZE,D,0.1),
        "W_q":init_mat(D,D),
        "W_k":init_mat(D,D),
        "W_v":init_mat(D,D),
        "W_o":init_mat(D,config.HIDDEN_LAYERS),
        "W1":init_mat(D,config.HIDDEN_LAYERS),
        "W2":init_mat(config.HIDDEN_LAYERS,D),
        "b1":np.zeros(config.HIDDEN_LAYERS),
        "b2":np.zeros(D),
        "W_lm":init_mat(D,V,0.05),
        "b_lm":np.zeros(V)     
}    
def softmax(x):
    x_shift=x-np.max(x,axis=-1,keepdims=True)
    e=np.exp(x)
    return e/np.sum(e,axis=-1,keepdims=True)
def forward_propagation(x_ids,target=None):
    T=len(T)
    pos_ids=np.arange(T)
    x0=params["E_tok"][x_ids]+params["E_pos"][x_ids]
    QUERY=x0@params["W_q"]
    KEY=x0@params["W_k"]    
    VALUE=x0@params["W_v"]
    #Masking
    scale=np.sqrt(D)
    mask=np.tril(np.ones((T,T)))
    score=(QUERY@KEY.T)/scale
    attenction=softmax(np.where(mask==1,score,-1e9))
    ctx=attenction@VALUE
    attn_out=ctx@params["W_o"]
    x1=x0+attn_out
    h_per=x1@params["W_1"]+params["b1"]
    h=np.max(0.0,h_per)
    ffn_out=h@params["w2"]+params["b2"]
    x2=x1+ffn_out
    logits=x2@params["W_lm"]+params["b_lm"]
    prob=softmax(logits)

    loss=None
    if target is not None:
       loss=-(np.mean(np.log(prob[np.arange(T),target]+1e-12)))
    cache=(x_ids,pos_ids,KEY,QUERY,VALUE,scale,mask,ctx,attenction,x1,h_per,h,x2,prob,target,x0)
    return cache,logits,loss
def back_propagation(cache):
    (x_ids,pos_ids,KEY,QUERY,VALUE,scale,mask,ctx,attenction,x1,h_per,h,x2,prob,target,x0)=cache
    T=len(x_ids)
    # Output + Cross-Entropy + Softmax
    grads={k:np.zeros_like(v) for k ,v in params.items()}
    d_logits=prob.copy()
    d_logits[np.arange(T),target]-=1 #dl/dz=pt-yt/T
    d_logits/=T
    params["W_lm"]=x2.T@d_logits
    params["b_lm"]=np.sum(d_logits,axis=0)
    d_x2=d_logits@params["W_lm"].T

    # Residual Connection 2 FFN
    d_x1=d_x2.copy()
    grads["W2"]=h.T@d_x2
    grads["b2"]=np.sum(d_x2,axis=0)
    d_h_pre=(d_x2@params["W2"].T)*(h_per>0)
    grads["W1"]=x1.T@d_h_pre
    grads["b1"]=np.sum(d_h_pre,axis=0)
    d_x1+=d_h_pre@params["W1"].T

    #Residual 1+ causal self-attenction
    d_x0=d_x1.copy()
    grads["W_o"]=ctx.T@d_x1
    d_ctx=d_x1@params["W_o"].T
    d_attn=d_ctx@VALUE.T
    d_V=attenction.T@d_ctx
    dot=np.sum(d_attn*attenction,axis=-1,keepdims=True)
    d_scores=np.where(mask==1,attenction*(d_attn-dot),0.0)/scale
    d_Q=d_scores@KEY
    d_K=d_scores.T@QUERY

    grads["W_q"]=x0.T@d_Q
    grads["W_k"]=x0.T@d_K
    grads["W_v"]=x0.T@d_V
    d_x0+=d_Q@params["W_q"].T+d_K@params["W_k"].T+d_V@params["W_v"].T
    
    if not config.FREEZE_EMBEDDING:
       np.add.at(grads["E_tok"],x_ids,d_x0)
    np.add.at(grads["E_pos"],pos_ids,d_x0)
    return grads    
