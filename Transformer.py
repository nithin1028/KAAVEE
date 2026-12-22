import numpy as np 
import torch 
import config
import matplotlib.pyplot as plt
import re
import os 
import json
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_TEXT ="""
the king ruled the kingdom with wisdom and power .
the queen ruled the castle with grace and love .
the king and the queen lived in the royal castle .
the prince walked in the garden near the river .
the knight rode a horse to the old castle .
the river flowed beside the green forest and the village .
the people loved the wise king and the kind queen .
the young prince wanted to be a brave knight .
"""
if os.path.exists(config.DATA_FILE):
    with open(config.DATA_FILE,"r",encoding="utf-8") as f:
        raw_text=f.read()
        print("DATA_FILE is lodes")
else:
   raw_text=DEFAULT_TEXT
   print("Using built-in sample text (add a data.txt file to train on more data).")
word=re.findall(r"[a-z]+|[.,!?]",raw_text.lower())
vocab=sorted(set(word))
word2id={w:i for i,w in enumerate(vocab) }
id2word={str(i):w for i,w in enumerate(vocab)}
data=np.array([word2id.get(w,0) for w in word],dtype=np.int64)
V=len(vocab)
BLOCK=min(config.CONTEXT_WINOW_SIZE,len(data)-2)
print(f"Vocab: {V} | Tokens: {len(data)} | Block: {BLOCK}")
def init_mat(row,col,scale=0.1):
    return np.random.randn(row,col)*scale
params={
        "E_tok":init_mat(V,config.DIMESTIONS),
        "E_pos":init_mat(BLOCK,config.DIMESTIONS,0.1),
        "W_q":init_mat(config.DIMESTIONS,config.DIMESTIONS),
        "W_k":init_mat(config.DIMESTIONS,config.DIMESTIONS),
        "W_v":init_mat(config.DIMESTIONS,config.DIMESTIONS),
        "W_o":init_mat(config.DIMESTIONS,config.DIMESTIONS),
        "W1":init_mat(config.DIMESTIONS,config.HIDDEN_LAYERS),
        "W2":init_mat(config.HIDDEN_LAYERS,config.DIMESTIONS),
        "b1":np.zeros(config.HIDDEN_LAYERS),
        "b2":np.zeros(config.DIMESTIONS),
        "W_lm":init_mat(config.DIMESTIONS,V,0.05),
        "b_lm":np.zeros(V),
        "g1":np.ones(config.DIMESTIONS),
        "g2":np.ones(config.DIMESTIONS),
        "bt1":np.zeros(config.DIMESTIONS),
        "bt2":np.zeros(config.DIMESTIONS),
        "gf":np.ones(config.DIMESTIONS),
        "btf":np.zeros(config.DIMESTIONS)     
}    
def softmax(x):
    x_shift=x-np.max(x,axis=-1,keepdims=True)
    e=np.exp(x_shift)
    return e/np.sum(e,axis=-1,keepdims=True)
def layer_norm(x,gamma,beta,e=1e-5):
    mean=np.mean(x,axis=-1,keepdims=True)
    var=np.var(x,axis=-1,keepdims=True)
    stnd_inv=1.0/np.sqrt(var+e)
    x_hat=(x-mean)*stnd_inv
    return gamma*x_hat+beta,(x_hat,stnd_inv,gamma) 
def layer_norm_dw(d_y,cache):
    x_hat, std_inv, gamma = cache
    N = d_y.shape[-1]
    d_gamma = np.sum(d_y * x_hat, axis=0)
    d_beta = np.sum(d_y, axis=0)
    d_xh = d_y * gamma
    d_x = (1.0 / N) * std_inv * (
        N * d_xh- np.sum(d_xh, axis=-1, keepdims=True)
        - x_hat * np.sum(d_xh * x_hat, axis=-1, keepdims=True)
    )
    return d_x,d_gamma,d_beta     
def forward_propagation(x_ids,target=None):
    T=len(x_ids)
    pos_ids=np.arange(T)
    x0=params["E_tok"][x_ids]+params["E_pos"][pos_ids]
    n1,c_ln1=layer_norm(x0,params["g1"],params["bt1"])
    QUERY=n1@params["W_q"]
    KEY=n1@params["W_k"]    
    VALUE=n1@params["W_v"]
    #Masking
    # Pre-LN + Causal Self-Attention + Residual 1
    scale=np.sqrt(config.DIMESTIONS)
    score=(QUERY@KEY.T)/scale
    mask=np.tril(np.ones((T,T)))
    attenction=softmax(np.where(mask==1,score,-1e9))
    ctx=attenction@VALUE
    x1=x0+(ctx@params["W_o"])

    # Pre-LN + FFN (ReLU) + Residual 2
    n2,c_ln2=layer_norm(x1,params["g2"],params["bt2"])
    h_per=n2@params["W1"]+params["b1"]
    h=np.maximum(0.0,h_per)
    x2=x1+(h@params["W2"]+params["b2"])

    # Final LN + Logits + Cross-Entropy Loss
    nf,c_lnf=layer_norm(x2,params["gf"],params["btf"])
    logits=nf@params["W_lm"]+params["b_lm"]
    prob=softmax(logits)

    #Loss
    loss=None
    if target is not None:
       loss=-(np.mean(np.log(prob[np.arange(T),target]+1e-12)))
    cache=(x_ids,pos_ids,KEY,QUERY,VALUE,scale,mask,ctx,attenction,x1,h_per,h,x2,prob,target,x0,n1,n2,nf,c_ln1,c_ln2,c_lnf)
    return cache,logits,loss
def back_propagation(cache):
    (x_ids,pos_ids,KEY,QUERY,VALUE,scale,mask,ctx,attenction,x1,h_per,h,x2,prob,target,x0,n1,n2,nf,c_ln1,c_ln2,c_lnf)=cache
    T=len(x_ids)
    grads={k:np.zeros_like(v) for k ,v in params.items()}

    # Output head + Cross-Entropy + Softmax + Final LN
    d_logits=prob.copy()
    d_logits[np.arange(T),target]-=1.0 #dl/dz=pt-yt/T
    d_logits/=T

    grads["W_lm"]=nf.T@d_logits
    grads["b_lm"]=np.sum(d_logits,axis=0)
    d_nf=d_logits@params["W_lm"].T
    d_x2,grads["gf"],grads["btf"]=layer_norm_dw(d_nf,c_lnf)

    # Residual Connection 2 FFN
    d_x1=d_x2.copy()
    grads["W2"]=h.T@d_x2
    grads["b2"]=np.sum(d_x2,axis=0)
    d_h_pre=(d_x2@params["W2"].T)*(h_per>0)
    grads["W1"]=n2.T@d_h_pre
    grads["b1"]=np.sum(d_h_pre,axis=0)
    d_n2=d_h_pre@params["W1"].T
    d_x1_ln,grads["g2"],grads["bt2"]=layer_norm_dw(d_n2,c_ln2)
    d_x1+=d_x1_ln

    # Residual 1 + Attention + LN1
    d_x0=d_x1.copy()
    grads["W_o"]=ctx.T@d_x1
    d_ctx=d_x1@params["W_o"].T
    d_attn=d_ctx@VALUE.T
    d_V=attenction.T@d_ctx
    dot=np.sum(d_attn*attenction,axis=-1,keepdims=True)
    d_scores=np.where(mask==1,attenction*(d_attn-dot),0.0)/scale
    d_Q=d_scores@KEY
    d_K=d_scores.T@QUERY

    grads["W_q"]=n1.T@d_Q
    grads["W_k"]=n1.T@d_K
    grads["W_v"]=n1.T@d_V
    d_n1=d_Q@params["W_q"].T+d_K@params["W_k"].T+d_V@params["W_v"].T
    d_x0_ln,grads["g1"],grads["bt1"]=layer_norm_dw(d_n1,c_ln1)
    d_x0+=d_x0_ln
    
    # Embeddings (add.at handles duplicate tokens)
    np.add.at(grads["E_tok"],x_ids,d_x0)
    np.add.at(grads["E_pos"],pos_ids,d_x0)
    return grads  
# Training 
m={k:np.zeros_like(v) for k ,v in params.items()}
v={k:np.zeros_like(w) for k, w in params.items()}
beta1,beta2,adam_eps=0.9,0.99,1e-9
cost=[]
step=[]
for steps in range(1,config.STEPS+1):
    start=np.random.randint(0,len(data)-BLOCK-1)
    x_ids=data[start:start+BLOCK]
    y_ids=data[start+1:start+BLOCK+1]
    cache,_,loss=forward_propagation(x_ids,y_ids)
    cost.append(loss)
    step.append(steps)
    grads=back_propagation(cache)
    for k in params:
        if k=="E_tok" and   config.FREEZE_EMBEDDING:
            continue   
        m[k]=beta1*m[k]+(1-beta1)*grads[k]
        v[k]=beta2*v[k]+(1-beta2)*(grads[k]**2)
        m_hat=m[k]/(1-beta1**steps)
        v_hat=v[k]/(1-beta2**steps)
        params[k]-=config.LR*m_hat/(np.sqrt(v_hat)+adam_eps)
    if  steps%100==0 or steps==1:
        print(f"Step: {steps:3d}/{config.STEPS}|Loss:{loss:.4f}")
np.savez(config.SAVE_WEIGHT,**params)
with open(config.SAVE_VOCAB,"w",encoding="utf-8") as f:
    json.dump({"word2id":word2id,"id2word":id2word,"block":BLOCK,"D":config.DIMESTIONS},f)  
print(f"Saved weights -> {config.SAVE_WEIGHT} and vocab -> {config.SAVE_VOCAB}")          

try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        plt.plot(cost, linewidth=1.2)
        plt.title("Pure NumPy Mini-GPT: Loss vs. Step")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("loss_np.png", dpi=150)
        print("Saved plot -> loss_np.png")
except ImportError:
        pass
