import numpy as np 
import torch 
import config
import matplotlib.pyplot as plt
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Running on device:", device)
checkpoint=torch.load("my_embeddings.pt",weights_only=False)
pretrained_E=checkpoint["embedding"].detach().cpu().numpy().astype(np.float64)
word2id=checkpoint["word2id"]
id2word=checkpoint["id2word"]
V,D=pretrained_E.shape
print(f"Loaded my_embeddings.pt -> Vocab: {V}, Embed Dim: {D}")
np.savez("my_embedding.npz",embedding=pretrained_E)
text = """
the king ruled the kingdom with wisdom and power
the queen ruled the castle with Ö and love
the king and the queen lived in the royal castle
the prince walked in the garden near the river
the knight rode a horse to the old castle
the river flowed beside the green forest and the village
the people loved the wise king and the kind queen
the young prince wanted to be a brave knight
"""
word=text.split()
data=np.array([word2id.get(w,0) for w in word],dtype=np.int64)

def init_mat(row,col,scale=0.1):
    return np.random.randn(row,col)*scale
params={
        "E_tok":pretrained_E.copy(),
        "E_pos":init_mat(config.CONTEXT_WINOW_SIZE,D,0.1),
        "W_q":init_mat(D,D),
        "W_k":init_mat(D,D),
        "W_v":init_mat(D,D),
        "W_o":init_mat(D,D),
        "W1":init_mat(D,config.HIDDEN_LAYERS),
        "W2":init_mat(config.HIDDEN_LAYERS,D),
        "b1":np.zeros(config.HIDDEN_LAYERS),
        "b2":np.zeros(D),
        "W_lm":init_mat(D,V,0.05),
        "b_lm":np.zeros(V)     
}    
def softmax(x):
    x_shift=x-np.max(x,axis=-1,keepdims=True)
    e=np.exp(x_shift)
    return e/np.sum(e,axis=-1,keepdims=True)
def forward_propagation(x_ids,target=None):
    T=len(x_ids)
    pos_ids=np.arange(T)
    x0=params["E_tok"][x_ids]+params["E_pos"][pos_ids]
    QUERY=x0@params["W_q"]
    KEY=x0@params["W_k"]    
    VALUE=x0@params["W_v"]
    #Masking
    scale=np.sqrt(D)
    score=(QUERY@KEY.T)/scale
    mask=np.tril(np.ones((T,T)))
    attenction=softmax(np.where(mask==1,score,-1e9))
    ctx=attenction@VALUE
    x1=x0+(ctx@params["W_o"])
    h_per=x1@params["W1"]+params["b1"]
    h=np.maximum(0.0,h_per)
    x2=x1+(h@params["W2"]+params["b2"])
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
    grads["W_lm"]=x2.T@d_logits
    grads["b_lm"]=np.sum(d_logits,axis=0)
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
# Training 
m={k:np.zeros_like(v) for k ,v in params.items()}
v={k:np.zeros_like(w) for k, w in params.items()}
beta1,beta2,adam_eps=0.9,0.99,1e-9
cost=[]
step=[]
for steps in range(1,config.STEPS+1):
    start=np.random.randint(0,len(data)-config.CONTEXT_WINOW_SIZE)
    x_ids=data[start:start+config.CONTEXT_WINOW_SIZE]
    y_ids=data[start+1:start+config.CONTEXT_WINOW_SIZE+1]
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
        print(f"Step{steps:3d}/{config.STEPS}|Loss:{loss}")
def generate(prompt,max_new_token=20,temperature=0.7):
    ids=[word2id.get(w,0) for w in prompt.lower().split()]
    for _ in range(max_new_token):
        x_cond=ids[-config.CONTEXT_WINOW_SIZE:]
        _,logits,_=forward_propagation(x_cond)
        probs=softmax(logits[-1]/temperature)
        next_id=int(np.random.choice(V,p=probs))
        ids.append(next_id)
    return " ".join(id2word[i] for i in ids)                 
print("\n Generate:",generate("Who ruled kingdom",max_new_token=10,temperature=0.7))    
plt.figure(figsize=(8, 4))
plt.plot(step, cost, linewidth=1.8, color="#2575fc", label="Cross-Entropy Loss")
plt.title("Cost Function: Loss vs. Iteration")
plt.xlabel("Iteration (Step)")
plt.ylabel("Loss")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("loss_vs_iteration.png", dpi=150)
plt.show()
