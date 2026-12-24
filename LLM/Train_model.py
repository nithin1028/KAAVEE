import json
import re
import numpy as np
weights = np.load("mini_gpt_best.npz")
params = {k: weights[k] for k in weights.files}
with open("vocab.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
word2id = meta["word2id"]
id2word = {int(k): v for k, v in meta["id2word"].items()}
BLOCK = meta["block"]
D = meta["D"]
N_HEADS = meta["n_heads"]
N_LAYERS = meta["n_layers"]
HEAD_DIM = D // N_HEADS
def softmax(x):
    xs = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(xs)
    return e / np.sum(e, axis=-1, keepdims=True)
def layernorm(x, g, b, eps=1e-5):
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.var(x, axis=-1, keepdims=True)
    return g * (x - m) / np.sqrt(v + eps) + b
def gelu(x):
    k = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * (x ** 3))))
def forward(x_ids):
    T = len(x_ids)
    x = params["E_tok"][x_ids] + params["E_pos"][np.arange(T)]
    mask = np.tril(np.ones((T, T)))
    scale = np.sqrt(HEAD_DIM)
    for i in range(N_LAYERS):
        n1 = layernorm(x, params[f"L{i}_g1"], params[f"L{i}_bt1"])
        Q = n1 @ params[f"L{i}_Wq"]
        K = n1 @ params[f"L{i}_Wk"]
        Val = n1 @ params[f"L{i}_Wv"]
        Q_h = Q.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
        K_h = K.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
        V_h = Val.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
        scores = (Q_h @ K_h.transpose(0, 2, 1)) / scale
        attn = softmax(np.where(mask == 1, scores, -1e9))
        ctx = (attn @ V_h).transpose(1, 0, 2).reshape(T, D)
        x1 = x + (ctx @ params[f"L{i}_Wo"])
        n2 = layernorm(x1, params[f"L{i}_g2"], params[f"L{i}_bt2"])
        h = gelu(n2 @ params[f"L{i}_W1"] + params[f"L{i}_b1"])
        x = x1 + (h @ params[f"L{i}_W2"] + params[f"L{i}_b2"])
    nf = layernorm(x, params["gf"], params["btf"])
    return nf @ params["E_tok"].T + params["b_lm"]
def generate(prompt, max_new_tokens=20, temperature=0.7, top_k=5):
    tokens = re.findall(r"[a-z]+|[.,!?]", prompt.lower())
    ids = [word2id[w] for w in tokens if w in word2id]
    if not ids:
        return "(No prompt words found in vocabulary.)"
    for _ in range(max_new_tokens):
        logits = forward(np.array(ids[-BLOCK:], dtype=np.int64))[-1] / temperature
        k = min(top_k, len(logits))
        top_idx = np.argsort(logits)[-k:]
        probs = softmax(logits[top_idx])
        ids.append(int(np.random.choice(top_idx, p=probs)))
    return " ".join(id2word[i] for i in ids)
print(f"Loaded Pure NumPy GPT ({N_LAYERS}L, {N_HEADS}H). Type a prompt (or 'quit').\n")
while True:
    prompt = input("You: ").strip()
    if prompt.lower() in ("quit", "exit"):
        break
    print("Model:", generate(prompt), "\n")