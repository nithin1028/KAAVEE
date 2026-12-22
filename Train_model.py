import json
import re
import numpy as np
# Load weights & vocabulary (pure NumPy + JSON)
weights = np.load("mini_gpt.npz")
params = {k: weights[k] for k in weights.files}
with open("vocab.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
word2id = meta["word2id"]
id2word = {int(k): v for k, v in meta["id2word"].items()}
BLOCK = meta["block"]
D = meta["D"]
V = len(word2id)
def softmax(x):
    xs = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(xs)
    return e / np.sum(e, axis=-1, keepdims=True)
def layernorm(x, gamma, beta, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta
def forward(x_ids):
    T = len(x_ids)
    x0 = params["E_tok"][x_ids] + params["E_pos"][np.arange(T)]
    n1 = layernorm(x0, params["g1"], params["bt1"])
    Q, K, Val = n1 @ params["W_q"], n1 @ params["W_k"], n1 @ params["W_v"]
    scores = (Q @ K.T) / np.sqrt(D)
    mask = np.tril(np.ones((T, T)))
    attn = softmax(np.where(mask == 1, scores, -1e9))
    x1 = x0 + ((attn @ Val) @ params["W_o"])
    n2 = layernorm(x1, params["g2"], params["bt2"])
    h = np.maximum(0.0, n2 @ params["W1"] + params["b1"])
    x2 = x1 + (h @ params["W2"] + params["b2"])
    nf = layernorm(x2, params["gf"], params["btf"])
    return nf @ params["W_lm"] + params["b_lm"]
def generate(prompt, max_new_tokens=15, temperature=0.7, top_k=5):
    tokens = re.findall(r"[a-z]+|[.,!?]", prompt.lower())
    ids = [word2id[w] for w in tokens if w in word2id]
    if not ids:
        return "(Prompt words not found in vocabulary.)"
    for _ in range(max_new_tokens):
        logits = forward(np.array(ids[-BLOCK:], dtype=np.int64))[-1] / temperature
        # Top-K filtering
        top_idx = np.argsort(logits)[-top_k:]
        probs = softmax(logits[top_idx])
        next_id = int(np.random.choice(top_idx, p=probs))
        ids.append(next_id)
    return " ".join(id2word[i] for i in ids)
print("Pure NumPy GPT loaded! Type a prompt (or 'quit' to exit).\n")
while True:
    prompt = input("You: ").strip()
    if prompt.lower() in ("quit", "exit"):
        break
    print("Model:", generate(prompt), "\n")