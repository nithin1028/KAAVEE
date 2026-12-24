import json
import os
import re
import numpy as np
DATA_FILE = "data.txt"          # Put any .txt dataset here (optional)
BLOCK = 16                      # Context window (max words seen at once)
D = 100                         # Embedding dimension (divisible by N_HEADS)
N_HEADS = 10                    # Parallel attention heads
N_LAYERS = 2                    # Stacked Transformer blocks
H = 64                          # FFN hidden size
STEPS = 1500                    # Training iterations
LR_MAX = 0.01                   # Peak learning rate (decays with cosine schedule)
LR_MIN = 0.001                  # Final learning rate
MAX_GRAD_NORM = 1.0             # Gradient clipping threshold
EVAL_EVERY = 100                # Print & check validation loss every N steps
SAVE_WEIGHTS = "mini_gpt_best.npz"
SAVE_VOCAB = "vocab.json"
assert D % N_HEADS == 0, "D must be divisible by N_HEADS"
HEAD_DIM = D // N_HEADS
np.random.seed(42)

# 1. DATA & TOKENIZER 
DEFAULT_TEXT = """
the king ruled the kingdom with wisdom and power .
the queen ruled the castle with grace and love .
the king and the queen lived in the royal castle .
the prince walked in the garden near the river .
the knight rode a horse to the old castle .
the river flowed beside the green forest and the village .
the people loved the wise king and the kind queen .
the young prince wanted to be a brave knight .
"""
if os.path.exists(DATA_FILE):
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        raw_text = f.read()
    print(f"Loaded dataset from {DATA_FILE}")
else:
    raw_text = DEFAULT_TEXT
    print("Using built-in sample text (add a data.txt file for better predictions).")

words = re.findall(r"[a-z]+|[.,!?]", raw_text.lower())
vocab = sorted(set(words))
word2id = {w: i for i, w in enumerate(vocab)}
id2word = {str(i): w for i, w in enumerate(vocab)}
all_data = np.array([word2id[w] for w in words], dtype=np.int64)
V = len(vocab)

# 90% train / 10% validation split
split = int(0.9 * len(all_data))
train_data = all_data[:split]
val_data = all_data[split:]
BLOCK = min(BLOCK, len(val_data) - 2, len(train_data) - 2)
print(f"Vocab: {V} | Train tokens: {len(train_data)} | Val tokens: {len(val_data)} | Block: {BLOCK}")

#PARAMETERS
def init_mat(r, c, s=0.05):
    return np.random.randn(r, c) * s
params = {
    "E_tok": init_mat(V, D, 0.1),   
    "E_pos": init_mat(BLOCK, D, 0.05),
    "gf": np.ones(D), "btf": np.zeros(D),
    "b_lm": np.zeros(V),
}
for i in range(N_LAYERS):
    params[f"L{i}_g1"] = np.ones(D)
    params[f"L{i}_bt1"] = np.zeros(D)
    params[f"L{i}_Wq"] = init_mat(D, D)
    params[f"L{i}_Wk"] = init_mat(D, D)
    params[f"L{i}_Wv"] = init_mat(D, D)
    params[f"L{i}_Wo"] = init_mat(D, D)
    params[f"L{i}_g2"] = np.ones(D)
    params[f"L{i}_bt2"] = np.zeros(D)
    params[f"L{i}_W1"] = init_mat(D, H)
    params[f"L{i}_b1"] = np.zeros(H)
    params[f"L{i}_W2"] = init_mat(H, D)
    params[f"L{i}_b2"] = np.zeros(D)

#MATH HELPERS 
def softmax(x):
    xs = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(xs)
    return e / np.sum(e, axis=-1, keepdims=True)
def layernorm_fwd(x, g, b, eps=1e-5):
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.var(x, axis=-1, keepdims=True)
    si = 1.0 / np.sqrt(v + eps)
    xh = (x - m) * si
    return g * xh + b, (xh, si, g)
def layernorm_bwd(dy, c):
    xh, si, g = c
    N = dy.shape[-1]
    dg, db = np.sum(dy * xh, axis=0), np.sum(dy, axis=0)
    dxh = dy * g
    dx = (1.0 / N) * si * (
        N * dxh
        - np.sum(dxh, axis=-1, keepdims=True)
        - xh * np.sum(dxh * xh, axis=-1, keepdims=True)
    )
    return dx, dg, db
def gelu_fwd(x):
    k = np.sqrt(2.0 / np.pi)
    u = k * (x + 0.044715 * (x ** 3))
    th = np.tanh(u)
    return 0.5 * x * (1.0 + th), (x, th, k)
def gelu_bwd(dy, c):
    x, th, k = c
    du_dx = k * (1.0 + 3.0 * 0.044715 * (x ** 2))
    dx = 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th ** 2) * du_dx
    return dy * dx
def clip_grads(grads, max_norm):
    total_sq = sum(np.sum(g ** 2) for g in grads.values())
    total_norm = np.sqrt(total_sq)
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for k in grads:
            grads[k] *= scale
    return grads
def cosine_lr(step, total_steps, lr_max, lr_min):
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + np.cos(np.pi * step / total_steps))

# FORWARD PASS 
def forward(x_ids, targets=None, p=params):
    T = len(x_ids)
    pos_ids = np.arange(T)
    x = p["E_tok"][x_ids] + p["E_pos"][pos_ids]
    mask = np.tril(np.ones((T, T)))
    scale = np.sqrt(HEAD_DIM)
    block_caches = []
    for i in range(N_LAYERS):
        # Pre-LN + Multi-Head Causal Self-Attention + Residual
        n1, c_ln1 = layernorm_fwd(x, p[f"L{i}_g1"], p[f"L{i}_bt1"])
        Q = n1 @ p[f"L{i}_Wq"]
        K = n1 @ p[f"L{i}_Wk"]
        Val = n1 @ p[f"L{i}_Wv"]
        Q_h = Q.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
        K_h = K.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
        V_h = Val.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
        scores = (Q_h @ K_h.transpose(0, 2, 1)) / scale
        attn = softmax(np.where(mask == 1, scores, -1e9))
        ctx = (attn @ V_h).transpose(1, 0, 2).reshape(T, D)
        x1 = x + (ctx @ p[f"L{i}_Wo"])

        # Pre-LN + FFN (GELU) + Residual
        n2, c_ln2 = layernorm_fwd(x1, p[f"L{i}_g2"], p[f"L{i}_bt2"])
        h_pre = n2 @ p[f"L{i}_W1"] + p[f"L{i}_b1"]
        h, c_gelu = gelu_fwd(h_pre)
        x = x1 + (h @ p[f"L{i}_W2"] + p[f"L{i}_b2"])

        block_caches.append((c_ln1, n1, Q_h, K_h, V_h, attn, ctx, c_ln2, n2, c_gelu, h))

    # Final LN + Weight-Tied Output Head (W_lm = E_tok.T)
    nf, c_lnf = layernorm_fwd(x, p["gf"], p["btf"])
    logits = nf @ p["E_tok"].T + p["b_lm"]
    probs = softmax(logits)

    loss = None
    if targets is not None:
        loss = -np.mean(np.log(probs[np.arange(T), targets] + 1e-12))

    cache = (x_ids, pos_ids, mask, scale, block_caches, c_lnf, nf, probs, targets)
    return logits, loss, cache
def backward(cache):
    x_ids, pos_ids, mask, scale, block_caches, c_lnf, nf, probs, targets = cache
    T = len(x_ids)
    grads = {k: np.zeros_like(v) for k, v in params.items()}

    # Cross-Entropy + Softmax + Weight-Tied Output Head + Final LN
    dl = probs.copy()
    dl[np.arange(T), targets] -= 1.0
    dl /= T
    grads["E_tok"] += dl.T @ nf
    grads["b_lm"] = np.sum(dl, axis=0)
    d_x, grads["gf"], grads["btf"] = layernorm_bwd(dl @ params["E_tok"], c_lnf)

    # Backprop through stacked blocks in reverse order
    for i in reversed(range(N_LAYERS)):
        c_ln1, n1, Q_h, K_h, V_h, attn, ctx, c_ln2, n2, c_gelu, h = block_caches[i]
        d_x1 = d_x.copy()
        grads[f"L{i}_W2"] = h.T @ d_x
        grads[f"L{i}_b2"] = np.sum(d_x, axis=0)
        d_hp = gelu_bwd(d_x @ params[f"L{i}_W2"].T, c_gelu)
        grads[f"L{i}_W1"] = n2.T @ d_hp
        grads[f"L{i}_b1"] = np.sum(d_hp, axis=0)
        dx1_ln, grads[f"L{i}_g2"], grads[f"L{i}_bt2"] = layernorm_bwd(d_hp @ params[f"L{i}_W1"].T, c_ln2)
        d_x1 += dx1_ln
        d_x0 = d_x1.copy()
        grads[f"L{i}_Wo"] = ctx.T @ d_x1
        d_ctx_h = (d_x1 @ params[f"L{i}_Wo"].T).reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
        d_attn = d_ctx_h @ V_h.transpose(0, 2, 1)
        d_V_h = attn.transpose(0, 2, 1) @ d_ctx_h
        dot = np.sum(d_attn * attn, axis=-1, keepdims=True)
        d_scores = np.where(mask == 1, attn * (d_attn - dot), 0.0) / scale
        d_Q = (d_scores @ K_h).transpose(1, 0, 2).reshape(T, D)
        d_K = (d_scores.transpose(0, 2, 1) @ Q_h).transpose(1, 0, 2).reshape(T, D)
        d_V = d_V_h.transpose(1, 0, 2).reshape(T, D)
        grads[f"L{i}_Wq"] = n1.T @ d_Q
        grads[f"L{i}_Wk"] = n1.T @ d_K
        grads[f"L{i}_Wv"] = n1.T @ d_V
        d_n1 = d_Q @ params[f"L{i}_Wq"].T + d_K @ params[f"L{i}_Wk"].T + d_V @ params[f"L{i}_Wv"].T
        dx0_ln, grads[f"L{i}_g1"], grads[f"L{i}_bt1"] = layernorm_bwd(d_n1, c_ln1)
        d_x = d_x0 + dx0_ln

    # Add embedding input gradients
    np.add.at(grads["E_tok"], x_ids, d_x)
    np.add.at(grads["E_pos"], pos_ids, d_x)
    return grads

def estimate_loss(dataset, samples=10):
    losses = []
    for _ in range(samples):
        s = np.random.randint(0, len(dataset) - BLOCK - 1)
        _, l, _ = forward(dataset[s : s + BLOCK], dataset[s + 1 : s + BLOCK + 1])
        losses.append(l)
    return float(np.mean(losses))
if __name__ == "__main__":
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(w) for k, w in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best_val = float("inf")
    eval_steps, train_hist, val_hist = [], [], []
    for step in range(1, STEPS + 1):
        s = np.random.randint(0, len(train_data) - BLOCK - 1)
        _, loss, cache = forward(train_data[s : s + BLOCK], train_data[s + 1 : s + BLOCK + 1])
        grads = clip_grads(backward(cache), MAX_GRAD_NORM)
        lr = cosine_lr(step, STEPS, LR_MAX, LR_MIN)
        for k in params:
            m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
            v[k] = beta2 * v[k] + (1 - beta2) * (grads[k] ** 2)
            m_hat = m[k] / (1 - beta1 ** step)
            v_hat = v[k] / (1 - beta2 ** step)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        if step == 1 or step % EVAL_EVERY == 0:
            tl = estimate_loss(train_data)
            vl = estimate_loss(val_data)
            eval_steps.append(step)
            train_hist.append(tl)
            val_hist.append(vl)
            print(f"Step {step:4d}/{STEPS} | LR: {lr:.5f} | Train: {tl:.4f} | Val: {vl:.4f}")
            if vl < best_val:
                best_val = vl
                np.savez(SAVE_WEIGHTS, **params)
                with open(SAVE_VOCAB, "w", encoding="utf-8") as f:
                    json.dump({
                        "word2id": word2id,
                        "id2word": id2word,
                        "block": BLOCK,
                        "D": D,
                        "n_heads": N_HEADS,
                        "n_layers": N_LAYERS,
                    }, f)
                print(f"   -> Saved best model to {SAVE_WEIGHTS} (val={vl:.4f})")
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        plt.plot(eval_steps, train_hist, label="Train Loss", linewidth=1.8)
        plt.plot(eval_steps, val_hist, label="Val Loss", linewidth=1.8)
        plt.title(f" GPT ({N_LAYERS}L, {N_HEADS}H, GELU, Weight-Tied)")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("loss_np.png", dpi=150)
        print("Saved plot -> loss_np.png")
    except ImportError:
        pass