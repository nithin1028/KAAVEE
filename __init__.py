import numpy as np
import torch  # Used ONLY once to read my_embeddings.pt into NumPy

# ---------------- 1. LOAD YOUR SAVED EMBEDDINGS ----------------
checkpoint = torch.load("my_embeddings.pt", weights_only=False)
pretrained_E = checkpoint["embedding"].detach().cpu().numpy().astype(np.float64)
word2id = checkpoint["word2id"]
id2word = checkpoint["id2word"]

V, D = pretrained_E.shape          # V = vocab size, D = your embedding dim (e.g., 64)
print(f"Loaded my_embeddings.pt -> Vocab: {V}, Embed Dim: {D}")

# Save a pure-NumPy copy so you never need torch to load it again
np.savez("my_embeddings.npz", embedding=pretrained_E)

# ---------------- 2. TRAINING TEXT (mapped to your word2id) ----------------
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

words = text.lower().split()
data = np.array([word2id.get(w, 0) for w in words], dtype=np.int64)

# Hyperparameters
H = 64                  # FFN hidden size
BLOCK = 6               # Context window (T)
LR = 0.01
STEPS = 400
FREEZE_EMBEDDINGS = False  # Set True to keep your Word2Vec vectors untouched
np.random.seed(42)

# ---------------- 3. PARAMETERS (reusing your E_tok!) ----------------
def init_mat(rows, cols, scale=0.1):
    return np.random.randn(rows, cols) * scale

params = {
    "E_tok": pretrained_E.copy(),        # <-- YOUR trained embeddings plugged in here!
    "E_pos": init_mat(BLOCK, D, 0.1),
    "W_q":   init_mat(D, D),
    "W_k":   init_mat(D, D),
    "W_v":   init_mat(D, D),
    "W_o":   init_mat(D, D),
    "W1":    init_mat(D, H),
    "b1":    np.zeros(H),
    "W2":    init_mat(H, D),
    "b2":    np.zeros(D),
    "W_lm":  init_mat(D, V, 0.05),
    "b_lm":  np.zeros(V),
}

def softmax(x):
    x_shift = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=-1, keepdims=True)

# ---------------- 4. FORWARD PASS ----------------
def forward(x_ids, targets=None):
    T = len(x_ids)
    pos_ids = np.arange(T)

    x0 = params["E_tok"][x_ids] + params["E_pos"][pos_ids]  # (T, D)

    Q = x0 @ params["W_q"]
    K = x0 @ params["W_k"]
    V_mat = x0 @ params["W_v"]

    scale = np.sqrt(D)
    scores = (Q @ K.T) / scale
    mask = np.tril(np.ones((T, T)))
    attn = softmax(np.where(mask == 1, scores, -1e9))

    ctx = attn @ V_mat
    x1 = x0 + (ctx @ params["W_o"])

    h_pre = x1 @ params["W1"] + params["b1"]
    h = np.maximum(0.0, h_pre)
    x2 = x1 + (h @ params["W2"] + params["b2"])

    logits = x2 @ params["W_lm"] + params["b_lm"]           # (T, V)
    probs = softmax(logits)

    loss = None
    if targets is not None:
        loss = -np.mean(np.log(probs[np.arange(T), targets] + 1e-12))

    cache = (x_ids, pos_ids, x0, Q, K, V_mat, scale, mask, attn, ctx,
             x1, h_pre, h, x2, probs, targets)
    return logits, loss, cache

# ---------------- 5. MANUAL BACKPROPAGATION ----------------
def backward(cache):
    (x_ids, pos_ids, x0, Q, K, V_mat, scale, mask, attn, ctx,
     x1, h_pre, h, x2, probs, targets) = cache
    T = len(x_ids)
    grads = {k: np.zeros_like(v) for k, v in params.items()}

    # Output + Cross-Entropy + Softmax
    d_logits = probs.copy()
    d_logits[np.arange(T), targets] -= 1.0
    d_logits /= T

    grads["W_lm"] = x2.T @ d_logits
    grads["b_lm"] = np.sum(d_logits, axis=0)
    d_x2 = d_logits @ params["W_lm"].T

    # Residual 2 + FFN
    d_x1 = d_x2.copy()
    grads["W2"] = h.T @ d_x2
    grads["b2"] = np.sum(d_x2, axis=0)
    d_h_pre = (d_x2 @ params["W2"].T) * (h_pre > 0)
    grads["W1"] = x1.T @ d_h_pre
    grads["b1"] = np.sum(d_h_pre, axis=0)
    d_x1 += d_h_pre @ params["W1"].T

    # Residual 1 + Causal Self-Attention
    d_x0 = d_x1.copy()
    grads["W_o"] = ctx.T @ d_x1
    d_ctx = d_x1 @ params["W_o"].T

    d_attn = d_ctx @ V_mat.T
    d_V = attn.T @ d_ctx

    dot = np.sum(d_attn * attn, axis=-1, keepdims=True)
    d_scores = np.where(mask == 1, attn * (d_attn - dot), 0.0) / scale

    d_Q = d_scores @ K
    d_K = d_scores.T @ Q

    grads["W_q"] = x0.T @ d_Q
    grads["W_k"] = x0.T @ d_K
    grads["W_v"] = x0.T @ d_V
    d_x0 += d_Q @ params["W_q"].T + d_K @ params["W_k"].T + d_V @ params["W_v"].T

    # Update your embeddings only if FREEZE_EMBEDDINGS is False
    if not FREEZE_EMBEDDINGS:
        np.add.at(grads["E_tok"], x_ids, d_x0)
    np.add.at(grads["E_pos"], pos_ids, d_x0)

    return grads

# ---------------- 6. MANUAL ADAM & TRAINING ----------------
m = {k: np.zeros_like(v) for k, v in params.items()}
v = {k: np.zeros_like(w) for k, w in params.items()}
beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

for step in range(1, STEPS + 1):
    start = np.random.randint(0, len(data) - BLOCK - 1)
    x_ids = data[start : start + BLOCK]
    y_ids = data[start + 1 : start + BLOCK + 1]

    _, loss, cache = forward(x_ids, y_ids)
    grads = backward(cache)

    for k in params:
        if k == "E_tok" and FREEZE_EMBEDDINGS:
            continue
        m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
        v[k] = beta2 * v[k] + (1 - beta2) * (grads[k] ** 2)
        m_hat = m[k] / (1 - beta1 ** step)
        v_hat = v[k] / (1 - beta2 ** step)
        params[k] -= LR * m_hat / (np.sqrt(v_hat) + adam_eps)

    if step % 100 == 0 or step == 1:
        print(f"Step {step:3d}/{STEPS} | Loss: {loss:.4f}")

# ---------------- 7. PREDICT / GENERATE TEXT ----------------
def generate(prompt, max_new_tokens=10, temperature=0.7):
    ids = [word2id.get(w, 0) for w in prompt.lower().split()]
    for _ in range(max_new_tokens):
        x_cond = np.array(ids[-BLOCK:], dtype=np.int64)
        logits, _, _ = forward(x_cond)
        probs = softmax(logits[-1] / temperature)
        next_id = int(np.random.choice(V, p=probs))
        ids.append(next_id)
    return " ".join(id2word[i] for i in ids)

print("\nGenerated:", generate("the king", max_new_tokens=10, temperature=0.7))