# Transformer & Embedding — Build an AI Model from Scratch

> **Project Theme:** A hands-on, from-scratch educational project built to help students understand how **Word Embeddings** and **Transformer Language Models (LLMs)** work internally—combining **Probability, Statistics, Calculus, NumPy, and PyTorch**.

---

## Tech Stack & Foundations

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Skip--Gram-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Pure%20Transformer-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualizations-11557C?style=for-the-badge)

- **Mathematics Used:** Probability (negative sampling unigram distribution, softmax probabilities), Statistics (variance & normalization in LayerNorm, cosine similarity), and Calculus (manual backpropagation gradients through attention, GELU, LayerNorm, and cross-entropy loss).
- **Research Foundations:** Word2Vec (Skip-Gram with Negative Sampling), *Attention Is All You Need* (Transformer), and *BERT* concepts.

---

## Project Split Overview (LLM vs. Embedding)

<table width="100%">
<tr>
<th width="50%">Left Side: LLM (Transformer)</th>
<th width="50%">Right Side: Word Embedding (Word2Vec)</th>
</tr>
<tr>
<td valign="top">

- **Folder:** `LLM/`
- **Core Idea:** Causal GPT-style Transformer written in **pure NumPy** (manual forward & backward pass).
- **Research Papers:** *Attention Is All You Need*, *BERT*.
- **Dataset:** Reads custom text from `data.txt` (add more text for better results) or falls back to built-in sample text.
- **Note:** Small educational model; larger models can leverage multi-GPU training/inference for speed and scale.
- **Train Command:** `python -m LLM.Transformer` (or `./train_llm.sh`)
- **Run / Chat Command:** `python -m LLM.Train_model` (or `./run_llm.sh`)
- **Output Plot:** `loss_np.png`

</td>
<td valign="top">

- **Folder:** `Embedding/`
- **Core Idea:** Skip-Gram with Negative Sampling in **PyTorch** to learn dense word vectors, find nearest words, measure word-to-word relationships, and study contextual/grammatical patterns.
- **Research Paper:** *Word2Vec* (Mikolov et al.).
- **Dataset:** Trained using Hugging Face **WikiText-103** (`Salesforce/wikitext`, `wikitext-103-raw-v1`), or adaptable to your own corpus.
- **Train Command:** `python -m Embedding.Loss` (or `./train_embedding.sh`)
- **Evaluate Command:** `python -m Embedding.evaluate` (or `./eval_embedding.sh`)
- **Output Plots:** `nearest_words_plot.png` & `nearest_words_3d.png`

</td>
</tr>
</table>

---

## 1. Word Embedding (`Embedding/`)

The `Embedding` module trains custom word vectors from scratch using **Word2Vec (Skip-Gram with Negative Sampling)**. These embeddings capture semantic and grammatical relationships between words, allowing you to measure similarity between two words and find the nearest neighboring words in vector space.

### How It Works
- **Data Pipeline (`Embedding/wordembedding.py`):** Loads WikiText-103 from Hugging Face (`Salesforce/wikitext`, `wikitext-103-raw-v1`), cleans lowercase alphabetic tokens, filters words by minimum frequency (`MIN_FREQ = 5`, `<UNK>` at index `0`), and builds `(center, context)` pairs with a symmetric context window (`WINDOW_SIZE = 2`).
- **Model & Training (`Embedding/Loss.py`):** Dual-embedding `SkipGramNegativeSampiling` (`input_embed` and `output_embed`) trained with Negative Sampling loss using $P_n(w) \propto f(w)^{0.75}$ and Adam optimizer, saving weights to `my_embeddings.pt`.
- **Configuration (`Embedding/config.py`):** `EMBED_DIM = 64`, `WINDOW_SIZE = 2`, `NUM_NEGATIVES = 5`, `MIN_FREQ = 5`, `BATCH_SIZE = 512`, `EPOCHS = 3`, `LEARNING_RATE = 0.003`, `MAX_SENTENCES = 15000`.
- **Evaluation (`Embedding/evaluate.py`):** Loads `my_embeddings.pt`, L2-normalizes embeddings, and computes cosine similarity to retrieve top-$k$ nearest words.

### How to Train & Run Embedding

```bash
# Train the word embeddings on Hugging Face WikiText-103
python -m Embedding.Loss
# or using the shell script:
./train_embedding.sh

# Evaluate and inspect nearest words
python -m Embedding.evaluate
# or using the shell script:
./eval_embedding.sh
```

### Embedding Output Visualizations

<table width="100%">
<tr>
<th width="50%">2D PCA Nearest Word Map</th>
<th width="50%">3D PCA Nearest Word Map</th>
</tr>
<tr>
<td align="center"><img src="nearest_words_plot.png" alt="Nearest Word Embeddings 2D PCA" /></td>
<td align="center"><img src="nearest_words_3d.png" alt="Nearest Word Embeddings 3D PCA" /></td>
</tr>
</table>

### Embedding References
- **Word2Vec Paper:** [Efficient Estimation of Word Representations in Vector Space (Mikolov et al., 2013)](https://arxiv.org/abs/1301.3781)
- **Negative Sampling Paper:** [Distributed Representations of Words and Phrases and their Compositionality (Mikolov et al., 2013)](https://arxiv.org/abs/1310.4546)
- **Dataset:** [Hugging Face — Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)

---

## 2. LLM / Transformer (`LLM/`)

The `LLM` module implements a **GPT-style causal Transformer from scratch using pure NumPy**—including every matrix multiplication, attention mask, LayerNorm, GELU activation, and analytical backpropagation gradient.

### How It Works
- **Architecture (`LLM/Transformer.py`):** 2 stacked Transformer blocks (`N_LAYERS = 2`), 10 attention heads (`N_HEADS = 10`), embedding size `D = 100`, context window `BLOCK = 16`, FFN hidden size `H = 64`, Pre-LayerNorm, GELU, and a weight-tied language modeling head (`E_tok.T`).
- **Optimization:** Manual backpropagation (`backward()`), gradient clipping (`MAX_GRAD_NORM = 1.0`), cosine learning-rate decay (`LR_MAX = 0.01` to `LR_MIN = 0.001`), and Adam optimizer over `STEPS = 1500`. Saves the best validation checkpoint to `mini_gpt_best.npz`, vocabulary metadata to `vocab.json`, and loss curve to `loss_np.png`.
- **Training Data & Scaling:** Add your own corpus in `data.txt` in the project root—providing more text significantly improves generation quality. This implementation is a compact single-process model for learning; production-scale Transformers use multi-GPU training and inference to process larger datasets and parameters efficiently.
- **Interactive Generation (`LLM/Train_model.py`):** Loads `mini_gpt_best.npz` and `vocab.json` to generate next-token predictions from your prompt using temperature and top-$k$ sampling.

### How to Train & Run LLM

```bash
# Train the Pure NumPy Transformer (saves mini_gpt_best.npz, vocab.json, loss_np.png)
python -m LLM.Transformer
# or using the shell script:
./train_llm.sh

# Run interactive text generation
python -m LLM.Train_model
# or using the shell script:
./run_llm.sh
```

### LLM Training Output (`loss_np.png`)

![GPT Train and Validation Loss](loss_np.png)

### LLM References
- **Transformer Paper:** [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- **BERT Paper:** [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (Devlin et al., 2018)](https://arxiv.org/abs/1810.04805)

---

## Project Structure

```text
kavi/
├── Embedding/
│   ├── config.py             # Hyperparameters for Word2Vec training
│   ├── wordembedding.py      # WikiText-103 loader, tokenizer, SkipGramDataset
│   ├── Loss.py               # SkipGramNegativeSampiling model & training loop
│   └── evaluate.py           # Cosine-similarity nearest-word evaluation
├── LLM/
│   ├── Transformer.py        # Pure NumPy GPT training & backprop
│   └── Train_model.py        # Interactive prompt text generation
├── train_embedding.sh        # Shell script -> python -m Embedding.Loss
├── eval_embedding.sh         # Shell script -> python -m Embedding.evaluate
├── train_llm.sh              # Shell script -> python -m LLM.Transformer
├── run_llm.sh                # Shell script -> python -m LLM.Train_model
├── nearest_words_plot.png    # 2D PCA embedding plot
├── nearest_words_3d.png      # 3D PCA embedding plot
├── loss_np.png               # LLM train/validation loss curve
└── README.md
```

---

## Copyright

**Copyright © Nithin.** All rights reserved.
