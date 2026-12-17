# Copy right reserved by Nithin 

## Word Embeddings (Skip-Gram with Negative Sampling)

This module implements custom word embeddings trained from scratch using PyTorch on the WikiText-103 dataset (`Salesforce/wikitext`, `wikitext-103-raw-v1`).

### Overview
- **Data Preprocessing (`Embedding/wordembedding.py`):** Cleans raw text into lowercase alphabetic sequences, builds a vocabulary filtered by minimum frequency (`MIN_FREQ = 5`, with `<UNK>` at index `0`), and generates `(center, context)` Skip-Gram pairs with a symmetric window (`WINDOW_SIZE = 2`).
- **Model & Loss (`Embedding/Loss.py`):** Uses a dual-embedding `SkipGramNegativeSampiling` architecture (`input_embed` and `output_embed`) trained with Negative Sampling loss using a unigram distribution raised to the `0.75` power ($P_n(w) \propto f(w)^{0.75}$).
- **Configuration (`Embedding/config.py`):** `EMBED_DIMS = 68`, `WINDOW_SIZE = 2`, `NUM_NEGATIVES = 5`, `BATCH_SIZE = 512`, `LEARNING_RATE = 0.003`, `MAX_SENTENCES = 15000`.
- **Evaluation (`Embedding/evaluate.py`):** Loads `my_embeddings.pt`, L2-normalizes the learned vectors, and retrieves top-$k$ nearest neighbors via cosine similarity.

### Embedding Visualizations (PCA)

#### 2D PCA Projection
![Nearest Word Embeddings 2D PCA](nearest_words_plot.png)

#### 3D PCA Projection
![Nearest Word Embeddings 3D PCA](nearest_words_3d.png)
