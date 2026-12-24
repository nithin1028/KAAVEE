
import torch
EMBED_DIM = 64          # Vector size (d) for each word
WINDOW_SIZE = 2         # Look 2 words left and 2 words right
NUM_NEGATIVES = 5       # Number of random wrong words (K) per pair
MIN_FREQ = 5            # Ignore words appearing fewer than 5 times
BATCH_SIZE = 512        # Training pairs per gradient update
EPOCHS = 3              # Full passes over the dataset
LEARNING_RATE = 0.003   # Step size (eta) for Adam optimizer
MAX_SENTENCES = 15000   # Set to None to use all ~36k rows of WikiText-2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"