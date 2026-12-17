import numpy as np 
import torch 
checkpoint=torch.load("my_embedding.pt",weights_only=False)
pretrained_E=checkpoint["embedding"].detach().cpu().numpy().astype(np.float64)
word2id=checkpoint["word2id"]
id2word=checkpoint["id2word"]
V,D=pretrained_E.shapeLLLlLLLLøøø