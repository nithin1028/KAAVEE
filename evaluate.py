
import torch
import torch.nn as nn
import torch.nn.functional as F
checkpoint = torch.load("my_embeddings.pt", weights_only=False)
embeddings = checkpoint["embedding"]  
word2id = checkpoint["word2id"]
id2word = checkpoint["id2word"]
#Normalsation v_normal=v/norm(v)
norm_embeddings = F.normalize(embeddings, p=2, dim=1)
def find_nearest(word, top_k=5):
    if word not in word2id:
        print(f"'{word}' not in vocabulary.")
        return
    query_id = word2id[word]
    query_vec = norm_embeddings[query_id]                  
    similarities = torch.matmul(norm_embeddings, query_vec) 

    top_scores, top_ids = torch.topk(similarities, top_k + 1)
    print(f"\nNearest words to '{word}':")
    for score, idx in zip(top_scores[1:], top_ids[1:]):    
        print(f"  {id2word[idx.item()]:<15} (cosine sim: {score.item():.3f})")
if __name__ == "__main__":
    for test_word in ["family", "love", "student", "girl"]:
        find_nearest(test_word)
    my_model_embedding_layer = nn.Embedding.from_pretrained(
        embeddings,
        freeze=False,  
    )
    sample_sentence_ids = torch.tensor([[word2id.get("the", 0), word2id.get("king", 0)]])
    vectors = my_model_embedding_layer(sample_sentence_ids)
    print("\nOutput tensor shape for your model:", vectors.shape)  