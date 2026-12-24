from functorch import dim
import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from Embedding.wordembedding import load_and_clean,build_vocab,negative_sampling_propability
from Embedding.wordembedding import SkipGramDataset
try:
    from Embedding import config
except ImportError:
    import config
from torch.utils.data import DataLoader
class SkipGramNegativeSampiling(nn.Module):
    def __init__(self,vocab_size,embed_dims):
        super().__init__()
        self.input_embed=nn.Embedding(vocab_size,embed_dims)
        self.output_embed=nn.Embedding(vocab_size,embed_dims)
        init_size=0.5/embed_dims
        self.input_embed.weight.data.uniform_(-init_size,init_size)
        self.output_embed.weight.data.uniform_(-init_size,init_size)
    def forward(self,center_embed,pos_embed,neg_embed):
        #formula L=(-1/B)sum(log(u.v)+log(-u.v))
        u=self.input_embed(center_embed)
        v_pos=self.output_embed(pos_embed)
        v_neg= self.output_embed(neg_embed)
        pos_score=torch.sum(u*v_pos,dim=1)
        pos_loss=F.logsigmoid(pos_score)
        neg_score=torch.bmm(v_neg,u.unsqueeze(2)).squeeze(2)
        neg_loss=F.logsigmoid(-neg_score).sum(dim=1)
        return -(pos_loss+neg_loss).mean()
def train():
    print("1. Loading and cleaning wikitext...")
    sentence=load_and_clean()
    print("2. Build vocabulary")
    encoded_sentence,word2id,id2word,counts=build_vocab(sentence)
    vocab_size=len(word2id)
    print(f"   Sentences: {len(encoded_sentence)} | Vocab size: {vocab_size}")
    print("3. Generating (center, context) training pairs...")
    dataset=SkipGramDataset(encoded_sentence,window_size=config.WINDOW_SIZE)
    loader=DataLoader(dataset,batch_size=config.BATCH_SIZE,shuffle=True)
    neg_probs=negative_sampling_propability(counts)
    print(f"   Total training pairs: {len(dataset):,}")
    model=SkipGramNegativeSampiling(vocab_size,config.EMBED_DIM).to(config.DEVICE)
    optimister=torch.optim.Adam(model.parameters(),lr=config.LEARNING_RATE)
    print(f"4. Training on {config.DEVICE} for {config.EPOCHS} epochs...")
    for epoch in range(1,config.EPOCHS):
        total_loss=0
        for state ,(center,pos) in enumerate(loader):
            batch_len=center.size(0)
            neg=torch.multinomial(
                 neg_probs,num_samples=batch_len*config.NUM_NEGATIVES,
                 replacement=True 
            ).view(batch_len,config.NUM_NEGATIVES)
            center=center.to(config.DEVICE)
            pos= pos.to(config.DEVICE)
            neg= neg.to(config.DEVICE)

            optimister.zero_grad()
            loss=model(center,pos,neg)
            loss.backward()
            optimister.step()
            total_loss+=loss
    avg_loss=total_loss/len(loader)
    print(f"   Epoch {epoch}/{config.EPOCHS} | Avg Loss: {avg_loss:.4f}")
    torch.save(
        {
            "embedding":model.input_embed.weight.detach().cpu(),
            "word2id":word2id,
            "id2word":id2word
        },"my_embeddings.pt"
    ) 
    print("5. Saved trained embeddings to my_embeddings.pt") 
if __name__=="__main__":
        train()     

    


     