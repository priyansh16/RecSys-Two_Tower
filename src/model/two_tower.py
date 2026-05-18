import torch
import torch.nn as nn
import torch.nn.functional as F

class UserTower(nn.Module):
    """
    Encodes a user via their session history (sequence of item IDs).
    This is the 'left tower' - learns user intent from context.
    """
    def __init__(self, n_items, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.item_embed = nn.Embedding(n_items, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.proj = nn.Linear(hidden_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, context_items):
        # context_items: (batch, seq_len)
        x = self.item_embed(context_items)          # (batch, seq, embed_dim)
        _, hidden = self.gru(x)                     # hidden: (1, batch, hidden_dim)
        out = self.proj(hidden.squeeze(0))          # (batch, embed_dim)
        return self.norm(out)

class ItemTower(nn.Module):
    """
    Encodes a candidate item.
    This is the 'right tower' - learns item representations.
    """
    def __init__(self, n_items, embed_dim=64):
        super().__init__()
        self.item_embed = nn.Embedding(n_items, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, item_ids):
        return self.norm(self.item_embed(item_ids))

class TwoTowerModel(nn.Module):
    def __init__(self, n_items, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.user_tower = UserTower(n_items, embed_dim, hidden_dim)
        self.item_tower = ItemTower(n_items, embed_dim)
    
    def forward(self, context_items, target_items):
        user_emb = self.user_tower(context_items)   # (batch, embed_dim)
        item_emb = self.item_tower(target_items)    # (batch, embed_dim)
        # Dot product similarity
        scores = (user_emb * item_emb).sum(dim=-1)
        return scores
    
    def get_user_embedding(self, context_items):
        with torch.no_grad():
            return self.user_tower(context_items)
    
    def get_all_item_embeddings(self):
        n_items = self.item_tower.item_embed.num_embeddings
        all_ids = torch.arange(n_items)
        with torch.no_grad():
            return self.item_tower(all_ids)