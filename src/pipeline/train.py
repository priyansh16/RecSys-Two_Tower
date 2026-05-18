import torch
import torch.nn.functional as F
import pickle
import faiss
from torch.utils.data import Dataset, DataLoader
from src.model.two_tower import TwoTowerModel

MAX_CTX = 6
TEMPERATURE = 0.1


class SessionDataset(Dataset):
    def __init__(self, sessions, n_items):
        self.sessions = sessions
        self.n_items = n_items
    
    def __len__(self):
        return len(self.sessions)
    
    def __getitem__(self, idx):
        s = self.sessions[idx]
        ctx = s["context"][-MAX_CTX:]
        pad = [0] * (MAX_CTX - len(ctx)) + ctx
        
        return {
            "context": torch.tensor(pad, dtype=torch.long),
            "target": torch.tensor(s["target"], dtype=torch.long),
        }


def train(epochs=20, batch_size=512, lr=1e-3):
    # ---- Load data ----
    with open("artifacts/train_sessions.pkl","rb") as f:
        train_sessions = pickle.load(f)

    with open("artifacts/meta.pkl","rb") as f:
        meta = pickle.load(f)

    n_items = meta["n_items"]

    # ---- Save model config ----
    meta["model_config"] = {
        "embed_dim": 128,
        "hidden_dim": 256,
        "max_ctx": MAX_CTX
    }

    # ---- Model ----
    model = TwoTowerModel(
        n_items=n_items,
        embed_dim=128,
        hidden_dim=256
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=5, gamma=0.5
    )

    train_dl = DataLoader(
        SessionDataset(train_sessions, n_items),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    # =========================
    # TRAINING LOOP
    # =========================
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch in train_dl:
            ctx = batch["context"]
            pos = batch["target"]

            # Normalize embeddings (critical)
            user_embs = F.normalize(model.user_tower(ctx), dim=-1)
            item_embs = F.normalize(model.item_tower(pos), dim=-1)

            # In-batch negatives
            logits = user_embs @ item_embs.T
            logits = logits / TEMPERATURE

            labels = torch.arange(logits.size(0))
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_dl)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

        scheduler.step()

    # =========================
    # SAVE ARTIFACTS
    # =========================
    model.eval()

    with torch.no_grad():
        item_embs = F.normalize(
            model.get_all_item_embeddings(), dim=-1
        )

    item_embs_np = item_embs.cpu().numpy()
    dim = item_embs_np.shape[1]

    # ---- FAISS (exact search) ----
    index = faiss.IndexFlatIP(dim)
    index.add(item_embs_np)

    # ---- Save everything ----
    torch.save(model.state_dict(), "artifacts/model.pt")
    torch.save(item_embs, "artifacts/item_embeddings.pt")
    faiss.write_index(index, "artifacts/faiss.index")

    with open("artifacts/meta.pkl","wb") as f:
        pickle.dump(meta, f)

    print("✅ Training complete. Model + FAISS index saved.")


if __name__ == "__main__":
    train()