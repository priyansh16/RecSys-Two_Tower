import torch
import torch.nn.functional as F
import pickle
import random
from collections import Counter
from src.model.two_tower import TwoTowerModel

def evaluate(sample_size=500):
    # ---- Load ----
    with open("artifacts/meta.pkl","rb") as f:
        meta = pickle.load(f)

    with open("artifacts/test_sessions.pkl","rb") as f:
        test_sessions = pickle.load(f)

    with open("artifacts/train_sessions.pkl","rb") as f:
        train_sessions = pickle.load(f)

    cfg = meta["model_config"]
    n_items = meta["n_items"]

    # ---- Load model ----
    model = TwoTowerModel(
        n_items=n_items,
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"]
    )

    model.load_state_dict(torch.load("artifacts/model.pt", map_location="cpu"))
    model.eval()

    max_ctx = cfg["max_ctx"]

    with torch.no_grad():
        all_item_embs = F.normalize(model.get_all_item_embeddings(), dim=-1)

    sample = random.sample(test_sessions, min(sample_size, len(test_sessions)))

    hits_10, hits_50, sampled_hits = 0, 0, 0

    for s in sample:
        ctx = s["context"][-max_ctx:]
        pad = [0] * (max_ctx - len(ctx)) + ctx
        ctx_t = torch.tensor([pad], dtype=torch.long)

        with torch.no_grad():
            user_emb = F.normalize(model.get_user_embedding(ctx_t), dim=-1)
            scores = (all_item_embs @ user_emb.T).squeeze()

        # Full ranking
        top10 = scores.topk(10).indices.tolist()
        top50 = scores.topk(50).indices.tolist()

        if s["target"] in top10:
            hits_10 += 1
        if s["target"] in top50:
            hits_50 += 1

        # Sampled
        negatives = random.sample(range(n_items), 99)
        candidates = negatives + [s["target"]]

        candidate_t = torch.tensor(candidates, dtype=torch.long)

        with torch.no_grad():
            candidate_embs = F.normalize(model.item_tower(candidate_t), dim=-1)
            scores_sampled = (candidate_embs @ user_emb.T).squeeze()

        if 99 in scores_sampled.topk(10).indices.tolist():
            sampled_hits += 1

    recall_10 = hits_10 / len(sample)
    recall_50 = hits_50 / len(sample)
    sampled_recall = sampled_hits / len(sample)

    # Baselines
    random_hits = sum(
        1 for s in sample
        if s["target"] in random.sample(range(n_items), 10)
    )
    random_recall = random_hits / len(sample)

    item_counts = Counter(s["target"] for s in train_sessions)
    top10_pop = [i for i, _ in item_counts.most_common(10)]

    pop_hits = sum(1 for s in sample if s["target"] in top10_pop)
    pop_recall = pop_hits / len(sample)

    print("==== Evaluation Results ====")
    print(f"Recall@10: {recall_10:.4f}")
    print(f"Recall@50: {recall_50:.4f}")
    print(f"Sampled Recall@10: {sampled_recall:.4f}")
    print(f"Random baseline: {random_recall:.4f}")
    print(f"Popularity baseline: {pop_recall:.4f}")

    return {
        "recall@10": recall_10,
        "recall@50": recall_50,
        "sampled": sampled_recall,
        "random": random_recall,
        "popularity": pop_recall
    }


if __name__ == "__main__":
    evaluate()