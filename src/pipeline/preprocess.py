import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import pickle, os

def load_data(data_dir="data/ml-1m"):
    ratings = pd.read_csv(
        f"{data_dir}/ratings.dat", sep="::",
        names=["user_id","movie_id","rating","timestamp"],
        engine="python"
    )
    movies = pd.read_csv(
        f"{data_dir}/movies.dat", sep="::",
        names=["movie_id","title","genres"],
        engine="python", encoding="latin-1"
    )
    return ratings, movies

def build_session_data(ratings, min_session_len=3):
    # Sort by user and time to create implicit sessions
    ratings = ratings.sort_values(["user_id","timestamp"])
    
    # Encode IDs
    user_ids = {u: i for i, u in enumerate(ratings.user_id.unique())}
    movie_ids = {m: i for i, m in enumerate(ratings.movie_id.unique())}
    
    ratings["user_idx"] = ratings.user_id.map(user_ids)
    ratings["movie_idx"] = ratings.movie_id.map(movie_ids)
    
    # Build sessions: for each user, take last N-1 items as context, Nth as target
    sessions = []
    for user_idx, group in ratings.groupby("user_idx"):
        items = group["movie_idx"].tolist()
        if len(items) < min_session_len:
            continue
        for i in range(min_session_len - 1, len(items)):
            context = items[max(0, i-6):i]   # up to 6 items of history
            target = items[i]
            sessions.append({
                "user_idx": user_idx,
                "context": context,
                "target": target
            })
    
    meta = {
        "n_users": len(user_ids),
        "n_items": len(movie_ids),
        "user_ids": user_ids,
        "movie_ids": movie_ids
    }
    
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    
    return sessions, meta

if __name__ == "__main__":
    ratings, movies = load_data()
    sessions, meta = build_session_data(ratings)
    print(f"Built {len(sessions)} sessions, {meta['n_users']} users, {meta['n_items']} items")
    
    train, test = train_test_split(sessions, test_size=0.1, random_state=42)
    
    import json
    with open("artifacts/train_sessions.pkl","wb") as f: pickle.dump(train, f)
    with open("artifacts/test_sessions.pkl","wb") as f: pickle.dump(test, f)
    print("Saved train/test splits")