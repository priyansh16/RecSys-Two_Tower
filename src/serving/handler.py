import json
import os
import pickle
import tempfile
import boto3
import torch
import torch.nn.functional as F
import faiss
from src.model.two_tower import TwoTowerModel

# Global state - loaded once per container lifecycle.
_model = None
_faiss_index = None
_meta = None

BUCKET = os.environ["ARTIFACT_BUCKET"] # Lambda env var

def _load_artifacts():
    global _model, _faiss_index, _meta

    if _model is not None:
        return
    
    print("Cold start: loading artifacts from S3...")
    s3 = boto3.client("s3")
    tmpdir = "/tmp"
    
    def download(key):
        path = os.path.join(tmpdir, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        s3.download_file(BUCKET, key, path)
        return path
    
    meta_path = download("meta.pkl")
    model_path = download("model.pt")
    idx_path   = download("faiss.index")
    
    
    with open(meta_path, "rb") as f:
        _meta = pickle.load(f)

    cfg = _meta["model_config"]

    _model = TwoTowerModel(
        n_items=_meta["n_items"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"]
    )

    _model.load_state_dict(
        torch.load(model_path, map_location="cpu")
        )
    _model.eval()

    _faiss_index = faiss.read_index(idx_path)

    print("Artifacts loaded")

def lambda_handler(event, context):
    try:
        _load_artifacts()
        
        body = json.loads(event.get("body", "{}"))

        context_items = body.get("context_items", [])
        top_k = body.get("top_k", 10)
        
        if not context_items:
            return {
                "statusCode": 400,
                "body": json.dumps({"error": "context_items is required"})
            }
        
        context_items = [
            i for i in context_items
            if 0 <= i < _meta["n_items"]
            ]

        #recommendation
        max_ctx = _meta["model_config"]["max_ctx"]
        
        ctx = context_items[-max_ctx:]
        pad = [0] * (max_ctx - len(ctx)) + ctx
        ctx_t = torch.tensor([pad], dtype=torch.long)
        
        with torch.no_grad():
            user_emb = F.normalize(
                _model.get_user_embedding(ctx_t), dim=-1
            ).cpu().numpy()
        
        scores, indices = _faiss_index.search(user_emb, top_k)
        
        recs = [
            {"item_idx": int(idx), "score": round(float(score), 4)}
            for idx, score in zip(indices[0], scores[0])
        ]

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({
                "recommendations": recs,
                "context_length": len(context_items)
            })
        }

    except Exception as e:
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }