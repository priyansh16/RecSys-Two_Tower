# Session-Based Two-Tower Recommender

A retrieval-focused recommendation system implementing a two-tower architecture with session-based user modeling, deployed as a serverless AWS Lambda endpoint.

---

## Architecture

                    User session (items i1...i6)
                            ↓
                      Embedding lookup
                            ↓
            ┌─────────  GRU encoder  ───────────────┐
            │                                       │
    Linear projection                          Item ID
            ↓                                     ↓
      LayerNorm                           Embedding lookup
            ↓                                     ↓
      L2 normalize                            LayerNorm
            ↓                                     ↓
    User embedding (128d)               Item embedding (128d)
            └──────────────┬────────────────────┘
                    Dot product
                    (cosine sim)
                          ↓
                  Ranked item list
                  via FAISS IndexFlatIP

* **User Tower**: GRU over recent session interactions → user embedding
* **Item Tower**: Embedding layer → item representation


### Training details

- Loss: In-batch softmax cross-entropy (InfoNCE)
- Negatives: 511 in-batch negatives per example
- Temperature: 0.1
- Optimizer: Adam with StepLR (step=5, gamma=0.5)
- Epochs: 20
- Batch size: 512

At inference:

* Item embeddings are precomputed and indexed
* User embedding is generated from session context
* Top-K items are retrieved via vector similarity search

---

## Dataset

MovieLens 1M

* ~1M interactions
* ~6K users
* ~4K items

Sessions are constructed from chronological user histories using sliding windows.

---

## Results

| Metric | Score | Baseline (Random) | Baseline (Popularity) |
|--------|-------|-------------------|----------------------|
| Recall@10 (full corpus) | 0.204 | 0.004 | 0.020 |
| Recall@50 (full corpus) | 0.458 | — | — |
| Sampled Recall@10 | 0.742 | — | — |

| Metric                             | Value    |
| ---------------------------------- | -------- |
| Recall@10 (full catalog)           | **0.20** |
| Recall@50                          | **0.46** |
| Sampled Recall@10 (100 candidates) | **0.74** |
| Random baseline Recall@10          | 0.004    |
| Popularity baseline Recall@10      | 0.02     |

**Interpretation:**

* ~10× improvement over popularity baseline
* Strong retrieval performance (high Recall@50)
* Gap between Recall@50 and Recall@10 indicates opportunity for improved ranking
* Popularity baseline at 0.020 confirms the model is personalizing rather than just surfacing popular content.

---

## Serving (AWS Lambda)

* Model and FAISS index loaded once per container (cold-start optimization)
* Precomputed item embeddings enable efficient retrieval

### Request

```json
{
  "context_items": [100, 245, 300],
  "top_k": 10
}
```

---

## Retrieval Design

* Uses **FAISS (IndexFlatIP)** for vector similarity search
* Exact nearest neighbor search (equivalent to dot product on normalized embeddings)
* Structured to scale to approximate methods (IVF, HNSW) for larger catalogs

---

## Design Trade-offs

* Current system performs exact retrieval (O(n)) → suitable for small catalogs

* For large-scale systems:

  * Replace with approximate nearest neighbor (ANN)
  * Introduce ranking model on top of retrieved candidates

* Lambda chosen for low operational overhead

* For higher throughput, a FastAPI service (e.g., on ECS) would enable batching and better latency control

---

## Future Improvements

* Add ranking model (e.g., MLP or cross-attention)
* Incorporate item metadata (genres, text embeddings)
* Introduce hard-negative mining
* Implement online evaluation / A/B testing
* Add cold-start handling strategies

---

## Key Takeaways

* Implemented a modern two-tower retrieval system
* Demonstrated scalable serving via AWS Lambda
* Structured retrieval layer using FAISS
* Evaluated system with multiple baselines and metrics
* Explored trade-offs between retrieval quality, latency, and system design
