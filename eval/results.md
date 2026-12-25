# Search Evaluation Results

- Queries evaluated: 20
- Queries with >= 1 relevant judgment: 20
- Relevance rule: labels `1` and `2` count as relevant; `nDCG@5` uses graded `0/1/2`

| Method | Recall@5 | MRR@5 | nDCG@5 | Median Latency (ms) | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.5253 | 0.9417 | 0.8132 | 1.30 | 1.87 |
| vector | 0.4354 | 0.9000 | 0.6820 | 5.50 | 8.87 |
| hybrid | 0.5254 | 0.9667 | 0.8294 | 9.07 | 28.35 |
| reranked | 0.5182 | 0.9750 | 0.8243 | 229.44 | 255.28 |
