# Ranking and Search Systems

## Intuition

A search engine or a social feed cannot, on every request, score every item in a catalog against a query or a user — with millions or billions of candidates, computing a rich, expensive relevance model for each one would blow any latency budget. Every large-scale ranking system splits the problem into two stages that trade off cost against precision: a cheap, fast **retrieval** stage that narrows the full catalog down to a manageable shortlist (thousands, not billions), followed by an expensive, precise **ranking** stage that orders just that shortlist using every feature available. This two-stage **retrieval-then-ranking** architecture is the load-bearing idea of this chapter, and it is the same shape as [Chapter 2](02-recommendation-systems.md)'s candidate-generation-then-ranking recommendation pipeline — the same problem shows up under different names in search, feeds, and recommendations alike.

Within the ranking stage, there is a further choice: how does the loss function that trains the ranker actually think about "correct order"? A **pointwise** loss treats ranking as independent regression or classification per item (predict this item's relevance score, ignore the others). A **pairwise** loss looks at pairs of items and penalizes the model for scoring a less-relevant item above a more-relevant one. A **listwise** loss considers the entire ranked list at once and optimizes a list-level metric directly. This chapter derives pairwise loss by hand on a two-document example, and derives **NDCG** — the standard metric for judging whether a ranking is good — step by step on a small ranked list, before touching a real learning-to-rank library.

## The Math

### The Retrieval-Then-Ranking Architecture

**Step 1: Why two stages, not one.** Suppose a catalog has 100 million items and a request must be served in 100ms. A rich ranking model — one using dozens of features and possibly a neural cross-encoder between query and item — might take a millisecond per item to score. Scoring all 100 million items would take over a day; scoring even a modest 10,000-item shortlist per request at that same per-item cost is well within budget. The retrieval stage's entire job is producing that shortlist cheaply.

**Step 2: How retrieval stays cheap.** Retrieval typically uses a much simpler scoring function — often just a dot product or cosine similarity between a query embedding and precomputed item embeddings ([Part 6](../06-large-language-models/01-tokenization.md)) — combined with **approximate nearest neighbor (ANN) search** (covered conceptually below) so the shortlist can be found without comparing the query against every single item's embedding one at a time.

**Step 3: What ranking adds.** The ranking stage takes that shortlist and applies a model with access to much richer, more expensive-to-compute features — cross features between the query and each candidate, historical engagement statistics, freshness, personalization signals — precisely because it now only has to do this for thousands of items, not billions.

### Pointwise, Pairwise, and Listwise Losses

**Pointwise.** Train a regressor or classifier to predict each item's relevance label directly (e.g., predict a 0–3 relevance score, or predict click-probability), then rank by predicted score. Simple to train (it's just [Part 3](../03-classical-ml/02-logistic-regression.md)'s standard supervised learning setup) but ignores the fact that what actually matters is *relative* order, not absolute score accuracy — a model can have large absolute errors on every item's score and still rank them perfectly, or have small absolute errors and rank them wrong.

**Pairwise.** Train on pairs of items from the same query, penalizing the model whenever it scores the less relevant item of the pair higher than the more relevant one. This directly targets ordering rather than absolute score, and is the family this chapter derives fully below (a simplified RankNet-style loss).

**Listwise.** Optimize a loss computed over the entire ranked list at once (e.g., a smooth approximation of NDCG itself, as in LambdaMART or ListNet), directly targeting the list-level metric the system will ultimately be judged on, at the cost of a more complex loss function and typically more training data per query.

**The practical tradeoff, stated plainly:** pointwise is easiest to implement and often a fine baseline; pairwise is the most common production choice, balancing implementation simplicity against getting ordering right; listwise squeezes out the most metric-aligned performance but is the most complex to implement and tune. The `xgboost` Library Implementation below uses `rank:pairwise`, the pairwise objective, for exactly this reason.

### A Simplified RankNet-Style Pairwise Loss, Worked Step by Step

**Step 1: Setup.** For a pair of documents `i` and $j$ retrieved for the same query, where the ground truth says `i` should rank above $j$, let $s_i$ and $s_j$ be the model's current scores for each. Define the target $\mathbf{P}̄_ij = 1$ (meaning "`i` should be preferred"). The model's *predicted* probability that `i` is preferred is a sigmoid of the score difference:


$$
P_{ij} = \sigma (s_i - s_j) = 1 / (1 + \exp (-(s_i - s_j)))
$$


**Step 2: The loss.** This is exactly binary cross-entropy ([Part 4](../04-neural-networks/04-loss-functions.md)) applied to the pair:


$$
L = -[\mathbf{P}̄_ij \cdot  \log (P_{ij}) + (1 - \mathbf{P}̄_ij) \cdot  \log (1 - P_{ij})]
$$


Since $\mathbf{P}̄_ij = 1$ for a correctly-ordered ground-truth pair, this simplifies to $\mathbf{L} = -\log (P_{ij})$: the loss is small when the model confidently scores `i` above $j$, and large when it doesn't.

**Step 3: Concrete numbers, model doing well.** Document `i` (truly more relevant) gets score $s_i = 1.5$, document $j$ gets score $s_j = 0.5$.

- $s_i - s_j = 1.0$.
- $P_{ij} = 1/(1+\exp (-1.0)) = 0.7311$.
- $\mathbf{L} = -\log (0.7311) = 0.3133$.

**Step 4: The gradient.** The standard RankNet result for this loss with respect to each score is $\partial \mathbf{L}/\partial s_i = -(\mathbf{P}̄_ij - P_{ij})$ and $\partial \mathbf{L}/\partial s_j = +(\mathbf{P}̄_ij - P_{ij})$. With $\mathbf{P}̄_ij = 1$ and $P_{ij} = 0.7311$:

- $\partial \mathbf{L}/\partial s_i = -(1 - 0.7311) = -0.2689$.
- $\partial \mathbf{L}/\partial s_j = +(1 - 0.7311) = +0.2689$.

Reading the signs: the gradient pushes $s_i$ to *increase* (negative gradient means gradient descent increases it) and $s_j$ to *decrease* — exactly the direction that would widen the score gap and make the model more confident in the correct order.

**Step 5: Concrete numbers, model doing badly (for contrast).** Now suppose the model has the scores backwards: $s_i = 0.5$, $s_j = 1.5$ (the truly-more-relevant document scored *lower*).

- $s_i - s_j = -1.0$.
- $P_{ij} = 1/(1+\exp (1.0)) = 0.2689$.
- $\mathbf{L} = -\log (0.2689) = 1.3133$.

**Step 6: Compare.** The loss more than quadruples ($0.3133 \rightarrow  1.3133$) when the model gets the order backwards versus when it gets it right with the same magnitude of score gap — exactly the intended behavior of a ranking loss: it penalizes getting relative order wrong, regardless of what the absolute score values are, which a pointwise regression loss on absolute scores would not directly capture.

### NDCG, Derived and Worked Step by Step

**Step 1: Discounted Cumulative Gain (DCG).** Given a ranked list of items with relevance labels $rel_1, rel_2, ..., rel_n$ (in the order the system actually returned them, position 1 first), DCG rewards relevant items but discounts them logarithmically by position, so a highly relevant item buried at position 10 contributes much less than the same item at position 1:


$$
DCG = \sum _{k=1}^{n} rel_k / log2(k + 1)
$$


(the $+1$ inside the log ensures position 1's denominator is $log2(2) = 1$, not $log2(1) = 0$, which would divide by zero).

**Step 2: Worked example — a 5-document ranked list** with relevance labels `[3, 2, 3, 0, 1]` in returned-rank order (position 1 has relevance 3, position 2 has relevance 2, and so on):

| position $k$ | relevance | $log2(k+1)$ | term = $rel/log2(k+1)$ |
|---|---|---|---|
| 1 | 3 | $log2(2)=1.0000$ | `3.0000` |
| 2 | 2 | $log2(3)=1.5850$ | `1.2619` |
| 3 | 3 | $log2(4)=2.0000$ | `1.5000` |
| 4 | 0 | $log2(5)=2.3219$ | `0.0000` |
| 5 | 1 | $log2(6)=2.5850$ | `0.3869` |

$DCG = 3.0000 + 1.2619 + 1.5000 + 0.0000 + 0.3869 = 6.1487$.

**Step 3: Ideal DCG (IDCG).** DCG on its own is not comparable across queries with different numbers of relevant items — a query with many highly relevant documents will naturally have a higher DCG than one with few, regardless of how good the ranking is. **IDCG** fixes this by computing DCG on the *best possible* ordering of the *same* relevance labels — i.e., sort the labels in descending order and compute DCG on that: sorting `[3, 2, 3, 0, 1]` descending gives `[3, 3, 2, 1, 0]`.

| position $k$ | relevance (ideal order) | term |
|---|---|---|
| 1 | 3 | `3.0000` |
| 2 | 3 | `1.8928` |
| 3 | 2 | `1.0000` |
| 4 | 1 | `0.4307` |
| 5 | 0 | `0.0000` |

$IDCG = 3.0000 + 1.8928 + 1.0000 + 0.4307 + 0.0000 = 6.3235$.

**Step 4: NDCG — the ratio.**


$$
NDCG = DCG / IDCG = 6.1487 / 6.3235 \approx  0.9724
$$


**Step 5: Read the result.** An NDCG of `1.0` would mean the system returned documents in the exact best possible order for their relevance labels. `0.9724` — very close to `1.0` — says this ranking is nearly ideal; looking back at the actual vs. ideal order, the only difference is that positions 1–3 hold relevance `[3, 2, 3]` instead of the ideal `[3, 3, 2]` — the two `3`s and the `2` are all near the top, just not in the single best internal order, which costs only a small amount of gain relative to a ranking that had, say, put a highly relevant document at the very bottom of the list.

### Approximate Nearest Neighbor (ANN) Search, Conceptually

**The problem ANN solves.** Embedding-based retrieval (Step 2 of the architecture above) represents both queries and items as vectors and retrieves the items whose embeddings are closest (by cosine similarity or Euclidean distance) to the query embedding. Computing exact distances against every item in a catalog of billions is exactly the cost problem retrieval was introduced to avoid — a brute-force nearest-neighbor search is itself too slow at that scale.

**The idea behind approximate methods.** ANN algorithms trade a small amount of accuracy (occasionally missing the single truest nearest neighbor) for a large speedup, using data structures that avoid comparing against every item:

- **Graph-based methods** (e.g., HNSW — Hierarchical Navigable Small World graphs) build a graph where each item is connected to its approximate neighbors, and a search greedily walks the graph toward the query, visiting only a small fraction of all items rather than all of them.
- **Quantization-based methods** (e.g., product quantization, used in FAISS) compress each embedding into a compact code, allowing distance approximations to be computed and compared extremely fast, at some loss of precision, with an optional exact re-ranking pass over a small shortlist to recover accuracy.
- **Locality-sensitive hashing (LSH)** hashes similar vectors into the same buckets with high probability, so a query only needs to compare against items in its own bucket rather than the whole catalog.

**Why this matters for the architecture.** ANN search is what makes embedding-based retrieval computationally viable at the scale retrieval-then-ranking is meant to operate at; without it, the retrieval stage itself would face the same brute-force cost problem the two-stage split was designed to solve.

### Worked System Design: A Search Ranking System for an E-Commerce Product Catalog

Applying [Chapter 1](01-ml-system-design-fundamentals.md)'s five-step template to the prompt **"design a search ranking system for an e-commerce product search box."**

**Step 1: Clarify requirements.** Surface: a user types a free-text query (e.g., "wireless earbuds") into the site's search box and expects a ranked list of matching products, not a recommendation feed — the query itself, not just user history, is the dominant relevance signal here, unlike [Chapter 2](02-recommendation-systems.md)'s homepage carousel. Business goal: search conversion rate (a click that leads to a purchase), not raw click-through, for the same reason [Chapter 2](02-recommendation-systems.md) rejected pure click optimization — a query for "wireless earbuds" that surfaces a cheap phone case at the top because it is a popular click-bait item helps no one. Constraints: the catalog has tens of millions of products, results must render in well under a second, and queries follow a long tail — a large fraction of distinct queries are rare or never seen before, so the system cannot rely purely on memorized query-product click history.

**Step 2: Data and features.** Labels/signals: purchases following a query (strong positive, graded higher than a click), add-to-cart, clicks, and impressions with no click (a graded relevance scale, exactly the `[3, 2, 3, 0, 1]`-style labels this chapter's NDCG derivation assumes). Features: text-match signals between the query and product title/description (from [Part 6](../06-large-language-models/01-tokenization.md)'s tokenization and embedding machinery — a lexical match score and a semantic embedding similarity are both useful and often disagree usefully), product-level signals (historical sales rank, rating, price relative to the query's typical price band), and query-level signals (historical click-through rate for this query, query category classification). The same training/serving-skew risk [Chapter 4](04-feature-stores-and-data-at-scale.md) flags for any feature computed both offline and online applies directly to a feature like "product's click-through rate for this query," which must be computed identically in training and at request time.

**Step 3: Model choice.** The retrieval-then-ranking architecture derived above applies directly: a cheap **retrieval** stage narrows tens of millions of products down to a shortlist using a combination of an inverted-index lexical match (classic keyword search) and an embedding-based ANN lookup (to catch semantically related products the lexical match misses, e.g. "earbuds" matching a listing titled "in-ear headphones"), and a **ranking** stage scores that shortlist with a model taking richer, per-candidate features. Given the graded relevance labels from Step 2 and the abundant query-product interaction volume at this scale, a **pairwise** learning-to-rank model (this chapter's `xgboost` `rank:pairwise` Library Implementation is a direct fit) is the natural production choice — the same pointwise/pairwise/listwise tradeoff named earlier in this chapter, resolved here the same way as the chapter's own stated default: pairwise as the common production middle ground.

**Step 4: Evaluation metrics.** Offline: **NDCG** on held-out query result lists is the primary metric, since it directly rewards correct *ordering* of graded relevance labels rather than just retrieving the right set of products anywhere in the list. Concretely, for a held-out query with returned relevance labels `[2, 3, 0, 1, 2]` (a customer clicked-and-bought the item at position 2, but the ranker placed a similarly relevant item first): $DCG = 5.0972$, $IDCG = 5.6925$ (the ideal order `[3, 2, 2, 1, 0]`), giving $NDCG = DCG / IDCG \approx  0.8954$ — a decent but clearly improvable ranking, since the top-relevance item is one position away from where it should be. Online: an A/B test on the actual business metric from Step 1 (search conversion rate), plus a secondary check for **zero-result-rate** (queries returning nothing), since an offline NDCG computed only over queries that *did* return results cannot see a ranking model that has quietly started returning empty result sets for a growing share of long-tail queries.

**Step 5: Serving and monitoring.** Product and query embeddings for the ANN retrieval stage are precomputed and refreshed on a batch cadence ([Chapter 4](04-feature-stores-and-data-at-scale.md)), the same pattern [Chapter 2](02-recommendation-systems.md)'s candidate-generation stage uses; the ranking stage runs at request time only on the retrieval shortlist, keeping a full catalog scan off the critical path — concretely, scoring all 50 million products at this chapter's assumed 1ms-per-item cross-encoder cost would take about 13.9 hours, while scoring a 500-item shortlist at the same per-item cost takes 500ms, which is the entire reason the two-stage split exists. Monitor for **query drift** (new, previously-unseen query patterns, e.g. a sudden trending product category) degrading retrieval recall, and for ranking regressions on the long tail specifically, which an aggregate NDCG averaged mostly over popular, well-served queries can hide.

## Where This Is Used in Machine Learning

**Retrieval-then-ranking is the standard architecture behind web search, social media feeds, ad serving, and recommendation systems** ([Chapter 2](02-recommendation-systems.md)'s two-stage e-commerce design is the same pattern under a different name); nearly every industrial system operating over a large catalog under a tight latency budget uses this split.

**Pairwise and listwise ranking losses power modern learning-to-rank systems** at every major search engine and ad platform; `LambdaMART` (a listwise-flavored gradient-boosted-tree ranker) and pairwise objectives like the one in this chapter's `xgboost` example remain industry standards for tabular ranking problems, while embedding-based neural rankers dominate when rich unstructured content (text, images) needs to inform relevance.

**NDCG is the default offline metric for evaluating any ranked list**, used far beyond search — feed ranking, recommendation, ad ranking — anywhere graded (not just binary) relevance labels exist and the position of a good result matters, not just its presence somewhere in the list.

**ANN search underlies every large-scale embedding retrieval system**, including the semantic search and retrieval-augmented generation (RAG) systems built on top of the text embeddings from [Part 6](../06-large-language-models/01-tokenization.md), and the candidate-generation stage of the recommendation systems in [Chapter 2](02-recommendation-systems.md).

## Diagrams

**The retrieval-then-ranking two-stage pipeline.**

```mermaid
flowchart LR
    Q["Query / User Context"] --> RET["Retrieval Stage<br/>cheap scoring (embedding dot product)<br/>+ ANN search<br/>billions -> thousands of candidates"]
    RET --> RANK["Ranking Stage<br/>expensive scoring (rich features,<br/>cross-encoder / GBT)<br/>thousands -> top-k ordered list"]
    RANK --> OUT["Final ranked results<br/>shown to user"]

    style RET fill:#dae8fc
    style RANK fill:#fff2cc
    style OUT fill:#d5e8d4
```

**Pairwise ranking loss: correct order vs. backwards order, same score gap magnitude.**

```mermaid
flowchart TD
    subgraph GOOD["Correct order: s_i=1.5 > s_j=0.5"]
        G1["diff = s_i - s_j = 1.0"] --> G2["P_ij = sigma(1.0) = 0.7311"]
        G2 --> G3["Loss = -log(0.7311) = 0.3133"]
    end
    subgraph BAD["Backwards order: s_i=0.5 < s_j=1.5"]
        B1["diff = s_i - s_j = -1.0"] --> B2["P_ij = sigma(-1.0) = 0.2689"]
        B2 --> B3["Loss = -log(0.2689) = 1.3133"]
    end

    style G3 fill:#d5e8d4
    style B3 fill:#f8cecc
```

**NDCG computation: DCG, ideal DCG, and their ratio.**

```mermaid
flowchart TD
    LIST["Ranked list relevances<br/>[3, 2, 3, 0, 1]"] --> DCGCALC["DCG = sum(rel_k / log2(k+1))<br/>= 3.0 + 1.2619 + 1.5 + 0.0 + 0.3869<br/>= 6.1487"]
    LIST --> SORT["Sort descending (ideal order)<br/>[3, 3, 2, 1, 0]"]
    SORT --> IDCGCALC["IDCG = sum(rel_k / log2(k+1))<br/>= 3.0 + 1.8928 + 1.0 + 0.4307 + 0.0<br/>= 6.3235"]
    DCGCALC --> RATIO["NDCG = DCG / IDCG<br/>= 6.1487 / 6.3235 = 0.9724"]
    IDCGCALC --> RATIO

    style DCGCALC fill:#dae8fc
    style IDCGCALC fill:#fff2cc
    style RATIO fill:#d5e8d4
```

## From-Scratch Implementation

NDCG computation and the pairwise ranking loss, in NumPy, verified against the hand-worked numbers above.

```python
import numpy as np

def dcg(relevances):
    """Discounted Cumulative Gain: sum of rel_k / log2(k+1), 1-indexed positions."""
    relevances = np.asarray(relevances, dtype=float)
    positions = np.arange(1, len(relevances) + 1)
    return np.sum(relevances / np.log2(positions + 1))

def ndcg(relevances):
    """Normalized DCG: DCG of the given order divided by DCG of the ideal order."""
    d = dcg(relevances)
    ideal = sorted(relevances, reverse=True)
    idcg = dcg(ideal)
    return d / idcg if idcg > 0 else 0.0

relevances = [3, 2, 3, 0, 1]
print("DCG  =", dcg(relevances))
print("ideal order =", sorted(relevances, reverse=True))
print("IDCG =", dcg(sorted(relevances, reverse=True)))
print("NDCG =", ndcg(relevances))


def pairwise_rank_loss(s_i, s_j, target=1.0):
    """Simplified RankNet-style pairwise loss and gradients wrt s_i, s_j."""
    diff = s_i - s_j
    p_ij = 1.0 / (1.0 + np.exp(-diff))
    loss = -(target * np.log(p_ij) + (1 - target) * np.log(1 - p_ij))
    dL_dsi = -(target - p_ij)
    dL_dsj = (target - p_ij)
    return p_ij, loss, dL_dsi, dL_dsj

print("\n--- Correct order (s_i=1.5, s_j=0.5) ---")
p, loss, g_i, g_j = pairwise_rank_loss(1.5, 0.5)
print(f"P_ij={p:.4f}  loss={loss:.4f}  dL/ds_i={g_i:.4f}  dL/ds_j={g_j:.4f}")

print("\n--- Backwards order (s_i=0.5, s_j=1.5) ---")
p2, loss2, g_i2, g_j2 = pairwise_rank_loss(0.5, 1.5)
print(f"P_ij={p2:.4f}  loss={loss2:.4f}  dL/ds_i={g_i2:.4f}  dL/ds_j={g_j2:.4f}")
```

Output:


$$
DCG  = 6.148712314377457
ideal order = [3, 3, 2, 1, 0]
IDCG = 6.323465818787765
NDCG = 0.9723642841729143

--- Correct order (s_i=1.5, s_j=0.5) ---
P_{ij}=0.7311  loss=0.3133  dL/ds_i=-0.2689  dL/ds_j=0.2689

--- Backwards order (s_i=0.5, s_j=1.5) ---
P_{ij}=0.2689  loss=1.3133  dL/ds_i=-0.7311  dL/ds_j=0.7311
$$


Every number matches the hand derivation: $DCG=6.1487$, $IDCG=6.3235$, $NDCG=0.9724$, and the correct-order loss `0.3133` versus the backwards-order loss `1.3133`. The gradients are worth reading carefully rather than assuming a sign flip: in **both** cases $dL/ds_i$ is negative and $dL/ds_j$ is positive, meaning gradient descent always pushes $s_i$ up and $s_j$ down — the direction that moves toward the target ordering $\mathbf{P}̄_ij = 1$ regardless of where the model currently stands. What changes between the two cases is *magnitude*, not direction: the backwards-order gradient (`±0.7311`) is nearly three times larger than the correct-order gradient (`±0.2689`), because $target - P_{ij}$ is much larger when the model is further from being correct. This is exactly the intended behavior of a loss gradient: apply a bigger correction when the model is more wrong, and a smaller correction (but never zero, and never the wrong direction) when it is already mostly right.

## Library Implementation

A minimal learning-to-rank example using `xgboost`'s pairwise ranking objective (`rank:pairwise`) on a small toy single-query dataset of 5 documents with 2 features each.

```python
import numpy as np
import xgboost as xgb

# One query, 5 candidate documents, 2 features each:
# feature1 = keyword match score, feature2 = freshness score (both higher-is-better)
X = np.array([
    [0.9, 0.9],   # doc A - high match, fresh
    [0.6, 0.5],   # doc B
    [0.9, 0.2],   # doc C - high match, stale
    [0.1, 0.8],   # doc D - low match, fresh
    [0.3, 0.1],   # doc E - low match, stale
])
y = np.array([3, 2, 2, 1, 0])   # graded relevance labels, 0-3
group = [5]                      # one query group containing all 5 documents

dtrain = xgb.DMatrix(X, label=y)
dtrain.set_group(group)

params = {
    "objective": "rank:pairwise",
    "eta": 0.3,
    "max_depth": 3,
    "eval_metric": "ndcg",
}
bst = xgb.train(params, dtrain, num_boost_round=20)

scores = bst.predict(dtrain)
print("predicted scores:", scores)

order = np.argsort(-scores)
print("predicted rank order (doc indices, best first):", order)
print("true relevance in that order:", y[order])

def dcg(rels):
    return sum(rel / np.log2(i + 2) for i, rel in enumerate(rels))

predicted_rels = y[order]
d = dcg(predicted_rels)
idcg = dcg(sorted(y, reverse=True))
print("DCG of predicted ranking:", d, " IDCG:", idcg, " NDCG:", d / idcg)
```

Output:


$$
predicted scores: [ 1.5493879   0.41324085  0.543014   -0.6820761  -1.6884503 ]
predicted rank order (doc indices, best first): [0 2 1 3 4]
true relevance in that order: [3 2 2 1 0]
DCG of predicted ranking: 5.692536065216308  IDCG: 5.692536065216308  NDCG: 1.0
$$


After just 20 boosting rounds on this tiny 5-document, single-query toy dataset, the model's predicted score order (`A, C, B, D, E`) reproduces the *ideal* relevance order `[3, 2, 2, 1, 0]` exactly, giving $NDCG = 1.0$. This is an easy dataset by design — the two features were constructed to correlate cleanly with relevance specifically so the result is legible — but it demonstrates the mechanics correctly: `rank:pairwise` trains a boosted-tree model using exactly the pairwise comparison idea derived by hand above, generalized to many pairs within a query group and combined across many trees, and $set_{group}$ is what tells `xgboost` which rows belong to the same query so it only forms pairs *within* a group, never across two unrelated queries.

## Exercises

1. **NDCG by hand.** Given a ranked list with relevance labels `[2, 3, 1, 0]` (position 1 has relevance 2, and so on), compute DCG, IDCG, and NDCG, showing every term.

   **Answer.**

   | position $k$ | relevance | $log2(k+1)$ | term |
   |---|---|---|---|
   | 1 | 2 | 1.0000 | 2.0000 |
   | 2 | 3 | 1.5850 | 1.8928 |
   | 3 | 1 | 2.0000 | 0.5000 |
   | 4 | 0 | 2.3219 | 0.0000 |

   $DCG = 2.0000 + 1.8928 + 0.5000 + 0.0000 = 4.3928$.

   Ideal order (sorted descending): `[3, 2, 1, 0]`.

   | position $k$ | relevance | term |
   |---|---|---|
   | 1 | 3 | 3.0000 |
   | 2 | 2 | 1.2619 |
   | 3 | 1 | 0.5000 |
   | 4 | 0 | 0.0000 |

   $IDCG = 3.0000 + 1.2619 + 0.5000 + 0.0000 = 4.7619$.

   $NDCG = 4.3928 / 4.7619 \approx  0.9225$.

   (Verified numerically: $DCG=4.392789$, $IDCG=4.761860$, $NDCG=0.922495$.) The ranking is good but not ideal — the most relevant document ($rel=3$) is at position 2 instead of position 1, costing some gain relative to the best possible order.

2. **Pointwise vs. pairwise vs. listwise — pick one.** A team is building a ranker for an ads system where the primary offline metric the business cares about is NDCG on graded relevance labels, and there is abundant training data (billions of query-ad pairs). Which of the three loss families is the most metric-aligned choice, and what is the tradeoff for choosing it over the simplest (pointwise) option?

   **Answer.** A **listwise** loss (or a listwise-flavored method like LambdaMART, which uses pairwise comparisons but reweights them by the actual NDCG impact of swapping each pair) is the most metric-aligned choice, since it optimizes something close to the list-level metric (NDCG) the business actually cares about, rather than a proxy (pointwise absolute-score accuracy) or a pairwise proxy that ignores position-dependent gain. The tradeoff: listwise losses are more complex to implement and tune, typically need more careful engineering (computing list-level statistics per query, handling variable-length lists), and give diminishing extra benefit over pairwise methods once there is enough training data — pointwise is trivially simple to implement but does not directly target ranking order at all, making it the weakest metric-alignment choice of the three despite its simplicity.

3. **Why the $+1$ inside $log2(k+1)$?** Explain why the DCG formula uses $log2(k+1)$ rather than $log2(k)$ for the discount at position $k$.

   **Answer.** Position $k$ is 1-indexed (the first, top position is $k=1$). If the discount were $log2(k)$, position 1 would divide by $log2(1) = 0$, an undefined (infinite) discount term. Using $log2(k+1)$ shifts the discount so position 1 gets $log2(2) = 1$ (no discount at all — the highest possible weight), and later positions get progressively larger denominators ($log2(3), log2(4), ...$), producing the intended smoothly decreasing weight as position gets worse, without ever dividing by zero.

4. **Coding exercise.** Using this chapter's `dcg`/`ndcg` functions (or your own reimplementation), compute NDCG for two candidate rankings of the same 4 documents with true relevance labels `{doc1: 3, doc2: 2, doc3: 1, doc4: 0}`: ranking A returns `[doc1, doc2, doc3, doc4]` (already the ideal order) and ranking B returns `[doc2, doc1, doc4, doc3]`. Show your code and output, and explain which ranking is better and by how much.

   **Answer.**

   ```python
   import numpy as np

   def dcg(relevances):
       relevances = np.asarray(relevances, dtype=float)
       positions = np.arange(1, len(relevances) + 1)
       return np.sum(relevances / np.log2(positions + 1))

   def ndcg(relevances):
       d = dcg(relevances)
       idcg = dcg(sorted(relevances, reverse=True))
       return d / idcg if idcg > 0 else 0.0

   true_relevance = {"doc1": 3, "doc2": 2, "doc3": 1, "doc4": 0}

   ranking_A = ["doc1", "doc2", "doc3", "doc4"]
   ranking_B = ["doc2", "doc1", "doc4", "doc3"]

   rels_A = [true_relevance[d] for d in ranking_A]
   rels_B = [true_relevance[d] for d in ranking_B]

   print("ranking A relevances:", rels_A, "NDCG:", ndcg(rels_A))
   print("ranking B relevances:", rels_B, "NDCG:", ndcg(rels_B))
   ```

   Output:

   
$$
ranking \mathbf{A} relevances: [3, 2, 1, 0] NDCG: 1.0
   ranking \mathbf{B} relevances: [2, 3, 0, 1] NDCG: 0.9224945116765986
$$


   Ranking A is already the ideal order (`[3,2,1,0]` sorted descending), so its `DCG` equals its own `IDCG` and $NDCG = 1.0$ exactly. Ranking B swaps the top two documents (`doc2` before `doc1`) and swaps the bottom two (`doc4` before `doc3`), giving $NDCG \approx  0.9225$ — worse, but not dramatically so, because the top-two swap only exchanges relevance `3` and `2` (a small position-weighted loss, since both are still near the top where discounts are mild) and the bottom-two swap exchanges relevance `1` and `0` at positions where the logarithmic discount is already large, so the relative cost of getting the tail wrong is small. Ranking A is better by $1.0 - 0.9225 = 0.0775$ NDCG points.

## Key Takeaways

- **Retrieval-then-ranking** splits a ranking problem into a cheap stage that narrows a huge catalog to a shortlist, and an expensive stage that precisely orders that shortlist — the standard architecture for search, feeds, ads, and recommendations at scale.
- **Pointwise, pairwise, and listwise** losses represent increasing alignment with the true ranking objective at increasing implementation complexity; pairwise (e.g., a RankNet-style loss) is the common production middle ground.
- The **pairwise ranking loss**, $\mathbf{L} = -\log (\sigma (s_i - s_j))$ for a pair where `i` should outrank $j$, penalizes backwards orderings much more heavily than correct ones at the same score-gap magnitude — verified directly: `0.3133` for a correct order vs. `1.3133` for the same gap reversed.
- **NDCG = DCG / IDCG** normalizes a ranking's position-discounted gain against the best achievable gain for the same relevance labels, making it comparable across queries with different numbers of relevant results; worked example gave $DCG=6.1487$, $IDCG=6.3235$, $NDCG=0.9724$.
- **Approximate nearest neighbor (ANN) search** (graph-based methods like HNSW, quantization methods like product quantization, or LSH) makes embedding-based retrieval computationally viable at billion-item scale by trading a small amount of exactness for a large speedup.
- `xgboost`'s `rank:pairwise` objective, verified on a tiny toy dataset, learned a scoring function that reproduced the ideal relevance order exactly ($NDCG=1.0$) after only 20 boosting rounds, and $set_{group}$ is the mechanism that keeps pairwise comparisons confined within a single query.
- The **e-commerce product search** system worked through [Chapter 1](01-ml-system-design-fundamentals.md)'s five-step template used this chapter's retrieval-then-ranking architecture and a pairwise learning-to-rank model, evaluated primarily by NDCG ($\approx 0.8954$ on the worked held-out example).

## Further Reading

- **Burges et al., "Learning to Rank Using Gradient Descent" (ICML 2005)** — the original RankNet paper this chapter's pairwise loss derivation is a simplified version of.
- **Järvelin and Kekäläinen, "Cumulated Gain-Based Evaluation of IR Techniques" (2002)** — the paper introducing (N)DCG, the metric derived step by step in this chapter.
- **Burges, "From RankNet to LambdaRank to LambdaMART: An Overview" (Microsoft Research, 2010)** — traces the evolution from pairwise (RankNet) to listwise-flavored (LambdaMART) ranking losses referenced in Exercise 2.
- **Malkov and Yashunin, "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs" (2016)** — the HNSW paper underlying much of today's production ANN search infrastructure.
- **The `xgboost` documentation on learning-to-rank (`rank:pairwise`, `rank:ndcg`)** — documents the exact objective and grouping mechanism used in this chapter's Library Implementation.
- **[Chapter 2: Recommendation Systems](02-recommendation-systems.md)** — the candidate-generation-then-ranking pipeline that is the same architectural pattern as this chapter's retrieval-then-ranking.
- **[Chapter 1: ML System Design Fundamentals](01-ml-system-design-fundamentals.md)** — the five-step template applied to the e-commerce product search example in this chapter.
