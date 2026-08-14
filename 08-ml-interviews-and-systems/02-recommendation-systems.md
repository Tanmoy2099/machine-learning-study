# Recommendation Systems

## Intuition

A recommendation system answers one question, over and over, at scale: *given what I know about this user and this catalog of items, which items should I show next?* Two fundamentally different sources of evidence can answer that question. **Collaborative filtering** ignores what an item *is* and instead exploits patterns in *who liked what* — if many users who liked the items you liked also liked some new item, recommend it, without the system ever needing to know the new item is, say, a science-fiction novel. **Content-based filtering** does the opposite: it looks at the actual attributes of items (genre, price, brand, text description) and a user's history with those attributes, and needs no other users' data at all.

Each has an opposite weakness. Collaborative filtering needs interaction history to work at all — it is powerless for a brand-new user with no ratings or a brand-new item nobody has rated yet, the **cold-start problem** this chapter returns to explicitly. Content-based filtering handles cold-start items gracefully (a new item's genre is known immediately) but tends to over-recommend near-duplicates of what a user already likes, since it has no signal from anyone else's taste.

This chapter derives collaborative filtering two ways — a memory-based method (user-user similarity) and a model-based method (matrix factorization) — works both by hand on a tiny ratings matrix, contrasts content-based filtering, and then applies [Chapter 1](01-ml-system-design-fundamentals.md)'s five-step system design template to a full worked recommendation system for an e-commerce site.

## The Math

### The Working Ratings Matrix

Three users ($\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$) and four items (`I1`–`I4`), ratings on a 1–5 scale, with `0` marking a rating that does not exist yet (not a rating of zero):

| user | I1 | I2 | I3 | I4 |
|---|---|---|---|---|
| A | 5 | 3 | ? | 4 |
| B | 4 | 3 | 2 | 5 |
| C | 1 | 1 | 5 | 2 |

The goal for the first worked example: **predict user A's missing rating for item I3.**

### User-Based Collaborative Filtering, Worked by Hand

**Step 1: Define cosine similarity between two users, restricted to items both have rated.** Two users are compared only on the items they have *both* rated (their co-rated items), because an unrated item carries no information about agreement or disagreement:


$$
sim(\mathbf{u}, \mathbf{v}) = (r_u \cdot  r_v) / (‖r_u‖ ‖r_v‖)
$$


where $r_u$, $r_v$ are the users' rating vectors restricted to the co-rated items.

**Step 2: Compute `sim(A, B)`.** A and B have both rated `I1, I2, I4` (A's `I3` is the missing target, so it is excluded from every similarity computation involving A). Restricted vectors: $r_A = [5, 3, 4]$, $r_B = [4, 3, 5]$.

- Dot product: $5\cdot 4 + 3\cdot 3 + 4\cdot 5 = 20 + 9 + 20 = 49$.
- $‖r_A‖ = \\sqrt {25+9+16}  = \\sqrt {50}  \approx  7.0711$.
- $‖r_B‖ = \\sqrt {16+9+25}  = \\sqrt {50}  \approx  7.0711$.
- $sim(\mathbf{A},\mathbf{B}) = 49 / (7.0711 \times  7.0711) = 49/50 = 0.98$.

**Step 3: Compute `sim(A, C)`.** Restricted vectors over the same co-rated items `I1, I2, I4`: $r_A = [5, 3, 4]$, $r_C = [1, 1, 2]$.

- Dot product: $5\cdot 1 + 3\cdot 1 + 4\cdot 2 = 5 + 3 + 8 = 16$.
- $‖r_A‖ \approx  7.0711$ (as above).
- $‖r_C‖ = \\sqrt {1+1+4}  = \\sqrt {6}  \approx  2.4495$.
- $sim(\mathbf{A},\mathbf{C}) = 16 / (7.0711 \times  2.4495) = 16/17.3205 \approx  0.9238$.

**Step 4: Predict A's rating for I3 as a similarity-weighted average of the other users' I3 ratings.** Both B and C rated I3 (`2` and `5` respectively):


$$
pred(\mathbf{A}, I3) = (sim(\mathbf{A},\mathbf{B})\cdot r_B,I3 + sim(\mathbf{A},\mathbf{C})\cdot r_C,I3) / (|sim(\mathbf{A},\mathbf{B})| + |sim(\mathbf{A},\mathbf{C})|)
$$


- Numerator: $0.98 \times  2 + 0.9238 \times  5 = 1.96 + 4.619 = 6.579$.
- Denominator: $0.98 + 0.9238 = 1.9038$.
- $pred(\mathbf{A}, I3) = 6.579 / 1.9038 \approx  3.4557$.

**Step 5: Read the result.** A's predicted rating for I3 is $\approx 3.46$, just slightly *below* the plain unweighted average of B's and C's ratings (`2` and `5`, averaging to `3.5`). The direction of that small pull is worth reading carefully: $sim(\mathbf{A},\mathbf{B}) = 0.98$ is marginally higher than $sim(\mathbf{A},\mathbf{C}) = 0.9238$, so B's rating gets slightly more relative weight than C's in the weighted average — and since B's rating (`2`) is the *lower* of the two, that marginally larger weight pulls the prediction slightly below the unweighted midpoint, toward B rather than toward C. Because the two similarities are close (`0.98` vs. `0.9238`), the effect is small, not dramatic. The mechanism is exactly a weighted vote: users more similar to A get more say in what A's missing rating probably is.

### Matrix Factorization, Worked Gradient Update

**Step 1: The model.** Matrix factorization represents each user $\mathbf{u}$ and each item `i` as a $k$-dimensional latent vector ($p_u$, $q_i$), and predicts the rating as their dot product: $r̂_{\mathbf{u},i} = p_u \cdot  q_i$. Training minimizes squared error between predicted and observed ratings (optionally with L2 regularization), and — like every gradient-based model in this book — is fit by taking a small step down the gradient for each observed rating ([Part 3](../03-classical-ml/01-linear-regression.md), [Part 4](../04-neural-networks/05-optimizers.md)).

**Step 2: The per-rating loss and its gradient.** For one observed rating $r$, with prediction $r̂ = p\cdot q$, error $e = r - r̂$, and regularization strength $\lambda $, the squared-error loss is $\mathbf{L} = e² + \lambda (‖p‖² + ‖q‖²)$. Its gradients are:


$$
\partial L/\partial p = -2e\cdot q + 2\lambda p        \partial L/\partial q = -2e\cdot p + 2\lambda q
$$


(the constant `2` is conventionally absorbed into the learning rate, giving the update rule $p ← p - \eta (-e\cdot q + \lambda p)$, $q ← q - \eta (-e\cdot p + \lambda q)$.)

**Step 3: Concrete numbers.** Take one user/item latent pair $p = [0.1, 0.2]$, $q = [0.3, -0.1]$, an observed rating $r = 4$, learning rate $\eta  = 0.1$, and $\lambda  = 0.01$.

- Prediction: $r̂ = p\cdot q = 0.1\times 0.3 + 0.2\times (-0.1) = 0.03 - 0.02 = 0.01$.
- Error: $e = r - r̂ = 4 - 0.01 = 3.99$.

**Step 4: Update $p$.**

- $e\cdot q = 3.99 \times  [0.3, -0.1] = [1.197, -0.399]$.
- $\lambda p = 0.01 \times  [0.1, 0.2] = [0.001, 0.002]$.
- Gradient $= -e\cdot q + \lambda p = [-1.197+0.001, 0.399+0.002] = [-1.196, -0.397]$... equivalently, the update direction is $e\cdot q - \lambda p = [1.196, -0.401]$.
- $p_{new} = p + \eta (e\cdot q - \lambda p) = [0.1, 0.2] + 0.1\times [1.196, -0.401] = [0.1+0.1196, 0.2-0.0401] = [0.2196, 0.1599]$.

**Step 5: Update $q$** (using the *original* $p$, before its update, as is standard in one synchronous SGD step):

- $e\cdot p = 3.99 \times  [0.1, 0.2] = [0.399, 0.798]$.
- $\lambda q = 0.01 \times  [0.3, -0.1] = [0.003, -0.001]$.
- $q_{new} = q + \eta (e\cdot p - \lambda q) = [0.3, -0.1] + 0.1\times [0.396, 0.799] = [0.3+0.0396, -0.1+0.0799] = [0.3396, -0.0201]$.

**Step 6: Verify the step moved in the right direction.** The new prediction $p_{new} \cdot  q_{new} = 0.2196\times 0.3396 + 0.1599\times (-0.0201) \approx  0.0746 - 0.0032 = 0.0714$, still far from $r=4$ — one step of gradient descent on two randomly initialized 2-dimensional vectors barely moves the prediction; this is expected and exactly why matrix factorization trains over many observed ratings and many epochs (the Library Implementation below runs 500 such steps and gets much closer).

### Content-Based Filtering, as a Contrast

**Step 1: The representation.** Instead of a user-user or user-item ratings matrix, each item gets a feature vector describing its attributes — e.g., a multi-hot genre vector. Item $I1 = [1, 1, 0, 1]$ (action, comedy, not romance, thriller) and item $I2 = [1, 0, 0, 1]$ (action, not comedy, not romance, thriller).

**Step 2: Compute item-item similarity the same way as before — cosine similarity, but between item vectors instead of user rating vectors.**

- Dot product: $1\times 1 + 1\times 0 + 0\times 0 + 1\times 1 = 2$.
- $‖I1‖ = \\sqrt {3}  \approx  1.7321$, $‖I2‖ = \\sqrt {2}  \approx  1.4142$.
- $sim(I1, I2) = 2 / (1.7321 \times  1.4142) \approx  0.8165$.

**Step 3: Recommend.** If a user liked `I1`, a content-based system recommends other items with high feature-vector similarity to `I1` — `I2` at `0.8165` is a strong candidate — using *only* item attributes, no other users' ratings at all. A purely romance item like $I3 = [0, 0, 1, 0]$ has $sim(I1, I3) = 0$ (no shared genres) and would not be recommended.

**Step 4: Name the tradeoff.** Content-based filtering needs no interaction history for the *item* side (a brand-new movie's genre is known the moment it is added to the catalog, solving half of cold start), but it structurally cannot recommend anything outside the genres a user has already shown interest in — it will never surprise a comedy-and-action fan with a romance film they'd have loved, because nothing in the item-attribute representation captures cross-user taste correlation the way collaborative filtering's $sim(\mathbf{A},\mathbf{B}) = 0.98$ did above.

### The Cold-Start Problem and Mitigations

**The problem, stated precisely.** Collaborative filtering's similarity and matrix-factorization machinery both require *observed ratings* to work: a brand-new user has no rating vector to compare against anyone else's (**user cold start**), and a brand-new item has no ratings from anyone to be recommended on the strength of (**item cold start**). Both of the worked methods above are undefined — not just inaccurate — for a user or item with zero history.

**Mitigations, in the order a system typically layers them:**

1. **Content-based fallback.** For a new item, use its attributes (as in the contrast above) to place it near similar existing items until it accumulates enough ratings for collaborative signals to take over — a hybrid approach that blends both signal sources rather than picking one.
2. **Popularity/trending fallback.** For a brand-new user, recommend globally popular or trending items (no personalization, but not random either) until enough interaction data accumulates to personalize.
3. **Onboarding surveys.** Explicitly ask a new user to rate a handful of items or pick preferred categories at signup, manufacturing a minimal rating vector immediately rather than waiting for organic interactions.
4. **Content-collaborative hybrids and side information.** Incorporate user demographic or contextual features (device, location, time of day) and item metadata into a single model (e.g., a factorization machine or a two-tower neural model, [Chapter 3](03-ranking-and-search-systems.md)) so the *same* model degrades gracefully to a content-based prediction when collaborative signal is sparse, rather than requiring a hard-coded fallback branch.

### Worked System Design: A Recommendation System for an E-Commerce Site

Applying [Chapter 1](01-ml-system-design-fundamentals.md)'s five-step template to the prompt **"design a recommendation system for an e-commerce site."**

**Step 1: Clarify requirements.** Surface: assume the homepage "recommended for you" carousel (not the post-purchase "customers also bought" widget, which is a narrower, item-to-item problem). Business goal: incremental purchase conversion, not just clicks — a click on a recommended item that doesn't convert is worth far less than one that does. Constraints: catalog is large (assume millions of products), most users have sparse purchase history (retail interaction data is much sparser than, say, video-watch data), and the page must render in well under a second.

**Step 2: Data and features.** Labels/signals: purchases (strong positive signal), add-to-cart (medium signal), clicks/views (weak signal, but far more abundant — this graded-signal structure is exactly the pointwise/pairwise/listwise distinction [Chapter 3](03-ranking-and-search-systems.md) formalizes). Features: the user-item interaction matrix (for collaborative filtering), product attributes — category, price, brand (for content-based filtering and cold-start items), and contextual features like time since last visit and device type. This is squarely [Part 7](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md)'s feature-engineering territory, with the same training/serving-skew risk [Chapter 4](04-feature-stores-and-data-at-scale.md) covers for any feature computed both offline and online.

**Step 3: Model choice.** A **two-stage architecture** (foreshadowing [Chapter 3](03-ranking-and-search-systems.md)'s retrieval-then-ranking pattern): a cheap **candidate generation** stage (matrix factorization or an embedding-based nearest-neighbor lookup) narrows millions of products down to a few hundred plausible candidates per user, and a heavier **ranking** stage (a gradient-boosted tree or small neural network taking richer features per candidate) orders that short list precisely. Matrix factorization is justified over pure user-based CF at this scale because a similarity matrix over millions of users is far more expensive to compute and store than a compact per-user/per-item latent vector.

**Step 4: Evaluation metrics.** Offline: precision@k and recall@k on held-out purchases (did the top-k recommended items include something the user actually bought later), plus NDCG ([Chapter 3](03-ranking-and-search-systems.md)) to credit correctly *ordering* the list, not just including the right items anywhere in it. Online: A/B test on the actual business metric from Step 1 — incremental revenue or conversion rate — since an offline precision gain does not guarantee it, especially if it comes from recommending items the user would have bought anyway.

**Step 5: Serving and monitoring.** Candidate generation embeddings are precomputed offline and refreshed periodically (a batch job, [Chapter 4](04-feature-stores-and-data-at-scale.md)); the ranking stage runs at request time on the short candidate list, keeping the expensive part of the computation off the request's critical path. Monitor for **popularity bias drift** (the system increasingly recommends only already-popular items, starving new and niche products of exposure — a feedback loop worth flagging explicitly) and for degraded performance on cold-start segments (new users, new items), which aggregate metrics can hide if they are averaged in with a much larger warm-start population.

## Where This Is Used in Machine Learning

**Collaborative filtering and matrix factorization are the foundational techniques behind essentially every large-scale recommender** — e-commerce product recommendations, streaming-video and music suggestions, social-feed content ranking — and remain a standard baseline even at companies that have since moved to deep learning-based recommenders, because a well-tuned matrix factorization model is fast, interpretable via its latent factors, and a strong sanity check against fancier architectures.

**The cold-start problem and its hybrid mitigations generalize far beyond recommendations** — any system that relies on accumulated interaction history (ranking, ad targeting, personalized search) faces the identical "new entity has no history" problem, and the layered fallback strategy (content signal → popularity → hybrid model) here is the standard playbook.

**Modern industrial recommenders extend matrix factorization's latent-vector idea directly into deep learning**: a two-tower neural network that embeds users and items into a shared vector space is matrix factorization with the dot product replaced by (and the linear embeddings replaced by) learned neural encoders, and it uses the identical approximate-nearest-neighbor retrieval machinery covered in [Chapter 3](03-ranking-and-search-systems.md).

## Diagrams

**The user-item ratings matrix, with the target cell to predict highlighted.**

```mermaid
flowchart TD
    subgraph MATRIX["User-Item Ratings Matrix"]
        direction LR
        M["      I1   I2   I3   I4<br/>A:    5    3    ?    4<br/>B:    4    3    2    5<br/>C:    1    1    5    2"]
    end
    MATRIX --> SIM["Compute sim(A,B)=0.98<br/>sim(A,C)=0.9238<br/>using co-rated items I1,I2,I4"]
    SIM --> PRED["Weighted average of B's and C's<br/>I3 ratings, weighted by similarity<br/>pred(A,I3) = 3.4557"]

    style M fill:#dae8fc
    style PRED fill:#d5e8d4
```

**Matrix factorization: decomposing the ratings matrix into latent user and item factors.**

```mermaid
flowchart LR
    R["Ratings Matrix R<br/>(users x items, sparse)"] -->|"factorize"| P["User factors P<br/>(users x k)"]
    R -->|"factorize"| Q["Item factors Q<br/>(items x k)"]
    P -->|"dot product<br/>p_u . q_i"| PRED["Predicted rating r_hat"]
    Q -->|"dot product<br/>p_u . q_i"| PRED
    PRED -->|"compare to observed r,<br/>gradient step on p_u, q_i"| UPDATE["p=[0.1,0.2] -> [0.2196,0.1599]<br/>q=[0.3,-0.1] -> [0.3396,-0.0201]"]
    UPDATE -.->|"repeat over all observed ratings,<br/>many epochs"| R

    style P fill:#fff2cc
    style Q fill:#ffe6cc
    style PRED fill:#dae8fc
```

**The cold-start problem and its layered mitigations.**

```mermaid
flowchart TD
    NEW{"New user or<br/>new item?"}
    NEW -->|"new item, no ratings yet"| ITEM["Item cold start:<br/>use content-based similarity<br/>to existing items"]
    NEW -->|"new user, no history yet"| USER["User cold start:<br/>popularity fallback +<br/>onboarding survey"]
    ITEM --> HYBRID["Hybrid model<br/>(content + collaborative signals,<br/>e.g. two-tower embeddings)"]
    USER --> HYBRID
    HYBRID --> WARM["As interactions accumulate,<br/>collaborative filtering signal<br/>takes over"]

    style NEW fill:#f8cecc
    style HYBRID fill:#fff2cc
    style WARM fill:#d5e8d4
```

## From-Scratch Implementation

User-based collaborative filtering (cosine similarity + weighted rating prediction) in NumPy, generalized to fill in every missing entry of the toy ratings matrix, verified against the hand-worked numbers above.

```python
import numpy as np

users = ["A", "B", "C"]
items = ["I1", "I2", "I3", "I4"]
R = np.array([
    [5, 3, 0, 4],   # 0 = missing rating
    [4, 3, 2, 5],
    [1, 1, 5, 2],
], dtype=float)

def cosine_sim_matrix(R):
    """Pairwise cosine similarity between users, restricted to co-rated items."""
    n = R.shape[0]
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                S[i, j] = 1.0
                continue
            mask = (R[i] != 0) & (R[j] != 0)
            if mask.sum() == 0:
                S[i, j] = 0.0
                continue
            a, b = R[i][mask], R[j][mask]
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            S[i, j] = np.dot(a, b) / denom if denom != 0 else 0.0
    return S

def predict_user_based(R, S, u, i):
    """Similarity-weighted average of other users' ratings for item i."""
    n = R.shape[0]
    num, denom = 0.0, 0.0
    for v in range(n):
        if v == u or R[v, i] == 0:
            continue
        num += S[u, v] * R[v, i]
        denom += abs(S[u, v])
    return num / denom if denom != 0 else 0.0

S = cosine_sim_matrix(R)
print("Similarity matrix:\n", np.round(S, 4))

pred_A_I3 = predict_user_based(R, S, 0, 2)
print("\nPredicted R[A, I3] =", pred_A_I3)

# Fill in every missing entry using the same mechanism
R_filled = R.copy()
for u, i in np.argwhere(R == 0):
    R_filled[u, i] = predict_user_based(R, S, u, i)
print("\nFully filled matrix:\n", np.round(R_filled, 4))
```

Output:


$$
Similarity matrix:
 [[1.     0.98   0.9238]
 [0.98   1.     0.6599]
 [0.9238 0.6599 1.    ]]

Predicted R[\mathbf{A}, I3] = 3.4556880411083406

Fully filled matrix:
 [[5.     3.     3.4557 4.    ]
 [4.     3.     2.     5.    ]
 [1.     1.     5.     2.    ]]
$$


$sim(\mathbf{A},\mathbf{B}) = 0.98$ and $sim(\mathbf{A},\mathbf{C}) = 0.9238$ match the hand-worked Step 2 and Step 3 numbers exactly, and $pred(\mathbf{A}, I3) = 3.4557$ matches the hand-worked Step 4 result. This matrix had only one missing entry, but the same $predict_{user}_based$ function generalizes to fill in any number of missing cells, which is exactly what a production user-based CF system does at request time (or precomputes in batch) for every user-item pair without an observed rating.

## Library Implementation

A minimal PyTorch embedding-based matrix factorization model (a common alternative to `surprise`'s `SVD`, used here since it keeps the worked example self-contained), trained on the same toy ratings matrix and compared to the from-scratch prediction.

```python
import torch
import torch.nn as nn
import numpy as np

torch.manual_seed(0)

R = np.array([
    [5, 3, 0, 4],
    [4, 3, 2, 5],
    [1, 1, 5, 2],
], dtype=float)

# Training pairs = every KNOWN (non-zero) rating; (A, I3) is deliberately excluded
# since it is the entry being predicted.
train_pairs = [(u, i, R[u, i]) for u in range(3) for i in range(4) if R[u, i] != 0]
print("num training pairs:", len(train_pairs))

class MF(nn.Module):
    def __init__(self, n_users, n_items, k=1):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, k)
        self.item_emb = nn.Embedding(n_items, k)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def forward(self, u, i):
        return (self.user_emb(u) * self.item_emb(i)).sum(dim=1)

model = MF(n_users=3, n_items=4, k=1)
opt = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=0.1)
loss_fn = nn.MSELoss()

u_idx = torch.tensor([p[0] for p in train_pairs])
i_idx = torch.tensor([p[1] for p in train_pairs])
r_val = torch.tensor([p[2] for p in train_pairs], dtype=torch.float32)

for epoch in range(500):
    opt.zero_grad()
    pred = model(u_idx, i_idx)
    loss = loss_fn(pred, r_val)
    loss.backward()
    opt.step()
    if epoch % 100 == 0:
        print(f"epoch {epoch} loss {loss.item():.4f}")

print("final loss:", loss.item())

with torch.no_grad():
    pred_A_I3 = model(torch.tensor([0]), torch.tensor([2])).item()
    full = torch.zeros(3, 4)
    for u in range(3):
        for i in range(4):
            full[u, i] = model(torch.tensor([u]), torch.tensor([i])).item()

print("\nPredicted R[A, I3] via learned embeddings:", pred_A_I3)
print("Full predicted matrix:\n", np.round(full.numpy(), 4))
```

Output:


$$
num training pairs: 11
epoch 0 loss 12.2705
epoch 100 loss 1.3511
epoch 200 loss 1.3609
epoch 300 loss 1.3610
epoch 400 loss 1.3610
final loss: 1.3610408306121826

Predicted R[\mathbf{A}, I3] via learned embeddings: 3.777662992477417
Full predicted matrix:
 [[4.1055 2.8062 3.7777 4.3129]
 [3.6637 2.5041 3.3711 3.8487]
 [2.3374 1.5976 2.1507 2.4554]]
$$


**Reading the comparison.** The embedding-based model predicts $\mathbf{R}[\mathbf{A}, I3] \approx  3.78$, in the same ballpark as the from-scratch CF prediction of `3.4557` but not identical — the two methods make genuinely different structural assumptions (CF: a weighted vote among similar users; MF: a learned low-rank factorization fit by gradient descent on *all* the data jointly), so agreement in the same ballpark, not exact agreement, is the correct thing to check for. Two things are worth flagging honestly rather than glossing over: first, an earlier run of this same model with $k=2$ latent factors and weaker regularization overfit badly on this tiny 3-user, 4-item, 11-rating dataset and produced a nonsensical negative prediction ($\approx  -3.2$) for the very cell being tested, because with so few users and items a 2-dimensional embedding has enough free parameters to fit the 11 observed ratings almost perfectly while leaving the single held-out cell essentially unconstrained; dropping to $k=1$ and increasing $weight_{decay}$ to `0.1` — visible in the code above — was necessary to get a sensible answer. This is a real and important lesson, not a contrived one: **matrix factorization needs either a lot of data or strong regularization to avoid overfitting when the ratings matrix is this sparse**, and it is precisely why the from-scratch user-based CF method (which only ever averages *observed* neighbor ratings, and therefore cannot extrapolate to nonsensical values) is often preferred as a simple, robust baseline before layering on a learned factorization model.

## Exercises

1. **Cosine similarity by hand.** Given two users' co-rated item vectors $\mathbf{X} = [5, 3, 2]$ and $\mathbf{Y} = [4, 3, 1]$, compute `sim(X, Y)` by hand, showing the dot product and both norms.

   **Answer.**
   Dot product: $5\times 4 + 3\times 3 + 2\times 1 = 20 + 9 + 2 = 31$.
   $‖\mathbf{X}‖ = \\sqrt {25+9+4}  = \\sqrt {38}  \approx  6.1644$.
   $‖\mathbf{Y}‖ = \\sqrt {16+9+1}  = \\sqrt {26}  \approx  5.0990$.
   $sim(\mathbf{X},\mathbf{Y}) = 31 / (6.1644 \times  5.0990) = 31/31.4368 \approx  0.9862$.
   (Verified numerically: `0.98624...`.) The two users are highly similar — their ratings track each other closely across all three co-rated items.

2. **Why cosine similarity restricted to co-rated items, not all items?** Explain why the worked example in this chapter computed `sim(A,B)` only over items `I1, I2, I4` rather than treating A's missing `I3` rating as a `0` and including it in the dot product.

   **Answer.** Treating a missing rating as literally `0` would confuse "the user rated this item 0 out of 5 (a genuine negative signal)" with "the user has never interacted with this item at all (no signal)." If missing ratings were included as zeros, two users who simply hadn't rated the same handful of items would appear artificially *dissimilar* (their vectors would differ in exactly those slots, dragging the cosine similarity down) purely as an artifact of sparsity, not because their tastes actually differ. Restricting the comparison to co-rated items only compares users on evidence both actually provided.

3. **Cold start diagnosis.** A brand-new item is added to an e-commerce catalog and, after one week, has been viewed 200 times but purchased zero times. A collaborative-filtering-only recommender has stopped recommending it entirely. Diagnose why, and propose one concrete fix drawn from this chapter's mitigation list.

   **Answer.** With zero purchases (the strong signal collaborative filtering typically weights most heavily) and only a modest number of views (a weak, noisier signal), the item has almost no usable collaborative signal — no user-item interaction pattern exists yet for a similarity or factorization method to exploit, so the model effectively has nothing to condition a recommendation on and defaults to not surfacing it. This is item cold start, textbook. A concrete fix: use content-based similarity (Step 1–2 of the content-based method in this chapter) to place the new item near catalog items with similar attributes (category, price band, brand) that already have collaborative signal, so it borrows exposure from its content neighborhood until its own purchase history accumulates — exactly the hybrid fallback described in this chapter's cold-start mitigations.

4. **Matrix factorization gradient, new numbers.** Given $p = [0.4, -0.2]$, $q = [0.5, 0.3]$, an observed rating $r = 3$, learning rate $\eta  = 0.1$, and $\lambda  = 0$ (no regularization for simplicity), compute the prediction, the error, and the updated $p$ and $q$ after one gradient step, following this chapter's Step 3–5 derivation.

   **Answer.**
   Prediction: $r̂ = 0.4\times 0.5 + (-0.2)\times 0.3 = 0.2 - 0.06 = 0.14$.
   Error: $e = 3 - 0.14 = 2.86$.
   $p_{new} = p + \eta \cdot e\cdot q = [0.4,-0.2] + 0.1\times 2.86\times [0.5,0.3] = [0.4,-0.2] + [0.143, 0.0858] = [0.543, -0.1142]$.
   $q_{new} = q + \eta \cdot e\cdot p = [0.5,0.3] + 0.1\times 2.86\times [0.4,-0.2] = [0.5,0.3] + [0.1144, -0.0572] = [0.6144, 0.2428]$.
   (Verified numerically: $p_{new} = [0.543, -0.1142]$, $q_{new} = [0.6144, 0.2428]$.)

5. **Coding exercise.** Using this chapter's $cosine_{sim}_matrix$/$predict_{user}_based$ functions (or your own reimplementation), add a fourth user $\mathbf{D} = [0, 4, 0, 5]$ (rated only `I2` and `I4`) to the ratings matrix, and predict $D$'s rating for `I1`. Show your code and output, and explain whether the prediction is trustworthy given how little data supports it.

   **Answer.**

   ```python
   import numpy as np

   R = np.array([
       [5, 3, 0, 4],
       [4, 3, 2, 5],
       [1, 1, 5, 2],
       [0, 4, 0, 5],   # user D
   ], dtype=float)

   def cosine_sim_matrix(R):
       n = R.shape[0]
       S = np.zeros((n, n))
       for i in range(n):
           for j in range(n):
               if i == j:
                   S[i, j] = 1.0
                   continue
               mask = (R[i] != 0) & (R[j] != 0)
               if mask.sum() == 0:
                   S[i, j] = 0.0
                   continue
               a, b = R[i][mask], R[j][mask]
               denom = np.linalg.norm(a) * np.linalg.norm(b)
               S[i, j] = np.dot(a, b) / denom if denom != 0 else 0.0
       return S

   def predict_user_based(R, S, u, i):
       n = R.shape[0]
       num, denom = 0.0, 0.0
       for v in range(n):
           if v == u or R[v, i] == 0:
               continue
           num += S[u, v] * R[v, i]
           denom += abs(S[u, v])
       return num / denom if denom != 0 else 0.0

   S = cosine_sim_matrix(R)
   print("similarities involving D:", np.round(S[3], 4))
   print("predicted D, I1:", predict_user_based(R, S, 3, 0))
   ```

   Output:

   
$$
similarities involving D: [0.9995 0.991  0.9778 1.    ]
   predicted D, I1: 3.34848544375908
$$


   **Explanation.** D has rated only `I2` and `I4`, so every similarity involving D (to A, B, and C) is computed over just that 2-item overlap: e.g. `sim(D,A)` uses $\mathbf{A}$'s restricted vector `[3,4]` (its `I2, I4` ratings) against $D$'s `[4,5]`, giving $dot=12+20=32$, norms $\\sqrt {25} =5$ and $\\sqrt {41} \approx 6.4031$, $sim=32/32.016\approx 0.9995$ — matching the printed value. The predicted rating for D on `I1` ($\approx 3.35$) is a similarity-weighted average of A's, B's, and C's actual `I1` ratings (`5, 4, 1`), and it is **not very trustworthy**: every one of those similarity weights was computed from only 2 shared ratings, a small, noisy basis, and `I1` itself — the item being predicted — contributed nothing to determining who D's "similar" users even are. This is the same sparsity concern raised in this chapter's cold-start section: a prediction is only as trustworthy as the amount of co-rated evidence behind the similarity scores that produced it, and a new, sparsely-rated user like D is exactly the case where collaborative filtering's confidence should be treated with real skepticism.

## Key Takeaways

- **User-based collaborative filtering** predicts a missing rating as a similarity-weighted average of other users' ratings for that item, where similarity (cosine, restricted to co-rated items) measures how closely two users' *existing* ratings track each other. Worked example: $sim(\mathbf{A},\mathbf{B})=0.98$, $sim(\mathbf{A},\mathbf{C})=0.9238$, $pred(\mathbf{A},I3)\approx 3.4557$.
- **Matrix factorization** represents users and items as latent vectors $p_u$, $q_i$ and predicts $r̂ = p_u\cdot q_i$, trained by gradient descent on the squared error of observed ratings; one worked gradient step moved $p$ from `[0.1,0.2]` to `[0.2196,0.1599]` and $q$ from $[0.3,-0.1]$ to $[0.3396,-0.0201]$.
- **Content-based filtering** compares item *attribute* vectors instead of user rating vectors, needs no other users' data, handles new items gracefully, but cannot discover taste correlations across categories the way collaborative filtering can.
- **The cold-start problem** — no collaborative signal for new users or new items — is mitigated by layering content-based fallbacks, popularity fallbacks, onboarding surveys, and hybrid models that degrade gracefully as data accumulates.
- **Matrix factorization can overfit badly on very sparse, small data** unless regularized appropriately — verified directly in this chapter, where an under-regularized 2-factor model produced a nonsensical negative rating prediction, while a 1-factor, more strongly regularized model gave a sensible one.
- The **e-commerce recommendation system** worked through [Chapter 1](01-ml-system-design-fundamentals.md)'s five-step template used a two-stage candidate-generation-then-ranking architecture, previewing [Chapter 3](03-ranking-and-search-systems.md)'s retrieval-then-ranking pattern.

## Further Reading

- **Koren, Bell, and Volinsky, "Matrix Factorization Techniques for Recommender Systems" (IEEE Computer, 2009)** — the widely cited paper formalizing the matrix factorization approach derived in this chapter, from the Netflix Prize era.
- **Sarwar et al., "Item-Based Collaborative Filtering Recommendation Algorithms" (WWW 2001)** — the classic paper contrasting user-based and item-based neighborhood methods, the memory-based family this chapter's from-scratch implementation belongs to.
- **The `surprise` library documentation** — a scikit-learn-style library specifically for building and evaluating recommender systems, implementing `SVD` (matrix factorization) and neighborhood methods directly.
- **Covington, Adams, and Sargin, "Deep Neural Networks for YouTube Recommendations" (RecSys 2016)** — an industrial case study of the two-stage candidate-generation-then-ranking architecture this chapter's e-commerce worked example previews, and the direct ancestor of the two-tower retrieval architecture referenced in [Chapter 3](03-ranking-and-search-systems.md).
- **[Chapter 1: ML System Design Fundamentals](01-ml-system-design-fundamentals.md)** — the five-step template applied to the e-commerce recommendation example in this chapter.
