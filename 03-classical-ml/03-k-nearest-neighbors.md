# K-Nearest Neighbors

## Intuition

Every model so far has worked the same way: assume a shape (a line), fit parameters to the data, throw the data away, and keep the parameters. K-nearest neighbors does none of that. It keeps the data and throws away the model.

The entire algorithm is one sentence: **to classify a new point, find the $k$ training examples closest to it and take a majority vote.**

That is not a simplification for the intuition section. That is the algorithm. There is no loss function, no gradient, no $\mathbf{w}$. "Training" consists of storing the training set, which is why KNN is called a **lazy learner** — it defers all computation until a prediction is requested. Everything expensive happens at prediction time, which is the exact opposite of every other model in this book and has real consequences for deployment.

The idea is one you already use. Asked to guess a stranger's profession from their clothing, posture, and the neighbourhood they are standing in, you do not fit a parametric model of profession; you think of the people you know who look most like them. Asked whether a mushroom is edible, you compare it to mushrooms you have seen. KNN formalizes "things that resemble each other tend to behave alike" and makes it a classifier.

**What makes it worth studying.** Three things.

1. **It is the simplest possible non-linear classifier.** Logistic regression can only draw a hyperplane. KNN can carve out arbitrarily complicated regions, including disconnected ones — an island of class 1 in the middle of class 0 territory is no problem at all. It gets that expressiveness for free, without any of the machinery of Part 4.
2. **It makes the bias-variance tradeoff visible in a single integer.** $k = 1$ is the most flexible model imaginable: it fits the training data perfectly (each point is its own nearest neighbour) and its decision boundary is a jagged fractal-like shape that changes completely if you move one training point. $k = n$ is the least flexible: it ignores the input entirely and predicts the majority class. Sliding $k$ from 1 to `n` walks you continuously from pure variance to pure bias. Nothing else in machine learning exposes the tradeoff so nakedly — this chapter is the concrete companion to [Bias, Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md).
3. **It is where the curse of dimensionality bites hardest and is easiest to see.** KNN rests entirely on "close in feature space means similar". In 100 dimensions that premise quietly stops being true, and understanding *why* will change how you think about high-dimensional data generally.

**What makes it painful in practice.** Prediction costs $O(nd)$ per query with a naive implementation — you must touch every training point. A million training rows means a million distance computations for every single prediction. The model is also the entire dataset, so it must all be in memory. And because everything depends on distance, it is catastrophically sensitive to feature scaling: a feature measured in millimetres will dominate one measured in metres by a factor of a thousand, purely because of the unit choice. Standardizing is not optional here, it is load-bearing.

## The Math

There is no derivation of parameters here, because there are no parameters. The math of KNN is the math of **distance**, plus the arithmetic of voting.

### Distance Metrics

A **distance metric** $d(a, b)$ measures how far apart two feature vectors are. Two dominate practice.

**Euclidean distance (L2)** — straight-line distance, the one from Pythagoras:


$$
d(a, b) = \\sqrt { \sum ⱼ (aⱼ - bⱼ} ^2 )
$$


**Manhattan distance (L1)** — also called taxicab or city-block distance, because it is the distance you walk on a grid of streets where you cannot cut through buildings:


$$
d(a, b) = \sum ⱼ |aⱼ - bⱼ|
$$


Both are special cases of the **Minkowski distance** $(\sum ⱼ|aⱼ - bⱼ|^p)^{1/p}$: $p = 2$ is Euclidean, $p = 1$ is Manhattan. (scikit-learn's $p$ parameter is exactly this.)

**Worked example: computing both distances step by step.** Take $a = (5, 5)$ (a new point we want to classify) and $b = (7, 6)$ (a training point).

**Step 1: compute the per-coordinate differences.** $a₁ - b₁ = 5 - 7 = -2$, and $a₂ - b₂ = 5 - 6 = -1$.

**Step 2 (Euclidean): square each difference.** $(-2)² = 4$ and $(-1)² = 1$. Squaring is what removes the signs, so direction does not matter.

**Step 3 (Euclidean): sum and take the square root.** $4 + 1 = 5$, and $\\sqrt {5}  = 2.2361$.

**Step 4 (Manhattan): take absolute values instead of squares.** $|-2| = 2$ and $|-1| = 1$.

**Step 5 (Manhattan): sum them.** $2 + 1 = 3$.

So $b$ is 2.2361 away by Euclidean distance and 3 away by Manhattan. Manhattan is always at least as large as Euclidean in this sense — the direct route is never longer than the grid route.

**A second pair, to show the metrics can disagree about *ordering*.** Compare $c = (9, 5)$ and $d = (6, 8)$ against the same $a = (5, 5)$.

- $c$: differences $(-4, 0)$. Euclidean $= \\sqrt {16 + 0}  = 4.0000$. Manhattan $= 4 + 0 = 4$.
- $d$: differences $(-1, -3)$. Euclidean $= \\sqrt {1 + 9}  = 3.1623$. Manhattan $= 1 + 3 = 4$.

By Euclidean distance $d$ is clearly nearer (3.16 vs 4.00). By Manhattan they are **tied** at 4. This is the difference between the two metrics in a nutshell: Euclidean rewards being close in *every* coordinate simultaneously, while Manhattan only cares about the total displacement and is indifferent to how it is distributed. In high dimensions Manhattan is often the better choice precisely because it is less dominated by whichever single coordinate happens to differ most.

**Two practical notes.**

- **Square roots are optional for ranking.** $\\sqrt {\mathbf{u}} $ is monotone in $\mathbf{u}$, so sorting by squared distance gives the identical neighbour ordering as sorting by distance. Real implementations skip the square root inside the search loop and save `n` calls to $\sqrt $ per query. Only take the root if you need to report or weight by the actual distance.
- **Other metrics exist for other data.** **Cosine distance** ($1 - cos \theta $ between vectors) ignores magnitude and compares only direction, which is what you want for text and for the embedding vectors of Part 6. **Hamming distance** counts differing positions, for categorical or binary features.

### The Algorithm

To classify a query point $q$ given a training set of `n` labelled examples:


$$
1. Compute d(q, xᵢ)\quad \text{for} \quad every training example i.        cost: O(nd)
2. Sort those n distances ascending (or partial-select).  cost: O(n \log  n) or O(n)
3. Take the k smallest — the k nearest neighbours.
4. Return the most common label among them.
$$


For **regression**, replace step 4 with "return the mean (or median) of the $k$ neighbours' target values". Everything else is identical, which is why `KNeighborsRegressor` exists and needs no separate chapter.

Two refinements you will meet:

- **Distance weighting.** Instead of one vote each, weight each neighbour by $1/d$, so nearer neighbours count more. This softens the arbitrariness of the cutoff at $k$ — a neighbour just inside the boundary and one just outside no longer have wildly different influence.
- **Odd $k$ for binary problems**, to avoid tied votes. With $k = 4$ and a 2–2 split you need a tie-breaking rule; with $k = 3$ you never do. (For $\mathbf{K} > 2$ classes, ties can still happen at any $k$; sklearn breaks them by class order.)

### A Fully Worked Classification

Ten labelled training points in two dimensions. Classify the query point $q = (5, 5)$.

| Point | Coordinates | Class |
|---|---|---|
| P1 | (1, 1) | 0 |
| P2 | (2, 3) | 0 |
| P3 | (4, 1) | 0 |
| P4 | (6, 1) | 0 |
| P5 | (4, 4) | 0 |
| Q1 | (7, 6) | 1 |
| Q2 | (8, 8) | 1 |
| Q3 | (6, 8) | 1 |
| Q4 | (9, 5) | 1 |
| Q5 | (7, 3) | 1 |

**Step 1: compute the Euclidean distance from $q = (5, 5)$ to every training point.** Each entry is $\\sqrt {(5 - x₁} ² + (5 - x₂)²)$.

| Point | Δ = q − point | squared terms | sum | distance |
|---|---|---|---|---|
| P1 (1,1) | (4, 4) | 16 + 16 | 32 | **5.6569** |
| P2 (2,3) | (3, 2) | 9 + 4 | 13 | **3.6056** |
| P3 (4,1) | (1, 4) | 1 + 16 | 17 | **4.1231** |
| P4 (6,1) | (−1, 4) | 1 + 16 | 17 | **4.1231** |
| P5 (4,4) | (1, 1) | 1 + 1 | 2 | **1.4142** |
| Q1 (7,6) | (−2, −1) | 4 + 1 | 5 | **2.2361** |
| Q2 (8,8) | (−3, −3) | 9 + 9 | 18 | **4.2426** |
| Q3 (6,8) | (−1, −3) | 1 + 9 | 10 | **3.1623** |
| Q4 (9,5) | (−4, 0) | 16 + 0 | 16 | **4.0000** |
| Q5 (7,3) | (−2, 2) | 4 + 4 | 8 | **2.8284** |

**Step 2: sort ascending.**

| Rank | Point | Distance | Class |
|---|---|---|---|
| 1 | P5 | 1.4142 | **0** |
| 2 | Q1 | 2.2361 | **1** |
| 3 | Q5 | 2.8284 | **1** |
| 4 | Q3 | 3.1623 | 1 |
| 5 | P2 | 3.6056 | 0 |
| 6 | Q4 | 4.0000 | 1 |
| 7 | P3 | 4.1231 | 0 |
| 8 | P4 | 4.1231 | 0 |
| 9 | Q2 | 4.2426 | 1 |
| 10 | P1 | 5.6569 | 0 |

**Step 3: vote, for $k = 1$.** The single nearest neighbour is P5 at distance 1.4142, class **0**. Prediction: **class 0**, with "probability" 1.0 — KNN's confidence at $k = 1$ is always 100%, which should immediately make you suspicious of it.

**Step 4: vote, for $k = 3$.** The three nearest are P5 (class 0), Q1 (class 1), Q5 (class 1). Tally: class 0 gets 1 vote, class 1 gets 2. Prediction: **class 1**, with estimated probability $2/3 = 0.6667$.

**The answer flipped.** This is the central lesson of the example. P5 at (4,4) is a lone class-0 point sitting deep in class-1 territory — noise, or at least an unrepresentative example. $k = 1$ trusts it completely. $k = 3$ outvotes it. Increasing $k$ is precisely how you buy robustness to individual bad points, and it is the reason $k = 1$ is almost never the right choice on real data.

**Step 5: vote, for $k = 5$.** Neighbours are P5(0), Q1(1), Q5(1), Q3(1), P2(0). Tally: 2 versus 3. Prediction: **class 1**, probability $3/5 = 0.6$. Same answer, slightly less confident, because the fifth neighbour P2 is a class-0 point.

**Step 6: vote, for $k = 9$.** Classes of the first nine, in order: `0, 1, 1, 1, 0, 1, 0, 0, 1`. Tally: class 0 gets 4, class 1 gets 5. Prediction: **class 1**, probability $5/9 = 0.5556$. Notice the confidence steadily decaying toward 0.5 as $k$ grows — at $k = n = 10$ the vote would be 5–5, a dead tie, and the query point's location would be completely irrelevant.

**Step 7: repeat with Manhattan distance, $k = 3$.** The Manhattan distances are P5: 2, Q1: 3, then a **three-way tie at 4** between Q5 (7,3), Q3 (6,8), and Q4 (9,5). Since all three tied points are class 1, the third vote is class 1 no matter how the tie is broken, and the prediction is again **class 1**. The lesson: the metric changed the neighbour *set* (Q3 and Q4 are now contenders for the third slot, which they were not under Euclidean) even though the final answer happened to be stable. On a harder problem it would not be, which is why the metric is a hyperparameter to be validated, not a detail.

**Step 8: note the tie at rank 7–8.** P3 and P4 are both at exactly 4.1231. If you had chosen $k = 7$, which one is included is decided by your sort's tie-breaking rule — i.e. by the order rows happen to sit in your CSV. Both are class 0 here so it does not matter, but be aware that KNN predictions can silently depend on row order. `np.argsort(..., kind="stable")` at least makes it reproducible.

### The Effect of $k$ on Bias and Variance

$k$ is the model's only real hyperparameter, and it controls complexity in the opposite direction from what people first expect: **larger $k$ means a simpler model.**

**Small $k$ (high variance, low bias).** At $k = 1$, every training point owns a region of space (its Voronoi cell), and the decision boundary is the jagged seam between cells of different classes. Training accuracy is exactly 100% — every training point's nearest neighbour is itself, at distance 0 — which is a perfect illustration of why training accuracy is worthless as an estimate of generalization. Move one training point and the boundary changes locally. Relabel one point and an entire island of the wrong class appears. The model has memorized the noise.

**Large $k$ (low variance, high bias).** As $k$ grows, each prediction averages over more and more of the data, so the boundary smooths out and stops reacting to individual points. Push it far enough and the model becomes constant: at $k = n$ every query gets the same answer, the global majority class, regardless of its features. That is maximal bias — the model cannot represent any structure at all.

**The optimum is in between and must be found empirically**, by cross-validation ([Evaluating Models](../02-ml-foundations/04-evaluating-models.md)). A common rule of thumb is $k \approx  \\sqrt {n} $, but it is a starting point for a search, not an answer.

**Worked example: the U-shape, measured.** Here are the from-scratch results from later in this chapter, on 200 training and 100 test points drawn from two overlapping Gaussian blobs:

| k | train accuracy | test accuracy |
|---|---|---|
| 1 | **1.0000** | 0.9200 |
| 3 | 0.9350 | **0.9700** |
| 5 | 0.9150 | 0.9600 |
| 11 | 0.9200 | 0.9500 |
| 25 | 0.9100 | 0.9500 |
| 51 | 0.9050 | 0.9600 |
| 101 | 0.9000 | 0.9400 |
| 199 | 0.5050 | 0.4900 |

Read it top to bottom. At $k = 1$, **training accuracy is exactly 1.0000** and test accuracy is 0.9200 — the largest train/test gap in the table, the signature of overfitting. By $k = 3$, training accuracy has dropped to 0.9350 while test accuracy has *risen* to 0.9700: giving up the ability to memorize bought five points of generalization. From there the test score drifts gently down as $k$ grows and bias creeps in. At $k = 199$ — one less than the entire training set — the model has no local information left at all, and accuracy collapses to 0.49, i.e. chance on a balanced two-class problem.

Two cautions about this table. First, the differences between 0.95 and 0.97 are **two or three test points out of a hundred** and are well inside the noise; the honest conclusion is "anything from 3 to 51 is fine, 1 is bad, 199 is catastrophic", not "3 is optimal". Second, the training-accuracy column is included only to show the $k = 1$ pathology. Never select $k$ on it: it is monotonically pessimistic in $k$ and would always tell you to pick 1.

### The Curse of Dimensionality

KNN works because "nearby" means "similar". In high dimensions, **nothing is nearby**, and the algorithm quietly stops working. Three ways to see the same phenomenon.

**View 1: neighbourhoods stop being local.** Suppose your data fills the unit hypercube $[0,1]^d$ uniformly, and you want a neighbourhood containing 10% of the points. In $d$ dimensions that neighbourhood is a small cube whose volume must be 0.1, so its edge length is $e = 0.1^{1/d}$.

**Step 1:** In $d = 1$, $e = 0.1$ — you cover 10% of the line. Genuinely local.

**Step 2:** In $d = 2$, $e = 0.1^{1/2} = 0.3162$ — a square covering 32% of each axis' range.

**Step 3:** In $d = 10$, $e = 0.1^{1/10} = 0.7943$. To capture a tenth of the data you must span **79% of the range of every single feature.**

**Step 4:** In $d = 100$, $e = 0.1^{1/100} = 0.9772$. Your "neighbourhood" now spans 98% of every axis. It is not a neighbourhood, it is the entire dataset with a corner shaved off.

The $k$ nearest neighbours of a query in 100 dimensions are, by any reasonable standard, not near it. KNN is still computing an average, but it is averaging over the whole space, which is exactly the high-bias failure mode — with none of the compensating stability, since the identity of those far-flung neighbours is noisy.

**View 2: everything is on the boundary.** What fraction of a $d$-dimensional unit cube lies within 0.1 of a face? The interior "core" is a cube of side 0.8, so the shell fraction is $1 - 0.8^d$. Using the slightly gentler 0.05-thick shell, $1 - 0.9^d$:

- $d = 1$: 0.100 — 10% of points are near an edge.
- $d = 10$: 0.651 — most points are near a face.
- $d = 50$: 0.995.
- $d = 100$: 0.99997 — essentially every point is on the boundary of the space.

Every point being an edge case means every prediction is an extrapolation, and there are no neighbours "surrounding" a query to interpolate between.

**View 3: distances concentrate.** The most direct symptom. Draw 1,000 uniform random points in $[0,1]^d$ and a random query, then compare the nearest and farthest distances:

| d | nearest | farthest | ratio |
|---|---|---|---|
| 2 | 0.0098 | 1.3341 | **135.62×** |
| 10 | 0.4707 | 2.1108 | **4.48×** |
| 100 | 3.3490 | 4.6533 | **1.39×** |
| 1000 | 12.1656 | 13.5527 | **1.11×** |

In two dimensions the closest point is 136 times closer than the farthest — "nearest neighbour" is a meaningful distinction. In 1,000 dimensions the closest point is 11% closer than the farthest. Every point is roughly the same distance from every other point, the ranking that KNN depends on is decided by noise, and the concept of a nearest neighbour has dissolved. (This is a named result: distances concentrate as $d \rightarrow  ∞$ under mild conditions. See Further Reading for the Beyer et al. paper.)

**What to do about it.** Reduce the dimension before applying KNN (PCA — see [Dimensionality Reduction](09-dimensionality-reduction.md)), select features aggressively, use a metric that degrades more gracefully (cosine for text and embeddings, Manhattan over Euclidean), or use a model that does its own feature weighting instead — trees and linear models both effectively ignore useless dimensions, while KNN gives every dimension an equal vote whether it carries signal or not. That last point is the key one: **KNN has no mechanism for deciding a feature is irrelevant.** Add fifty columns of pure noise to a two-feature problem and KNN's accuracy will collapse while logistic regression's barely moves.

## Where This Is Used in Machine Learning

**Recommender systems.** "Users who liked what you liked also liked X" is user-based collaborative filtering, which is KNN with cosine distance over a user-item matrix. Item-item KNN ("customers who bought this also bought") powered Amazon's recommendations for years and remains a strong baseline. Part 8's [Recommendation Systems](../08-ml-interviews-and-systems/02-recommendation-systems.md) develops this.

**Vector search and RAG.** This is where KNN matters most in 2020s ML. Embed documents into vectors with a neural model, embed the query the same way, and retrieve the $k$ nearest documents by cosine distance — that is retrieval-augmented generation's retrieval step, and it is KNN. The whole vector-database industry (FAISS, Pinecone, pgvector) exists to make this specific operation fast at billion-scale, using **approximate** nearest neighbour indexes (HNSW graphs, IVF, product quantization) that trade a little recall for enormous speed. Note the irony: everything above says KNN fails in high dimensions, yet embeddings are 768- or 1536-dimensional. The escape is that learned embeddings do not fill their space uniformly — they occupy a much lower-dimensional manifold — so distances do not concentrate the way the uniform-cube analysis predicts.

**Anomaly detection.** If a point's distance to its $k$th nearest neighbour is unusually large, it is in a sparse region and probably anomalous. `sklearn.neighbors.LocalOutlierFactor` refines this into a density comparison and is a standard first tool for fraud and monitoring.

**Imputing missing values.** `sklearn.impute.KNNImputer` fills a missing cell with the average of that column among the rows most similar on the *other* columns. Usually better than mean imputation, at real computational cost. See [Data, Features and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md).

**As a baseline and as a diagnostic.** KNN with a validated $k$ is a fast sanity check on whether your features carry any local signal at all. If KNN on your features cannot beat the majority-class baseline, the problem is usually the features, not the model. And because KNN needs no training, it is the cheapest possible way to check that a labelling pipeline produces separable classes.

**Where it is deliberately avoided:** any low-latency, high-volume serving path with a large training set. A logistic regression predicts in microseconds from a few hundred floats; exact KNN over ten million rows does not. When you see KNN in production it is almost always behind an approximate index.

## Diagrams

**Diagram 1: the worked classification of $q = (5, 5)$.** Distances, sorting, and how the vote changes with $k$.

```mermaid
flowchart TD
    Q["QUERY POINT q = (5, 5)<br/>class unknown"]
    Q --> CALC["STEP 1: distance to all 10 training points<br/>d = sqrt((5-x1)^2 + (5-x2)^2)<br/>cost O(n d) -- every point, every time"]
    CALC --> SORT["STEP 2: sort ascending"]
    SORT --> N1["1st: P5 (4,4) d=1.4142 CLASS 0"]
    SORT --> N2["2nd: Q1 (7,6) d=2.2361 CLASS 1"]
    SORT --> N3["3rd: Q5 (7,3) d=2.8284 CLASS 1"]
    SORT --> N4["4th: Q3 (6,8) d=3.1623 class 1<br/>5th: P2 (2,3) d=3.6056 class 0<br/>6th: Q4 (9,5) d=4.0000 class 1<br/>7th-8th: P3, P4 both d=4.1231 class 0 (TIE)<br/>9th: Q2 d=4.2426 class 1<br/>10th: P1 d=5.6569 class 0"]
    N1 --> K1["k = 1: votes [0]<br/>PREDICT CLASS 0, confidence 1.00<br/>trusts a single point completely"]
    N1 --> K3
    N2 --> K3["k = 3: votes [0, 1, 1]<br/>PREDICT CLASS 1, confidence 0.667"]
    N3 --> K3
    N4 --> K9["k = 5: votes 2 vs 3 -> CLASS 1, conf 0.600<br/>k = 9: votes 4 vs 5 -> CLASS 1, conf 0.556<br/>confidence decays toward 0.5 as k grows"]
    K1 --> FLIP["THE ANSWER FLIPPED between k=1 and k=3.<br/>P5 at (4,4) is a lone class-0 point sitting<br/>inside class-1 territory -- noise.<br/>k=1 believes it; k=3 outvotes it.<br/>THIS is what raising k buys you."]
    K3 --> FLIP
    K9 --> FLIP
```

**Diagram 2: how $k$ moves the decision boundary, and the bias-variance tradeoff.** Numbers are the measured train/test accuracies from the code below.

```mermaid
flowchart LR
    K["Choice of k<br/>the ONLY real hyperparameter"]
    K --> SMALL["k = 1<br/>train 1.0000 / test 0.9200"]
    K --> MID["k = 3 to 51<br/>train 0.905 to 0.935<br/>test 0.9500 to 0.9700"]
    K --> BIG["k = 199 (n = 200)<br/>train 0.5050 / test 0.4900"]
    SMALL --> SB["BOUNDARY: jagged Voronoi seams.<br/>Every training point owns a cell.<br/>Islands of one class inside the other."]
    MID --> MB["BOUNDARY: smooth, roughly follows<br/>the true generative boundary.<br/>Isolated noisy points get outvoted."]
    BIG --> BB["BOUNDARY: none. Every query returns<br/>the global majority class.<br/>Features are ignored entirely."]
    SB --> SV["HIGH VARIANCE, LOW BIAS<br/>train accuracy is exactly 1.0 because<br/>each point is its own neighbour --<br/>which is why train accuracy is useless here.<br/>Move one point, the boundary moves."]
    MB --> MV["THE SWEET SPOT<br/>found by cross-validation, NOT by<br/>train accuracy (which always says k=1).<br/>Rule of thumb to START from: k = sqrt(n)"]
    BB --> BV["LOW VARIANCE, HIGH BIAS<br/>the model is a constant function.<br/>0.49 accuracy = chance on balanced classes."]
    SV --> U["The test-accuracy curve is a shallow U.<br/>Left wall: memorized noise.<br/>Right wall: washed-out signal.<br/>Differences of 0.02 are 2 test points -- noise.<br/>Report a RANGE of good k, not a winner."]
    MV --> U
    BV --> U
```

**Diagram 3: the curse of dimensionality, three ways.** Each branch is the same phenomenon measured differently.

```mermaid
flowchart TD
    D["Data uniform in the unit cube [0,1]^d<br/>KNN assumes CLOSE means SIMILAR.<br/>What happens as d grows?"]
    D --> V1["VIEW 1: NEIGHBOURHOODS STOP BEING LOCAL<br/>edge length to capture 10% of points<br/>e = 0.1^(1/d)"]
    D --> V2["VIEW 2: EVERYTHING IS ON THE BOUNDARY<br/>fraction of points within 0.05 of a face<br/>= 1 - 0.9^d"]
    D --> V3["VIEW 3: DISTANCES CONCENTRATE<br/>ratio of farthest to nearest point<br/>among 1000 random points"]
    V1 --> V1A["d=1: e = 0.100 (truly local)<br/>d=2: e = 0.316<br/>d=10: e = 0.794 -- spans 79% of EVERY axis<br/>d=100: e = 0.977 -- basically the whole cube"]
    V2 --> V2A["d=1: 10.0%<br/>d=10: 65.1%<br/>d=50: 99.5%<br/>d=100: 99.997% -- every point is an edge case,<br/>so every prediction is an extrapolation"]
    V3 --> V3A["d=2: 135.6x -- nearest is meaningfully near<br/>d=10: 4.48x<br/>d=100: 1.39x<br/>d=1000: 1.11x -- the nearest point is only<br/>11% closer than the farthest. Ranking is noise."]
    V1A --> WHY["CONSEQUENCE FOR KNN<br/>'the k nearest neighbours' are not near.<br/>Worse: KNN gives EVERY feature an equal vote,<br/>so 50 noise columns bury 2 good ones.<br/>Linear models and trees down-weight junk features;<br/>KNN structurally cannot."]
    V2A --> WHY
    V3A --> WHY
    WHY --> FIX["FIXES<br/>1. Reduce d first (PCA, feature selection)<br/>2. Cosine distance for text and embeddings<br/>3. Manhattan degrades more gently than Euclidean<br/>4. Use a different model"]
    FIX --> NOTE["WHY VECTOR SEARCH STILL WORKS AT d=1536:<br/>learned embeddings do NOT fill their space<br/>uniformly -- they lie on a much<br/>lower-dimensional manifold, so distances<br/>do not concentrate the way this analysis predicts."]
```

## From-Scratch Implementation

KNN in NumPy, with both metrics, run first on the ten-point toy problem worked through above and then on a larger set to expose the $k$ curve.

```python
import numpy as np
from collections import Counter

# --- the ten-point toy dataset worked through by hand -------------------
X_toy = np.array([[1, 1], [2, 3], [4, 1], [6, 1], [4, 4],      # class 0
                  [7, 6], [8, 8], [6, 8], [9, 5], [7, 3]])     # class 1
y_toy = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
query = np.array([5.0, 5.0])


def distances(X, point, metric="euclidean"):
    """Distance from every row of X to `point`. No loops: broadcasting does it."""
    diff = X - point
    if metric == "euclidean":
        return np.sqrt(np.sum(diff ** 2, axis=1))
    elif metric == "manhattan":
        return np.sum(np.abs(diff), axis=1)
    raise ValueError(f"unknown metric {metric!r}")


def knn_predict_one(X, y, point, k=3, metric="euclidean"):
    """Classify a single point by majority vote of its k nearest neighbours."""
    d = distances(X, point, metric)
    nearest = np.argsort(d, kind="stable")[:k]     # stable: ties broken by index
    votes = Counter(y[nearest])
    return votes.most_common(1)[0][0], nearest, d[nearest]


def knn_predict(X_train, y_train, X_query, k=3, metric="euclidean"):
    return np.array([knn_predict_one(X_train, y_train, p, k, metric)[0]
                     for p in X_query])


d = distances(X_toy, query)
order = np.argsort(d, kind="stable")
print("neighbours of (5, 5), nearest first:")
for rank, i in enumerate(order, start=1):
    print(f"  {rank:2d}. point {tuple(int(v) for v in X_toy[i])}  class {int(y_toy[i])}  "
          f"euclid {d[i]:.4f}  manhattan {distances(X_toy, query, 'manhattan')[i]:.1f}")

print()
for k in [1, 3, 5, 9]:
    label, nearest, dk = knn_predict_one(X_toy, y_toy, query, k)
    print(f"k = {k:2d}: neighbour classes {[int(c) for c in y_toy[nearest]]} -> predict class {int(label)}")

print(f"\nk=3 with Manhattan distance: "
      f"class {int(knn_predict_one(X_toy, y_toy, query, 3, 'manhattan')[0])}")

# --- a larger synthetic dataset, to see k trade bias against variance ----
rng = np.random.default_rng(0)
n = 300
Xa = rng.normal([2.0, 2.0], 1.2, size=(n // 2, 2))
Xb = rng.normal([4.5, 4.5], 1.2, size=(n // 2, 2))
X = np.vstack([Xa, Xb])
y = np.concatenate([np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)])

idx = rng.permutation(n)
train, test = idx[:200], idx[200:]
X_tr, y_tr, X_te, y_te = X[train], y[train], X[test], y[test]

print("\n  k   train acc   test acc")
for k in [1, 3, 5, 11, 25, 51, 101, 199]:
    tr_acc = np.mean(knn_predict(X_tr, y_tr, X_tr, k) == y_tr)
    te_acc = np.mean(knn_predict(X_tr, y_tr, X_te, k) == y_te)
    print(f"{k:3d}     {tr_acc:.4f}     {te_acc:.4f}")
```

Output:

```
neighbours of (5, 5), nearest first:
   1. point (4, 4)  class 0  euclid 1.4142  manhattan 2.0
   2. point (7, 6)  class 1  euclid 2.2361  manhattan 3.0
   3. point (7, 3)  class 1  euclid 2.8284  manhattan 4.0
   4. point (6, 8)  class 1  euclid 3.1623  manhattan 4.0
   5. point (2, 3)  class 0  euclid 3.6056  manhattan 5.0
   6. point (9, 5)  class 1  euclid 4.0000  manhattan 4.0
   7. point (4, 1)  class 0  euclid 4.1231  manhattan 5.0
   8. point (6, 1)  class 0  euclid 4.1231  manhattan 5.0
   9. point (8, 8)  class 1  euclid 4.2426  manhattan 6.0
  10. point (1, 1)  class 0  euclid 5.6569  manhattan 8.0

k =  1: neighbour classes [0] -> predict class 0
k =  3: neighbour classes [0, 1, 1] -> predict class 1
k =  5: neighbour classes [0, 1, 1, 1, 0] -> predict class 1
k =  9: neighbour classes [0, 1, 1, 1, 0, 1, 0, 0, 1] -> predict class 1

k=3 with Manhattan distance: class 1

  k   train acc   test acc
  1     1.0000     0.9200
  3     0.9350     0.9700
  5     0.9150     0.9600
 11     0.9200     0.9500
 25     0.9100     0.9500
 51     0.9050     0.9600
101     0.9000     0.9400
199     0.5050     0.4900
```

**Reading the output.** The first block reproduces the hand-worked table exactly, including the rank 6 inversion that shows the metrics disagreeing: Q4 at (9,5) is the *sixth* nearest by Euclidean distance (4.0000) but tied for *third* by Manhattan (4.0). The $k$ sweep reproduces the table from the math section: perfect training accuracy at $k = 1$ with the worst train/test gap, the best test score at $k = 3$, a long flat plateau, and total collapse to chance at $k = 199$.

One implementation detail worth internalizing. The `distances` function has no Python loop — $\mathbf{X} - point$ broadcasts the query across all `n` rows and NumPy does the arithmetic in C. A Python loop over rows would be roughly 100× slower and is the single most common performance mistake in hand-written KNN. Even so, $knn_{predict}$ *does* loop over query points, which is why the $k = 199$ row takes noticeably longer than the rest: the cost is `O(n_query × n_train × d)` no matter what, and that is KNN's real weakness.

## Library Implementation

`KNeighborsClassifier` on the same data, plus the two things the from-scratch version does not do: automatic spatial indexing and proper cross-validation.

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# --- the same toy dataset ----------------------------------------------
X_toy = np.array([[1, 1], [2, 3], [4, 1], [6, 1], [4, 4],
                  [7, 6], [8, 8], [6, 8], [9, 5], [7, 3]])
y_toy = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

for k in [1, 3, 5, 9]:
    clf = KNeighborsClassifier(n_neighbors=k).fit(X_toy, y_toy)
    print(f"k = {k}: predict((5,5)) = {clf.predict([[5.0, 5.0]])[0]}, "
          f"P(class 1) = {clf.predict_proba([[5.0, 5.0]])[0, 1]:.4f}")

clf = KNeighborsClassifier(n_neighbors=3, metric="manhattan").fit(X_toy, y_toy)
print(f"k = 3, manhattan: predict((5,5)) = {clf.predict([[5.0, 5.0]])[0]}")

# kneighbors() exposes the distances and indices directly
clf3 = KNeighborsClassifier(n_neighbors=3).fit(X_toy, y_toy)
dist, idx = clf3.kneighbors([[5.0, 5.0]])
print(f"3 nearest: indices {idx[0].tolist()}, distances {np.round(dist[0], 4).tolist()}, "
      f"classes {y_toy[idx[0]].tolist()}")

# --- the larger dataset, choosing k by cross-validation -----------------
rng = np.random.default_rng(0)
n = 300
X = np.vstack([rng.normal([2.0, 2.0], 1.2, size=(n // 2, 2)),
               rng.normal([4.5, 4.5], 1.2, size=(n // 2, 2))])
y = np.concatenate([np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=100, random_state=0,
                                          stratify=y)

print("\n  k   train acc   test acc   5-fold CV mean")
for k in [1, 3, 5, 11, 25, 51, 101]:
    clf = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
    cv = cross_val_score(KNeighborsClassifier(n_neighbors=k), X_tr, y_tr, cv=5)
    print(f"{k:3d}     {clf.score(X_tr, y_tr):.4f}     {clf.score(X_te, y_te):.4f}"
          f"        {cv.mean():.4f}")

# --- why scaling matters: blow up one feature's units --------------------
X_bad = X.copy()
X_bad[:, 1] *= 1000.0                       # feature 2 now measured in millimetres
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(X_bad, y, test_size=100,
                                              random_state=0, stratify=y)
raw = KNeighborsClassifier(n_neighbors=5).fit(Xb_tr, yb_tr)
piped = make_pipeline(StandardScaler(),
                      KNeighborsClassifier(n_neighbors=5)).fit(Xb_tr, yb_tr)
print(f"\nfeature 2 rescaled x1000, k=5:")
print(f"  raw KNN          test acc = {raw.score(Xb_te, yb_te):.4f}")
print(f"  StandardScaler + KNN       = {piped.score(Xb_te, yb_te):.4f}")

# --- distance weighting -------------------------------------------------
for weights in ["uniform", "distance"]:
    clf = KNeighborsClassifier(n_neighbors=25, weights=weights).fit(X_tr, y_tr)
    print(f"k=25, weights={weights:9s}: test acc = {clf.score(X_te, y_te):.4f}")
```

Output:

```
k = 1: predict((5,5)) = 0, P(class 1) = 0.0000
k = 3: predict((5,5)) = 1, P(class 1) = 0.6667
k = 5: predict((5,5)) = 1, P(class 1) = 0.6000
k = 9: predict((5,5)) = 1, P(class 1) = 0.5556
k = 3, manhattan: predict((5,5)) = 1
3 nearest: indices [4, 5, 9], distances [1.4142, 2.2361, 2.8284], classes [0, 1, 1]

  k   train acc   test acc   5-fold CV mean
  1     1.0000     0.8900        0.9000
  3     0.9500     0.9000        0.9300
  5     0.9400     0.9100        0.9300
 11     0.9450     0.8900        0.9350
 25     0.9350     0.9200        0.9300
 51     0.9250     0.9000        0.9250
101     0.9350     0.8900        0.9350

feature 2 rescaled x1000, k=5:
  raw KNN          test acc = 0.8000
  StandardScaler + KNN       = 0.8900
k=25, weights=uniform  : test acc = 0.9200
k=25, weights=distance : test acc = 0.9000
```

**Reading the output.**

The toy block matches the hand computation to the digit: $predict_{proba}$ returns exactly the vote fractions `1.0000`, `0.6667`, `0.6000`, `0.5556` derived in Steps 3–6, `kneighbors` returns the three distances `1.4142, 2.2361, 2.8284` from the table, and the Manhattan run agrees. That agreement is the point of running both implementations.

The $k$ sweep uses a *different* train/test split from the from-scratch run (sklearn's stratified $train_{test}_split$ rather than a raw permutation), and the accuracies differ by a couple of points as a result — 0.89–0.92 here versus 0.92–0.97 there. **That spread, across nothing but a reshuffle, is larger than the spread across $k$ from 3 to 101.** It is the most useful thing in this output: it says the apparent "best $k$" from a single split is mostly noise. The 5-fold CV column, which averages over five splits, is correspondingly flatter and more trustworthy, and it declines to pick a winner between $k = 11$ (0.9350) and $k = 101$ (0.9350) — which is the honest answer.

The scaling experiment is the practical headline. Multiplying one feature by 1000 — changing metres to millimetres, a decision with no informational content whatsoever — drops test accuracy from 0.89 to **0.80**, because Euclidean distance is now essentially one-dimensional: the second feature's differences are a thousand times larger and completely determine which points count as near. Wrapping the same estimator in a `StandardScaler` restores 0.89 exactly. **Always put KNN in a pipeline with a scaler.** (Inside $cross_{val}_score$, the pipeline also refits the scaler per fold, which is the only leak-free way to do it.)

Finally, $weights="distance"$ did *not* help here (0.9000 versus 0.9200 for uniform). It usually helps when $k$ is large relative to the local density; it is a hyperparameter to try, not a free win.

Two `KNeighborsClassifier` options worth knowing: `algorithm` ($"kd_{tree}"$, $"ball_{tree}"$, or `"brute"`) chooses the spatial index, and `"auto"` picks for you — KD-trees give big speedups in low dimensions and degrade to brute force above roughly 20 features, which is the curse of dimensionality showing up in the *runtime* as well as the accuracy. $n_{jobs}=-1$ parallelizes the query across cores, which is the cheapest real speedup available.

## Exercises

1. **Hand-classify a point with $k = 3$.** Given this training set, classify the query $q = (3, 4)$ using Euclidean distance and $k = 3$. Then redo it with $k = 5$, and state which answer you would trust.

   | Point | Coords | Class |
   |---|---|---|
   | A | (1, 2) | red |
   | B | (2, 5) | red |
   | C | (4, 6) | blue |
   | D | (5, 3) | blue |
   | E | (3, 1) | red |
   | F | (6, 5) | blue |
   | G | (2, 3) | red |

   **Answer.**

   *Step 1 — squared distances from (3, 4).* Work with squares and skip the roots until the end; the ordering is identical.

   | Point | Δ | squared distance | distance |
   |---|---|---|---|
   | A (1,2) | (2, 2) | $4 + 4 = 8$ | 2.8284 |
   | B (2,5) | (1, −1) | $1 + 1 = 2$ | 1.4142 |
   | C (4,6) | (−1, −2) | $1 + 4 = 5$ | 2.2361 |
   | D (5,3) | (−2, 1) | $4 + 1 = 5$ | 2.2361 |
   | E (3,1) | (0, 3) | $0 + 9 = 9$ | 3.0000 |
   | F (6,5) | (−3, −1) | $9 + 1 = 10$ | 3.1623 |
   | G (2,3) | (1, 1) | $1 + 1 = 2$ | 1.4142 |

   *Step 2 — sort.* `B (1.4142, red)`, `G (1.4142, red)`, then `C (2.2361, blue)` and `D (2.2361, blue)` tied, then `A (2.8284, red)`, `E (3.0, red)`, `F (3.1623, blue)`.

   *Step 3 — $k = 3$.* The first two slots are B and G, both red. The third slot is a tie between C and D — but both are blue, so it does not matter. Votes: **red 2, blue 1 → predict red**, with confidence $2/3 = 0.667$.

   *Step 4 — $k = 5$.* Neighbours are B(red), G(red), C(blue), D(blue), A(red). Votes: **red 3, blue 2 → predict red**, confidence $3/5 = 0.6$.

   *Step 5 — which to trust.* Both say red, which is reassuring, and with only seven training points that is about as much as you can ask. But note the fragility: there is a genuine two-way tie at rank 1–2 and another at rank 3–4, so with a different row order and $k = 4$ you could get a 2–2 split. The honest answer on a seven-point dataset is "red, weakly" — and the general lesson is that KNN's confidence numbers ($2/3$, $3/5$) are just vote fractions, not calibrated probabilities. They can only take $k + 1$ distinct values.

2. **Why does $k = 1$ always achieve 100% training accuracy, and why is that not evidence of anything?** Then explain what leave-one-out cross-validation would report for $k = 1$ on the same data, and why it differs.

   **Answer.** When you evaluate a $k = 1$ model on its own training set, the nearest neighbour of training point `xᵢ` is `xᵢ` itself, at distance exactly 0. No other point can be closer. So the predicted label is the point's own label, and the accuracy is 1.0000 by construction — regardless of whether the features contain any signal at all. Replace every feature with random noise and $k = 1$ still scores 1.0000 on training data. **It measures memorization, not generalization**, and it is the cleanest example in the book of why training accuracy is not evidence.

   Leave-one-out cross-validation removes exactly this degeneracy: to score point `i`, it fits on the other $n - 1$ points, so `xᵢ` is no longer available to be its own neighbour, and the prediction comes from the genuinely nearest *other* point. On the from-scratch dataset LOO would report something near the 0.92 test accuracy rather than 1.0. On pure noise it would report chance. This is also why sklearn's $cross_{val}_score$ gave sane numbers for $k = 1$ (0.9000) while $clf.score(X_{tr}, y_{tr})$ gave 1.0000 — the CV column is the one to read.

3. **The curse of dimensionality, by hand.** (a) To capture 5% of uniformly distributed data, what edge length does the neighbourhood cube need in $d = 1$, $d = 4$, and $d = 20$? (b) A colleague says "I'll just add more features, KNN can only get better." Give the specific mechanism by which this is wrong, and contrast it with what happens to logistic regression.

   **Answer.**

   *(a)* The required edge is $e = 0.05^{1/d}$.
   - $d = 1$: $e = 0.05$ — a genuinely local 5% slice of the line.
   - $d = 4$: $e = 0.05^{0.25}$. Since $ln(0.05) = -2.9957$, $e = \exp (-2.9957/4) = \exp (-0.7489) = 0.4729$ — the "neighbourhood" already spans 47% of every axis.
   - $d = 20$: $e = \exp (-2.9957/20) = \exp (-0.14979) = 0.8609$ — 86% of every axis, for a *twentieth* of the data.

   *(b)* The mechanism is that **Euclidean distance sums contributions from all $d$ features with equal weight, and KNN has no way to down-weight a useless one.** Suppose two features carry all the signal and you add fifty of pure noise. The squared distance between two points becomes $(signal part) + (sum of 50 noise terms)$. The noise part is a sum of 50 random contributions with nonzero mean, so it grows roughly linearly in the number of junk features and swamps the two-dimensional signal part. The neighbour ranking is then decided almost entirely by noise, and accuracy decays toward chance. On top of that, the analysis in (a) says the neighbours are no longer local anyway.

   Logistic regression is structurally protected: it fits one weight per feature, and a feature uncorrelated with the target gets a weight near zero, so its contribution to `wᵀx` vanishes. It pays only a variance cost (more parameters to estimate from the same data), which regularization further limits — this is exactly what ridge and lasso are for. Trees are protected too, because a split on a noise feature yields no information gain and is never chosen. **KNN is the model most damaged by irrelevant features, and it is the reason feature selection or PCA is close to mandatory before using it.**

4. **Coding exercise: implement distance-weighted KNN and demonstrate the curse of dimensionality empirically.** Write a $knn_{weighted}$ function that votes with weight $1/(d + \epsilon )$ instead of one-vote-each, then measure how KNN's test accuracy degrades as you append columns of pure noise to a 2-feature problem — and compare against logistic regression on the same data.

   **Answer.**

   ```python
   import numpy as np
   from collections import defaultdict
   from sklearn.linear_model import LogisticRegression

   rng = np.random.default_rng(0)

   def knn_weighted(X_tr, y_tr, X_q, k=5, eps=1e-9):
       """KNN where each neighbour votes with weight 1/(distance + eps)."""
       preds = []
       for q in X_q:
           d = np.sqrt(np.sum((X_tr - q) ** 2, axis=1))
           nearest = np.argsort(d, kind="stable")[:k]
           score = defaultdict(float)
           for i in nearest:
               score[int(y_tr[i])] += 1.0 / (d[i] + eps)
           preds.append(max(score, key=score.get))
       return np.array(preds)

   def knn_uniform(X_tr, y_tr, X_q, k=5):
       preds = []
       for q in X_q:
           d = np.sqrt(np.sum((X_tr - q) ** 2, axis=1))
           nearest = np.argsort(d, kind="stable")[:k]
           counts = np.bincount(y_tr[nearest], minlength=2)
           preds.append(int(np.argmax(counts)))
       return np.array(preds)

   # two informative features, then we bolt junk onto them
   n = 400
   base = np.vstack([rng.normal([0.0, 0.0], 1.0, size=(n // 2, 2)),
                     rng.normal([2.5, 2.5], 1.0, size=(n // 2, 2))])
   y = np.concatenate([np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)])
   split = rng.permutation(n)
   tr, te = split[:300], split[300:]

   print(" noise dims |  KNN uniform  KNN weighted  LogisticRegression")
   for n_noise in [0, 2, 10, 50, 200]:
       noise = rng.normal(0.0, 3.0, size=(n, n_noise))
       X = np.hstack([base, noise])
       a_u = np.mean(knn_uniform(X[tr], y[tr], X[te]) == y[te])
       a_w = np.mean(knn_weighted(X[tr], y[tr], X[te]) == y[te])
       lr = LogisticRegression(max_iter=5000).fit(X[tr], y[tr])
       print(f"{n_noise:11d} |     {a_u:.4f}        {a_w:.4f}          "
             f"{lr.score(X[te], y[te]):.4f}")
   ```

   Output:

   
$$
noise dims |  KNN uniform  KNN weighted  LogisticRegression
             0 |     0.9500        0.9400          0.9600
             2 |     0.9300        0.9100          0.9500
            10 |     0.7600        0.7600          0.9300
            50 |     0.6800        0.6800          0.9600
           200 |     0.5600        0.5600          0.8200
$$


   What to read from it. With no junk features KNN and logistic regression are indistinguishable (0.95 vs 0.96). Every batch of noise columns costs KNN accuracy: 0.93 at 2 extra dimensions, 0.76 at 10, 0.68 at 50, and **0.56 — barely above chance — at 200.** The two informative features are still there, unchanged, and still just as separable; KNN simply cannot find them any more, because 200 noise terms dominate every distance computation. Logistic regression on the identical matrices holds 0.96 at 50 noise dimensions and only drops to 0.82 at 200, where it is fitting 202 parameters from 300 examples — that is ordinary overfitting, curable with a smaller $\mathbf{C}$, not a breakdown of the distance concept itself.

   Distance weighting does not rescue anything: it is within one test point of the uniform version at every dimension, and identical to four decimals from 10 noise columns onward. That is worth knowing. Weighting changes *how* the $k$ chosen neighbours vote, but the curse of dimensionality corrupts *which* neighbours get chosen, and no voting scheme can repair a neighbour set that is effectively random.

## Key Takeaways

- **KNN has no training phase and no parameters.** It stores the data and does all the work at prediction time — "lazy learning". Prediction costs $O(nd)$ per query and the model *is* the dataset, which is the opposite of every other model in this book and the main obstacle to deploying it.
- **The algorithm is: compute all distances, sort, take the $k$ closest, majority vote.** For regression, average the neighbours' targets instead. That is the whole thing.
- **Euclidean (L2) is $\\sqrt  \sum (aⱼ-bⱼ)²$; Manhattan (L1) is $\sum |aⱼ-bⱼ|$.** They can rank neighbours differently: from `(5,5)`, the point `(9,5)` is 6th nearest by Euclidean (4.0000) but tied for 3rd by Manhattan (4.0). Skip the square root when you only need the ordering.
- **$k$ is the bias-variance dial, and larger $k$ means a *simpler* model.** In the worked 10-point example the prediction flipped from class 0 at $k = 1$ (trusting one noisy point at (4,4)) to class 1 at $k = 3$ (outvoting it). In the measured sweep, $k = 1$ gave train 1.0000 / test 0.9200; $k = 3$ gave 0.9350 / 0.9700; $k = 199$ collapsed to 0.4900, i.e. chance.
- **$k = 1$ always scores 100% on training data** because every point is its own nearest neighbour. This is true even on pure noise, so training accuracy is meaningless here — select $k$ by cross-validation, and report a range of acceptable values rather than a single winner, since differences of 0.02 are a couple of test points.
- **Scale your features or the model is broken.** Multiplying one feature by 1000 dropped test accuracy from 0.89 to 0.80 in the measured example, purely from a unit change. Always use $make_{pipeline}(StandardScaler(), KNeighborsClassifier(...))$.
- **The curse of dimensionality is KNN's fundamental limit.** To capture 10% of uniform data you need an edge of $0.1^{1/d}$: 0.10 in 1D, 0.794 in 10D, 0.977 in 100D. Almost all points sit near a boundary (99.997% in 100D), and nearest/farthest distance ratios collapse from 135.6× at $d = 2$ to 1.11× at $d = 1000$.
- **KNN gives every feature an equal vote and cannot learn to ignore one.** Adding 200 noise columns to a 2-feature problem drove KNN from 0.95 to 0.56 (near chance) while logistic regression held 0.82. Feature selection or PCA before KNN is close to mandatory.
- **Distance weighting ($weights="distance"$) is a hyperparameter, not a free win** — it was neutral-to-harmful in both measured experiments. It cannot rescue a corrupted neighbour set.
- **KNN's modern relevance is vector search.** Embedding retrieval, RAG, and recommender systems are KNN with cosine distance plus an approximate index (HNSW, IVF, FAISS). It works at $d = 1536$ despite everything above because learned embeddings occupy a low-dimensional manifold rather than filling their space uniformly.
- **KNN's $predict_{proba}$ is just the vote fraction** and can only take $k + 1$ distinct values. It is not a calibrated probability — do not threshold it as though it were without checking.

## Further Reading

- **Gareth James et al., *An Introduction to Statistical Learning*, Sections 2.2.3 and 4.7.6** — KNN introduced alongside the bias-variance decomposition, with the classic pictures of how the $k = 1$, $k = 10$, and $k = 100$ decision boundaries compare against the Bayes-optimal boundary. Free online.
- **Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, Chapter 13.3 and Section 2.5** — nearest-neighbour methods at depth, plus the definitive short treatment of the curse of dimensionality with the same edge-length calculation done in this chapter. Section 13.4 covers adaptive metrics, which is what you reach for when plain Euclidean distance fails. Free online.
- **Beyer, Goldstein, Ramakrishnan and Shaft, "When Is 'Nearest Neighbor' Meaningful?" (ICDT 1999)** — the paper behind View 3 above. It establishes the conditions under which the distance to the nearest point converges to the distance to the farthest, and is short and readable. The most useful thing to cite when someone proposes KNN on 500 raw features.
- **The scikit-learn User Guide, section 1.6 ("Nearest Neighbors")** — KD-trees versus ball trees versus brute force and when each wins, the full metric list, `KNeighborsRegressor`, `RadiusNeighborsClassifier`, and `NearestNeighbors` for unsupervised retrieval.
- **Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs" (2016)** — the HNSW algorithm that essentially every vector database now uses. This is what makes KNN viable at billion-scale, and the graph construction idea is elegant enough to be worth an hour.
- **Aggarwal, Hinneburg and Keim, "On the Surprising Behavior of Distance Metrics in High Dimensional Space" (ICDT 2001)** — the follow-up showing that Manhattan (L1) and fractional $L_p$ metrics concentrate more slowly than Euclidean, which is the evidence behind the standard advice to prefer L1 in high dimensions.
