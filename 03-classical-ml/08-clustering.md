# Clustering

## Intuition

Every algorithm in this part of the book so far has been handed the answers. Linear regression got a column of prices, logistic regression got a column of yes/no labels, decision trees and [SVMs](06-support-vector-machines.md) and [Naive Bayes](07-naive-bayes.md) all learned by comparing their guesses against a ground truth someone had already written down. Clustering is what you do when nobody wrote anything down.

**The everyday version.** You empty a drawer of loose photographs onto a table and start sorting them into piles. Nobody told you how many piles there should be, or what each pile means. You just notice that these five are all beach, those three are all snow, and those two do not go with anything. Afterwards you look at the piles and *name* them — "holidays", "the dog", "documents I should have shredded". The naming comes last, and it comes from you, not from the algorithm. **That is clustering: the machine finds the groups, and a human decides what the groups mean.**

**Why this is genuinely harder than supervised learning.** In supervised learning "correct" is defined for you: the label is either right or it isn't. In clustering, "correct" is a modelling choice you make when you pick the algorithm, because *every clustering algorithm answers a slightly different question*:

- **k-means** asks: *which $k$ centres minimize the total squared distance from every point to its nearest centre?* Its notion of a cluster is a **blob around a centre**.
- **Agglomerative hierarchical clustering** asks: *if I repeatedly glue together the two closest groups, what tree do I get?* Its notion of a cluster is **whatever sits at some level of that tree**, and it gives you *all* the levels at once.
- **DBSCAN** asks: *where is the data dense, and where is it empty?* Its notion of a cluster is a **connected region of high density**, with the freedom to declare some points to be nothing at all.

Hand the same dataset to all three and you can easily get three different, all defensible, answers. This chapter's real subject is not three algorithms — it is learning which question you are actually asking.

**A concrete miniature, used throughout.** Eight points in two dimensions:

| point | `x₁` | `x₂` |
|---|---|---|
| A | 1 | 1 |
| B | 1 | 3 |
| C | 3 | 1 |
| D | 3 | 3 |
| E | 8 | 1 |
| F | 8 | 3 |
| G | 10 | 1 |
| H | 10 | 3 |

Plot them and you see two obvious squares: `{A, B, C, D}` on the left with centre `(2, 2)`, and `{E, F, G, H}` on the right with centre `(9, 2)`. This is deliberately easy, because we are going to run k-means on it *by hand*, step by step, and watch it discover exactly that — and then watch it fail on the same data from a different starting point, ending at a solution that is **6.6× worse** and that it has no way of recognizing as wrong.

**Where the difficulty really lives.** Three questions that will not go away:

1. **How many clusters?** k-means makes you say $k$ up front, and there is no test-set accuracy to appeal to. The elbow method and the silhouette score are the two standard answers, and both are heuristics, not proofs.
2. **What does "close" mean?** All three algorithms in this chapter run on distances, usually the **Euclidean distance** $‖\mathbf{x} - \mathbf{y}‖₂$ introduced in [K-Nearest Neighbours](03-k-nearest-neighbors.md). Distance has units, so multiplying one feature by 50 changes the answer. Measured below: the *same* three blobs go from a perfect $ARI = 1.0000$ to $ARI = 0.4975$ purely because one column was recorded in a different unit. **Standardize first, essentially always.**
3. **Is the structure real?** Every clustering algorithm returns clusters. Feed k-means pure uniform noise with $k = 5$ and you get five clusters, with centroids and an inertia and everything. The algorithm has no way to say "there is nothing here."

**Where you meet this at work.** Customer segmentation, anomaly and fraud detection (DBSCAN's *noise* label is a fraud score), grouping near-duplicate documents or images, quantizing embeddings for fast retrieval, compressing colour palettes, and — the most common use of all — the exploratory first pass on a new dataset, before anyone has decided what to predict.

## The Math

### k-means: The Objective

**Step 1: write down what "good" means.** Choose $k$ **centroids** $\mu ₁, ..., \mu _k$ and an assignment `c(i) ∈ {1, ..., k}` for every point. The cost is the **within-cluster sum of squares**, universally abbreviated **WCSS** and called **inertia** in scikit-learn:


$$
J(c, \mu ) = \sum ᵢ₌₁ⁿ ‖ xᵢ - \mu _{c(i)} ‖^2
$$


Read it as: *for every point, measure how far it is from its own cluster's centre, square that, and add it all up.* Squaring is what makes the whole thing tractable, and it is also why k-means dislikes outliers — a point twice as far away contributes four times as much.

**Step 2: notice that you cannot just try all the options.** $J$ depends on two things at once, the assignment and the centroids, and the assignment is discrete. The number of ways to split `n` points into $k$ non-empty groups is a **Stirling number of the second kind**. For our eight points and $k = 2$ that is $2⁷ - 1 = 127$, small enough to brute force (we will). For $n = 100$ and $k = 3$ it is about **8.6 × 10⁴⁶**. Exhaustive search is out, and minimizing $J$ exactly is in fact NP-hard in general — a named result, mentioned here with a pointer in Further Reading, not proved.

**Step 3: the trick — optimize one thing at a time.** $J$ is hard *jointly* but trivial in each variable separately.

*Fix the centroids, solve for the assignment.* Each point appears in exactly one term of the sum, and that term is $‖xᵢ - \mu _{c(i)}‖²$. Nothing about point `i` affects any other point. So the best possible choice is the obvious one:


$$
c(i) = argmin_j ‖ xᵢ - \mu _j ‖^2
$$


**assign every point to its nearest centroid.** (Squared distance and distance have the same argmin because squaring is monotone on non-negative numbers, so you can skip the square root — a real speedup.)

*Fix the assignment, solve for the centroids.* Now the sum splits into $k$ independent pieces, one per cluster. For cluster $j$ we want the $\mu _j$ minimizing $\sum _{i ∈ S_j} ‖xᵢ - \mu _j‖²$. Differentiate with respect to $\mu _j$ using the vector calculus from [Calculus](../01-math-foundations/02-calculus.md):


$$
\partial /\partial \mu _j  \sum _{i ∈ S_j} ‖xᵢ - \mu _j‖^2  =  -2 \sum _{i ∈ S_j} (xᵢ - \mu _j)  =  0
⟹   \sum _{i ∈ S_j} xᵢ  =  |S_j| \mu _j
⟹   \mu _j = (1/|S_j|) \sum _{i ∈ S_j} xᵢ
$$


**the centroid is the mean of its members.** That is where the name comes from, and it is why the algorithm is tied to squared *Euclidean* distance specifically: the mean is the minimizer of squared error, and of nothing else. (Switch to absolute distance and the minimizer becomes the median — that is k-medians. Insist the centre be an actual data point and you get k-medoids.)

**Step 4: alternate.** This is **Lloyd's algorithm**, and it is the entire method:


$$
initialize k centroids
repeat:
    ASSIGN : c(i) = argmin_j ||x_i - mu_j||^2\quad \text{for} \quad every point i
    UPDATE : mu_j = mean of the points assigned to j
until the assignments (equivalently the centroids) stop changing
$$


Each half-step can only lower $J$ or leave it alone, and there are finitely many assignments, so the procedure cannot run forever — it terminates at a point where neither step can improve anything. That is a **local** minimum, and nothing about the argument says it is the global one. We will see it fail concretely in a moment.

**Cost.** Each iteration computes $n \times  k$ distances in $d$ dimensions: $O(n k d)$ time, $O(n k d I)$ for $I$ iterations. $I$ is usually small — 3 iterations on the toy set below, 3 on a 300-point three-blob set. This is why k-means scales to millions of points while [hierarchical clustering](#hierarchical-clustering-agglomerative), at $O(n^2)$ memory, does not.

### k-means Worked End to End: Three Iterations by Hand

The eight points from the Intuition, $k = 2$, starting from the deliberately lopsided pair of centroids $\mu ₁ = \mathbf{A} = (1, 1)$ and $\mu ₂ = \mathbf{C} = (3, 1)$ — both inside the *left* square, which is exactly the sort of unlucky start random initialization produces.

---

**Iteration 1 — assign.** Compute the Euclidean distance from each point to each centroid and take the smaller. (I show real distances rather than squared ones because they are easier to sanity-check against the picture; the argmin is identical.)

| point | to $\mu ₁ = (1,1)$ | to $\mu ₂ = (3,1)$ | winner |
|---|---|---|---|
| A (1,1) | $\\sqrt {0+0}  = 0.0000$ | $\\sqrt {4+0}  = 2.0000$ | **1** |
| B (1,3) | $\\sqrt {0+4}  = 2.0000$ | $\\sqrt {4+4}  = 2.8284$ | **1** |
| C (3,1) | $\\sqrt {4+0}  = 2.0000$ | $\\sqrt {0+0}  = 0.0000$ | **2** |
| D (3,3) | $\\sqrt {4+4}  = 2.8284$ | $\\sqrt {0+4}  = 2.0000$ | **2** |
| E (8,1) | $\\sqrt {49+0}  = 7.0000$ | $\\sqrt {25+0}  = 5.0000$ | **2** |
| F (8,3) | $\\sqrt {49+4}  = 7.2801$ | $\\sqrt {25+4}  = 5.3852$ | **2** |
| G (10,1) | $\\sqrt {81+0}  = 9.0000$ | $\\sqrt {49+0}  = 7.0000$ | **2** |
| H (10,3) | $\\sqrt {81+4}  = 9.2195$ | $\\sqrt {49+4}  = 7.2801$ | **2** |

Clusters: $S₁ = {\mathbf{A}, \mathbf{B}}$, $S₂ = {\mathbf{C}, \mathbf{D}, \mathbf{E}, \mathbf{F}, \mathbf{G}, \mathbf{H}}$. Notice how bad this is — six of the eight points are lumped together, including the entire right-hand square with two points of the left one. That is what a bad initialization buys you.

**Iteration 1 — update.** Average each cluster's members, coordinate by coordinate.


$$
\mu ₁ = ( (1+1)/2 , (1+3)/2 ) = ( 2/2 , 4/2 ) = (1, 2)
\mu ₂ = ( (3+3+8+8+10+10)/6 , (1+3+1+3+1+3)/6 ) = ( 42/6 , 12/6 ) = (7, 2)
$$


The second centroid just jumped from `(3, 1)` to `(7, 2)` — it was dragged right by the four far-away points it had swallowed. **The maximum coordinate shift is 4.0**, so we are nowhere near converged.

---

**Iteration 2 — assign.** Same table, new centroids $\mu ₁ = (1, 2)$ and $\mu ₂ = (7, 2)$.

| point | to $\mu ₁ = (1,2)$ | to $\mu ₂ = (7,2)$ | winner |
|---|---|---|---|
| A (1,1) | $\\sqrt {0+1}  = 1.0000$ | $\\sqrt {36+1}  = 6.0828$ | **1** |
| B (1,3) | $\\sqrt {0+1}  = 1.0000$ | $\\sqrt {36+1}  = 6.0828$ | **1** |
| C (3,1) | $\\sqrt {4+1}  = 2.2361$ | $\\sqrt {16+1}  = 4.1231$ | **1** |
| D (3,3) | $\\sqrt {4+1}  = 2.2361$ | $\\sqrt {16+1}  = 4.1231$ | **1** |
| E (8,1) | $\\sqrt {49+1}  = 7.0711$ | $\\sqrt {1+1}  = 1.4142$ | **2** |
| F (8,3) | $\\sqrt {49+1}  = 7.0711$ | $\\sqrt {1+1}  = 1.4142$ | **2** |
| G (10,1) | $\\sqrt {81+1}  = 9.0554$ | $\\sqrt {9+1}  = 3.1623$ | **2** |
| H (10,3) | $\\sqrt {81+1}  = 9.0554$ | $\\sqrt {9+1}  = 3.1623$ | **2** |

$\mathbf{C}$ and $D$ have switched sides. Clusters are now $S₁ = {\mathbf{A}, \mathbf{B}, \mathbf{C}, \mathbf{D}}$, $S₂ = {\mathbf{E}, \mathbf{F}, \mathbf{G}, \mathbf{H}}$ — the correct answer, reached after one bad round.

**Iteration 2 — update.**


$$
\mu ₁ = ( (1+1+3+3)/4 , (1+3+1+3)/4 ) = ( 8/4 , 8/4 ) = (2, 2)
\mu ₂ = ( (8+8+10+10)/4 , (1+3+1+3)/4 ) = ( 36/4 , 8/4 ) = (9, 2)
$$


Maximum shift **2.0**. Still moving, so we must run at least one more round — the algorithm does not know it has arrived until it checks.

---

**Iteration 3 — assign.** With $\mu ₁ = (2, 2)$ and $\mu ₂ = (9, 2)$, every one of the four left points is at distance $\\sqrt {1+1}  = 1.4142$ from $\mu ₁$ and at `6.0828` or `8.0623` from $\mu ₂$; symmetrically on the right. **No point changes cluster.**

**Iteration 3 — update.** The means of unchanged sets are the unchanged means: $\mu ₁ = (2, 2)$, $\mu ₂ = (9, 2)$. **Maximum shift 0.0 — converged. Stop.**

**Final cost.** Each of the eight points sits at squared distance $1² + 1² = 2$ from its centroid, so


$$
WCSS = 8 \times  2 = 16
$$


**The same data, a different start, a much worse answer.** Now initialize at $\mu ₁ = \mathbf{A} = (1, 1)$ and $\mu ₂ = \mathbf{B} = (1, 3)$ — both on the left again, but stacked *vertically*. Every point's nearest centroid is now decided purely by its `x₂` coordinate: A, C, E, G (all with $x₂ = 1$) go to $\mu ₁$; B, D, F, H (all with $x₂ = 3$) go to $\mu ₂$. The update gives $\mu ₁ = (5.5, 1)$ and $\mu ₂ = (5.5, 3)$; on the next pass nothing changes, and the algorithm stops after **2 iterations** with


$$
WCSS = 106
$$


It has sliced the data **horizontally**, straight through the middle of both real clusters, and it is completely stable there. $106 / 16 = 6.625$, so this local optimum is **6.6× worse than the global one** — and k-means has no internal signal that anything is wrong. This is the single most important practical fact about the algorithm.

### Fixing Initialization: $n_{init}$ and k-means++

**The cheap fix: restart.** Run Lloyd's algorithm from $n_{init}$ different random starts and keep the run with the lowest inertia. Inertia is directly comparable across runs on the same data with the same $k$, so this is a valid selection rule. `sklearn.cluster.KMeans` defaults to $n_{init}=10$. On a 300-point three-blob problem, measured in the from-scratch section below, twenty *single* random starts produced inertias ranging from **496.6703** (the good answer) up to **2213.9093**, with **4 of the 20** stuck above the best. Restarting is not optional.

**The better fix: k-means++ initialization** (Arthur and Vassilvitskii, 2007). Instead of choosing all $k$ starting centroids uniformly at random, choose them one at a time, biased *away* from the ones you already have:

**Step 1.** Pick the first centroid uniformly at random from the data.

**Step 2.** For every point $\mathbf{x}$, let $D(\mathbf{x})$ be the distance to the nearest centroid chosen so far.

**Step 3.** Pick the next centroid at random from the data, with point $\mathbf{x}$ having probability $\mathbf{D}(\mathbf{x})² / \sum  \mathbf{D}(\mathbf{x}')²$.

**Step 4.** Repeat Steps 2–3 until $k$ centroids exist, then run ordinary Lloyd's.

**Worked example on the toy set.** Suppose Step 1 picks $\mathbf{A} = (1, 1)$. The squared distances to $\mathbf{A}$ are:

| point | B | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|
| $D(\mathbf{x})^2$ | 4 | 4 | 8 | 49 | 53 | 81 | 85 |

These sum to **284**, giving selection probabilities


$$
\mathbf{P}(\mathbf{B}) = 4/284  = 0.014085      \mathbf{P}(F) = 53/284 = 0.186620
\mathbf{P}(\mathbf{C}) = 4/284  = 0.014085      \mathbf{P}(G) = 81/284 = 0.285211
\mathbf{P}(D) = 8/284  = 0.028169      \mathbf{P}(H) = 85/284 = 0.299296
\mathbf{P}(E) = 49/284 = 0.172535
$$


The probability that the second centroid lands in the **right-hand square** (E, F, G or H) is $(49+53+81+85)/284 = 268/284 = 0.9437$. Uniform random selection would give only $4/7 = 0.5714$. k-means++ turns a coin flip into a **94% chance** of a sensible start — and the exact disaster we walked through above (picking $\mathbf{A}$ and $\mathbf{B}$, both left) has probability $4/284 = 1.4%$ instead of $1/7 = 14.3%$. It costs one extra pass over the data per centroid.

### Choosing k: The Elbow Method

**Step 1: understand why you cannot just minimize inertia.** Inertia is monotonically non-increasing in $k$: any $k$-clustering can be improved (or matched) by splitting one cluster in two, and at $k = n$ every point is its own centroid and $WCSS = 0$ exactly. So "pick the $k$ with lowest inertia" always answers `n`. Inertia measures *fit*, and more clusters always fit better — the same overfitting logic as [Bias, Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md), with $k$ as the complexity dial.

**Step 2: look at the *rate* of improvement instead.** Plot inertia against $k$. While $k$ is below the true number of groups, each extra cluster splits a genuinely heterogeneous blob and inertia falls off a cliff. Once $k$ passes the true number, extra clusters can only carve up blobs that were already tight, and the improvement becomes small and roughly linear. The $k$ at the **corner** — the last big drop — is the elbow.

**Step 3: worked example on the eight toy points.** Here is the *optimal* WCSS at each $k$, found by exhaustively enumerating every partition (127 of them for $k = 2$, 966 for $k = 3$) rather than trusting a local optimum:

| $k$ | optimal WCSS | drop from previous |
|---|---|---|
| 1 | 114.0 | — |
| 2 | **16.0** | **98.0** |
| 3 | 12.0 | 4.0 |
| 4 | 8.0 | 4.0 |
| 5 | 6.0 | 2.0 |

Check $k = 1$ by hand: the single centroid is the mean of all eight points, $(44/8, 16/8) = (5.5, 2)$. Each point contributes $(x₁ - 5.5)² + (x₂ - 2)²$; for the four points with `x₁ ∈ {1, 10}` that is $20.25 + 1 = 21.25$ each, and for the four with `x₁ ∈ {3, 8}` it is $6.25 + 1 = 7.25$ each. Total: $4(21.25) + 4(7.25) = 85 + 29 = 114$. ✓

The elbow is unmistakable. Going from 1 to 2 clusters removes **98** units of cost — **86% of everything there was** — and every later step removes at most 4. **$k = 2$.** Note also that inertia keeps falling after the elbow (16 → 12 → 8 → 6) exactly as Step 1 predicted; the elbow is in the *derivative*, not the level.

**Step 4: the same picture on realistic data.** On 450 standardized points in three Gaussian blobs, measured in the library section:

| $k$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| inertia | 900.00 | 282.85 | **28.38** | 24.36 | 20.65 | 16.97 | 15.26 |
| drop | — | 617.15 | **254.47** | 4.02 | 3.71 | 3.68 | 1.71 |

The drops are 617, then 254, then **4.02** — a factor-of-63 collapse in the improvement rate the moment $k$ exceeds 3. ($k = 1$ gives exactly 900 because standardizing 450 points with 2 features makes the total variance $450 \times  2 = 900$.)

**Step 5: know when the elbow lies.** It is a *visual* heuristic with no theory behind it, and on real data the curve is often a smooth arc with no corner at all. Three things to do about that:

- **Cross-check with the silhouette score.** For each point, let `a` be its mean distance to the other members of its own cluster and $b$ its mean distance to the members of the nearest *other* cluster; the point's silhouette is $s = (b - a) / max(a, b) ∈ [-1, 1]$. Average over all points. Near 1 means tight and well-separated; near 0 means on a boundary; negative means the point is probably in the wrong cluster. On the blob data above, silhouette peaks decisively at $k = 3$ (**0.8450**, against 0.6870 at $k = 2$ and 0.6877 at $k = 4$), which agrees with the elbow. You implement this from scratch in Exercise 5.
- **Beware that silhouette has the same blind spot as k-means.** It rewards compact, roughly spherical clusters. On the two-moons data below, silhouette *prefers* the wrong k-means answer (**0.4938**) to the perfectly correct single-linkage answer (**0.3803**). An internal index cannot rescue you from a model whose assumptions do not fit.
- **Let the problem choose.** If the clusters become a marketing team's segments, $k = 47$ is useless no matter what the curve says. Domain constraints beat both heuristics.

### Hierarchical Clustering (Agglomerative)

k-means needs $k$ in advance and gives one flat partition. **Agglomerative clustering** gives you every $k$ at once, as a tree.

**Step 1: start with `n` clusters, one per point.**

**Step 2: compute the distance between every pair of clusters** under a chosen **linkage** rule, and merge the closest pair. Record the height at which they merged.

**Step 3: repeat** until a single cluster remains. The record of merges is the **dendrogram**.

**Step 4: cut the tree** at whatever height (or whatever number of clusters) you want. Cutting is a separate decision made *after* fitting — that is the whole appeal.

**The linkage rule is the model.** Given clusters $U$ and $\mathbf{V}$:

| linkage | $d(U, \mathbf{V})$ | character |
|---|---|---|
| **single** | `min` over pairs | follows thin chains; finds long, snaky, non-convex clusters; prone to *chaining*, where two dense blobs get bridged by a line of stragglers |
| **complete** | `max` over pairs | insists every member be close to every member; produces compact, roughly equal-diameter clusters; sensitive to outliers |
| **average** (UPGMA) | mean over all pairs | a compromise; the default in much of biology |
| **Ward** | the increase in total WCSS caused by merging | minimizes exactly the k-means objective, greedily; scikit-learn's default; requires Euclidean distance |

**Worked example, five points, by hand.** Take $P1 = (1,1)$, $P2 = (2,2)$, $P3 = (5,6)$, $P4 = (7,7)$, $P5 = (12,2)$. The Euclidean distance matrix:

|  | P1 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|
| **P1** | 0.0000 | 1.4142 | 6.4031 | 8.4853 | 11.0454 |
| **P2** | 1.4142 | 0.0000 | 5.0000 | 7.0711 | 10.0000 |
| **P3** | 6.4031 | 5.0000 | 0.0000 | 2.2361 | 8.0623 |
| **P4** | 8.4853 | 7.0711 | 2.2361 | 0.0000 | 7.0711 |
| **P5** | 11.0454 | 10.0000 | 8.0623 | 7.0711 | 0.0000 |

Spot-check one entry: $d(P1, P3) = \\sqrt {(5-1} ² + (6-1)²) = \\sqrt {16 + 25}  = \\sqrt {41}  = 6.4031$. ✓

**Single linkage, merge by merge.**

**Merge 1.** The smallest entry anywhere in the matrix is $d(P1, P2) = 1.4142$. Merge them. **Height 1.4142.**

**Merge 2.** Update: $d({P1,P2}, P3) = min(6.4031, 5.0000) = 5.0000$; $d({P1,P2}, P4) = min(8.4853, 7.0711) = 7.0711$; $d({P1,P2}, P5) = min(11.0454, 10.0000) = 10.0000$. The remaining originals are unchanged. The smallest live distance is now $d(P3, P4) = 2.2361$. Merge. **Height 2.2361.**

**Merge 3.** Three clusters left: `{P1,P2}`, `{P3,P4}`, `{P5}`.
- $d({P1,P2}, {P3,P4}) = min(6.4031, 8.4853, 5.0000, 7.0711) = 5.0000$
- $d({P1,P2}, {P5}) = 10.0000$
- $d({P3,P4}, {P5}) = min(8.0623, 7.0711) = 7.0711$

Smallest is 5.0000. Merge `{P1,P2}` with `{P3,P4}`. **Height 5.0000.**

**Merge 4.** Only `{P1,P2,P3,P4}` and `{P5}` remain, at $min(11.0454, 10.0000, 8.0623, 7.0711) = 7.0711$. **Height 7.0711.** Done — 4 merges for 5 points, as always.

**Now redo it with complete linkage, and watch the tree change shape.** Merges 1 and 2 are identical (a merge of two singletons has the same distance under every linkage). But at merge 3:

- $d({P1,P2}, {P3,P4}) = max(6.4031, 8.4853, 5.0000, 7.0711) = 8.4853$
- $d({P1,P2}, {P5}) = max(11.0454, 10.0000) = 11.0454$
- $d({P3,P4}, {P5}) = max(8.0623, 7.0711) = 8.0623$

The smallest is now **8.0623**, so complete linkage merges `{P3,P4}` with `{P5}` — a **different topology**. The final merge happens at $max(...) = 11.0454$.

| | merge 3 | merge 4 | 2-cluster cut gives |
|---|---|---|---|
| single | ${P1,P2} + {P3,P4}$ at 5.0000 | $+ P5$ at 7.0711 | `{P1,P2,P3,P4}` and `{P5}` |
| complete | ${P3,P4} + P5$ at 8.0623 | $+ {P1,P2}$ at 11.0454 | `{P1,P2}` and `{P3,P4,P5}` |
| average | ${P1,P2} + {P3,P4}$ at 6.7399 | $+ P5$ at 9.0447 | `{P1,P2,P3,P4}` and `{P5}` |
| Ward | ${P3,P4} + P5$ at 8.6603 | $+ {P1,P2}$ at 11.4368 | `{P1,P2}` and `{P3,P4,P5}` |

Same five points, same distances, **two different two-cluster answers** depending on a single keyword argument. Single linkage sees `P5` as the lone outsider; complete linkage sees `{P1, P2}` as the tight little pair and everything else as one loose group. (Check the average-linkage height: $(6.4031 + 8.4853 + 5.0000 + 7.0711)/4 = 26.9595/4 = 6.7399$. ✓) Neither is "right"; they answer different questions.

**Cost.** You need all $n^2$ pairwise distances, so agglomerative clustering is $O(n^2)$ in memory and $\mathbf{O}(n² \log  n)$ to $O(n^3)$ in time. At $n = 100,000$ the distance matrix alone is 80 GB in float64. **This is a small-to-medium-data algorithm**, and the honest reason k-means dominates in industry.

### DBSCAN: Clustering by Density

**Density-Based Spatial Clustering of Applications with Noise** throws out the idea of a cluster centre entirely. Its picture is: *a cluster is a region where points are packed together, separated from other such regions by sparse space, and anything in the sparse space is noise.*

**Step 1: the two hyperparameters.**
- $\epsilon $ (**eps**) — the radius of a neighbourhood.
- **minPts** — how many points must be inside that radius (including the point itself, in scikit-learn's convention) for the neighbourhood to count as dense.

**Step 2: classify every point into one of three kinds.**
- **Core point:** $|N_\epsilon (\mathbf{x})| \geq  minPts$. It sits in a dense region.
- **Border point:** not core, but lies within $\epsilon $ of some core point. It sits on the fringe of a cluster.
- **Noise point:** neither. It belongs to nothing.

**Step 3: grow clusters from core points.** Two core points within $\epsilon $ of each other are joined; follow those links transitively (this is just connected components on the core points) and each component becomes a cluster. Then attach every border point to a cluster of a core point that reaches it.

**Step 4: return.** Every point ends up with a cluster label or the label $-1$ for noise. **You never specified the number of clusters** — it fell out of the density structure.

**Worked example, nine points, by hand.** Take $\epsilon  = 2$ and $minPts = 3$:

| point | coords | | point | coords |
|---|---|---|---|---|
| Q1 | (1, 1) | | Q6 | (8, 8) |
| Q2 | (1, 2) | | Q7 | (9, 9) |
| Q3 | (2, 1) | | Q8 | (8, 9) |
| Q4 | (2, 3) | | Q9 | (5, 8) |
| Q5 | (4, 3) | | | |

**Step A — every neighbourhood.** List, for each point, everything within distance 2 (itself included).

| point | neighbours within $\epsilon  = 2$ | $\|N\|$ | verdict |
|---|---|---|---|
| Q1 | Q1, Q2 (1.0000), Q3 (1.0000) | 3 | **core** |
| Q2 | Q2, Q1 (1.0000), Q3 (1.4142), Q4 (1.4142) | 4 | **core** |
| Q3 | Q3, Q1 (1.0000), Q2 (1.4142), Q4 (2.0000) | 4 | **core** |
| Q4 | Q4, Q2 (1.4142), Q3 (2.0000), Q5 (2.0000) | 4 | **core** |
| Q5 | Q5, Q4 (2.0000) | 2 | not core |
| Q6 | Q6, Q7 (1.4142), Q8 (1.0000) | 3 | **core** |
| Q7 | Q7, Q6 (1.4142), Q8 (1.0000) | 3 | **core** |
| Q8 | Q8, Q6 (1.0000), Q7 (1.0000) | 3 | **core** |
| Q9 | Q9 | 1 | not core |

Two boundary cases worth checking by hand. $d(Q1, Q4) = \\sqrt {(2-1} ² + (3-1)²) = \\sqrt {5}  = 2.2361 > 2$, so Q4 is *not* in Q1's neighbourhood — which is why Q1 has exactly 3 neighbours and only just qualifies as core. And $d(Q3, Q5) = \\sqrt {(4-2} ² + (3-1)²) = \\sqrt {8}  = 2.8284 > 2$, so Q5 is reachable only from Q4.

**Step B — classify the two non-core points.**
- **Q5** is within $\epsilon $ of **Q4**, which is core ⟹ **border point**, joining Q4's cluster.
- **Q9**'s nearest neighbours are Q6 at distance 3.0000 and Q8 at $\\sqrt {9+1}  = 3.1623$ — both beyond $\epsilon  = 2$. It is within $\epsilon $ of no core point ⟹ **noise**.

**Step C — connect the core points.** Q1–Q2–Q3–Q4 are all mutually within 2 of at least one other in the group, so they form one connected component. Q6–Q7–Q8 form another. The gap between the two groups is at least $d(Q5, Q6) = \\sqrt {16+25}  = 6.4031$, far more than $\epsilon $, so they never join.

**Result.**


$$
cluster 0 : Q1, Q2, Q3, Q4  (core)  +  Q5 (border)
cluster 1 : Q6, Q7, Q8      (core)
noise     : Q9
$$


Verified against $sklearn.cluster.DBSCAN(eps=2, min_{samples}=3)$, which returns labels $[0, 0, 0, 0, 0, 1, 1, 1, -1]$ and core-point indices `{Q1, Q2, Q3, Q4, Q6, Q7, Q8}` — exactly the hand computation.

**Step 5: how the two knobs behave.** Measured on the same nine points:

| $\epsilon $ (minPts = 3) | clusters | noise | | minPts ($\epsilon $ = 2) | clusters | noise |
|---|---|---|---|---|---|---|
| 1.0 | 2 | 3 (Q4, Q5, Q9) | | 2 | 2 | 1 |
| 1.5 | 2 | 2 (Q5, Q9) | | 3 | 2 | 1 |
| **2.0** | **2** | **1 (Q9)** | | 4 | 1 | 4 |
| 3.0 | 2 | 0 | | 5 | 0 | 9 |
| 6.0 | 1 | 0 | | | | |

Turn $\epsilon $ down and everything becomes noise; turn it up and everything becomes one cluster. Turn `minPts` up and the same thing happens from the other direction — at $minPts = 5$ no point in this dataset has five neighbours within 2, so **every point is noise and there are zero clusters**. DBSCAN never errors; it just quietly returns a degenerate answer, so always check `len(set(labels) - {-1})` and the noise fraction.

**Step 6: how to pick them in practice.**
- **minPts**: a common default is $2 \times  d$, and at minimum $d + 1$. Larger values give more robust clusters and more noise.
- **$\epsilon $**: the **k-distance plot**. Compute each point's distance to its $(minPts - 1)$-th nearest neighbour, sort those distances ascending, and plot. Points inside clusters have small values; noise points have large ones, so the curve has a knee. Set $\epsilon $ at the knee. Measured on the moons data below with $minPts = 5$, the 4th-nearest-neighbour distance is 0.1042 at the median, 0.1553 at the 90th percentile, 0.2231 at the 99th, and 0.5226 at the maximum — the jump between the 99th percentile and the maximum is the noise tail, and any $\epsilon $ in the 0.2–0.3 range works.

**Step 7: know the failure modes.**
- **Varying density.** A single global $\epsilon $ cannot serve a dense cluster and a sparse one at the same time: tune it for the dense one and the sparse one becomes noise; tune it for the sparse one and the dense ones merge. **HDBSCAN** exists precisely to fix this.
- **High dimensions.** $\epsilon $ is a distance, and distances concentrate as $d$ grows ([K-Nearest Neighbours](03-k-nearest-neighbors.md), [Dimensionality Reduction](09-dimensionality-reduction.md)); above roughly 10–20 dimensions the neighbourhood counts stop discriminating. Reduce dimensions first.
- **Border points are order-dependent.** A border point within $\epsilon $ of core points in *two* different clusters is assigned to whichever cluster the scan reached first. Verified: on nine 1-D points with $\epsilon  = 1, minPts = 4$, the shared border point at $\mathbf{x} = 2.0$ joins the left cluster when the rows are in ascending order and the right cluster when they are reversed. It is a real, documented non-determinism, and it affects only border points — cores and noise are order-invariant.

### Where the Three Algorithms Disagree

| | k-means | agglomerative | DBSCAN |
|---|---|---|---|
| number of clusters | you specify $k$ | cut the tree afterwards | emerges from $\epsilon $, minPts |
| cluster shape | convex, roughly spherical | depends on linkage | arbitrary |
| outliers | forced into a cluster; drag centroids | forced into a cluster | labelled $-1$, excluded |
| complexity | $O(n k d I)$ | $O(n^2)$ memory | $\mathbf{O}(n \log  n)$ with an index, $O(n^2)$ without |
| new points | `predict()` from centroids | no | no (no `predict`) |
| determinism | no (random init) | yes | yes except border points |
| main knob | $k$ | linkage, cut height | $\epsilon $, minPts |

**The one-line summary:** k-means when you have many points, roughly round clusters, and a $k$ in mind; agglomerative when `n` is modest and the *nesting* is what you care about; DBSCAN when clusters are oddly shaped or you need outliers named as outliers.

## Where This Is Used in Machine Learning

**Customer and user segmentation.** The archetype. Take behavioural features — recency, frequency, monetary value, session length, feature-adoption counts — standardize them, run k-means with $k$ between 4 and 8, and hand the centroids to a product team who name the segments. The centroid *is* the deliverable: "segment 3 is high-frequency, low-basket-size, mobile-only." Almost every consumer company has this pipeline, and almost every one of them rebuilds it quarterly because behaviour drifts.

**Anomaly and fraud detection.** DBSCAN's $-1$ label is an outlier detector you get for free: a transaction that is not density-reachable from any dense region of normal behaviour is, by construction, unusual. In practice this is a *candidate generator* feeding a supervised model or a human review queue, because unlabeled anomalies are cheap and labelled fraud is expensive. k-means gets used the same way via distance-to-nearest-centroid as a score.

**Vector quantization and embedding compression.** The technique behind **product quantization**, which is how billion-scale vector search (FAISS, ScaNN) fits in RAM: split a 768-dimensional embedding into 8 sub-vectors of 96 dimensions, run k-means with $k = 256$ on each sub-space, and store 8 one-byte codebook indices instead of 768 floats — a 384× compression with modest recall loss. The same idea compresses images by clustering pixel colours down to a 16- or 256-entry palette. See [Dimensionality Reduction](09-dimensionality-reduction.md) for the linear-projection alternative.

**Semi-supervised labelling and active learning.** With 10,000 unlabeled examples and budget to label 100, do not sample randomly. Cluster into 100 groups and label the point nearest each centroid; you cover the space instead of over-sampling the majority region. This routinely beats random sampling by a wide margin on the resulting model's accuracy.

**Feature engineering.** Cluster the training set, then add "distance to each of the $k$ centroids" as $k$ new features for a supervised model. This gives a linear model a cheap, data-driven nonlinearity — closely related to what a radial-basis-function kernel does in [Support Vector Machines](06-support-vector-machines.md), and what an RBF network's hidden layer computes.

**Deduplication and entity resolution.** Near-duplicate documents, product listings that are the same item from three sellers, user accounts belonging to one person. Embed, then cluster with DBSCAN or single-linkage agglomerative at a tight threshold — both handle the "chain of near-identical items" structure that k-means, with its fixed $k$ and round clusters, cannot.

**Image segmentation.** Cluster pixels by `(R, G, B, x, y)` to split an image into regions. Crude by modern standards, but it is the classical baseline and still shows up inside superpixel algorithms (SLIC is essentially local k-means) that feed modern segmentation networks.

**Bioinformatics and the dendrogram as the deliverable.** Hierarchical clustering of gene-expression matrices, where the *tree* is the scientific result — which tissues group with which, and at what height — not a flat partition. This is also where the linkage-choice question is taken most seriously.

**Exploratory analysis, the honest most-common use.** Before anyone decides what to predict, you cluster and look. The output is not a model that ships; it is the sentence "there appear to be three kinds of user here, and one of them we did not know about."

**A warning that will save you.** Never run k-means on a t-SNE or UMAP embedding. Those methods are *optimized* to make groups look separated, so you will always find clusters, whether or not they exist. Cluster in the original space (or a PCA of it) and use the embedding only to display the result — see [Dimensionality Reduction](09-dimensionality-reduction.md).

## Diagrams

**Diagram 1 — the k-means iteration sequence.** The complete hand walkthrough from "The Math": the loop structure on the left of your mind, the actual numbers at every step.

```mermaid
flowchart TD
    INIT["INITIALIZE k = 2 centroids<br/>mu1 = A = (1,1), mu2 = C = (3,1)<br/>both inside the LEFT square -- a bad,<br/>realistic random start<br/><br/>data: A(1,1) B(1,3) C(3,1) D(3,3)<br/>E(8,1) F(8,3) G(10,1) H(10,3)"]
    INIT --> A1["ITERATION 1 -- ASSIGN<br/>each point to its NEAREST centroid<br/>C(3,1): 2.0000 vs 0.0000 -&gt; cluster 2<br/>E(8,1): 7.0000 vs 5.0000 -&gt; cluster 2<br/>cluster 1 = {A, B}<br/>cluster 2 = {C, D, E, F, G, H}<br/>six of eight points in one lump"]
    A1 --> U1["ITERATION 1 -- UPDATE<br/>each centroid := MEAN of its members<br/>mu1 = (2/2, 4/2) = (1, 2)<br/>mu2 = (42/6, 12/6) = (7, 2)<br/>max coordinate shift = 4.0<br/>mu2 was DRAGGED right by the<br/>four far points it swallowed"]
    U1 --> A2["ITERATION 2 -- ASSIGN<br/>C(3,1): 2.2361 vs 4.1231 -&gt; cluster 1<br/>D(3,3): 2.2361 vs 4.1231 -&gt; cluster 1<br/>C and D SWITCH SIDES<br/>cluster 1 = {A, B, C, D}<br/>cluster 2 = {E, F, G, H}"]
    A2 --> U2["ITERATION 2 -- UPDATE<br/>mu1 = (8/4, 8/4) = (2, 2)<br/>mu2 = (36/4, 8/4) = (9, 2)<br/>max coordinate shift = 2.0<br/>still moving, so keep going"]
    U2 --> A3["ITERATION 3 -- ASSIGN<br/>every left point is 1.4142 from mu1<br/>and 6.0828 or 8.0623 from mu2<br/>NO POINT CHANGES CLUSTER"]
    A3 --> U3["ITERATION 3 -- UPDATE<br/>means of unchanged sets are unchanged<br/>mu1 = (2, 2), mu2 = (9, 2)<br/>max coordinate shift = 0.0"]
    U3 --> CHK{"did anything move?"}
    CHK -->|"yes"| A1
    CHK -->|"no"| DONE["CONVERGED after 3 iterations<br/>WCSS = 8 points x 2 = 16"]
    INIT --> BAD["THE SAME DATA, A DIFFERENT START<br/>mu1 = A = (1,1), mu2 = B = (1,3)<br/>nearest centroid now depends only on x2:<br/>A,C,E,G (x2=1) vs B,D,F,H (x2=3)<br/>mu1 = (5.5, 1), mu2 = (5.5, 3)<br/>stable after 2 iterations, WCSS = 106"]
    BAD --> LOCAL["LOCAL MINIMUM, 6.6x WORSE<br/>106 / 16 = 6.625<br/>k-means has NO internal signal that<br/>anything is wrong. Fixes:<br/>1. n_init restarts, keep lowest inertia<br/>2. k-means++ : P(next centroid = x) prop D(x)^2<br/>   -&gt; 94.37% chance of landing in the<br/>   far square vs 57.14% for uniform"]
```

**Diagram 2 — the dendrogram, and how the linkage rule reshapes it.** The same five points and the same distance matrix, merged two different ways. Read each tree top-down: the root is the last merge, the leaves are the original points, and the number on each internal node is the height at which that merge happened.

```mermaid
flowchart TD
    subgraph SL["SINGLE LINKAGE -- d(U,V) = MIN over pairs"]
        S4["merge 4 at height 7.0711<br/>{P1,P2,P3,P4} + {P5}"] --> S3["merge 3 at height 5.0000<br/>{P1,P2} + {P3,P4}<br/>min(6.4031, 8.4853, 5.0000, 7.0711)"]
        S4 --> SP5["P5 (12,2)"]
        S3 --> S1["merge 1 at height 1.4142<br/>the smallest entry in the matrix"]
        S3 --> S2["merge 2 at height 2.2361"]
        S1 --> SP1["P1 (1,1)"]
        S1 --> SP2["P2 (2,2)"]
        S2 --> SP3["P3 (5,6)"]
        S2 --> SP4["P4 (7,7)"]
    end
    subgraph CL["COMPLETE LINKAGE -- d(U,V) = MAX over pairs"]
        C4["merge 4 at height 11.0454<br/>{P1,P2} + {P3,P4,P5}"] --> C1["merge 1 at height 1.4142<br/>identical: singleton merges do not<br/>depend on the linkage rule"]
        C4 --> C3["merge 3 at height 8.0623<br/>{P3,P4} + {P5}<br/>max(8.0623, 7.0711) beats<br/>max(6.4031, 8.4853, 5.0, 7.0711) = 8.4853"]
        C1 --> CP1["P1 (1,1)"]
        C1 --> CP2["P2 (2,2)"]
        C3 --> C2["merge 2 at height 2.2361"]
        C3 --> CP5["P5 (12,2)"]
        C2 --> CP3["P3 (5,6)"]
        C2 --> CP4["P4 (7,7)"]
    end
    CUT["CUT THE TREE TO GET A PARTITION<br/>Cutting is done AFTER fitting -- that is<br/>the whole point of the hierarchy.<br/><br/>cut for 2 clusters:<br/>single -&gt; {P1,P2,P3,P4} and {P5}<br/>complete -&gt; {P1,P2} and {P3,P4,P5}<br/>average -&gt; same as single (heights 6.7399, 9.0447)<br/>Ward -&gt; same as complete (heights 8.6603, 11.4368)<br/><br/>SAME POINTS. SAME DISTANCES.<br/>DIFFERENT ANSWER. The linkage IS the model.<br/>Cost: O(n^2) memory -- 80 GB at n = 100,000."]
    SL --> CUT
    CL --> CUT
```

**Diagram 3 — DBSCAN's three kinds of point.** All nine points of the worked example at $\epsilon  = 2$, $minPts = 3$, with the neighbourhood count that decides each verdict.

```mermaid
flowchart TD
    DEF["THE RULE, eps = 2, minPts = 3<br/>N(x) = every point within distance eps, x included<br/>CORE   : size of N(x) &gt;= minPts<br/>BORDER : not core, but within eps of a CORE point<br/>NOISE  : neither -- label -1, belongs to nothing"]

    subgraph C0["CLUSTER 0 -- one connected component of core points"]
        Q1["Q1 (1,1)<br/>N = {Q1,Q2,Q3}, size = 3<br/>CORE (only just: d(Q1,Q4) = 2.2361 &gt; 2)"]
        Q2["Q2 (1,2)<br/>N = {Q1,Q2,Q3,Q4}, size = 4<br/>CORE"]
        Q3["Q3 (2,1)<br/>N = {Q1,Q2,Q3,Q4}, size = 4<br/>CORE"]
        Q4["Q4 (2,3)<br/>N = {Q2,Q3,Q4,Q5}, size = 4<br/>CORE"]
        Q5["Q5 (4,3)<br/>N = {Q4,Q5}, size = 2 &lt; 3<br/>NOT core, but d(Q4,Q5) = 2.0 &lt;= eps<br/>and Q4 IS core -&gt; BORDER<br/>a border point EXTENDS a cluster<br/>but cannot GROW it further"]
        Q1 ---|"1.0000"| Q2
        Q1 ---|"1.0000"| Q3
        Q2 ---|"1.4142"| Q3
        Q2 ---|"1.4142"| Q4
        Q3 ---|"2.0000"| Q4
        Q4 -.->|"2.0000, one-way"| Q5
    end

    subgraph C1["CLUSTER 1 -- a second component"]
        Q6["Q6 (8,8)<br/>size = 3, CORE"]
        Q7["Q7 (9,9)<br/>size = 3, CORE"]
        Q8["Q8 (8,9)<br/>size = 3, CORE"]
        Q6 ---|"1.4142"| Q7
        Q6 ---|"1.0000"| Q8
        Q7 ---|"1.0000"| Q8
    end

    Q9["Q9 (5,8)<br/>N = {Q9}, size = 1<br/>nearest core points: Q6 at 3.0000,<br/>Q8 at 3.1623 -- both &gt; eps<br/>NOISE, label -1"]

    DEF --> C0
    DEF --> C1
    DEF --> Q9
    C0 -.->|"the gap: d(Q5,Q6) = 6.4031 &gt;&gt; eps<br/>so the components never join"| C1

    C1 --> KNOBS["WHAT THE KNOBS DO (measured on these 9 points)<br/>eps = 1.0 -&gt; 2 clusters, 3 noise<br/>eps = 2.0 -&gt; 2 clusters, 1 noise<br/>eps = 3.0 -&gt; 2 clusters, 0 noise<br/>eps = 6.0 -&gt; 1 cluster, 0 noise<br/>minPts = 4 -&gt; 1 cluster, 4 noise<br/>minPts = 5 -&gt; 0 clusters, ALL 9 noise<br/><br/>DBSCAN never raises an error --<br/>it returns a degenerate answer.<br/>Always check the cluster count and<br/>the noise fraction."]
```

## From-Scratch Implementation

k-means in pure NumPy: k-means++ initialization, Lloyd's algorithm, multiple restarts, and inertia. The distance computation is written as a single matrix product rather than a loop, which is the one optimization that actually matters.

```python
import numpy as np


def pairwise_sq_dists(X, C):
    """Squared Euclidean distance from every row of X to every row of C.

    Uses ||x - c||^2 = ||x||^2 - 2 x·c + ||c||^2 so the whole (n, k) matrix is
    one matrix multiply instead of a Python loop. Clipped at 0 because floating
    point can make a true zero come out as -1e-16.
    """
    return np.maximum(
        (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :], 0.0
    )


def kmeans_plusplus_init(X, k, rng):
    """Pick k starting centroids, spread out on purpose (Arthur & Vassilvitskii)."""
    centroids = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = pairwise_sq_dists(X, np.array(centroids)).min(axis=1)
        total = d2.sum()
        # If every point already sits on a centroid, fall back to uniform.
        probs = d2 / total if total > 0 else np.full(len(X), 1 / len(X))
        centroids.append(X[rng.choice(len(X), p=probs)])
    return np.array(centroids)


def lloyd(X, centroids, max_iter=300, tol=1e-10, trace=False):
    """One run of Lloyd's algorithm from a given starting set of centroids."""
    k = len(centroids)
    centroids = centroids.astype(float).copy()
    labels = np.zeros(len(X), dtype=int)
    for it in range(1, max_iter + 1):
        # --- assignment step: each point takes the nearest centroid -------
        labels = pairwise_sq_dists(X, centroids).argmin(axis=1)
        # --- update step: each centroid becomes its members' mean ---------
        new_centroids = centroids.copy()
        for j in range(k):
            members = X[labels == j]
            if len(members):                 # empty cluster -> leave it put
                new_centroids[j] = members.mean(axis=0)
        shift = np.abs(new_centroids - centroids).max()
        centroids = new_centroids
        if trace:
            print(f"    iter {it}: labels={labels.tolist()} "
                  f"centroids={np.round(centroids, 4).tolist()} shift={shift:.4f}")
        if shift <= tol:                     # nothing moved -> converged
            break
    inertia = pairwise_sq_dists(X, centroids)[np.arange(len(X)), labels].sum()
    return labels, centroids, inertia, it


def kmeans(X, k, n_init=10, max_iter=300, seed=0, init=None, trace=False):
    """Full k-means: n_init restarts, keep the run with the lowest inertia."""
    rng = np.random.default_rng(seed)
    if init is not None:                     # caller supplied fixed centroids
        return lloyd(X, np.asarray(init, float), max_iter, trace=trace)
    best = None
    for _ in range(n_init):
        out = lloyd(X, kmeans_plusplus_init(X, k, rng), max_iter)
        if best is None or out[2] < best[2]:
            best = out
    return best


# ---------------------------------------------------------------- demo 1 --
# The eight-point toy set from "The Math", run from the same bad starting
# centroids A = (1,1) and C = (3,1) used in the hand walkthrough.
X_toy = np.array([[1, 1], [1, 3], [3, 1], [3, 3],
                  [8, 1], [8, 3], [10, 1], [10, 3]], float)

print("=== demo 1: reproducing the hand walkthrough (init at A and C) ===")
labels, C, inertia, iters = kmeans(X_toy, 2, init=[[1, 1], [3, 1]], trace=True)
print(f"  final labels   {labels.tolist()}")
print(f"  final centroids{np.round(C, 4).tolist()}")
print(f"  inertia (WCSS) {inertia:.4f}   iterations {iters}")

# ---------------------------------------------------------------- demo 2 --
print("\n=== demo 2: a bad initialization that converges to a local minimum ===")
for name, init in [("A=(1,1), C=(3,1)  (good)", [[1, 1], [3, 1]]),
                   ("A=(1,1), B=(1,3)  (bad) ", [[1, 1], [1, 3]])]:
    lab, cc, inr, it = kmeans(X_toy, 2, init=init)
    print(f"  {name} -> labels {lab.tolist()} centroids "
          f"{np.round(cc, 4).tolist()} inertia {inr:.4f} in {it} iters")

# ---------------------------------------------------------------- demo 3 --
print("\n=== demo 3: the elbow curve on the toy set ===")
print(f"  {'k':>2} {'inertia':>10} {'drop':>10}")
prev = None
for k in range(1, 6):
    _, _, inr, _ = kmeans(X_toy, k, n_init=50, seed=1)
    drop = "" if prev is None else f"{prev - inr:10.4f}"
    print(f"  {k:>2} {inr:>10.4f} {drop:>10}")
    prev = inr

# ---------------------------------------------------------------- demo 4 --
# A larger, noisier problem: three Gaussian blobs, 300 points, no sklearn.
print("\n=== demo 4: 300 points in three Gaussian blobs ===")
rng = np.random.default_rng(7)
true_centres = np.array([[0.0, 0.0], [6.0, 6.0], [0.0, 7.0]])
X_big = np.vstack([c + rng.normal(0, 1.0, size=(100, 2)) for c in true_centres])
y_big = np.repeat([0, 1, 2], 100)

lab, cent, inr, it = kmeans(X_big, 3, n_init=10, seed=42)
order = np.argsort(cent[:, 1])                      # sort for stable printing
emp = np.array([X_big[y_big == j].mean(0) for j in range(3)])
print(f"  generating centres  {true_centres[np.argsort(true_centres[:, 1])].tolist()}")
print(f"  empirical means     {np.round(emp[np.argsort(emp[:, 1])], 4).tolist()}")
print(f"  recovered centroids {np.round(cent[order], 4).tolist()}")
print(f"  inertia {inr:.4f}, converged in {it} iterations")

# purity: how often the majority true label in a cluster covers the cluster
purity = sum(np.bincount(y_big[lab == j]).max() for j in range(3)) / len(X_big)
print(f"  cluster purity {purity:.4f}")

# ---------------------------------------------------------------- demo 5 --
print("\n=== demo 5: why n_init matters (random single starts vs 10 restarts) ===")
singles = [lloyd(X_big, X_big[np.random.default_rng(s).choice(len(X_big), 3,
                                                              replace=False)])[2]
           for s in range(20)]
singles = np.array(singles)
print(f"  20 single random starts: best {singles.min():.4f}, "
      f"worst {singles.max():.4f}, {np.sum(singles > singles.min() + 1e-6)} "
      f"of 20 landed above the best")
print(f"  kmeans(n_init=10, k-means++): {inr:.4f}")
```

Output:


$$
=== demo 1: reproducing the hand walkthrough (init at \mathbf{A} and \mathbf{C}) ===
    iter 1: labels=[0, 0, 1, 1, 1, 1, 1, 1] centroids=[[1.0, 2.0], [7.0, 2.0]] shift=4.0000
    iter 2: labels=[0, 0, 0, 0, 1, 1, 1, 1] centroids=[[2.0, 2.0], [9.0, 2.0]] shift=2.0000
    iter 3: labels=[0, 0, 0, 0, 1, 1, 1, 1] centroids=[[2.0, 2.0], [9.0, 2.0]] shift=0.0000
  final labels   [0, 0, 0, 0, 1, 1, 1, 1]
  final centroids[[2.0, 2.0], [9.0, 2.0]]
  inertia (WCSS) 16.0000   iterations 3

=== demo 2: a bad initialization that converges to a local minimum ===
  \mathbf{A}=(1,1), \mathbf{C}=(3,1)  (good) -> labels [0, 0, 0, 0, 1, 1, 1, 1] centroids [[2.0, 2.0], [9.0, 2.0]] inertia 16.0000 in 3 iters
  \mathbf{A}=(1,1), \mathbf{B}=(1,3)  (bad)  -> labels [0, 1, 0, 1, 0, 1, 0, 1] centroids [[5.5, 1.0], [5.5, 3.0]] inertia 106.0000 in 2 iters

=== demo 3: the elbow curve on the toy set ===
   k    inertia       drop
   1   114.0000           
   2    16.0000    98.0000
   3    12.0000     4.0000
   4     8.0000     4.0000
   5     6.0000     2.0000

=== demo 4: 300 points in three Gaussian blobs ===
  generating centres  [[0.0, 0.0], [6.0, 6.0], [0.0, 7.0]]
  empirical means     [[-0.1497, -0.1142], [5.9234, 5.9176], [0.0267, 6.5939]]
  recovered centroids [[-0.1497, -0.1142], [5.9555, 5.9221], [0.0536, 6.5827]]
  inertia 496.6703, converged in 3 iterations
  cluster purity 0.9967

=== demo 5: why n_{init} matters (random single starts vs 10 restarts) ===
  20 single random starts: best 496.6703, worst 2213.9093, 4 of 20 landed above the best
  kmeans(n_{init}=10, k-means++): 496.6703
$$


**Reading the output.** Five things worth stopping on.

**1. The trace matches the hand computation line for line.** `iter 1` produces centroids `(1, 2)` and `(7, 2)` with a shift of 4.0; `iter 2` produces `(2, 2)` and `(9, 2)` with a shift of 2.0; `iter 3` moves nothing and stops. Final inertia **16.0000**. This is the whole point of working an example by hand first: when the code and the arithmetic agree to the last digit, you know the code is right *and* you know you understood the algorithm.

**2. The local minimum is real, reproducible, and silent.** Starting from A and C gives inertia 16; starting from A and B gives **106**, in *fewer* iterations. Both runs terminated normally. Nothing in the output of the bad run says "warning, this is 6.6× worse" — you only know because you ran the other one. That is what $n_{init}$ buys.

**3. The elbow on the toy set matches the exhaustive search exactly.** With 50 restarts, k-means++ finds the true optimum at every $k$ from 1 to 5 (114, 16, 12, 8, 6), and the drops are 98, 4, 4, 2. One enormous drop, then nothing. Note that the drop from $k = 3$ to $k = 4$ (4.0) *equals* the drop from 2 to 3, which is a small reminder that the elbow is about the big structural break, not about monotone decay in the drops.

**4. k-means recovers the *sample* means, not the generating centres.** The third blob was generated around `(0, 7)`, but the 100 points actually drawn have mean `(0.0267, 6.5939)` — that is sampling noise, not an algorithmic error. The recovered centroid `(0.0536, 6.5827)` tracks the *empirical* mean almost exactly. It is worth internalizing: k-means estimates the centre of the data you have, and cluster purity of **0.9967** means exactly one of 300 points was assigned to the wrong blob (the blobs at `(6,6)` and `(0,7)` are only about 6 units apart with standard deviation 1, so a little leakage is expected).

**5. Random initialization is genuinely dangerous at realistic sizes.** Twenty single random starts on the same 300 points spanned **496.6703 to 2213.9093** — a factor of 4.5 — and only 16 of 20 found the best solution. The worst run had presumably placed two centroids inside one blob and let a single centroid cover the other two, exactly the failure the toy example showed. The k-means++ plus $n_{init}=10$ version found 496.6703.

## Library Implementation

All three algorithms from scikit-learn, first checked against every hand computation in this chapter, then compared on the same synthetic data — once where k-means is the right tool, and once where it is not.

```python
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

np.set_printoptions(suppress=True, precision=4)

# ---- 0. sklearn agrees with every hand computation in this chapter -------
X_toy = np.array([[1, 1], [1, 3], [3, 1], [3, 3],
                  [8, 1], [8, 3], [10, 1], [10, 3]], float)
km_toy = KMeans(n_clusters=2, init=np.array([[1., 1.], [3., 1.]]),
                n_init=1, algorithm="lloyd").fit(X_toy)
print("toy k-means  centroids", np.round(km_toy.cluster_centers_, 4).tolist(),
      "inertia", round(km_toy.inertia_, 4), "n_iter", km_toy.n_iter_)

H = np.array([[1, 1], [2, 2], [5, 6], [7, 7], [12, 2]], float)
for link in ["single", "complete", "average", "ward"]:
    lab = AgglomerativeClustering(n_clusters=2, linkage=link).fit_predict(H)
    print(f"toy hierarchical {link:>8} 2-cluster labels {lab.tolist()}")

Q = np.array([[1, 1], [1, 2], [2, 1], [2, 3], [4, 3],
              [8, 8], [9, 9], [8, 9], [5, 8]], float)
db_toy = DBSCAN(eps=2.0, min_samples=3).fit(Q)
print("toy DBSCAN   labels", db_toy.labels_.tolist(),
      "core points", (db_toy.core_sample_indices_ + 1).tolist())

# ---- 1. the shared synthetic dataset: three well-separated blobs ---------
Xb, yb = make_blobs(n_samples=450, centers=3, cluster_std=1.0,
                    random_state=42)
Xb = StandardScaler().fit_transform(Xb)

print("\n=== choosing k on the blob data ===")
print(f"{'k':>2} {'inertia':>10} {'silhouette':>11}")
for k in range(1, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xb)
    sil = silhouette_score(Xb, km.labels_) if k > 1 else float("nan")
    print(f"{k:>2} {km.inertia_:>10.2f} {sil:>11.4f}")

# ---- 2. all three algorithms on the SAME dataset -------------------------
def report(name, X, y, models):
    print(f"\n=== {name} ===")
    print(f"{'algorithm':<34} {'#clusters':>10} {'#noise':>7} {'ARI':>8} {'silh':>8}")
    for label, model in models:
        lab = model.fit_predict(X)
        nclust = len(set(lab) - {-1})
        nnoise = int((lab == -1).sum())
        ari = adjusted_rand_score(y, lab)
        mask = lab != -1
        sil = (silhouette_score(X[mask], lab[mask])
               if nclust > 1 and mask.sum() > nclust else float("nan"))
        print(f"{label:<34} {nclust:>10} {nnoise:>7} {ari:>8.4f} {sil:>8.4f}")

blob_models = [
    ("KMeans(k=3)", KMeans(n_clusters=3, n_init=10, random_state=0)),
    ("Agglomerative(ward, k=3)", AgglomerativeClustering(n_clusters=3)),
    ("Agglomerative(single, k=3)",
     AgglomerativeClustering(n_clusters=3, linkage="single")),
    ("DBSCAN(eps=0.3, minPts=5)", DBSCAN(eps=0.3, min_samples=5)),
    ("DBSCAN(eps=0.5, minPts=5)", DBSCAN(eps=0.5, min_samples=5)),
]
report("three spherical blobs (n=450, standardized)", Xb, yb, blob_models)

# ---- 3. the same three algorithms on a non-convex dataset ----------------
Xm, ym = make_moons(n_samples=400, noise=0.06, random_state=42)
Xm = StandardScaler().fit_transform(Xm)
moon_models = [
    ("KMeans(k=2)", KMeans(n_clusters=2, n_init=10, random_state=0)),
    ("Agglomerative(ward, k=2)", AgglomerativeClustering(n_clusters=2)),
    ("Agglomerative(single, k=2)",
     AgglomerativeClustering(n_clusters=2, linkage="single")),
    ("DBSCAN(eps=0.3, minPts=5)", DBSCAN(eps=0.3, min_samples=5)),
]
report("two interleaving half-moons (n=400, standardized)", Xm, ym, moon_models)

# ---- 4. picking eps with the k-distance heuristic ------------------------
print("\n=== k-distance heuristic for eps on the moons (minPts = 5) ===")
d, _ = NearestNeighbors(n_neighbors=5).fit(Xm).kneighbors(Xm)
kd = np.sort(d[:, 4])
for p in [50, 75, 90, 95, 99, 100]:
    print(f"  {p:>3}th percentile of the 4th-NN distance: "
          f"{np.percentile(kd, p):.4f}")

# ---- 5. what happens if you forget to standardize ------------------------
# Three blobs whose separation lives in BOTH features, but feature 0 is
# recorded in a unit 50x smaller (think "metres" vs "millimetres").
print("\n=== scale sensitivity ===")
Xraw, yraw = make_blobs(n_samples=450,
                        centers=np.array([[0., 0.], [4., 0.], [2., 4.]]),
                        cluster_std=0.6, random_state=42)
Xunit = Xraw.copy()
Xunit[:, 0] /= 50.0
for tag, data in [("both features same unit ", Xraw),
                  ("feature 0 in a 50x unit ", Xunit),
                  ("...then standardized    ",
                   StandardScaler().fit_transform(Xunit))]:
    lab = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(data)
    print(f"  {tag} ARI = {adjusted_rand_score(yraw, lab):.4f}")
```

Output:


$$
toy k-means  centroids [[2.0, 2.0], [9.0, 2.0]] inertia 16.0 n_{iter} 3
toy hierarchical   single 2-cluster labels [0, 0, 0, 0, 1]
toy hierarchical complete 2-cluster labels [1, 1, 0, 0, 0]
toy hierarchical  average 2-cluster labels [0, 0, 0, 0, 1]
toy hierarchical     ward 2-cluster labels [1, 1, 0, 0, 0]
toy DBSCAN   labels [0, 0, 0, 0, 0, 1, 1, 1, -1] core points [1, 2, 3, 4, 6, 7, 8]

=== choosing k on the blob data ===
 k    inertia  silhouette
 1     900.00         nan
 2     282.85      0.6870
 3      28.38      0.8450
 4      24.36      0.6877
 5      20.65      0.5048
 6      16.97      0.3539
 7      15.26      0.3524

=== three spherical blobs (n=450, standardized) ===
algorithm                           #clusters  #noise      ARI     silh
KMeans(k=3)                                 3       0   1.0000   0.8450
Agglomerative(ward, k=3)                    3       0   1.0000   0.8450
Agglomerative(single, k=3)                  3       0   1.0000   0.8450
DBSCAN(eps=0.3, minPts=5)                   3       1   0.9967   0.8457
DBSCAN(eps=0.5, minPts=5)                   3       0   1.0000   0.8450

=== two interleaving half-moons (n=400, standardized) ===
algorithm                           #clusters  #noise      ARI     silh
KMeans(k=2)                                 2       0   0.4748   0.4938
Agglomerative(ward, k=2)                    2       0   0.4959   0.4383
Agglomerative(single, k=2)                  2       0   1.0000   0.3803
DBSCAN(eps=0.3, minPts=5)                   2       1   0.9950   0.3820

=== k-distance heuristic\quad \text{for} \quad eps on the moons (minPts = 5) ===
   50th percentile of the 4th-NN distance: 0.1042
   75th percentile of the 4th-NN distance: 0.1294
   90th percentile of the 4th-NN distance: 0.1553
   95th percentile of the 4th-NN distance: 0.1721
   99th percentile of the 4th-NN distance: 0.2231
  100th percentile of the 4th-NN distance: 0.5226

=== scale sensitivity ===
  both features same unit  ARI = 1.0000
  feature 0 in a 50x unit  ARI = 0.4975
  \dotsthen standardized     ARI = 1.0000
$$


**Reading the output.** Six results.

**1. scikit-learn reproduces every hand computation in this chapter.** `KMeans` from `[(1,1), (3,1)]` returns centroids `(2,2)` and `(9,2)`, inertia **16.0**, $n_{iter}_ = 3$ — the three iterations we walked through. The five-point hierarchical example gives `[0,0,0,0,1]` under single and average linkage (`{P1..P4}` vs `{P5}`) and `[1,1,0,0,0]` under complete and Ward (`{P1,P2}` vs `{P3,P4,P5}`), exactly the topology split the linkage table predicted. DBSCAN returns $[0,0,0,0,0,1,1,1,-1]$ with core points `{Q1,Q2,Q3,Q4,Q6,Q7,Q8}` — Q5 border, Q9 noise. Nothing in this chapter is asserted without a machine agreeing.

**2. The elbow and the silhouette agree, and both say 3.** Inertia drops 617, then 254, then **4.02** — the collapse in improvement rate is a factor of 63. Silhouette peaks at $k = 3$ with **0.8450**, well above 0.6870 at $k = 2$ and 0.6877 at $k = 4$. When two independent heuristics agree this loudly, take the answer.

**3. On easy data, everything works — which is why you must test on hard data.** All five configurations on the spherical blobs score $ARI \approx  1$. If your evaluation only ever uses $make_{blobs}$, you will conclude that the choice of algorithm does not matter. It matters enormously; you just picked a dataset that hides it.

**4. On the moons, the ranking inverts completely.**

| algorithm | blobs ARI | moons ARI |
|---|---|---|
| KMeans | 1.0000 | **0.4748** |
| Agglomerative (Ward) | 1.0000 | **0.4959** |
| Agglomerative (single) | 1.0000 | **1.0000** |
| DBSCAN | 1.0000 | **0.9950** |

k-means gets $ARI = 0.4748$, barely better than chance-corrected nothing, and Ward — which greedily optimizes the same squared-error objective — fails identically at 0.4959. Both can only produce clusters separated by a straight line, and the two half-moons interleave. Single linkage scores a **perfect 1.0000** because it follows the thin chain of each arc; DBSCAN scores 0.9950, missing only by declaring one point noise. **The lesson is not "DBSCAN is better." It is that the objective function is the assumption**, and k-means' objective assumes convex, comparably sized blobs.

**5. Silhouette inherits k-means' blind spot.** On the moons, silhouette scores the *wrong* k-means partition at **0.4938** and the *perfect* single-linkage partition at **0.3803**. An internal validity index that rewards compactness will prefer round wrong answers to snaky right ones. Use it to choose $k$ within an algorithm; do not use it to choose between algorithms with different cluster-shape assumptions.

**6. Scale is not a detail.** Three blobs, perfectly recovered at $ARI = 1.0000$. Record feature 0 in a unit 50× smaller — the *same data*, just different units — and k-means drops to **0.4975**, because that feature's contribution to the squared distance has shrunk by 2500× and effectively disappeared. `StandardScaler` restores it to **1.0000**. This applies to all three algorithms, since all three are distance-based; see [Data, Features and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md). The one caveat: standardizing *creates* variance in a near-constant noise column too, so drop obviously useless features before scaling rather than after.

**API notes worth knowing.** `KMeans` defaults to $init="k-means++"$ and, since scikit-learn 1.4, $n_{init}="auto"$ (which is 1 for k-means++ and 10 for random init) — pin it explicitly if you care. `MiniBatchKMeans` trades a little quality for a large speedup above roughly 10⁵ points. `AgglomerativeClustering` accepts either $n_{clusters}$ or $distance_{threshold}$ (set one and leave the other `None`), and $compute_{full}_tree$ plus $children_$ gives you the dendrogram, though `scipy.cluster.hierarchy.linkage` and `dendrogram` are the friendlier tools for plotting one. `DBSCAN` has no `predict`; to label new points you must refit, or use `HDBSCAN` (in scikit-learn since 1.3) which handles varying density and approximate prediction.

## Exercises

1. **Hand-run one full iteration of k-means.** Eight points: $P1 = (2,10)$, $P2 = (2,5)$, $P3 = (8,4)$, $P4 = (5,8)$, $P5 = (7,5)$, $P6 = (6,4)$, $P7 = (1,2)$, $P8 = (4,9)$. Initial centroids $\mu ₁ = (2,10)$, $\mu ₂ = (5,8)$, $\mu ₃ = (1,2)$. Perform one assignment step and one update step. Then state the WCSS before and after the update, and say why the two numbers differ.

   **Answer.**

   *Step 1 — distances to each centroid.* Euclidean, to 4 decimal places.

   | point | to $\mu ₁ = (2,10)$ | to $\mu ₂ = (5,8)$ | to $\mu ₃ = (1,2)$ | nearest |
   |---|---|---|---|---|
   | P1 (2,10) | `0.0000` | $\\sqrt {9+4}  = 3.6056$ | $\\sqrt {1+64}  = 8.0623$ | **1** |
   | P2 (2,5) | $\\sqrt {0+25}  = 5.0000$ | $\\sqrt {9+9}  = 4.2426$ | $\\sqrt {1+9}  = 3.1623$ | **3** |
   | P3 (8,4) | $\\sqrt {36+36}  = 8.4853$ | $\\sqrt {9+16}  = 5.0000$ | $\\sqrt {49+4}  = 7.2801$ | **2** |
   | P4 (5,8) | $\\sqrt {9+4}  = 3.6056$ | `0.0000` | $\\sqrt {16+36}  = 7.2111$ | **2** |
   | P5 (7,5) | $\\sqrt {25+25}  = 7.0711$ | $\\sqrt {4+9}  = 3.6056$ | $\\sqrt {36+9}  = 6.7082$ | **2** |
   | P6 (6,4) | $\\sqrt {16+36}  = 7.2111$ | $\\sqrt {1+16}  = 4.1231$ | $\\sqrt {25+4}  = 5.3852$ | **2** |
   | P7 (1,2) | $\\sqrt {1+64}  = 8.0623$ | $\\sqrt {16+36}  = 7.2111$ | `0.0000` | **3** |
   | P8 (4,9) | $\\sqrt {4+1}  = 2.2361$ | $\\sqrt {1+1}  = 1.4142$ | $\\sqrt {9+49}  = 7.6158$ | **2** |

   *Step 2 — the assignment.* $S₁ = {P1}$, $S₂ = {P3, P4, P5, P6, P8}$, $S₃ = {P2, P7}$.

   *Step 3 — the update.*
   - $\mu ₁ = (2, 10)$ (a one-member cluster is its own centroid).
   - $\mu ₂ = ((8+5+7+6+4)/5, (4+8+5+4+9)/5) = (30/5, 30/5) = (6, 6)$.
   - $\mu ₃ = ((2+1)/2, (5+2)/2) = (1.5, 3.5)$.

   *Step 4 — the two WCSS values.* Using the **old** centroids and this assignment, sum the squared distances just computed: $0 + 3.1623² + 5² + 0 + 3.6056² + 4.1231² + 0 + 1.4142² = 0 + 10 + 25 + 0 + 13 + 17 + 0 + 2 = 67$. Using the **new** centroids and the same assignment: `S₁` contributes 0; `S₂` contributes $(8-6)²+(4-6)² + (5-6)²+(8-6)² + (7-6)²+(5-6)² + (6-6)²+(4-6)² + (4-6)²+(9-6)² = 8 + 5 + 2 + 4 + 13 = 32$; `S₃` contributes $(2-1.5)²+(5-3.5)² + (1-1.5)²+(2-3.5)² = 2.5 + 2.5 = 5$. Total **37**.

   *Why they differ:* the update step replaces each centroid by the mean of its members, and the mean is by construction the point minimizing that cluster's sum of squared distances (the Step-3 derivation in "The Math"). So the update can only lower the cost — here from **67 to 37**, a drop of 30 — with the assignment held fixed. That, plus the mirror-image argument for the assignment step, is why the algorithm cannot cycle. (Verified against $sklearn.cluster.KMeans(n_{clusters}=3, init=[[2,10],[5,8],[1,2]], n_{init}=1, max_{iter}=1)$, which returns centroids `[[2,10], [6,6], [1.5,3.5]]`. Run to convergence it takes 4 iterations and ends at `[[3.6667, 9.0], [7.0, 4.3333], [1.5, 3.5]]` with inertia **14.3333** — so this first iteration is nowhere near the final answer.)

2. **Compute the elbow curve for a 1-D dataset, and explain what the curve does and does not tell you.** The nine points are `1, 2, 3, 10, 11, 12, 20, 21, 22`. Find the *optimal* WCSS for $k = 1$ through `5` and state where the elbow is. Then answer: why can you not simply pick the $k$ with the smallest WCSS?

   **Answer.**

   *$k = 1$.* Mean $= (1+2+3+10+11+12+20+21+22)/9 = 102/9 = 11.3333$. WCSS $= \sum (xᵢ - 11.3333)²$. The deviations are $-10.3333, -9.3333, -8.3333, -1.3333, -0.3333, 0.6667, 8.6667, 9.6667, 10.6667$; squaring and summing gives **548.0000**.

   *$k = 2$.* The best split is `{1,2,3,10,11,12}` (mean 6.5) and `{20,21,22}` (mean 21). First group: $(-5.5)² + (-4.5)² + (-3.5)² + 3.5² + 4.5² + 5.5² = 30.25+20.25+12.25+12.25+20.25+30.25 = 125.5$. Second group: $1 + 0 + 1 = 2$. Total **127.5000**.

   *$k = 3$.* The three obvious triples, means 2, 11, 21. Each contributes $1 + 0 + 1 = 2$. Total **6.0000**.

   *$k = 4$.* Split one triple into a pair and a singleton: e.g. `{20,21}` (mean 20.5, cost 0.5) and `{22}` (cost 0). Total $2 + 2 + 0.5 + 0 = $ **4.5000**.

   *$k = 5$.* Two such splits: **3.0000**.

   | $k$ | 1 | 2 | 3 | 4 | 5 |
   |---|---|---|---|---|---|
   | WCSS | 548.0 | 127.5 | **6.0** | 4.5 | 3.0 |
   | drop | — | 420.5 | **121.5** | 1.5 | 1.5 |

   **The elbow is at $k = 3$.** Going from 2 to 3 removes 121.5 units of cost; going from 3 to 4 removes 1.5, a factor of 81 less. (All five values confirmed by exhaustive enumeration of every partition of the nine points.)

   *Why not just minimize WCSS?* Because WCSS is monotonically non-increasing in $k$ and reaches exactly 0 at $k = n = 9$, where every point is its own cluster. "Smallest WCSS" therefore always answers $k = n$, which is not a clustering — it is the identity function. WCSS measures how well the clusters *fit* the data, and more clusters always fit better, exactly as more parameters always fit better in supervised learning. The elbow method sidesteps this by looking at the **second difference** — the point where the marginal benefit of another cluster collapses — rather than at the level.

3. **Build both dendrograms by hand from a distance matrix.** Five items with these pairwise distances:

   |  | A | B | C | D | E |
   |---|---|---|---|---|---|
   | **A** | 0 | 2 | 6 | 10 | 9 |
   | **B** | 2 | 0 | 5 | 9 | 8 |
   | **C** | 6 | 5 | 0 | 4 | 5 |
   | **D** | 10 | 9 | 4 | 0 | 3 |
   | **E** | 9 | 8 | 5 | 3 | 0 |

   Produce the merge sequence and heights under (a) single linkage and (b) complete linkage. Does the *topology* change? Does the *2-cluster cut* change?

   **Answer.**

   *(a) Single linkage — $d(\mathbf{U},\mathbf{V}) = min$ over cross-pairs.*

   **Merge 1:** smallest entry overall is $d(\mathbf{A},\mathbf{B}) = 2$. Merge `{A,B}`, **height 2**.
   **Merge 2:** updated distances $d({\mathbf{A},\mathbf{B}},\mathbf{C}) = min(6,5) = 5$, $d({\mathbf{A},\mathbf{B}},\mathbf{D}) = min(10,9) = 9$, $d({\mathbf{A},\mathbf{B}},\mathbf{E}) = min(9,8) = 8$. Live minimum is $d(\mathbf{D},\mathbf{E}) = 3$. Merge `{D,E}`, **height 3**.
   **Merge 3:** $d({\mathbf{A},\mathbf{B}},\mathbf{C}) = 5$, $d({\mathbf{A},\mathbf{B}},{\mathbf{D},\mathbf{E}}) = min(10,9,9,8) = 8$, $d(\mathbf{C},{\mathbf{D},\mathbf{E}}) = min(4,5) = 4$. Minimum is 4. Merge $\mathbf{C}$ with `{D,E}`, **height 4**.
   **Merge 4:** $d({\mathbf{A},\mathbf{B}},{\mathbf{C},\mathbf{D},\mathbf{E}}) = min(6,10,9,5,9,8) = 5$. **Height 5.**

   *(b) Complete linkage — $d(\mathbf{U},\mathbf{V}) = max$ over cross-pairs.*

   **Merge 1:** $d(\mathbf{A},\mathbf{B}) = 2$ again — merges of two singletons are linkage-independent. **Height 2.**
   **Merge 2:** $d(\mathbf{D},\mathbf{E}) = 3$. **Height 3.**
   **Merge 3:** $d({\mathbf{A},\mathbf{B}},\mathbf{C}) = max(6,5) = 6$, $d(\mathbf{C},{\mathbf{D},\mathbf{E}}) = max(4,5) = 5$, $d({\mathbf{A},\mathbf{B}},{\mathbf{D},\mathbf{E}}) = max(10,9,9,8) = 10$. Minimum is 5. Merge $\mathbf{C}$ with `{D,E}`, **height 5**.
   **Merge 4:** $d({\mathbf{A},\mathbf{B}},{\mathbf{C},\mathbf{D},\mathbf{E}}) = max(6,10,9,5,9,8) = 10$. **Height 10.**

   *Answers to the questions.* The **topology is identical** — `((A,B), (C,(D,E)))` both times — but the **heights differ**, 2/3/4/5 versus 2/3/5/10. The 2-cluster cut is therefore also identical: `{A,B}` and `{C,D,E}`. This is the *opposite* of the five-point example in "The Math", where the same two linkages produced different trees, and it is the honest lesson: linkage choice sometimes matters enormously and sometimes not at all, and the only way to know which case you are in is to run both. The heights, however, always differ, and single linkage's heights are always ≤ complete linkage's, since a minimum over a set never exceeds the maximum. (Verified with `scipy.cluster.hierarchy.linkage`; average linkage gives the same topology with heights 2, 3, 4.5, 7.8333.)

4. **Classify every point as core, border, or noise, and show how `minPts` changes the answer.** Six points: $R1 = (0,0)$, $R2 = (0,1)$, $R3 = (1,0)$, $R4 = (1,1)$, $R5 = (2,1)$, $R6 = (5,5)$. Use $\epsilon  = 1.5$. Do it for (a) $minPts = 4$ and (b) $minPts = 3$, and state the resulting clusters in both cases.

   **Answer.**

   *Step 1 — the relevant distances.* $d(R1,R2) = d(R1,R3) = 1.0000$; $d(R1,R4) = \\sqrt {2}  = 1.4142$; $d(R2,R3) = \\sqrt {2}  = 1.4142$; $d(R2,R4) = d(R3,R4) = 1.0000$; $d(R4,R5) = 1.0000$; $d(R3,R5) = \\sqrt {(2-1} ²+(1-0)²) = 1.4142$; $d(R2,R5) = \\sqrt {4+0}  = 2.0000$ (**outside** $\epsilon $); $d(R1,R5) = \\sqrt {4+1}  = 2.2361$ (outside); `R6`'s nearest neighbour is `R5` at $\\sqrt {9+16}  = 5.0000$ (far outside).

   *Step 2 — neighbourhoods (self included).*

   | point | $N_\epsilon (\mathbf{x})$ | $\|N\|$ |
   |---|---|---|
   | R1 | R1, R2, R3, R4 | 4 |
   | R2 | R1, R2, R3, R4 | 4 |
   | R3 | R1, R2, R3, R4, R5 | 5 |
   | R4 | R1, R2, R3, R4, R5 | 5 |
   | R5 | R3, R4, R5 | 3 |
   | R6 | R6 | 1 |

   *(a) $minPts = 4$.* Core points are those with $|\mathbf{N}| \geq  4$: **R1, R2, R3, R4**. R5 has only 3, so it is not core — but $d(R4, R5) = 1.0 \leq  \epsilon $ and R4 is core, so **R5 is a border point**. R6 has $|\mathbf{N}| = 1$ and is within $\epsilon $ of no core point, so **R6 is noise**. The four core points are mutually reachable, giving **one cluster `{R1, R2, R3, R4, R5}` and one noise point `R6`** — labels $[0, 0, 0, 0, 0, -1]$.

   *(b) $minPts = 3$.* Now $|\mathbf{N}(R5)| = 3 \geq  3$, so **R5 is promoted to core**. R6 still has $|\mathbf{N}| = 1 < 3$ and remains **noise**. The cluster membership is unchanged — $[0, 0, 0, 0, 0, -1]$ — but its *internal structure* is not: with R5 a core point, any further point within $\epsilon $ of R5 would now be pulled into the cluster, whereas under (a) a border point cannot extend a cluster any further. Lowering `minPts` grows clusters outward and shrinks the noise set; raising it does the reverse, until (as in the chapter's nine-point example at $minPts = 5$) everything becomes noise. (Both cases verified against `sklearn.cluster.DBSCAN`.)

5. **Coding exercise: implement the silhouette coefficient from scratch and use it to choose $k$.** Write a function `silhouette(X, labels)` returning the per-point coefficient $s = (b - a)/max(a, b)$, where `a` is the mean distance from the point to the *other* members of its own cluster and $b$ is the smallest mean distance from the point to the members of any *other* cluster. Verify it against $sklearn.metrics.silhouette_{samples}$, then use the mean coefficient to pick $k$ on a three-blob dataset.

   **Answer.**

   ```python
   import numpy as np
   from sklearn.cluster import KMeans
   from sklearn.datasets import make_blobs
   from sklearn.metrics import silhouette_score, silhouette_samples
   from sklearn.preprocessing import StandardScaler


   def silhouette(X, labels):
       """Silhouette coefficient for every point, from the definition."""
       X = np.asarray(X, float)
       labels = np.asarray(labels)
       n = len(X)
       D = np.sqrt(np.maximum(
           (X ** 2).sum(1)[:, None] - 2 * X @ X.T + (X ** 2).sum(1)[None, :], 0.0))
       clusters = np.unique(labels)
       s = np.zeros(n)
       for i in range(n):
           own = labels == labels[i]
           own[i] = False
           if own.sum() == 0:            # singleton cluster: s is 0 by convention
               s[i] = 0.0
               continue
           a = D[i, own].mean()                      # mean distance inside own cluster
           b = min(D[i, labels == c].mean()          # mean distance to nearest other
                   for c in clusters if c != labels[i])
           s[i] = (b - a) / max(a, b)
       return s


   X, y = make_blobs(n_samples=450, centers=3, cluster_std=1.0, random_state=42)
   X = StandardScaler().fit_transform(X)
   print(f"{'k':>2} {'mine':>10} {'sklearn':>10} {'max |diff| per point':>22}")
   for k in range(2, 7):
       lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
       mine = silhouette(X, lab)
       theirs = silhouette_samples(X, lab)
       print(f"{k:>2} {mine.mean():>10.6f} {silhouette_score(X, lab):>10.6f} "
             f"{np.abs(mine - theirs).max():>22.2e}")
   ```

   Output:

   
$$
k       mine    sklearn   max |diff| per point
    2   0.686982   0.686982               8.88e-16
    3   0.844986   0.844986               3.33e-16
    4   0.687710   0.687710               6.94e-16
    5   0.504793   0.504793               8.33e-16
    6   0.353886   0.353886               7.29e-16
$$


   The implementation matches scikit-learn to machine precision (the largest per-point discrepancy anywhere is $8.88 \times  10⁻¹⁶$, which is float64 rounding), and the mean coefficient peaks unambiguously at **$k = 3$ with 0.844986** — the same answer the elbow gave. Three implementation details worth noticing: (i) `a` excludes the point itself, which is why $own[i] = False$; forgetting this divides by the wrong count and shrinks `a`, inflating every score. (ii) $b$ is a **minimum over other clusters**, not an average over all of them — the silhouette compares you against your *nearest rival*, not against everyone. (iii) A singleton cluster has no other members, so `a` is undefined; the convention (which scikit-learn follows) is $s = 0$. Unlike inertia, the silhouette is **not** monotone in $k$, which is exactly what makes it usable as a selection criterion on its own.

6. **An interviewer gives you four scenarios and asks which clustering algorithm you would reach for and why.** (a) 50 million user embeddings, 128 dimensions, you want 20 segments for a marketing campaign. (b) 800 gene-expression profiles where the biologist wants to see how the samples nest. (c) 200,000 GPS pings from delivery vehicles; you want to find real stop locations and ignore points on the road. (d) Two interleaving crescent-shaped groups in 2-D.

   **Answer.**

   **(a) k-means (or `MiniBatchKMeans`).** It is the only one of the three that scales: $O(n k d I)$ with $n = 5 \times  10⁷$, $k = 20$, $d = 128$ is a handful of matrix multiplies per iteration, whereas agglomerative clustering would need a 5 × 10⁷ squared distance matrix — about 10¹⁵ entries, or 10⁷ GB. $k = 20$ is given by the business, so the elbow question does not even arise. Standardize (or L2-normalize, if the embeddings are meant to be compared by cosine similarity) first, use $n_{init} \geq  10$, and be ready to re-fit on a schedule because embeddings drift. Bonus: `predict()` assigns new users instantly, which neither of the other two can do.

   **(b) Agglomerative, and the dendrogram is the deliverable.** $n = 800$ means the 800 × 800 distance matrix is trivial (5 MB), and the requirement is explicitly about *nesting* — the biologist wants to see which samples group at which height, not a flat partition. Report the tree, let them choose the cut. Average linkage (UPGMA) is the field convention; run complete and Ward too and say so if the topology is unstable, because that instability is itself a finding.

   **(c) DBSCAN.** The task description *is* the DBSCAN definition: dense regions are stops, sparse regions are transit, and the transit pings should be labelled as belonging to nothing rather than forced into a cluster. k-means would be doubly wrong — you do not know how many stops there are, and every road ping would be dragged into some stop's centroid, corrupting it. Set `minPts` from how many pings a genuine stop generates (a vehicle pinging every 30 s and stopping for 5 minutes gives ~10) and set $\epsilon $ in metres from the GPS accuracy plus parking-lot size, cross-checked with a k-distance plot. Note that 200,000 points is fine because scikit-learn uses a spatial index in 2-D, giving $\mathbf{O}(n \log  n)$.

   **(d) DBSCAN or single-linkage agglomerative — anything but k-means.** Measured in the library section on exactly this data: k-means scores $ARI = 0.4748$ and Ward 0.4959, because both minimize squared distance to a centre and therefore can only carve the plane with straight lines; single linkage scores **1.0000** and DBSCAN 0.9950, because both propagate along the *chain* of each crescent without ever asking where its middle is. The general statement to give the interviewer: **k-means' objective function encodes an assumption that clusters are convex and comparably sized**, so it fails whenever a cluster is not well described by its mean. Kernel k-means and spectral clustering are the other standard escapes, and they work here for the same reason a kernel [SVM](06-support-vector-machines.md) works on non-linearly-separable data.

## Key Takeaways

- **Clustering has no ground truth, so the algorithm's objective *is* your definition of a cluster.** k-means defines a cluster as a blob around a mean; agglomerative defines it as a level of a merge tree; DBSCAN defines it as a connected dense region. Choosing an algorithm is choosing a definition, and you should be able to state which one you chose and why.
- **k-means minimizes WCSS by alternating two trivially optimal half-steps.** Assign each point to its nearest centroid; set each centroid to its members' mean. Both are derived, not asserted: the mean is the minimizer of squared error, which is exactly why the algorithm is welded to Euclidean distance.
- **Worked example, verified end to end.** Eight points, $k = 2$, starting at `(1,1)` and `(3,1)`: iteration 1 gives centroids `(1,2)` and `(7,2)`; iteration 2 gives `(2,2)` and `(9,2)`; iteration 3 changes nothing. Final **WCSS = 16**, reproduced digit-for-digit by both the from-scratch NumPy code and `sklearn.KMeans`.
- **Local minima are real, common, and silent.** The *same eight points* starting at `(1,1)` and `(1,3)` converge in two iterations to a horizontal split with **WCSS = 106** — **6.6× worse** — with no warning of any kind. Always use $n_{init} \geq  10$. On a 300-point problem, 20 single random starts spanned inertia 496.6703 to 2213.9093.
- **k-means++ is nearly free and hugely effective.** Pick each new centroid with probability proportional to $D(\mathbf{x})^2$. On the toy set, after picking $\mathbf{A}$, the chance of landing the second centroid in the far cluster is $268/284 = 94.37%$ versus $4/7 = 57.14%$ for uniform selection.
- **Inertia always falls as $k$ rises, so you cannot minimize it.** Use the elbow — the $k$ after which the *drop* collapses. Toy set: 114 → 16 → 12 → 8 → 6, drops of 98, 4, 4, 2, elbow at $k = 2$. Blob data: 900 → 282.85 → 28.38 → 24.36, drops of 617, 254, **4.02**, elbow at $k = 3$.
- **Cross-check with the silhouette score**, $s = (b - a)/max(a, b)$, which is *not* monotone in $k$. It peaked at 0.8450 for $k = 3$ on the blob data, agreeing with the elbow. But it shares k-means' bias toward round clusters: on the moons it rated the wrong k-means answer (0.4938) above the perfect single-linkage answer (0.3803).
- **Agglomerative clustering gives you every $k$ at once, and the linkage rule is the model.** Five points, one distance matrix: single and average linkage cut into `{P1,P2,P3,P4}` + `{P5}`; complete and Ward cut into `{P1,P2}` + `{P3,P4,P5}`. Single follows chains, complete enforces compactness, Ward greedily minimizes the k-means objective. The cost is $O(n^2)$ memory — 80 GB at $n = 100,000$ — which is why it stays a small-data tool.
- **DBSCAN needs no $k$ and labels outliers explicitly.** Core: $|N_\epsilon (\mathbf{x})| \geq  minPts$. Border: not core but within $\epsilon $ of a core point. Noise: neither. On the nine-point example at $\epsilon  = 2, minPts = 3$: Q1–Q4 core plus Q5 border form cluster 0, Q6–Q8 form cluster 1, and Q9 is noise — matching scikit-learn exactly. Pick $\epsilon $ from a k-distance plot and `minPts` from $2 \times  d$.
- **DBSCAN fails on varying density, in high dimensions, and (mildly) on border-point ordering.** A single global $\epsilon $ cannot serve a dense and a sparse cluster at once — use HDBSCAN. It never raises an error: at $minPts = 5$ on the nine-point example it returned **zero clusters and nine noise points** without complaint, so always check the cluster count and noise fraction.
- **The objective function is the assumption, and the moons prove it.** Same 400 points: k-means $ARI = 0.4748$, Ward 0.4959, single linkage **1.0000**, DBSCAN 0.9950. k-means and Ward can only separate with straight lines. On easy spherical blobs all four score 1.0000, which is exactly why you must never benchmark clustering on $make_{blobs}$ alone.
- **Standardize before clustering — all three are distance-based.** The same three blobs with one feature recorded in a 50× smaller unit dropped k-means from $ARI = 1.0000$ to **0.4975**; `StandardScaler` restored it to 1.0000.
- **Clustering always returns clusters, even from noise.** There is no "no structure found" output. Validate against something external — a downstream metric, a holdout, stability under resampling, or a domain expert who can look at the segments and tell you whether they are real.

## Further Reading

- **Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, Chapter 14 ("Unsupervised Learning"), Sections 14.3.6–14.3.12** — k-means, k-medoids, hierarchical clustering with all four linkages, and the gap statistic for choosing $k$. The gap statistic is the principled alternative to the elbow: it compares your inertia curve against the curve you would get from uniformly random data with the same bounding box, which is the closest thing clustering has to a null hypothesis.
- **Arthur and Vassilvitskii, "k-means++: The Advantages of Careful Seeding" (SODA 2007)** — the source of the $D(\mathbf{x})^2$ seeding rule, with the guarantee that it is $\mathbf{O}(\log  k)$-competitive with the optimal clustering *in expectation, before Lloyd's algorithm even runs*. Short, readable, and the reason $init="k-means++"$ is the scikit-learn default.
- **Lloyd, "Least Squares Quantization in PCM" (written 1957, published IEEE Trans. Inf. Theory 1982)** — the original algorithm, framed as a signal-quantization problem rather than a clustering one. Worth skimming to see that k-means was invented for compression, which is still one of its best uses.
- **Ester, Kriegel, Sander and Xu, "A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise" (KDD 1996)** — the DBSCAN paper, and the source of the core/border/noise vocabulary and the k-distance heuristic for $\epsilon $. It won the KDD test-of-time award in 2014. Follow it with **Schubert et al., "DBSCAN Revisited, Revisited" (TODS 2017)**, which corrects a decade of accumulated misconceptions about its complexity and parameter selection.
- **Campello, Moulavi and Sander, "Density-Based Clustering Based on Hierarchical Density Estimates" (PAKDD 2013)** — HDBSCAN, which builds a hierarchy over all values of $\epsilon $ at once and extracts the most stable clusters, solving DBSCAN's varying-density failure. Available as `sklearn.cluster.HDBSCAN` since scikit-learn 1.3, and the better default for most real data.
- **Rousseeuw, "Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis" (J. Comput. Appl. Math. 1987)** — the original silhouette paper, which is really about the *plot* (every point's coefficient, sorted within cluster) rather than the single averaged number everyone reports. The plot shows you which specific clusters are weak, which the average hides.
- **Aloise, Deshpande, Hansen and Popat, "NP-hardness of Euclidean Sum-of-Squares Clustering" (Machine Learning, 2009)** — the formal statement of the hardness result mentioned in Step 2 of "The Math", for $k = 2$ in general dimension. Pair it with **Mahajan, Nimbhorkar and Varadarajan (2009)** for the planar case.
- **The scikit-learn User Guide, section 2.3 ("Clustering")** — the practical reference for all ten-plus estimators, plus the invaluable side-by-side plot of every algorithm on six synthetic datasets (blobs, moons, circles, anisotropic, varied-variance, uniform noise). That single figure teaches the "objective function is the assumption" lesson faster than any text, and the uniform-noise column is the reminder that every algorithm returns clusters whether or not any exist.
- **von Luxburg, "A Tutorial on Spectral Clustering" (Statistics and Computing, 2007)** — the standard escape route when clusters are non-convex but you still want something more principled than single linkage: build a similarity graph, embed it using the eigenvectors of the graph Laplacian, then run k-means in that space. Connects directly to the eigen-decomposition machinery in [Linear Algebra](../01-math-foundations/01-linear-algebra.md) and [Dimensionality Reduction](09-dimensionality-reduction.md).
- **Jain, "Data Clustering: 50 Years Beyond K-Means" (Pattern Recognition Letters, 2010)** — a survey by one of the field's elders on why k-means has survived everything thrown at it, what the open problems are (choosing $k$, validating clusters, semi-supervised constraints), and where the alternatives actually win.
