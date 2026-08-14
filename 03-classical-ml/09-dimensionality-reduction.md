# Dimensionality Reduction

## Intuition

Every chapter so far has quietly assumed that more features are better. This one is about the discovery that they are frequently worse — and about what to do when a dataset arrives with 500 columns and three ideas in it.

The everyday version is a photograph. A photograph of a building is a two-dimensional object standing in for a three-dimensional one, and it throws away an entire spatial axis. Yet you can still recognize the building, count its floors, and tell it from its neighbour. The photographer's whole job is choosing the *angle* — the projection that destroys the least of what mattered. Shoot the building edge-on and it collapses into a meaningless vertical stripe; shoot it from the corner and the loss is barely noticeable. **Dimensionality reduction is choosing that angle, automatically, by looking at where the data actually varies.**

**A concrete miniature.** Six people, measured on two features that happen to be strongly related:

| person | `x₁` (say, height in a standardized unit) | `x₂` (arm span, same unit) |
|---|---|---|
| A | 2 | 1 |
| B | 3 | 3 |
| C | 4 | 3 |
| D | 5 | 5 |
| E | 6 | 4 |
| F | 4 | 2 |

Plot these and they lie in a tilted cigar-shaped cloud running from bottom-left to top-right. There are two columns, but there is really only **one direction of interest** — the diagonal. Move along `[1, 1]` and the points spread out a lot; move perpendicular to it, along $[1, -1]$, and they barely move at all. If you record only each person's position along the diagonal you have compressed 2 numbers into 1, and this chapter will compute exactly how much you lost: **10% of the total variance**, with the other **90% retained**.

**Why bother.** Four distinct reasons, and it is worth being clear which one you are chasing, because they pull toward different tools.

1. **The curse of dimensionality.** [K-Nearest Neighbours](03-k-nearest-neighbors.md) showed the damage in detail: to capture 10% of uniformly distributed data you need a neighbourhood spanning $0.1^{1/d}$ of every axis — 0.10 in one dimension, 0.794 in ten, 0.977 in a hundred. Nearly every point sits on the boundary of the space (99.997% in 100 dimensions), and the ratio of the farthest to the nearest distance collapses from 135.6× at $d = 2$ to 1.11× at $d = 1000$. Any method that relies on distance — KNN, [k-means](08-clustering.md), kernel [SVMs](06-support-vector-machines.md), radial basis functions — degrades as $d$ grows. Cutting $d$ restores it.
2. **Statistical efficiency.** The number of examples needed to estimate a model grows with the number of parameters, and the number of parameters usually grows with $d$. With 200 rows and 500 columns, almost any model can fit the training data perfectly and none of them will generalize ([Bias, Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md)).
3. **Compute and storage.** A 1536-dimensional embedding stored in float32 costs 6 KB per item. Compress to 128 dimensions and a billion-item index goes from 6 TB to 0.5 TB, with the nearest-neighbour search speeding up by a similar factor.
4. **Visualization.** Humans see in two dimensions. Every "here is a scatter plot of our user embeddings, coloured by segment" chart in every ML deck is a dimensionality reduction, and it is usually t-SNE or UMAP.

**Two families, two philosophies.** The distinction runs through the whole chapter.

**Linear projection**, of which **PCA** is the canonical member, finds a new set of axes as *linear combinations* of the original features and keeps the few that carry the most variance. It is fast, deterministic, invertible (approximately), has an explicit formula, and can be applied to new data it has never seen. It is the workhorse.

**Nonlinear manifold embedding**, of which **t-SNE** and **UMAP** are the canonical members, abandons the idea of axes entirely and instead searches for a 2-D or 3-D arrangement of points whose *neighbourhood structure* imitates the original. It produces far better pictures and almost nothing else — no formula, no components to interpret, usually no way to embed a new point. It is a microscope, not a preprocessing step.

The single sentence to carry out of this chapter: **PCA is for compression and preprocessing; t-SNE and UMAP are for looking.** Confusing the two is the most common mistake in this area, and the rest of the chapter is about why.

## The Math

### The Objective: What Should a Projection Preserve?

**Step 1: set up the projection.** Take data $\mathbf{X}$ with `n` rows and $d$ columns. Choose a unit vector $\mathbf{v}$ (so $‖\mathbf{v}‖ = 1$), and project each centred row $\mathbf{x}̃ᵢ = xᵢ - \mathbf{x}̄$ onto it. The projection is a single number, the **score**:


$$
zᵢ = \mathbf{x}̃ᵢ \cdot  \mathbf{v}
$$


Because $\mathbf{v}$ has length 1, `zᵢ` is the signed distance from the mean along the direction $\mathbf{v}$ — exactly the coordinate of `xᵢ` in a one-dimensional world whose axis is $\mathbf{v}$.

**Step 2: two natural objectives, which turn out to be one.** There are two obvious things to ask of $\mathbf{v}$.

- **Maximum variance:** choose $\mathbf{v}$ so the scores $\mathbf{z}$ are as spread out as possible. Spread is information; a direction along which every point has the same score tells you nothing about which point is which.
- **Minimum reconstruction error:** rebuild each point as $\mathbf{x}̂ᵢ = \mathbf{x}̄ + zᵢ \mathbf{v}$ and choose $\mathbf{v}$ to minimize $\sum ᵢ ‖xᵢ - \mathbf{x}̂ᵢ‖²$, the total squared distance from each point to the line.

These sound different. They are the same problem. By Pythagoras, for each point, $‖\mathbf{x}̃ᵢ‖² = zᵢ² + ‖\mathbf{x}̃ᵢ - zᵢv‖²$ — the squared distance from the mean splits into "along $\mathbf{v}$" plus "perpendicular to $\mathbf{v}$". Sum over `i`: the left side does not depend on $\mathbf{v}$ at all, so **maximizing the along-$\mathbf{v}$ part is identical to minimizing the perpendicular part.** The worked example below verifies this numerically to the last decimal.

**Step 3: write the variance in matrix form.** With `X̃` the centred data matrix, the sample variance of the scores is


$$
Var(\mathbf{z}) = (1/(n-1)) \sum ᵢ zᵢ^2 = (1/(n-1)) ‖\mathbf{X}̃ \mathbf{v}‖^2 = vᵀ [ (1/(n-1)) \mathbf{X}̃ᵀX̃ ] \mathbf{v} = vᵀ \mathbf{C} \mathbf{v}
$$


where $\mathbf{C} = (1/(n-1)) \mathbf{X}̃ᵀX̃$ is the $d \times  d$ **covariance matrix** — entry `C[j,k]` is exactly `Cov(feature j, feature k)` as defined in [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md), and the diagonal holds the per-feature variances.

**A note on the divisor, because it causes real confusion.** This chapter uses $n - 1$ throughout, matching `numpy.cov`'s default ($ddof=1$) and scikit-learn's $PCA.explained_{variance}_$. Using `n` instead scales every eigenvalue by $(n-1)/n$ and changes nothing about the *directions* or the *ratios* — the eigenvectors are identical and the explained-variance ratios are identical, because the constant cancels. Only the raw eigenvalues shift. Be consistent and it never matters; be inconsistent and you will spend an afternoon on it.

**Step 4: the constrained maximization.** We want `max vᵀ C v` subject to $vᵀv = 1$. Without the constraint the answer is "make $\mathbf{v}$ infinitely long", which is why the constraint is needed. Setting up the Lagrangian $\mathbf{L} = vᵀ \mathbf{C} \mathbf{v} - \lambda (vᵀv - 1)$ and differentiating with respect to $\mathbf{v}$ gives $2Cv - 2\lambda \mathbf{v} = 0$, that is:


$$
\mathbf{C} \mathbf{v} = \lambda  \mathbf{v}
$$


**This is the eigenvector equation**, exactly as derived in [Linear Algebra](../01-math-foundations/01-linear-algebra.md). The directions of extremal variance are the eigenvectors of the covariance matrix.

**Step 5: which eigenvector, and what is the variance?** Multiply $\mathbf{C} \mathbf{v} = \lambda  \mathbf{v}$ on the left by `vᵀ`: $vᵀCv = \lambda  vᵀv = \lambda $. But `vᵀCv` *is* the variance of the scores. So **the variance captured by an eigenvector is its own eigenvalue.** To maximize variance, take the eigenvector with the largest eigenvalue. That is **PC1**. The second-largest gives **PC2**, and so on.

**Step 6: why the components are perpendicular, for free.** $\mathbf{C}$ is symmetric by construction ($Cov(j,k) = Cov(k,j)$), and the **spectral theorem** — named here, with a Further Reading pointer, not proved — guarantees that a symmetric matrix has real eigenvalues and mutually orthogonal eigenvectors. So the principal components form a rotated, orthogonal coordinate system. In that system the features are *uncorrelated*: PCA is a rotation that diagonalizes the covariance matrix.

**Step 7: explained variance ratio.** The total variance in the data is $\sum ⱼ \mathbf{C}[j,j] = trace(\mathbf{C})$, and a standard fact about eigenvalues is that they sum to the trace. So the eigenvalues *are* a decomposition of the total variance, and


$$
explained variance ratio of PC_j  =  \lambda _j / (\lambda _1 + \lambda _2 + \dots + \lambda _d)
$$


is the fraction of the dataset's total variance living along that component. Keeping the top $k$ retains $(\lambda _1 + ... + \lambda _k) / \sum \lambda $, and this cumulative number is the single most reported quantity in all of PCA.

### PCA Worked End to End: 2D to 1D

The six points from the Intuition. $\mathbf{X}$ has $n = 6$ rows and $d = 2$ columns.


$$
x₁ = [2, 3, 4, 5, 6, 4]
x₂ = [1, 3, 3, 5, 4, 2]
$$


**Step 1: centre the data.** PCA measures variance, and variance is defined around the mean, so the mean must go to the origin first. Skipping this step is the most common from-scratch PCA bug: PC1 comes out pointing at the mean instead of along the spread.

$\mathbf{x}̄₁ = (2+3+4+5+6+4)/6 = 24/6 = 4$. $\mathbf{x}̄₂ = (1+3+3+5+4+2)/6 = 18/6 = 3$. So the mean vector is `[4, 3]`, and the centred data is:

| point | `x̃₁` | `x̃₂` |
|---|---|---|
| A | −2 | −2 |
| B | −1 | 0 |
| C | 0 | 0 |
| D | 1 | 2 |
| E | 2 | 1 |
| F | 0 | −1 |

Check: each column sums to zero. $-2-1+0+1+2+0 = 0$ ✓ and $-2+0+0+2+1-1 = 0$ ✓.

**Step 2: compute the covariance matrix.** Three numbers to compute ($\mathbf{C}$ is symmetric, so $C₁₂ = C₂₁$), each a sum of products of deviations divided by $n - 1 = 5$.

$C₁₁ = Var(x₁)$: squared deviations `4, 1, 0, 1, 4, 0`, summing to `10`. Divide by 5: **2.0**.

$C₂₂ = Var(x₂)$: squared deviations `4, 0, 0, 4, 1, 1`, summing to `10`. Divide by 5: **2.0**.

$C₁₂ = Cov(x₁, x₂)$: paired products $(-2)(-2)=4$, $(-1)(0)=0$, $(0)(0)=0$, $(1)(2)=2$, $(2)(1)=2$, $(0)(-1)=0$, summing to `8`. Divide by 5: **1.6**.


$$
\mathbf{C} = [ 2.0  1.6 ]
    [ 1.6  2.0 ]
$$


The positive off-diagonal says the two features rise together — that is the tilt of the cloud. Total variance is $trace(\mathbf{C}) = 2.0 + 2.0 = 4.0$.

**Step 3: form the characteristic equation.** Following the recipe from [Linear Algebra](../01-math-foundations/01-linear-algebra.md), subtract $\lambda $ from the diagonal and set the determinant to zero:


$$
\det (\mathbf{C} - \lambda I) = (2 - \lambda )(2 - \lambda ) - (1.6)(1.6) = 0
$$


**Step 4: solve it.** Expand: $(2-\lambda )² = 2.56$, so $2 - \lambda  = ±1.6$, giving $\lambda  = 2 - 1.6 = 0.4$ and $\lambda  = 2 + 1.6 = 3.6$. Sorted largest first:


$$
\lambda ₁ = 3.6      \lambda ₂ = 0.4
$$


Sanity check: eigenvalues sum to the trace, $3.6 + 0.4 = 4.0$ ✓. (Both are positive, as they must be — a covariance matrix cannot have a negative variance along any direction.)

**Step 5: find the eigenvector for λ₁ = 3.6.**


$$
\mathbf{C} - 3.6 I = [ -1.6   1.6 ]
            [  1.6  -1.6 ]
$$


Row 1 gives $-1.6 v₁ + 1.6 v₂ = 0$, i.e. $v₂ = v₁$. Row 2 says the same thing (the matrix is singular, so its rows must be redundant — a useful check). Pick `[1, 1]` and normalize to unit length by dividing by $‖[1,1]‖ = \\sqrt {2}  = 1.414214$:


$$
PC1 = [0.707107, 0.707107]
$$


**Step 6: find the eigenvector for λ₂ = 0.4.** $\mathbf{C} - 0.4I = [[1.6, 1.6], [1.6, 1.6]]$, giving $v₂ = -v₁$. Normalizing $[1, -1]$:


$$
PC2 = [0.707107, -0.707107]
$$


Check orthogonality: $PC1 \cdot  PC2 = 0.707107(0.707107) + 0.707107(-0.707107) = 0$ ✓, exactly as the spectral theorem promises.

**Step 7: compute the explained variance ratios.**


$$
PC1: 3.6 / 4.0 = 0.90        PC2: 0.4 / 4.0 = 0.10
$$


**Keeping only PC1 retains 90% of the variance and discards 10%.** Two columns have become one at a cost of a tenth of the information, measured in variance.

**Step 8: project onto PC1.** The score of each point is $zᵢ = \mathbf{x}̃ᵢ \cdot  PC1 = 0.707107(\mathbf{x}̃₁ + \mathbf{x}̃₂)$.

| point | `x̃₁` | `x̃₂` | $\mathbf{x}̃₁ + \mathbf{x}̃₂$ | $\mathbf{z} = 0.707107 \times  (\mathbf{x}̃₁+\mathbf{x}̃₂)$ |
|---|---|---|---|---|
| A | −2 | −2 | −4 | **−2.828427** |
| B | −1 | 0 | −1 | **−0.707107** |
| C | 0 | 0 | 0 | **0.000000** |
| D | 1 | 2 | 3 | **2.121320** |
| E | 2 | 1 | 3 | **2.121320** |
| F | 0 | −1 | −1 | **−0.707107** |

Two checks. The scores sum to zero ($-2.828427 - 0.707107 + 0 + 2.121320 + 2.121320 - 0.707107 = 0$ ✓), because a projection of centred data is centred. And their variance should equal $\lambda ₁$: squared scores are `8.0, 0.5, 0, 4.5, 4.5, 0.5`, summing to `18.0`, and $18.0/5 = 3.6 = \lambda ₁$ ✓. **That check — variance of the scores equals the eigenvalue — is the fastest way to catch a broken PCA implementation.**

Note that D and E receive the *same* score, 2.121320. They are genuinely different people (`[5,5]` and `[6,4]`) and the compression has made them indistinguishable. That is the 10% being lost, and it is what "information loss" means concretely.

**Step 9: reconstruct, and confirm the two objectives agree.** Rebuild each point as $\mathbf{x}̂ᵢ = \mathbf{x}̄ + zᵢ \cdot  PC1 = [4, 3] + zᵢ[0.707107, 0.707107]$:

| point | original | reconstructed | squared error |
|---|---|---|---|
| A | (2, 1) | (2.0, 1.0) | **0.0** |
| B | (3, 3) | (3.5, 2.5) | 0.25 + 0.25 = **0.5** |
| C | (4, 3) | (4.0, 3.0) | **0.0** |
| D | (5, 5) | (5.5, 4.5) | **0.5** |
| E | (6, 4) | (5.5, 4.5) | **0.5** |
| F | (4, 2) | (3.5, 2.5) | **0.5** |

Total squared reconstruction error: $0 + 0.5 + 0 + 0.5 + 0.5 + 0.5 = 2.0$. Divide by $n - 1 = 5$: **0.4 — exactly $\lambda ₂$.**

That is Step 2 of the previous section made numeric: **the variance you throw away is precisely the mean squared reconstruction error.** Points A and C are rebuilt perfectly because their deviations from the mean happened to lie exactly along PC1; every other point loses its small perpendicular component.

### Standardization: The Step Everyone Skips Once

PCA maximizes *variance*, and variance has units. Multiply a feature by 1000 and its variance multiplies by 1,000,000, so it will dominate PC1 regardless of whether it carries any information.

**Worked example.** Take the same six points but record the second feature in centimetres instead of metres — multiply column 2 by 100. Nothing about the data has changed; only the unit has.

**Step 1:** The new covariance matrix scales entry-wise: `C₂₂` scales by $100² = 10,000$ and `C₁₂` by `100`.


$$
\mathbf{C} = [    2.0    160.0 ]
    [  160.0  20000.0 ]
$$


**Step 2:** Total variance is now $2.0 + 20000.0 = 20002.0$, of which feature 2 supplies 99.99%.

**Step 3:** The eigenvalues come out as `20001.28` and `0.71995` (they sum to the trace, `20002.0`), so the explained variance ratios are **0.999964 and 0.000036**, and PC1 is `[0.008000, 0.999968]` — essentially "just feature 2". **PCA has become a unit converter.** It reports that one direction explains 99.996% of the variance, which is true and completely uninformative.

**Step 4:** Standardize instead — subtract each feature's mean and divide by its standard deviation, as in [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md). Every column then has variance exactly 1, and the covariance matrix of standardized data *is* the **correlation matrix**:


$$
\mathbf{C} = [ 1.0  0.8 ]
    [ 0.8  1.0 ]
$$


**Step 5:** Its eigenvalues are $1 + 0.8 = 1.8$ and $1 - 0.8 = 0.2$, ratios **0.90 and 0.10**, PC1 `[0.707107, 0.707107]` — the original, unit-free answer restored.

**The rule.** Standardize before PCA whenever the features are in different units, which is almost always for tabular data. The exception is when all features share a unit *and* their relative magnitudes are meaningful — pixel intensities, or the 64 grey levels used later in this chapter, where a high-variance pixel really is more informative than a constant one. Then centring alone is right, and standardizing would amplify near-constant border pixels into noise. Note that scikit-learn's `PCA` centres but does **not** scale; the scaling is your job, via a `StandardScaler` in the pipeline.

### Three Things That Trip People Up

**The sign of a component is arbitrary.** If $Cv = \lambda \mathbf{v}$ then $\mathbf{C}(-\mathbf{v}) = \lambda (-\mathbf{v})$, so $-\mathbf{v}$ is an equally valid eigenvector with the same eigenvalue. Negating a component negates every score along it and leaves the reconstruction, the variance, and every downstream model bit-identical. Different LAPACK versions, different solvers, and different platforms can and do return opposite signs for the same data. **Never interpret the sign of a PCA loading, and never compare two PCA runs component-wise without first aligning signs.** The from-scratch code below pins the sign by a convention (largest-magnitude entry positive); scikit-learn uses a similar convention internally.

**PCA is unsupervised, so PC1 is not necessarily the most predictive direction.** PCA never sees $\mathbf{y}$. It finds the direction of largest *variance*, which is the direction of largest *signal* only if the two happen to coincide. They need not. The Library section constructs a two-feature dataset where PC1 carries 99.71% of the variance and predicts the label at **0.5117 accuracy — chance** — while PC2, carrying 0.29%, predicts it at **0.9783**. Dropping "low-variance" components is a heuristic, not a theorem. When you need a supervised projection, **Linear Discriminant Analysis (LDA)** maximizes between-class separation instead of total variance, and plain feature selection against the target is often better than either.

**In practice PCA is computed by SVD, not by eigendecomposition.** Every real implementation — scikit-learn included — skips the covariance matrix and takes the **singular value decomposition** of the centred data, $\mathbf{X}̃ = \mathbf{U} \sum  Vᵀ$. The rows of `Vᵀ` are the principal components and $\sigma _j²/(n-1)$ are the eigenvalues; the two routes are mathematically identical (which Exercise 4 verifies to 1e−13). The reason to prefer SVD is numerical: forming `X̃ᵀX̃` *squares* the condition number of the data, so precision that was marginal becomes lost. Exercise 4 exhibits data where the covariance route reports a variance of **−2.4364e−04** — a negative variance, which is impossible — while SVD returns $6.1381e-20$, correctly essentially zero. The covariance-and-eigenvectors derivation is how PCA is *understood*; SVD is how it is *computed*. This chapter derives it the first way and implements it the second in the exercises.

### t-SNE: Preserving Neighbourhoods, Not Directions

**The problem PCA cannot solve.** PCA is a rotation followed by a truncation. If the interesting structure in your data is a curved surface — points arranged on a spiral, a Swiss roll, or the manifold of "images that look like a handwritten 3" — then no single flat projection captures it, because flattening a curved sheet necessarily tears or overlaps it. Measured below: a 2-D PCA of handwritten digits retains only **28.51%** of the variance and supports 10-NN classification at **0.6367**, versus 0.9517 on the full 64 dimensions.

**The t-SNE idea, in four sentences and no derivation.** (The full objective involves Student-*t* kernels, a per-point bandwidth found by binary search on a target entropy, and a Kullback–Leibler divergence minimized by gradient descent; that machinery is well beyond this book's rigour level, and Further Reading points to the paper.)

1. In the original high-dimensional space, convert distances into **probabilities**: for each point `i`, define $p_{j|i}$ as the probability that `i` would pick $j$ as its neighbour, using a Gaussian centred on `i` whose width is tuned so that `i` has a target *effective* number of neighbours. That target is the **perplexity** hyperparameter.
2. Place the points randomly (or by PCA) in 2-D and define an analogous set of neighbour probabilities $q_{ij}$ there, using a heavy-tailed Student-*t* kernel instead of a Gaussian.
3. Move the 2-D points by gradient descent to make $q$ match $p$ as closely as possible.
4. Because $p$ is built from *local* neighbourhoods only, the result faithfully reproduces who-is-near-whom and says essentially nothing about who-is-far-from-whom.

**Why the heavy tail matters** — this is the one design decision worth knowing. In high dimensions there is room for many points to be moderately far apart; in 2-D there is not, so a faithful embedding wants to shove moderately-distant points to the edges. The Student-*t* kernel's fat tail assigns a non-negligible $q$ to large 2-D distances, which lets moderately-distant points sit far apart without incurring a penalty. Without it, everything collapses into one blob — the "crowding problem" that t-SNE was invented to fix.

**What t-SNE gets right and what it does not.**

| property | status |
|---|---|
| Local neighbourhoods | **Faithful.** Measured trustworthiness 0.9859 on digits, against PCA's 0.8283. |
| Cluster membership | **Faithful.** 10-NN accuracy 0.9500 on the 2-D embedding, versus 0.9517 on all 64 dimensions. |
| Distances *between* clusters | **Meaningless.** Two clusters drawn far apart may be near-identical in the original space. |
| Cluster *sizes* | **Meaningless.** t-SNE expands sparse regions and contracts dense ones by construction. |
| Axes | **Meaningless.** There are no components, no loadings, nothing to interpret. |
| Applying to new data | **Not available.** `TSNE` has $fit_{transform}$ and no `transform`; adding a point means rerunning the whole thing. |
| Determinism | **No.** Different $random_{state}$ gives a visually different (though structurally similar) picture. |
| Cost | **$\mathbf{O}(n \log  n)$** with the Barnes-Hut approximation, but with a large constant — measured 0.609 s for 600 points against PCA's 0.004 s, a 150× gap. |

**Perplexity** is the one hyperparameter that matters. It is roughly "how many neighbours each point should pay attention to", conventionally 5–50, default 30. Low perplexity emphasizes fine local structure and fragments large clusters; high perplexity emphasizes broader structure and merges them. Measured below, trustworthiness rises monotonically from 0.9831 at perplexity 5 to 0.9885 at perplexity 50 while 10-NN accuracy *falls* from 0.9617 to 0.9417 — the two metrics disagree, which is the honest situation. **Always run t-SNE at two or three perplexities; a feature that survives all of them is real, and one that does not is an artefact.**

### UMAP: The Same Job, Faster

**UMAP** (Uniform Manifold Approximation and Projection) attacks the same problem with different machinery — it builds a weighted k-nearest-neighbour graph, treats it as a fuzzy topological representation of the manifold, and optimizes a low-dimensional graph to match it, using a negative-sampling scheme borrowed from word embeddings. Its theoretical framing comes from Riemannian geometry and algebraic topology; as with t-SNE, that is named here and left to Further Reading.

Practically, the differences that matter:

| | **t-SNE** | **UMAP** |
|---|---|---|
| Speed on 100k points | minutes to hours | seconds to minutes |
| Local structure | excellent | excellent |
| Global structure | poor | better, but still not trustworthy as distance |
| Embeds new points | no | **yes** (`umap.transform`) |
| Output dimensions | 2–3 in practice | any, usable as features |
| Key hyperparameters | `perplexity` | $n_{neighbors}$, $min_{dist}$ |
| Availability | `sklearn.manifold.TSNE` | separate $umap-learn$ package |
| Supervised mode | no | yes (can use labels) |

$n_{neighbors}$ plays perplexity's role (local vs global emphasis) and $min_{dist}$ controls how tightly points are allowed to pack, which is purely aesthetic but strongly changes how a plot reads. **UMAP is the default choice in 2020s practice** — it is faster, it can transform new data, and it preserves somewhat more global structure. t-SNE remains the reference and is in scikit-learn, which is why this chapter measures it.

### Choosing a Technique

| goal | reach for |
|---|---|
| Preprocess before a distance-based model | **PCA**, $k$ chosen by cumulative variance |
| Compress embeddings for a vector index | **PCA** (or product quantization) |
| Decorrelate collinear features | **PCA** — the components are uncorrelated by construction |
| Denoise | **PCA** — drop low-variance components, which are usually noise |
| Make a picture for a slide | **UMAP**, or **t-SNE** |
| Explore whether clusters exist at all | **UMAP/t-SNE** to look, then [k-means](08-clustering.md) on the *original* data to actually cluster |
| Maximize class separation in $k$ dimensions | **LDA**, not PCA — PCA never sees the labels |
| Sparse, high-dimensional text counts | **Truncated SVD** (a.k.a. LSA), which skips centring so it can stay sparse |
| Speed above all, $d$ in the thousands | **Random projection** — the Johnson-Lindenstrauss lemma (named, not proved; see Further Reading) says a random linear map into $\mathbf{O}(\log  n / \epsilon ²)$ dimensions preserves all pairwise distances to within $1 ± \epsilon $, with no data-dependent fitting at all |

And a hard rule worth memorizing: **never cluster on a t-SNE or UMAP embedding.** The embedding was optimized to make clusters look separated, so k-means will always find clusters in it, whether or not any exist. Cluster in the original space (or a PCA of it) and use the embedding only to display the result.

## Where This Is Used in Machine Learning

**Preprocessing for distance-based models.** Any pipeline containing KNN, k-means, or an RBF-kernel SVM on more than a few dozen features usually has a PCA in front of it. The measurement below is the typical shape: on 64-pixel digits, logistic regression scores 0.9204 on all features and 0.8993 on 21 PCA components — a 2-point drop for a 3× reduction in dimension — with the accuracy cost falling to nearly nothing by 40 components.

**Eigenfaces, and the historical role of PCA in vision.** The 1991 "Eigenfaces" work ran PCA over face images, keeping ~100 components out of thousands of pixels, and did recognition by nearest neighbour in that space. It was the state of the art for a decade and is the clearest illustration of PCA as *learned basis*: each component is itself an image, and any face is a weighted sum of a hundred of them.

**Embedding compression in retrieval.** A production vector index over 1536-dimensional embeddings is usually PCA-reduced to 128–256 dimensions first, cutting memory and query latency by an order of magnitude for a recall loss of a percent or two. This is the same curse-of-dimensionality escape hatch described in [K-Nearest Neighbours](03-k-nearest-neighbors.md) — learned embeddings occupy a much lower-dimensional manifold than their nominal dimension, so most of the coordinates are redundant and PCA finds that out.

**Latent Semantic Analysis.** Applying truncated SVD to a term-document matrix and keeping a few hundred components was the dominant text representation before word embeddings, and `TruncatedSVD` remains the standard companion to `TfidfVectorizer` in scikit-learn. It is PCA without the centring step, precisely so the sparse matrix stays sparse.

**Anomaly detection.** Fit PCA on normal data, keep $k$ components, reconstruct, and flag anything with a large reconstruction error. A point that cannot be rebuilt from the normal subspace is, by construction, unlike the normal data. This is a strong, cheap baseline for sensor and network-traffic monitoring, and it is the linear ancestor of the autoencoder.

**Visualization of learned representations.** Every "our embeddings cluster by class" figure in every modern paper is a t-SNE or UMAP plot of a neural network's penultimate layer. It is genuinely useful for debugging — if your classes do not separate at all in a UMAP of the final hidden layer, the model has not learned them — and it is also the single most over-interpreted figure type in ML. Read cluster *membership*; ignore cluster *positions*, *sizes*, and *distances*.

**Single-cell genomics.** The standard pipeline is PCA to ~50 components, then a k-NN graph, then UMAP for display and Leiden clustering for the actual clusters. It is worth noting because it follows exactly the discipline recommended above: PCA for compression, UMAP only for the picture, clustering on the graph rather than on the picture.

**Where dimensionality reduction is the wrong move.** When $d$ is already small (fewer than ~10 features, PCA buys nothing and costs interpretability). When you need to explain the model to a regulator, since "a 0.31-weighted mixture of income and tenure minus 0.2 times region" is not an explanation. When the model already handles irrelevant features well — tree ensembles ignore useless columns natively, and PCA can actively *hurt* them by smearing a clean axis-aligned split across many components. And when the signal genuinely lives in a low-variance direction, which is the failure mode measured in the Library section.

## Diagrams

**Diagram 1: PCA on the worked example — before and after the projection.** Every number is from the six-point calculation above.

```mermaid
flowchart TD
    RAW["BEFORE: 6 points, 2 features<br/>A(2,1) B(3,3) C(4,3) D(5,5) E(6,4) F(4,2)<br/>a tilted cigar-shaped cloud<br/>Var(x1) = 2.0, Var(x2) = 2.0, total = 4.0<br/>the two columns are 0.8 correlated,<br/>so they carry redundant information"]
    RAW --> CTR["STEP 1 -- CENTRE<br/>mean = (4, 3), subtract it<br/>centred rows:<br/>(-2,-2) (-1,0) (0,0) (1,2) (2,1) (0,-1)<br/>each column now sums to exactly 0"]
    CTR --> AXES["STEP 2 -- FIND THE AXES<br/>PC1 = (0.7071, 0.7071), the diagonal:<br/>the direction of MAXIMUM spread<br/>PC2 = (0.7071, -0.7071), perpendicular:<br/>the direction of MINIMUM spread<br/>(orthogonal because C is symmetric --<br/>the spectral theorem)"]
    AXES --> PROJ["STEP 3 -- PROJECT onto PC1<br/>z = 0.7071 x (x1 + x2), centred<br/>A -2.828427   D +2.121320<br/>B -0.707107   E +2.121320<br/>C  0.000000   F -0.707107<br/>scores sum to 0; their variance is 3.6"]
    PROJ --> AFTER["AFTER: 6 points, 1 feature<br/>50% of the storage<br/>90% of the variance retained<br/>10% discarded"]
    AFTER --> LOSS["WHAT WAS LOST, CONCRETELY<br/>D(5,5) and E(6,4) both map to +2.121320.<br/>Two different people, one number --<br/>they are now indistinguishable.<br/>Reconstructions: D and E both -&gt; (5.5, 4.5)"]
    AFTER --> DUAL["THE TWO OBJECTIVES ARE ONE<br/>max variance along the line<br/>= min squared distance TO the line<br/>(Pythagoras: along + perpendicular is constant)<br/>total squared reconstruction error = 2.0<br/>2.0 / (n-1) = 2.0/5 = 0.4 = lambda_2 EXACTLY.<br/>The variance you drop IS the error you incur."]
```

**Diagram 2: the covariance-matrix-to-eigenvector pipeline.**

```mermaid
flowchart TD
    X["DATA MATRIX X<br/>n rows (examples) x d columns (features)"]
    X --> SCALE["OPTIONAL BUT USUALLY REQUIRED:<br/>STANDARDIZE each column to z-scores.<br/>PCA maximizes VARIANCE, and variance<br/>has units. Multiply a column by 100 and<br/>its variance grows 10,000x, so it seizes PC1.<br/>MEASURED on the worked data with feature 2<br/>in centimetres: ratios 0.999964 / 0.000036,<br/>PC1 = (0.008, 0.99997) -- PCA became a<br/>unit converter. After standardizing:<br/>0.90 / 0.10 and PC1 = (0.7071, 0.7071)."]
    SCALE --> CENTER["CENTRE: X_tilde = X - column means.<br/>NOT optional. Variance is defined around<br/>the mean; skip this and PC1 points at<br/>the mean instead of along the spread."]
    CENTER --> COV["COVARIANCE MATRIX  C = X_tilde^T X_tilde / (n-1)<br/>shape d x d, SYMMETRIC<br/>diagonal  = per-feature variances<br/>off-diagonal = how features co-vary<br/>worked example: C = [[2.0, 1.6], [1.6, 2.0]]<br/>trace(C) = 4.0 = TOTAL VARIANCE"]
    COV --> EIG["EIGENDECOMPOSE  C v = lambda v<br/>solve det(C - lambda I) = 0, then back-substitute.<br/>Symmetric =&gt; real eigenvalues and<br/>orthogonal eigenvectors (spectral theorem).<br/>lambda_1 = 3.6 with v_1 = (0.7071, 0.7071)<br/>lambda_2 = 0.4 with v_2 = (0.7071, -0.7071)<br/>CHECK: eigenvalues sum to the trace, 3.6+0.4 = 4.0"]
    EIG --> SORT["SORT DESCENDING BY EIGENVALUE.<br/>np.linalg.eig promises NO ordering, and<br/>np.linalg.eigh returns ASCENDING.<br/>Then fix the arbitrary SIGN by convention:<br/>v and -v are both eigenvectors."]
    SORT --> EVR["EXPLAINED VARIANCE RATIO<br/>lambda_j / sum(lambda) -- because the variance<br/>captured by v is v^T C v = lambda.<br/>3.6/4.0 = 0.90 and 0.4/4.0 = 0.10<br/>Cumulative sum picks k: 'smallest k with<br/>cumulative &gt;= 0.95' is the standard rule."]
    EVR --> PROJ["PROJECT: Z = X_tilde @ V_k^T,  shape n x k<br/>RECONSTRUCT: X_hat = Z @ V_k + mean<br/>CHECK: Var(column j of Z) = lambda_j"]
    EIG --> SVD["IN PRACTICE, USE SVD INSTEAD.<br/>X_tilde = U S V^T; rows of V^T are the PCs<br/>and s_j^2/(n-1) are the eigenvalues.<br/>Identical maths, better numerics: forming<br/>X^T X SQUARES the condition number.<br/>MEASURED on rank-deficient scaled data:<br/>covariance route returns -2.4364e-04, a<br/>NEGATIVE variance; SVD returns 6.1381e-20.<br/>This is what sklearn's PCA actually runs."]
```

**Diagram 3: PCA versus t-SNE — different jobs, different tools.** All numbers measured on 600 handwritten digits (64 pixel features, 10 classes) in the Library section.

```mermaid
flowchart TD
    Q["YOU HAVE HIGH-DIMENSIONAL DATA.<br/>WHAT DO YOU ACTUALLY WANT?"]
    Q -->|"compress / preprocess / denoise<br/>feed the result to a MODEL"| P["PCA"]
    Q -->|"make a PICTURE<br/>look for cluster structure"| T["t-SNE or UMAP"]
    P --> PH["HOW: rotate to the orthogonal axes of<br/>maximum variance, keep the top k.<br/>A single linear map, fitted once."]
    PH --> PP["PROPERTIES<br/>+ deterministic, no random seed<br/>+ has .transform() for NEW data<br/>+ invertible (approximately)<br/>+ components are interpretable directions<br/>+ fast: 0.004 s for 600 x 64<br/>+ explained variance ratio tells you the cost<br/>- LINEAR: cannot unroll a curved manifold<br/>- UNSUPERVISED: never sees y"]
    PP --> PM["MEASURED ON DIGITS<br/>2 components  -&gt; 28.51% of variance,<br/>                 10-NN accuracy 0.6367<br/>21 components -&gt; 90.3% of variance,<br/>                 logistic regression 0.8993<br/>                 (all 64 pixels: 0.9204)<br/>41 of 64 components reach 99% of variance"]
    T --> TH["HOW: turn distances into neighbour<br/>PROBABILITIES in high-d, do the same in 2-d<br/>with a heavy-tailed kernel, then gradient<br/>descent until the two match.<br/>Optimizes an ARRANGEMENT, not a map."]
    TH --> TP["PROPERTIES<br/>+ NONLINEAR: unrolls curved manifolds<br/>+ superb local / cluster structure<br/>- NO .transform(): new points need a refit<br/>- stochastic: a new seed, a new picture<br/>- distances BETWEEN clusters are meaningless<br/>- cluster SIZES are meaningless<br/>- axes mean nothing<br/>- slow: 0.609 s, ~150x PCA here"]
    TP --> TM["MEASURED ON THE SAME 600 DIGITS<br/>trustworthiness  t-SNE 0.9859 vs PCA 0.8283<br/>10-NN on the 2-D embedding<br/>  t-SNE 0.9500 vs PCA 0.6367<br/>  (all 64 raw pixels: 0.9517)<br/>t-SNE in 2-D nearly MATCHES 64-D accuracy.<br/>perplexity 5 / 30 / 50 -&gt; trust<br/>0.9831 / 0.9859 / 0.9885 -- always run 2-3."]
    PM --> RULE["THE RULE<br/>PCA for MODELS. t-SNE/UMAP for EYES.<br/>NEVER run k-means on a t-SNE embedding:<br/>it was optimized to make clusters LOOK<br/>separated, so you will always find some.<br/>Cluster in the original space (or a PCA of it)<br/>and use the embedding only to DISPLAY."]
    TM --> RULE
    RULE --> UMAP["UMAP: same job as t-SNE, and usually<br/>the better default in practice.<br/>Much faster at scale, HAS a transform()<br/>for new points, keeps somewhat more<br/>global structure. Knobs: n_neighbors<br/>(like perplexity) and min_dist.<br/>Separate umap-learn package."]
```

## From-Scratch Implementation

PCA in pure NumPy: centre, build the covariance matrix, eigendecompose with `numpy.linalg.eig`, sort, fix the sign, project, and reconstruct. No ML libraries.

```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def pca_fit(X, n_components=None):
    """PCA from first principles: centre, covariance, eigendecompose, sort."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape

    # Step 1: centre. PCA is about VARIANCE, which is defined around the mean.
    mean = X.mean(axis=0)
    Xc = X - mean

    # Step 2: covariance matrix, d x d, using the n-1 divisor (matching np.cov
    # and sklearn). C[j,k] = Cov(feature j, feature k).
    C = (Xc.T @ Xc) / (n - 1)

    # Step 3: eigendecomposition. np.linalg.eig is the general routine and
    # returns complex dtype, so .real strips the +0j. For a symmetric matrix
    # like C, np.linalg.eigh is the better choice -- see the note below.
    eigvals, eigvecs = np.linalg.eig(C)
    eigvals, eigvecs = eigvals.real, eigvecs.real

    # Step 4: sort by eigenvalue, largest first. eig promises no ordering.
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    # Step 5: pin down the sign. v and -v are both eigenvectors, so force the
    # largest-magnitude entry of each component to be positive.
    for j in range(eigvecs.shape[1]):
        if eigvecs[np.argmax(np.abs(eigvecs[:, j])), j] < 0:
            eigvecs[:, j] *= -1

    k = d if n_components is None else n_components
    return dict(mean=mean,
                components=eigvecs[:, :k].T,          # rows are the PCs
                explained_variance=eigvals[:k],
                explained_variance_ratio=eigvals[:k] / eigvals.sum())


def pca_transform(model, X):
    """Project onto the components: subtract the mean, then dot with each PC."""
    return (np.asarray(X, dtype=float) - model["mean"]) @ model["components"].T


def pca_inverse(model, Z):
    """Rebuild an approximation of X from the low-dimensional scores."""
    return np.asarray(Z) @ model["components"] + model["mean"]


# ---------------------------------------------------------------------------
# The worked example from The Math: six points, two features, 2D -> 1D
# ---------------------------------------------------------------------------
X = np.array([[2., 1], [3, 3], [4, 3], [5, 5], [6, 4], [4, 2]])

full = pca_fit(X)
print("mean vector          :", full["mean"])
print("centred data (X - mu):\n", X - full["mean"])
print("covariance matrix    :\n", (X - full["mean"]).T @ (X - full["mean"]) / (len(X) - 1))
print("eigenvalues (sorted) :", full["explained_variance"])
print("components (rows)    :\n", full["components"])
print("explained var ratio  :", full["explained_variance_ratio"])
print("cumulative           :", np.cumsum(full["explained_variance_ratio"]))

one = pca_fit(X, n_components=1)
Z = pca_transform(one, X)
print("\nprojection onto PC1  :", Z.ravel())
print("variance of scores   : %.4f  (should equal lambda_1 = %.4f)"
      % (Z.ravel().var(ddof=1), full["explained_variance"][0]))
Xr = pca_inverse(one, Z)
print("reconstruction       :\n", Xr)
err = X - Xr
print("squared error / point:", (err ** 2).sum(axis=1))
print("total squared error  : %.4f" % (err ** 2).sum())
print("that / (n-1)         : %.4f  (should equal lambda_2 = %.4f)"
      % ((err ** 2).sum() / (len(X) - 1), full["explained_variance"][1]))

# ---------------------------------------------------------------------------
# Why standardization matters: put feature 2 into different units
# ---------------------------------------------------------------------------
X_units = X * np.array([1.0, 100.0])       # feature 2 is now in centimetres
raw = pca_fit(X_units)
print("\n--- same data, feature 2 multiplied by 100 ---")
print("covariance matrix    :\n", np.cov(X_units, rowvar=False))
print("explained var ratio  : [%.6f %.6f]" % tuple(raw["explained_variance_ratio"]))
print("PC1                  : [%.6f %.6f]" % tuple(raw["components"][0]))

Xs = (X_units - X_units.mean(axis=0)) / X_units.std(axis=0, ddof=1)
std = pca_fit(Xs)
print("--- after standardizing to z-scores ---")
print("covariance matrix    :\n", np.cov(Xs, rowvar=False))
print("explained var ratio  : [%.6f %.6f]" % tuple(std["explained_variance_ratio"]))
print("PC1                  : [%.6f %.6f]" % tuple(std["components"][0]))

# ---------------------------------------------------------------------------
# Scaling up: how many components do 30 correlated features really need?
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)
latent = rng.normal(size=(400, 3))                          # only 3 real axes
mix = rng.normal(size=(3, 30))
Xbig = latent @ mix + rng.normal(0, 0.15, size=(400, 30))    # + a little noise

big = pca_fit(Xbig)
cum = np.cumsum(big["explained_variance_ratio"])
print("\n30 features generated from 3 latent factors plus noise:")
for j in range(6):
    print("  PC%-2d eigenvalue %9.4f   ratio %.4f   cumulative %.4f"
          % (j + 1, big["explained_variance"][j],
             big["explained_variance_ratio"][j], cum[j]))
for thr in (0.90, 0.95, 0.99):
    print("  components needed for %2.0f%% of the variance: %d"
          % (thr * 100, int(np.searchsorted(cum, thr) + 1)))
```

Output:


$$
mean vector          : [4. 3.]
centred data (\mathbf{X} - mu):
 [[-2. -2.]
 [-1.  0.]
 [ 0.  0.]
 [ 1.  2.]
 [ 2.  1.]
 [ 0. -1.]]
covariance matrix    :
 [[2.  1.6]
 [1.6 2. ]]
eigenvalues (sorted) : [3.6 0.4]
components (rows)    :
 [[ 0.7071  0.7071]
 [ 0.7071 -0.7071]]
explained var ratio  : [0.9 0.1]
cumulative           : [0.9 1. ]

projection onto PC1  : [-2.8284 -0.7071  0.      2.1213  2.1213 -0.7071]
variance of scores   : 3.6000  (should equal lambda_1 = 3.6000)
reconstruction       :
 [[2.  1. ]
 [3.5 2.5]
 [4.  3. ]
 [5.5 4.5]
 [5.5 4.5]
 [3.5 2.5]]
squared error / point: [0.  0.5 0.  0.5 0.5 0.5]
total squared error  : 2.0000
that / (n-1)         : 0.4000  (should equal lambda_2 = 0.4000)

--- same data, feature 2 multiplied by 100 ---
covariance matrix    :
 [[    2.   160.]
 [  160. 20000.]]
explained var ratio  : [0.999964 0.000036]
PC1                  : [0.008000 0.999968]
--- after standardizing to \mathbf{z}-scores ---
covariance matrix    :
 [[1.  0.8]
 [0.8 1. ]]
explained var ratio  : [0.900000 0.100000]
PC1                  : [0.707107 0.707107]

30 features generated from 3 latent factors plus noise:
  PC1  eigenvalue   39.2740   ratio 0.4387   cumulative 0.4387
  PC2  eigenvalue   29.6948   ratio 0.3317   cumulative 0.7703
  PC3  eigenvalue   19.9642   ratio 0.2230   cumulative 0.9933
  PC4  eigenvalue    0.0349   ratio 0.0004   cumulative 0.9937
  PC5  eigenvalue    0.0316   ratio 0.0004   cumulative 0.9940
  PC6  eigenvalue    0.0304   ratio 0.0003   cumulative 0.9944
  components needed\quad \text{for} \quad 90% of the variance: 3
  components needed\quad \text{for} \quad 95% of the variance: 3
  components needed\quad \text{for} \quad 99% of the variance: 3
$$


**Reading the output.** Four things, in order of importance.

1. **Every number from the hand derivation is reproduced exactly.** Mean `[4, 3]`, covariance `[[2.0, 1.6], [1.6, 2.0]]`, eigenvalues `3.6` and `0.4`, components `±0.7071`, ratios `0.90` and `0.10`, scores $[-2.8284, -0.7071, 0, 2.1213, 2.1213, -0.7071]$. If you are implementing PCA yourself, this six-point dataset is a good unit test: every quantity is a short decimal.
2. **The two consistency checks both fire.** The variance of the PC1 scores is **3.6000**, which is $\lambda ₁$ — that is the identity $vᵀCv = \lambda $, confirmed numerically. And the total squared reconstruction error is **2.0000**, which divided by $n - 1 = 5$ gives **0.4000 = λ₂** — the discarded eigenvalue *is* the mean squared reconstruction error. Note also that points A and C have reconstruction error exactly 0 while the other four each lose exactly 0.5.
3. **The scaling experiment is the practical headline.** The identical data, with one feature expressed in centimetres rather than metres, gives explained variance ratios of **0.999964 / 0.000036** and a PC1 of `[0.008000, 0.999968]` — PCA has reported that a single direction explains 99.996% of the variance, which is true and utterly uninformative, because that direction is just "feature 2". Standardizing restores **0.90 / 0.10** and $PC1 = [0.707107, 0.707107]$. Notice that the covariance matrix of standardized data, `[[1.0, 0.8], [0.8, 1.0]]`, is the correlation matrix. **Put a `StandardScaler` before PCA unless every feature genuinely shares a unit.**
4. **PCA finds latent structure it was never told about.** The 30-column matrix was built from just 3 hidden factors plus small noise, and PCA recovers exactly that: PC1–PC3 hold 0.4387, 0.3317 and 0.2230 of the variance, cumulating to **0.9933**, and then the eigenvalues fall off a cliff to 0.0349 — a **570× drop** from PC3 to PC4. Three components suffice for 90%, 95% *and* 99%. That cliff is the "elbow" people look for in a scree plot, and here it is unambiguous because the data really does have rank 3. On real data it is usually a gentle slope with no obvious elbow, which is why the cumulative-variance threshold (typically 95%) is the more common selection rule.

One implementation note worth internalizing. `np.linalg.eig` was used because it is the general-purpose routine, but it returns *complex* dtype (hence the `.real`) and makes no ordering guarantee, which is why Step 4 exists. For a symmetric matrix — and a covariance matrix is always symmetric — **`np.linalg.eigh` is strictly better**: real output, ascending order, better numerics. The `Linear Algebra` chapter makes the same recommendation. And in production, neither: use SVD, for the reasons in Exercise 4.

## Library Implementation

`sklearn.decomposition.PCA` and `sklearn.manifold.TSNE`, on the six-point example and then on a real dataset.

```python
import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

np.set_printoptions(precision=4, suppress=True)

# ---------------------------------------------------------------------------
# 1. sklearn PCA on the six-point worked example -- does it match by hand?
# ---------------------------------------------------------------------------
X = np.array([[2., 1], [3, 3], [4, 3], [5, 5], [6, 4], [4, 2]])
p = PCA(n_components=2).fit(X)
print("mean_                  :", p.mean_)
print("components_ (rows)     :\n", p.components_)
print("explained_variance_    :", p.explained_variance_)
print("explained_variance_ratio_:", p.explained_variance_ratio_)
print("singular_values_       :", p.singular_values_)
print("sigma^2/(n-1)          :", p.singular_values_ ** 2 / (len(X) - 1))
print("scores (transform)     :\n", p.transform(X))

p1 = PCA(n_components=1).fit(X)
print("\n1-component PC1        :", p1.components_[0])
print("1-component scores     :", p1.transform(X).ravel())
print("inverse_transform      :\n", p1.inverse_transform(p1.transform(X)))
print("reconstruction MSE     : %.4f"
      % np.mean((X - p1.inverse_transform(p1.transform(X))) ** 2))

# ---------------------------------------------------------------------------
# 2. A real dataset: 8x8 handwritten digits, 64 raw pixel features
# ---------------------------------------------------------------------------
digits = load_digits()
Xd, yd = digits.data, digits.target
print("\ndigits: %d samples x %d pixel features, %d classes"
      % (Xd.shape[0], Xd.shape[1], len(np.unique(yd))))

full = PCA().fit(Xd)
cum = np.cumsum(full.explained_variance_ratio_)
print("first 5 explained variance ratios:", full.explained_variance_ratio_[:5])
for k in (2, 5, 10, 21, 40):
    print("  k = %2d components -> %.4f of the variance retained" % (k, cum[k - 1]))
for thr in (0.80, 0.90, 0.95, 0.99):
    print("  %.0f%% of the variance needs %d of 64 components"
          % (thr * 100, PCA(n_components=thr).fit(Xd).n_components_))

# ---------------------------------------------------------------------------
# 3. Does compression cost accuracy? Logistic regression on k components
# ---------------------------------------------------------------------------
print("\nlogistic regression, 5-fold CV accuracy:")
base = make_pipeline(StandardScaler(),
                     LogisticRegression(max_iter=2000, random_state=0))
print("  all 64 raw pixels          : %.4f"
      % cross_val_score(base, Xd, yd, cv=5).mean())
for k in (2, 5, 10, 21, 40):
    pipe = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=0),
                         LogisticRegression(max_iter=2000, random_state=0))
    print("  PCA to %2d components       : %.4f"
          % (k, cross_val_score(pipe, Xd, yd, cv=5).mean()))

# ---------------------------------------------------------------------------
# 4. PCA vs t-SNE as 2-D visualizations of the same data
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)
idx = rng.choice(len(Xd), 600, replace=False)
Xs, ys = Xd[idx], yd[idx]

t0 = time.perf_counter()
Zp = PCA(n_components=2, random_state=0).fit_transform(Xs)
t_pca = time.perf_counter() - t0

t0 = time.perf_counter()
# NOTE: in scikit-learn 1.9 the iteration budget is max_iter, not n_iter.
Zt = TSNE(n_components=2, perplexity=30, max_iter=1000,
          init="pca", random_state=0).fit_transform(Xs)
t_tsne = time.perf_counter() - t0

knn = KNeighborsClassifier(n_neighbors=10)
print("\n2-D embeddings of 600 digits (10 classes):")
print("  %-22s %8s %10s %14s" % ("method", "fit s", "trust", "10-NN acc"))
for name, Z, t in [("PCA (2 comps)", Zp, t_pca), ("t-SNE (2 comps)", Zt, t_tsne)]:
    tw = trustworthiness(Xs, Z, n_neighbors=10)
    acc = cross_val_score(knn, Z, ys, cv=5).mean()
    print("  %-22s %8.3f %10.4f %14.4f" % (name, t, tw, acc))
print("  %-22s %8s %10s %14.4f"
      % ("(all 64 pixels)", "-", "1.0000", cross_val_score(knn, Xs, ys, cv=5).mean()))

print("\nt-SNE at three perplexities (trustworthiness of the 10-NN structure):")
for perp in (5, 30, 50):
    Z = TSNE(n_components=2, perplexity=perp, max_iter=1000,
             init="pca", random_state=0).fit_transform(Xs)
    print("  perplexity %2d -> trust %.4f   10-NN acc %.4f"
          % (perp, trustworthiness(Xs, Z, n_neighbors=10),
             cross_val_score(knn, Z, ys, cv=5).mean()))

# ---------------------------------------------------------------------------
# 5. PCA is UNSUPERVISED: the top component need not be the useful one
# ---------------------------------------------------------------------------
n = 600
noise_axis = rng.normal(0, 10.0, n)                    # huge variance, no signal
signal_axis = rng.normal(0, 0.5, n)                    # tiny variance
label = (signal_axis > 0).astype(int)                  # the label lives HERE
Xu = np.column_stack([noise_axis, signal_axis])

pu = PCA(n_components=2).fit(Xu)
print("\nPCA is unsupervised -- a deliberately adversarial dataset:")
print("  explained_variance_ratio_:", pu.explained_variance_ratio_)
Zu = pu.transform(Xu)
lr = LogisticRegression(random_state=0)
for j in (0, 1):
    print("  logistic regression on PC%d alone: CV accuracy %.4f"
          % (j + 1, cross_val_score(lr, Zu[:, [j]], label, cv=5).mean()))
```

Output:


$$
mean_                  : [4. 3.]
components_ (rows)     :
 [[ 0.7071  0.7071]
 [ 0.7071 -0.7071]]
explained_variance_    : [3.6 0.4]
explained_variance_ratio_: [0.9 0.1]
singular_values_       : [4.2426 1.4142]
sigma^2/(n-1)          : [3.6 0.4]
scores (transform)     :
 [[-2.8284 -0.    ]
 [-0.7071 -0.7071]
 [ 0.      0.    ]
 [ 2.1213 -0.7071]
 [ 2.1213  0.7071]
 [-0.7071  0.7071]]

1-component PC1        : [0.7071 0.7071]
1-component scores     : [-2.8284 -0.7071  0.      2.1213  2.1213 -0.7071]
inverse_{transform}      :
 [[2.  1. ]
 [3.5 2.5]
 [4.  3. ]
 [5.5 4.5]
 [5.5 4.5]
 [3.5 2.5]]
reconstruction MSE     : 0.1667

digits: 1797 samples \mathbf{x} 64 pixel features, 10 classes
first 5 explained variance ratios: [0.1489 0.1362 0.1179 0.0841 0.0578]
  k =  2 components -> 0.2851 of the variance retained
  k =  5 components -> 0.5450 of the variance retained
  k = 10 components -> 0.7382 of the variance retained
  k = 21 components -> 0.9032 of the variance retained
  k = 40 components -> 0.9882 of the variance retained
  80% of the variance needs 13 of 64 components
  90% of the variance needs 21 of 64 components
  95% of the variance needs 29 of 64 components
  99% of the variance needs 41 of 64 components

logistic regression, 5-fold CV accuracy:
  all 64 raw pixels          : 0.9204
  PCA to  2 components       : 0.5348
  PCA to  5 components       : 0.7713
  PCA to 10 components       : 0.8403
  PCA to 21 components       : 0.8993
  PCA to 40 components       : 0.9138

2-D embeddings of 600 digits (10 classes):
  method                    fit s      trust      10-NN acc
  PCA (2 comps)             0.004     0.8283         0.6367
  t-SNE (2 comps)           0.609     0.9859         0.9500
  (all 64 pixels)               -     1.0000         0.9517

t-SNE at three perplexities (trustworthiness of the 10-NN structure):
  perplexity  5 -> trust 0.9831   10-NN acc 0.9617
  perplexity 30 -> trust 0.9859   10-NN acc 0.9500
  perplexity 50 -> trust 0.9885   10-NN acc 0.9417

PCA is unsupervised -- a deliberately adversarial dataset:
  explained_variance_ratio_: [0.9971 0.0029]
  logistic regression on PC1 alone: CV accuracy 0.5117
  logistic regression on PC2 alone: CV accuracy 0.9783
$$


**Reading the output.** Five lessons, and the last two are the ones that come up in interviews.

**sklearn matches the hand derivation exactly**, which is the first thing to confirm. $mean_ = [4, 3]$, $components_$ are `±0.7071`, $explained_{variance}_ = [3.6, 0.4]$, ratios `[0.9, 0.1]`, and `transform` returns the same scores computed by hand. Two API details are worth extracting. First, $singular_{values}_$ is `[4.2426, 1.4142]` and squaring-then-dividing by $n - 1$ gives `[3.6, 0.4]` exactly — **visible proof that sklearn computes PCA by SVD**, never forming the covariance matrix. Second, $reconstruction MSE = 0.1667$ is the total squared error 2.0 divided by $n \times  d = 12$, whereas the chapter's `0.4` divides by $n - 1 = 5$; both are correct, they just answer different questions ("per number" versus "variance discarded"). Divisor bookkeeping is where most PCA confusion lives.

**Compression is remarkably cheap on real data, up to a point.** Digits needs **21 of 64 components for 90% of the variance and 41 for 99%** — a third of the columns carry nine-tenths of the variance, because neighbouring pixels in an 8×8 image are heavily correlated and the border pixels are nearly constant. Downstream, logistic regression scores 0.9204 on all 64 raw pixels and **0.8993 on 21 components**: a 2.1-point loss for a 3× dimensionality cut. At 40 components it is 0.9138, essentially free. But at 2 components it collapses to **0.5348** — the projection that makes a nice picture is not the projection that makes a good model, which is precisely the tension this chapter is about.

**t-SNE's 2-D embedding is dramatically better than PCA's, on exactly the metrics it optimizes.** Trustworthiness (a measure in [0,1] of how well the embedding preserves each point's 10 nearest neighbours) is **0.9859 for t-SNE against 0.8283 for PCA**, and 10-NN classification accuracy on the two coordinates is **0.9500 versus 0.6367**. The headline number is the comparison to the top row: 10-NN on all 64 original pixels scores **0.9517**, so **t-SNE compressed 64 dimensions into 2 and lost 0.17 accuracy points**, while PCA's 2 components lost 31.5 points. This is what "nonlinear manifold embedding" buys, and it is why the t-SNE picture of a neural network's hidden layer looks so convincing.

**But read the price tag.** t-SNE took **0.609 s to PCA's 0.004 s** — 150× — on only 600 points, and the gap widens superlinearly. It has no `transform` method at all, so those 0.9500-accuracy coordinates cannot be computed for a new digit without refitting on the whole dataset; the $cross_{val}_score$ above is therefore *optimistic* by construction, since the embedding saw every point including the held-out folds. That is not a flaw in the experiment, it is the point: **t-SNE coordinates are not features and cannot be used as features.** And the perplexity sweep shows the two quality metrics disagreeing — trustworthiness rises 0.9831 → 0.9885 from perplexity 5 to 50 while 10-NN accuracy falls 0.9617 → 0.9417. Neither is wrong; higher perplexity smooths over fine local detail in favour of broader structure. Run two or three settings and only trust what survives all of them.

**The adversarial dataset is the one to remember.** Two features: the first is pure noise with standard deviation 10, the second carries the label but has standard deviation 0.5. PCA reports $explained_{variance}_ratio_ = [0.9971, 0.0029]$, so the standard advice — "keep the components covering 99% of the variance" — keeps PC1 and drops PC2. Logistic regression on **PC1 alone scores 0.5117, indistinguishable from chance**, while on the discarded **PC2 it scores 0.9783**. PCA never saw the labels and had no way to know. This is contrived, but the mechanism is entirely real: a high-variance nuisance factor (lighting in images, a scanner calibration offset, an overall spending level) routinely dominates the top components while the signal lives in a small residual direction. **Always validate that PCA helped rather than assuming it did**, and put the PCA inside the cross-validation pipeline so $k$ is chosen against held-out performance, not against a variance threshold.

Finally, API notes for real use. $PCA(n_{components}=0.95)$ accepts a *float* and selects the smallest $k$ reaching that cumulative ratio, which is usually what you want. $svd_{solver}="randomized"$ is far faster than `"full"` when `k ≪ d` and is chosen automatically for large inputs. $whiten=True$ additionally rescales each component to unit variance, which some downstream models like and which destroys the relative importance information. And for sparse input (text), use `TruncatedSVD`, which skips centring so the matrix stays sparse — `PCA` would densify a 100,000-column TF-IDF matrix and exhaust memory.

## Exercises

1. **Hand-compute the covariance matrix and first principal component for a small two-feature dataset.** The data is $\mathbf{x} = [1, 2, 3, 4, 5]$ and $\mathbf{y} = [3, 5, 4, 8, 10]$. Compute (a) the means, (b) the full 2×2 covariance matrix using the $n - 1$ divisor, (c) both eigenvalues, (d) the explained variance ratio of PC1, and (e) PC1 as a unit vector. Then state what fraction of the information a 2D→1D projection would discard.

   **Answer.**

   *Step 1 — means.* $\mathbf{x}̄ = (1+2+3+4+5)/5 = 15/5 = 3$. $ȳ = (3+5+4+8+10)/5 = 30/5 = 6$.

   *Step 2 — deviations.* $dx = [-2, -1, 0, 1, 2]$ and $dy = [-3, -1, -2, 2, 4]$. Both sum to zero ($-2-1+0+1+2 = 0$ ✓; $-3-1-2+2+4 = 0$ ✓), which is the check to always run first.

   *Step 3 — the three covariance entries*, each a sum of products divided by $n - 1 = 4$.
   - $C₁₁ = Var(\mathbf{x})$: squared deviations `4, 1, 0, 1, 4` sum to `10`; $10/4 = 2.50$.
   - $C₂₂ = Var(\mathbf{y})$: squared deviations `9, 1, 4, 4, 16` sum to `34`; $34/4 = 8.50$.
   - $C₁₂ = Cov(\mathbf{x},\mathbf{y})$: products $(-2)(-3)=6$, $(-1)(-1)=1$, $(0)(-2)=0$, $(1)(2)=2$, $(2)(4)=8$, summing to `17`; $17/4 = 4.25$.

   
$$
\mathbf{C} = [ 2.50  4.25 ]
       [ 4.25  8.50 ]
$$


   *Step 4 — the characteristic equation.* $det(\mathbf{C} - \lambda \mathbf{I}) = (2.5-\lambda )(8.5-\lambda ) - 4.25² = 0$. Expand: $\lambda ² - 11\lambda  + 21.25 - 18.0625 = \lambda ² - 11\lambda  + 3.1875 = 0$. Note $11 = trace(\mathbf{C})$ and $3.1875 = det(\mathbf{C})$, which is the general 2×2 shortcut: $\lambda ² - trace\cdot \lambda  + det = 0$.

   *Step 5 — solve.* $\lambda  = (11 ± \\sqrt {121 - 12.75} )/2 = (11 ± \\sqrt {108} .25)/2 = (11 ± 10.404326)/2$, giving

   
$$
\lambda ₁ = 10.702163      \lambda ₂ = 0.297837
$$


   Check: they sum to $11.000000 = trace(\mathbf{C})$ ✓, and both are positive as a covariance matrix requires.

   *Step 6 — explained variance ratios.* $10.702163/11 = 0.972924$ and $0.297837/11 = 0.027076$. **PC1 alone retains 97.29% of the variance; a 2D→1D projection discards 2.71%.** Much less lossy than the chapter's worked example (which discarded 10%) because these two features are more tightly correlated — $r = 4.25/\\sqrt {2.5 \times  8.5}  = 4.25/4.6098 = 0.9219$.

   *Step 7 — PC1.* Substitute $\lambda ₁$ into the first row of $(\mathbf{C} - \lambda ₁I)\mathbf{v} = 0$: $(2.5 - 10.702163)v₁ + 4.25 v₂ = 0$, i.e. $-8.202163 v₁ + 4.25 v₂ = 0$, so $v₂/v₁ = 8.202163/4.25 = 1.929921$. Take $\mathbf{v} = [1, 1.929921]$, whose length is $\\sqrt {1 + 3.724594}  = \\sqrt {4} .724594 = 2.173612$. Dividing:

   
$$
PC1 = [0.460063, 0.887886]
$$


   Check it is a unit vector: $0.460063² + 0.887886² = 0.211658 + 0.788342 = 1.000000$ ✓. It points up and to the right, steeper than 45°, because $\mathbf{y}$ has the larger variance. (`numpy.linalg.eigh` on this matrix returns exactly `[0.460063, 0.887886]`, or its negation depending on the build — see Exercise 3.)

2. **Two teams get different PCA results on the same data. Diagnose each case.** (a) Team A's PC1 is `[0.71, 0.71]` and Team B's is $[-0.71, -0.71]$. (b) Team A's PC1 loads almost entirely on $annual_{income}$; Team B's spreads evenly across all features. (c) Team A reports $explained_{variance}_ = [3.6, 0.4]$ and Team B reports `[3.0, 0.333]` on identical data. (d) Team A kept 3 components covering 99% of the variance, and their downstream classifier got *worse* than using all features.

   **Answer.**

   *(a) The sign ambiguity, and it is not a bug.* If $Cv = \lambda \mathbf{v}$ then $\mathbf{C}(-\mathbf{v}) = \lambda (-\mathbf{v})$, so $\mathbf{v}$ and $-\mathbf{v}$ are equally valid eigenvectors with the same eigenvalue. Every observable quantity is unchanged: the scores flip sign, the reconstruction $\mathbf{z}\cdot \mathbf{v} = (-\mathbf{z})\cdot (-\mathbf{v})$ is identical, the variance is identical, and any downstream linear model simply learns a coefficient of the opposite sign. Different LAPACK builds, solvers, and platforms return different signs routinely. The lesson is to **never interpret the sign of a loading in isolation** and to align signs before comparing two runs component-wise. Only the *relative* signs within one component are meaningful — "income up, debt down" is a real statement; "income positive" is not.

   *(b) Team A did not standardize.* $annual_{income}$ has a numeric range in the tens of thousands, so its variance dwarfs every other feature's by a factor of millions, and PCA — which maximizes raw variance — has effectively returned "the income axis". Team B put a `StandardScaler` in front, which is the correct behaviour for mixed-unit tabular data. The chapter measured exactly this: scaling one feature by 100 moved the explained variance ratio from $0.90 / 0.10$ to $0.999964 / 0.000036$.

   *(c) A divisor mismatch.* $3.6/3.0 = 1.2$ and $0.4/0.3333 = 1.2$, a constant factor across both eigenvalues — the signature of one team using `n` and the other $n - 1$. With $n = 6$, $(n-1)/n = 5/6$, and indeed $3.6 \times  5/6 = 3.0$. Note what does *not* change: the eigenvectors are identical and the explained variance ratios are identical ($3.0/3.333 = 0.90$), because the constant cancels in the ratio. Harmless as long as each team is internally consistent, and confusing forever if they are not. `numpy.cov` and sklearn both default to $n - 1$; `numpy.var` defaults to `n`.

   *(d) PCA is unsupervised and discarded the signal.* Variance is not the same thing as predictive information. The 1% Team A dropped may be exactly where the label lives, especially if a high-variance nuisance factor (a lighting level, a scanner offset, an overall-spend factor) dominates the data. The chapter measured a deliberate version: PC1 with 99.71% of the variance predicted at 0.5117 (chance) while PC2 with 0.29% predicted at 0.9783. The fix is procedural: **put PCA inside the cross-validation pipeline and select $k$ by held-out score, not by a variance threshold** — and if class separation is the goal, use LDA or supervised feature selection instead, which do look at $\mathbf{y}$.

3. **You have 50,000 sentence embeddings of dimension 768 and three tasks.** For each, choose a technique and justify it. (a) Shrink the vectors so a nearest-neighbour index fits in RAM, with new embeddings arriving continuously. (b) Produce a figure for a paper showing that the embeddings separate by topic. (c) Decide how many genuine topic clusters exist.

   **Answer.**

   *(a) PCA.* It is the only one of the three that has a `transform` method, which is non-negotiable when new vectors arrive continuously — you fit once on a sample and apply the same fixed linear map forever. Fit $PCA(n_{components}=0.95)$ (or pick $k$ by the cumulative-variance curve; 768 → 128 or 256 is typical), and expect a recall loss of a percent or two for a 3–6× memory saving. Use $svd_{solver}="randomized"$, which is far faster than the full SVD when `k ≪ d`. If even PCA is too slow at fit time, a **random projection** needs no fitting at all: the Johnson-Lindenstrauss lemma guarantees that a random linear map into $\mathbf{O}(\log  n / \epsilon ²)$ dimensions preserves all pairwise distances within $1 ± \epsilon $, which for $n = 50,000$ and $\epsilon  = 0.2$ is a few thousand dimensions — worse compression than PCA but effectively free.

   *(b) UMAP, or t-SNE.* This is a picture, which is exactly and only what these tools are for. PCA in 2-D would be a blob: measured on digits, 2 PCA components retained 28.51% of the variance and supported 10-NN at 0.6367, while t-SNE reached 0.9500. Prefer UMAP at 50,000 points — t-SNE will take a long time — and run two or three $n_{neighbors}$ settings, publishing only the structure that appears in all of them. In the caption, state the hyperparameters and note that inter-cluster distances are not meaningful, because reviewers will otherwise read them.

   *(c) Neither of the above — cluster in the original space, or on a PCA of it.* Do not run k-means on the UMAP coordinates. UMAP's objective is to make neighbourhoods look tight and separated, so a clustering algorithm applied to its output will find crisp clusters whether or not any exist in the data; you will have measured your visualization, not your data. The standard, defensible pipeline is: PCA to ~50 components (which denoises and makes distances behave), then k-means or HDBSCAN there, chosen by silhouette score or the elbow method as in [Clustering](08-clustering.md), and *then* colour the UMAP plot by the resulting labels. The picture becomes a display of the result rather than its source.

4. **Coding exercise: implement PCA via SVD, verify it agrees with the eigendecomposition and with scikit-learn, demonstrate the sign ambiguity, and find data where the covariance route breaks numerically.**

   **Answer.**

   ```python
   import numpy as np
   from sklearn.datasets import load_digits
   from sklearn.decomposition import PCA

   np.set_printoptions(precision=6, suppress=True)


   def pca_eig(X, k):
       """Route A: covariance matrix + eigendecomposition (the textbook route)."""
       Xc = X - X.mean(axis=0)
       C = Xc.T @ Xc / (len(X) - 1)
       vals, vecs = np.linalg.eigh(C)                 # eigh: ascending, symmetric
       order = np.argsort(vals)[::-1]
       return vals[order][:k], vecs[:, order][:, :k].T


   def pca_svd(X, k):
       """Route B: SVD of the CENTRED data -- never forms the covariance matrix."""
       Xc = X - X.mean(axis=0)
       U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
       return (S ** 2 / (len(X) - 1))[:k], Vt[:k]


   def align_signs(A, B):
       """Flip rows of B so each matches the sign convention of A (v and -v are
       both valid eigenvectors, so this comparison is meaningless without it)."""
       return B * np.sign(np.sum(A * B, axis=1))[:, None]


   X = np.array([[2., 1], [3, 3], [4, 3], [5, 5], [6, 4], [4, 2]])
   va, Va = pca_eig(X, 2)
   vb, Vb = pca_svd(X, 2)
   print("worked example, eigen route: eigenvalues", va)
   print("worked example, SVD route  : eigenvalues", vb)
   print("max eigenvalue difference  : %.3e" % np.max(np.abs(va - vb)))
   print("max component difference   : %.3e" % np.max(np.abs(Va - align_signs(Va, Vb))))

   # --- the sign ambiguity, made visible ------------------------------------
   Va_flipped = Va.copy()
   Va_flipped[0] *= -1                     # negate PC1: still a valid eigenvector
   Xc = X - X.mean(axis=0)
   print("\nsign ambiguity: negate PC1 and nothing observable changes")
   print("  PC1          :", Va[0], " scores:", Xc @ Va[0])
   print("  -PC1         :", Va_flipped[0], " scores:", Xc @ Va_flipped[0])
   print("  variance of scores, either way: %.6f / %.6f"
         % ((Xc @ Va[0]).var(ddof=1), (Xc @ Va_flipped[0]).var(ddof=1)))
   r1 = np.outer(Xc @ Va[0], Va[0]) + X.mean(axis=0)
   r2 = np.outer(Xc @ Va_flipped[0], Va_flipped[0]) + X.mean(axis=0)
   print("  reconstructions identical? ", np.allclose(r1, r2))

   # --- does the agreement survive on real, high-dimensional data? ----------
   Xd = load_digits().data
   va, Va = pca_eig(Xd, 10)
   vb, Vb = pca_svd(Xd, 10)
   sk = PCA(n_components=10, svd_solver="full", random_state=0).fit(Xd)
   print("\ndigits (1797 x 64), top 10 components")
   print("  eigen vs SVD : max eigenvalue diff %.3e" % np.max(np.abs(va - vb)))
   print("  eigen vs SVD : max component  diff %.3e"
         % np.max(np.abs(Va - align_signs(Va, Vb))))
   print("  SVD vs sklearn: max eigenvalue diff %.3e"
         % np.max(np.abs(vb - sk.explained_variance_)))
   print("  SVD vs sklearn: max component  diff %.3e"
         % np.max(np.abs(sk.components_ - align_signs(sk.components_, Vb))))

   # --- where the covariance route actually breaks --------------------------
   # Forming X^T X SQUARES the condition number. Give the data a duplicated
   # column (so one true eigenvalue is exactly 0) and a large scale, and the
   # covariance route returns a NEGATIVE variance -- an impossibility.
   rng = np.random.default_rng(0)
   Z = rng.normal(size=(200, 3))
   Z = np.column_stack([Z, Z[:, 0]]) * 1e6        # column 4 duplicates column 1
   ea, _ = pca_eig(Z, 4)
   eb, _ = pca_svd(Z, 4)
   print("\nrank-deficient, badly scaled data (duplicated column, scale 1e6):")
   print("  covariance + eigh eigenvalues:", ea)
   print("  SVD eigenvalues              :", eb)
   print("  true smallest eigenvalue is exactly 0")
   print("  covariance route gave %.4e  (negative: %s)" % (ea[-1], ea[-1] < 0))
   print("  SVD route gave        %.4e  (negative: %s)" % (eb[-1], eb[-1] < 0))
   ```

   Output:

   
$$
worked example, eigen route: eigenvalues [3.6 0.4]
   worked example, SVD route  : eigenvalues [3.6 0.4]
   max eigenvalue difference  : 4.441e-16
   max component difference   : 2.220e-16

   sign ambiguity: negate PC1 and nothing observable changes
     PC1          : [0.707107 0.707107]  scores: [-2.828427 -0.707107  0.        2.12132   2.12132  -0.707107]
     -PC1         : [-0.707107 -0.707107]  scores: [ 2.828427  0.707107 -0.       -2.12132  -2.12132   0.707107]
     variance of scores, either way: 3.600000 / 3.600000
     reconstructions identical?  True

   digits (1797 \mathbf{x} 64), top 10 components
     eigen vs SVD : max eigenvalue diff 3.979e-13
     eigen vs SVD : max component  diff 1.034e-14
     SVD vs sklearn: max eigenvalue diff 0.000e+00
     SVD vs sklearn: max component  diff 0.000e+00

   rank-deficient, badly scaled data (duplicated column, scale 1e6):
     covariance + eigh eigenvalues: [ 2.081313e+12  1.014819e+12  9.265011e+11 -2.436378e-04]
     SVD eigenvalues              : [2.081313e+12 1.014819e+12 9.265011e+11 6.138142e-20]
     true smallest eigenvalue is exactly 0
     covariance route gave -2.4364e-04  (negative: True)
     SVD route gave        6.1381e-20  (negative: False)
$$


   What to read from it. **The two routes are mathematically the same thing**, and the numbers say so: agreement to $4.441e-16$ on the toy data and to $3.979e-13$ on 1797×64 digits — floating-point dust. The SVD route agrees with scikit-learn to **exactly zero** difference in both eigenvalues and components, which is the strongest possible evidence that `PCA` is implemented as an SVD of the centred data and not as an eigendecomposition of a covariance matrix. The connecting identity is $\lambda _j = \sigma _j²/(n-1)$, verified against $singular_{values}_$ in the Library section.

   **The sign demonstration shows the ambiguity is harmless but real.** Negating PC1 negates every score, and yet the score variance is `3.600000` either way and the reconstructions are bit-identical. Any comparison of components across implementations must align signs first, which is what $align_{signs}$ does — without it, the "max component difference" on digits would have come out near 2.0 instead of $1.034e-14$.

   **And the last block shows why SVD is preferred.** The data has a duplicated column, so one eigenvalue is *exactly* zero, and a factor of `1e6` inflates the scale. Forming `X̃ᵀX̃` squares the condition number, and the covariance route returns **−2.4364e−04 — a negative variance, which cannot exist**. SVD returns $6.1381e-20$, correctly zero to machine precision, because it works with the singular values directly and $\sigma ²$ cannot be negative by construction. On well-conditioned data you will never notice; on collinear, badly scaled, or nearly rank-deficient data you very much will. **Derive PCA through the covariance matrix, compute it through SVD.**

## Key Takeaways

- **PCA finds the orthogonal directions of maximum variance, and they are the eigenvectors of the covariance matrix.** The derivation is short: maximize `vᵀCv` subject to $‖\mathbf{v}‖ = 1$, and the Lagrangian condition is exactly $Cv = \lambda \mathbf{v}$. The variance captured by a component is its own eigenvalue, since $vᵀCv = \lambda $.
- **Maximizing variance and minimizing squared reconstruction error are the same problem**, by Pythagoras. The chapter's worked example confirms it exactly: discarding $\lambda ₂ = 0.4$ produced a total squared reconstruction error of `2.0`, and $2.0/(n-1) = 2.0/5 = 0.4$.
- **The five steps are: centre, covariance, eigendecompose, sort descending, project.** On the six-point example: mean `[4, 3]`, $\mathbf{C} = [[2.0, 1.6], [1.6, 2.0]]$, eigenvalues `3.6` and `0.4`, $PC1 = [0.707107, 0.707107]$, scores $[-2.828427, -0.707107, 0, 2.121320, 2.121320, -0.707107]$. Centring is not optional; skip it and PC1 points at the mean.
- **Explained variance ratio is $\lambda _j / \sum \lambda $, and eigenvalues sum to `trace(C)` = total variance.** Here $3.6/4.0 = 0.90$ and $0.4/4.0 = 0.10$ — **2D→1D at a cost of 10%**. On the 64-pixel digits dataset, **21 components reach 90% of the variance and 41 reach 99%**.
- **Standardize before PCA whenever features have different units.** Expressing one feature of the same six points in centimetres changed the ratios from $0.90 / 0.10$ to **$0.999964 / 0.000036$** and made PC1 `[0.008000, 0.999968]` — PCA reduced to a unit converter. sklearn's `PCA` centres but does not scale; add a `StandardScaler`.
- **The sign of a component is arbitrary.** $\mathbf{v}$ and $-\mathbf{v}$ are both eigenvectors with the same eigenvalue; scores flip, reconstructions and variances do not. Never interpret a loading's sign in isolation, and align signs before comparing runs.
- **Be consistent about the `n` versus $n-1$ divisor.** It scales every eigenvalue by the same constant, so eigenvectors and explained variance *ratios* are unaffected. `numpy.cov` and sklearn use $n-1$; `numpy.var` defaults to `n`.
- **PCA is unsupervised, so the top component is not necessarily the predictive one.** Measured on a deliberately adversarial dataset: PC1 held **99.71% of the variance and predicted the label at 0.5117 — chance** — while PC2 held 0.29% and predicted it at **0.9783**. Select $k$ by cross-validated downstream score, not by a variance threshold; use LDA when class separation is the actual goal.
- **In practice PCA is computed by SVD of the centred data, not by eigendecomposition of the covariance matrix.** Identical mathematics ($\lambda _j = \sigma _j²/(n-1)$, verified to $3.979e-13$), better numerics, because forming `X̃ᵀX̃` squares the condition number. On rank-deficient scaled data the covariance route returned a variance of **−2.4364e−04**; SVD returned $6.1381e-20$.
- **t-SNE and UMAP preserve local neighbourhoods, not directions or distances.** Measured on 600 digits: t-SNE's 2-D embedding reached trustworthiness **0.9859** and 10-NN accuracy **0.9500**, against PCA's **0.8283** and **0.6367** — and against **0.9517** on all 64 original dimensions. Two dimensions, essentially no accuracy lost.
- **What t-SNE plots do not mean: distances between clusters, cluster sizes, and axes.** Perplexity (5–50, default 30) trades local detail against global structure and changes the picture materially — measured trustworthiness 0.9831 / 0.9859 / 0.9885 at perplexity 5 / 30 / 50, with 10-NN accuracy moving the *opposite* way. Always run two or three settings.
- **t-SNE has no `transform` method and cost 150× PCA's runtime here (0.609 s versus 0.004 s on 600 points).** Its coordinates are not features. UMAP does the same job faster, does have a `transform`, and is the better default in modern practice.
- **Never cluster on a t-SNE or UMAP embedding.** It was optimized to make clusters look separated, so you will always find some. Cluster in the original space (or a PCA of it) and use the embedding to display the result.
- **The one-line rule: PCA for models, t-SNE/UMAP for eyes.** Also in the toolkit: `TruncatedSVD` for sparse text, LDA for supervised projection, and random projection (Johnson-Lindenstrauss) when even fitting a PCA is too expensive.

**This closes Part 3.** Across nine chapters the classical toolkit has been assembled from the ground up: [linear](01-linear-regression.md) and [logistic regression](02-logistic-regression.md) for the parametric baseline, [KNN](03-k-nearest-neighbors.md) for the non-parametric one, [trees](04-decision-trees.md) and [ensembles](05-ensemble-methods.md) for tabular dominance, [SVMs](06-support-vector-machines.md) for margin-based classification, [naive Bayes](07-naive-bayes.md) for the probabilistic view, [clustering](08-clustering.md) for unsupervised structure, and PCA here for unsupervised *representation*. Every one of these models still ships in production systems today, and every one of them appears in interviews.

The thread running through this chapter — learn a compressed representation by minimizing reconstruction error — is also the bridge to what comes next. A linear PCA that maps $d$ dimensions to $k$ and back is precisely a two-layer linear autoencoder; make those layers nonlinear and stack them, and you have a neural network. Part 4 begins with [The Perceptron and Multi-Layer Perceptrons](../04-neural-networks/01-perceptron-and-mlp.md), where the manual feature engineering of Part 3 gives way to representations the model learns for itself.

## Further Reading

- **Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, Sections 14.5 and 3.4.1** — PCA presented from both the maximum-variance and minimum-reconstruction-error angles, plus its connection to ridge regression (ridge shrinks along low-variance principal directions, which is a genuinely clarifying way to see both methods). Section 14.9 covers non-negative matrix factorization and 14.8 covers multidimensional scaling, t-SNE's ancestor. Free online.
- **Jolliffe, *Principal Component Analysis* (2nd ed.)** — the definitive book-length treatment, including the scaling question (correlation versus covariance matrices), component-selection rules beyond the cumulative-variance threshold, and the many things practitioners get wrong. Jolliffe and Cadima's 2016 review paper ("Principal component analysis: a review and recent developments") is a compact, free alternative.
- **Trefethen and Bau, *Numerical Linear Algebra*, Lectures 4–5 and 31** — the SVD properly introduced, the spectral theorem, and why forming `AᵀA` squares the condition number. This is the reference for the numerical claims made in this chapter, and the proper home for the spectral theorem's proof.
- **van der Maaten and Hinton, "Visualizing Data using t-SNE" (JMLR, 2008)** — the original paper, unusually readable, including why the Student-*t* kernel solves the crowding problem. Pair it with **Wattenberg, Viégas and Johnson, "How to Use t-SNE Effectively" (Distill, 2016)**, an interactive article that is the single best cure for over-reading a t-SNE plot; work through its examples before you present one.
- **McInnes, Healy and Melville, "UMAP: Uniform Manifold Approximation and Projection" (2018)** and the $umap-learn$ documentation — the algorithm and, more usefully, the docs' guidance on $n_{neighbors}$ and $min_{dist}$. The "UMAP is not a clustering algorithm" section of the FAQ is required reading.
- **The scikit-learn User Guide, sections 2.5 ("Decomposing signals in components") and 2.2 ("Manifold learning")** — the practical reference for `PCA`, `TruncatedSVD`, `KernelPCA`, `NMF`, `TSNE`, and the $random_{projection}$ module, including the plot comparing every manifold-learning method on the same dataset.
- **Turk and Pentland, "Eigenfaces for Recognition" (1991)** — short, historically important, and the clearest possible demonstration that principal components can themselves be meaningful objects rather than abstract directions.
- **Dasgupta and Gupta, "An Elementary Proof of a Theorem of Johnson and Lindenstrauss" (2003)** — the accessible route into the lemma named in this chapter, if you want to know why random projection works.
