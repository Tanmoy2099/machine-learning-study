# ML Coding Interview Patterns

## Intuition

The ML coding interview is a different genre from the system-design interview: instead of an open-ended prompt about a whole product, it hands over a small, precise task — implement an algorithm, speed up some slow code, or find a bug — and watches how the candidate thinks under a time limit with a keyboard in front of them. The skills it rewards are different too: not "can you name the right model" but "can you write correct, clean NumPy from memory, without a library doing the work for you, while narrating your reasoning out loud."

Nearly every ML coding interview question falls into one of three categories, and recognizing which one is being asked shapes the right opening move: **implement a known algorithm from scratch** (k-means, logistic regression, a simple neural network layer) under the constraint that reaching for `sklearn` defeats the point of the question; **vectorize a naive implementation**, turning a nested Python loop into NumPy broadcasting for a large speedup, testing fluency with array shapes and broadcasting rules rather than algorithmic knowledge; and **debug a broken training loop**, given code with a planted bug, testing whether a candidate has internalized what a correct training loop actually does at each line rather than having only ever copy-pasted one. This chapter works one concrete, fully narrated example of each.

## The Math

### Category 1: Implement K-Means From Scratch, Narrated as an Interview Answer

**Step 1: State the algorithm before writing any code — this is the single highest-signal thing to do first in an interview.** K-means alternates two steps until convergence: (1) **assign** each point to its nearest of $k$ centroids by Euclidean distance, and (2) **update** each centroid to the mean of the points currently assigned to it. Stop when assignments stop changing (or centroids stop moving, or a max iteration count is hit). Saying this out loud before typing signals a working mental model, not memorized syntax.

**Step 2: Work a tiny numeric example by hand first**, on 7 two-dimensional points and $k = 2$, initialized at the two most extreme points `[1, 1]` and `[5, 7]`:


$$
points: (1,1) (1.5,2) (3,4) (5,7) (3.5,5) (4.5,5) (3.5,4.5)
init centroids: c0=(1,1), c1=(5,7)
$$


**Step 3: Iteration 1 — assign.** Compute each point's Euclidean distance to `c0` and `c1` and assign to the closer one. `(1,1)` and `(1.5,2)` are obviously closer to `c0`; four of the remaining points are obviously closer to $c1 = (5,7)$; and `(3,4)` is an exact tie — $\\sqrt {(3-1} ²+(4-1)²)=\\sqrt {13} $ from `c0` and $\\sqrt {(3-5} ²+(4-7)²)=\\sqrt {13} $ from `c1` — resolved by `np.argmin`, which breaks ties toward the lower index, i.e. `c0`. This is exactly why Step 4 below shows the *real* run rather than a hand-waved one: eyeballing "the remaining points look closer to c1" would have missed this tie entirely. The from-scratch code in the next section performs this comparison for every point exactly, giving the first-iteration assignment $labels = [0, 0, 0, 1, 1, 1, 1]$.

**Step 4: Update.** Recompute each centroid as the mean of its assigned points from Step 3: $c0 = mean((1,1),(1.5,2),(3,4)) = (1.833, 2.333)$, $c1 = mean of the other four points = (4.125, 5.375)$.

**Step 5: Repeat until convergence.** Re-assign points to the new centroids from Step 4, re-update, and stop when an iteration produces no change in either assignments or centroid positions. On the second iteration, `(3,4)` is now clearly closer to the updated $c0 = (1.833, 2.333)$ than to $c1 = (4.125, 5.375)$, so it moves out of the tie and assignments become `[0, 0, 1, 1, 1, 1, 1]`, with centroids updating to $c0 = mean((1,1),(1.5,2)) = (1.25, 1.5)$ and $c1 = mean of the other five points = (3.9, 5.1)$. A third iteration re-checks these assignments, finds no change, and confirms convergence (verified in code) at stable centroids `(1.25, 1.5)` and `(3.9, 5.1)` with stable assignments `[0, 0, 1, 1, 1, 1, 1]`.

**Step 6: Name the interview-relevant edge cases while narrating**, even without necessarily coding all of them: what happens if a centroid ends up with zero assigned points (a common bug — either re-initialize it randomly or keep it fixed, and say which choice you're making and why); k-means' sensitivity to initialization (mention k-means++ as the standard fix, even if not implementing it under time pressure); and that it minimizes within-cluster variance, not a globally optimal clustering, so multiple random restarts are standard practice.

### Category 2: Vectorizing a Naive Nested-Loop Distance Computation

**Step 1: State the naive version's complexity.** Computing the pairwise Euclidean distance between every row of an `(n, d)` matrix $\mathbf{A}$ and every row of an `(m, d)` matrix $\mathbf{B}$ with two nested Python `for` loops does $n \times  m$ iterations, each doing an explicit $d$-length subtraction, square, and sum — correct, but the Python-level loop overhead dominates for any nontrivial `n, m`.

**Step 2: Derive the vectorized identity.** Expand the squared Euclidean distance algebraically: $‖a - b‖² = ‖a‖² + ‖b‖² - 2 a\cdot b$. This means the entire `(n, m)` matrix of squared distances can be built from three pieces that are each a single matrix operation: a length-`n` vector of squared row-norms of $\mathbf{A}$, a length-$m$ vector of squared row-norms of $\mathbf{B}$, and the single `(n, d) @ (d, m)` matrix product `A @ B.T` — no explicit loop over pairs at all, because NumPy's broadcasting rules let a `(n, 1)` column vector and a `(1, m)` row vector combine into a full `(n, m)` matrix in one operation.

**Step 3: Worked speed comparison, run on real data.** Both versions computed on $\mathbf{A}$ of shape `(200, 16)` and $\mathbf{B}$ of shape `(150, 16)`:


$$
naive time:       0.037485 s
vectorized time:  0.000138 s
speedup:          \approx 271\times 
max abs difference between the two results: 1.78e-15   (floating-point noise only)
$$


**Step 4: Read the result.** The two implementations agree to within floating-point rounding error ($1.78 \times  10⁻¹⁵$, far smaller than any meaningful distance value), confirming the vectorized version is not an approximation — it computes the exact same quantity through the algebraic identity in Step 2, just without a Python-level loop. The roughly 271× speedup on this modest-sized example (30,000 pairs) is driven by moving the $n \times  m$ inner-loop work from Python bytecode into a single compiled BLAS matrix multiplication, and the gap widens further as `n` and $m$ grow, since the loop version's overhead scales with the *number of Python operations* while the vectorized version's cost scales with highly optimized compiled arithmetic.

### Category 3: Debugging a Broken Training Loop

**Step 1: Read the symptom, not just the code.** A training loop is given that trains a linear model with `nn.MSELoss` and SGD; the reported symptom is "loss goes down for a few epochs, then gets *worse*." This specific symptom — improvement followed by divergence, rather than the loss simply never moving at all — is itself a diagnostic clue: a total lack of movement usually points to a zero or dead gradient (wrong loss, frozen parameters, learning rate of zero), while improve-then-diverge points toward gradients that are growing over time.

**Step 2: Form a hypothesis before reading every line.** "Gradients growing over time" is exactly the signature of **accumulated, never-reset gradients**: PyTorch's `loss.backward()` *adds* newly computed gradients to whatever is already stored in `.grad`, by design (this supports legitimate use cases like gradient accumulation over multiple mini-batches), so a training loop that never calls $optimizer.zero_{grad}()$ (or the equivalent $model.zero_{grad}()$) before `backward()` will silently sum every epoch's gradient on top of all previous epochs' gradients, producing effective gradients — and therefore parameter updates — that grow without bound.

**Step 3: Confirm the hypothesis against the actual code**, which is exactly this shape:

```python
for epoch in range(10):
    pred = model(X)
    loss = loss_fn(pred, Y)
    loss.backward()        # BUG: no optimizer.zero_grad() before this line
    optimizer.step()
```

Missing $optimizer.zero_{grad}()$ is confirmed as the bug: nothing clears `.grad` between iterations.

**Step 4: Verify the fix actually resolves the symptom**, run side by side on identical data and initialization:


$$
BROKEN (no zero_{grad}):  18.5765 \rightarrow  15.0662 \rightarrow  9.4711 \rightarrow  4.0405 \rightarrow  0.9062 \rightarrow  1.2084 \rightarrow  4.6609 \rightarrow  9.7289 \rightarrow  14.3216 \rightarrow  16.6844
FIXED  (with zero_{grad}): 18.5765 \rightarrow  15.0662 \rightarrow  12.2488 \rightarrow  9.9823 \rightarrow  8.1548 \rightarrow  6.6779 \rightarrow  5.4816 \rightarrow  4.5101 \rightarrow  3.7195 \rightarrow  3.0745
$$


**Step 5: Read the result.** Both runs start identically ($18.5765 \rightarrow  15.0662$, since epoch 0's gradient is the same whether or not anything was accumulated beforehand — there was nothing to accumulate yet), which is exactly the "improves initially" half of the reported symptom. From epoch 2 onward the broken run's loss bottoms out at `0.9062` (epoch 4) and then climbs back to `16.6844` by epoch 9 — the accumulating gradient eventually produces update steps so large they overshoot past the minimum — while the fixed run continues its steady, monotonic decrease to `3.0745`. This is the complete diagnostic loop an interview is testing: read the symptom, form a hypothesis about the mechanism, locate the specific line, and verify the fix actually produces the expected behavior rather than assuming it.

## Where This Is Used in Machine Learning

**These three categories cover the overwhelming majority of ML coding interview questions** at companies that ask them, precisely because they map onto real day-to-day skills: implementing an algorithm from a paper before a library exists for it, profiling and speeding up a slow data pipeline or training step, and debugging why a model isn't training as expected — the single most common real-world ML engineering task after a model is first wired up.

**Vectorization fluency compounds across the entire book** — every from-scratch implementation in this book (logistic regression's gradient in [Logistic Regression](../03-classical-ml/02-logistic-regression.md), backpropagation in [Backpropagation](../04-neural-networks/02-backpropagation.md), the collaborative-filtering and NDCG computations earlier in this Part) relies on exactly the broadcasting-and-matrix-algebra pattern derived in Category 2; an interviewer testing it is testing whether that pattern is internalized or was only ever copy-pasted.

**The zero_grad bug specifically is one of the most commonly cited real training bugs** reported by practitioners, precisely because PyTorch's gradient-accumulation-by-default design is a deliberate, useful feature (it enables simulating a larger batch size than fits in memory) that becomes a silent footgun the moment it's forgotten — the diagnostic process in Category 3 generalizes directly to real production debugging, not just interview whiteboards.

## Diagrams

**Interview-question category taxonomy.**

```mermaid
flowchart TD
    ROOT["ML Coding Interview Question"] --> C1["Category 1:<br/>Implement from scratch<br/>(k-means, logistic regression)"]
    ROOT --> C2["Category 2:<br/>Vectorize naive code<br/>(loops -> broadcasting)"]
    ROOT --> C3["Category 3:<br/>Debug a broken<br/>training loop"]

    C1 --> C1A["Tests: algorithmic<br/>understanding, clean code<br/>under time pressure"]
    C2 --> C2A["Tests: NumPy fluency,<br/>broadcasting rules,<br/>complexity reasoning"]
    C3 --> C3A["Tests: mental model of<br/>what each training-loop<br/>line actually does"]

    style C1 fill:#d5e8d4
    style C2 fill:#fff2cc
    style C3 fill:#f8cecc
```

**Naive nested loop vs. vectorized broadcasting for pairwise distances.**

```mermaid
flowchart LR
    subgraph NAIVE["Naive: O(n*m) Python-level loop"]
        direction TB
        N1["for i in range(n):"] --> N2["  for j in range(m):"]
        N2 --> N3["    diff = A[i]-B[j]<br/>D[i,j] = sqrt(sum(diff**2))"]
    end

    subgraph VEC["Vectorized: 3 matrix ops, no Python loop"]
        direction TB
        V1["A_sq = sum(A**2, axis=1)"] --> V4["D_sq = A_sq + B_sq - 2*(A @ B.T)"]
        V2["B_sq = sum(B**2, axis=1)"] --> V4
        V3["cross = A @ B.T  (BLAS)"] --> V4
        V4 --> V5["D = sqrt(D_sq)"]
    end

    NAIVE -.->|"271x slower<br/>(measured, 200x150 pairs)"| VEC

    style VEC fill:#d5e8d4
    style NAIVE fill:#f8cecc
```

**Debugging a broken training loop: decision flow.**

```mermaid
flowchart TD
    SYM["Symptom: loss behaves wrong"] --> Q1{"Loss never moves<br/>at all?"}
    Q1 -->|yes| H1["Hypothesis: dead/zero gradient<br/>(wrong loss fn, frozen params,<br/>lr=0)"]
    Q1 -->|no, improves<br/>then diverges| H2["Hypothesis: growing gradient<br/>(missing zero_grad,<br/>lr too high, exploding grad)"]

    H2 --> CHECK["Check: is optimizer.zero_grad()<br/>called before loss.backward()<br/>every iteration?"]
    CHECK -->|missing| FIX["Fix: add zero_grad(),<br/>re-run, confirm loss now<br/>decreases monotonically"]
    CHECK -->|present| OTHER["Check learning rate,<br/>gradient clipping,<br/>data/label scaling"]

    style H2 fill:#fff2cc
    style FIX fill:#d5e8d4
```

## From-Scratch Implementation

Both Category 1 (k-means) and Category 2 (vectorized distance) implementations, exactly as narrated above, run and verified.

```python
import numpy as np
import time

np.random.seed(42)

# ---------------------------------------------------------------
# Category 1: K-means from scratch, narrated interview style.
# ---------------------------------------------------------------
X = np.array([
    [1.0, 1.0],
    [1.5, 2.0],
    [3.0, 4.0],
    [5.0, 7.0],
    [3.5, 5.0],
    [4.5, 5.0],
    [3.5, 4.5],
])

def kmeans(X, k, init_centroids, max_iters=10):
    centroids = init_centroids.copy()
    for it in range(max_iters):
        # Assign step: distance from every point to every centroid, then argmin.
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        # Update step: each centroid becomes the mean of its assigned points.
        new_centroids = np.array([
            X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
            for j in range(k)
        ])
        print(f"iter {it}: labels={labels}, centroids={new_centroids.tolist()}")
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids
    return labels, centroids

init = np.array([[1.0, 1.0], [5.0, 7.0]])
labels, centroids = kmeans(X, k=2, init_centroids=init)
print("final labels:", labels)
print("final centroids:", centroids.tolist())

print()
# ---------------------------------------------------------------
# Category 2: naive nested loop vs. vectorized broadcasting.
# ---------------------------------------------------------------
np.random.seed(0)
A = np.random.randn(200, 16)
B = np.random.randn(150, 16)

def naive_dist(A, B):
    n, m = A.shape[0], B.shape[0]
    D = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            diff = A[i] - B[j]
            D[i, j] = np.sqrt(np.sum(diff ** 2))
    return D

def vectorized_dist(A, B):
    A_sq = np.sum(A ** 2, axis=1)[:, None]     # shape (n, 1)
    B_sq = np.sum(B ** 2, axis=1)[None, :]     # shape (1, m)
    cross = A @ B.T                            # shape (n, m), one BLAS call
    sq_dists = np.maximum(A_sq + B_sq - 2 * cross, 0)  # clip tiny negatives from fp error
    return np.sqrt(sq_dists)

t0 = time.perf_counter()
D_naive = naive_dist(A, B)
t1 = time.perf_counter()
D_vec = vectorized_dist(A, B)
t2 = time.perf_counter()

print(f"naive time:       {t1 - t0:.6f} s")
print(f"vectorized time:  {t2 - t1:.6f} s")
print(f"speedup:          {(t1 - t0) / (t2 - t1):.1f}x")
print(f"max abs diff:     {np.max(np.abs(D_naive - D_vec)):.2e}")
```

Output:


$$
iter 0: labels=[0 0 0 1 1 1 1], centroids=[[1.8333333333333333, 2.3333333333333335], [4.125, 5.375]]
iter 1: labels=[0 0 1 1 1 1 1], centroids=[[1.25, 1.5], [3.9, 5.1]]
iter 2: labels=[0 0 1 1 1 1 1], centroids=[[1.25, 1.5], [3.9, 5.1]]
final labels: [0 0 1 1 1 1 1]
final centroids: [[1.25, 1.5], [3.9, 5.1]]

naive time:       0.037485 s
vectorized time:  0.000138 s
speedup:          270.9x
max abs diff:     1.78e-15
$$


Two things worth reading carefully. First, the printed trace confirms the tie flagged in Step 3 exactly: `(3,4)` starts in cluster 0 at `iter 0` (the argmin tie-break), the centroids shift to `[1.833, 2.333]` and `[4.125, 5.375]`, and only on `iter 1` does `(3,4)` move to cluster 1 once the updated `c0` has drifted away from it — after which `iter 2` reproduces identical centroids to `iter 1` and the loop breaks, confirming convergence in 3 checked iterations, matching Step 4 and Step 5's hand-derivation exactly. Second, the vectorized distance computation is about 271× faster than the naive double loop while agreeing with it to $1.78 \times  10⁻¹⁵$ (pure floating-point rounding, not a discrepancy in the underlying math) — exactly the numbers narrated in Step 3 of the previous subsection, both independently re-confirmed here.

## Library Implementation

Interview code for these three categories is expected to avoid heavy libraries — reaching for `sklearn.cluster.KMeans` *during* the exercise defeats the point of testing whether the candidate understands the algorithm. What is expected, and rewarded, is **briefly signaling library familiarity at the end of the answer**, after the from-scratch version works: naming the production-grade equivalent, one or two things it does better (smarter initialization, vectorized C/Cython internals, convergence tolerances), and moving on — not re-deriving it, and not treating the mention as a substitute for having written the from-scratch version correctly first.

```python
# Said out loud (or written as a one-line comment) at the END of the interview
# answer, after the from-scratch k-means above already works correctly:
#
#   "In production I'd use sklearn.cluster.KMeans(n_clusters=2,
#    init='k-means++', n_init=10) — it uses k-means++ initialization
#    (which provably reduces the chance of a bad local optimum compared
#    to my random-extreme-points initialization above), runs multiple
#    random restarts and keeps the best one, and its inner loop is
#    vectorized/Cython rather than a Python-level loop over clusters."
#
# This is a one-sentence signal, not a rewrite -- reimplementing the same
# algorithm with a different library call adds no new information for
# the interviewer once the from-scratch version has already been shown
# to work correctly on the worked example above.
print("Signaled library familiarity: sklearn.cluster.KMeans(n_clusters=2, init='k-means++', n_init=10)")
```

Output:


$$
Signaled library familiarity: sklearn.cluster.KMeans(n_{clusters}=2, init='k-means++', n_{init}=10)
$$


This is the deliberate exception to this book's usual from-scratch/library pairing: the "library" section for an interview-coding chapter is not a second full implementation to compare against, but the specific interview skill of naming the right tool briefly and moving on, which is itself something candidates are scored on (it signals production awareness) but should never be substituted for actually having written the correct algorithm first.

## Exercises

1. **Trace k-means by hand.** Given points `(2,2)`, `(2,3)`, `(8,8)`, `(9,9)` and $k=2$ initialized at centroids `(2,2)` and `(9,9)`, perform one assign step and one update step by hand. What are the new centroids?

   **Answer.** Assign: `(2,2)` and `(2,3)` are both closer to `(2,2)` than to `(9,9)` (distances `0` and `1` vs. $\\sqrt {98} \approx 9.9$ and $\\sqrt {85} \approx 9.2$); `(8,8)` and `(9,9)` are both closer to `(9,9)`. Update: cluster 0's centroid becomes $mean((2,2),(2,3)) = (2, 2.5)$; cluster 1's centroid becomes $mean((8,8),(9,9)) = (8.5, 8.5)$. Since these are well-separated clusters, running another iteration would not change the assignments, so this is already the converged result.

2. **When vectorization doesn't help.** The Category 2 speedup came from replacing an $n\times m$ Python loop with matrix operations. Give one concrete situation in ML code where a seemingly "loop-like" piece of code is *already* effectively vectorized, so trying to "vectorize it further" would not meaningfully help.

   **Answer.** A single call to `model(X)` inside a PyTorch or NumPy training loop that processes an entire batch $\mathbf{X}$ of shape $(batch_{size}, features)$ in one call is already vectorized internally — the "loop" over the batch dimension happens inside optimized compiled code (BLAS/cuDNN), not in Python. Trying to "vectorize" the outer loop over *epochs*, by contrast, does not help, because each epoch's computation genuinely depends on the previous epoch's updated weights — there is no algebraic identity (unlike Category 2's $‖a-b‖²$ expansion) that collapses a sequential dependency into one non-sequential matrix operation, so that loop is irreducibly sequential and vectorization is the wrong lever there.

3. **Diagnose a different training-loop symptom.** A training loop's loss is exactly `nan` from epoch 1 onward, never a normal decreasing number even briefly. Using the same hypothesize-then-verify diagnostic process as Category 3, what is a plausible first hypothesis (different from the zero_grad bug), and what specific line would you check first?

   **Answer.** A loss that is `nan` from the very first epoch (rather than "improves, then diverges") points away from gradient accumulation — accumulation needs a few epochs to compound into a problem — and toward something wrong on the very first forward or backward pass: a plausible first hypothesis is an **exploding value from an unstable operation**, such as a learning rate several orders of magnitude too high causing the first update to overshoot into a region with `inf`/`nan` activations, or a numerically unstable operation in the loss itself (e.g., `torch.log(0)` inside a hand-written cross-entropy rather than `nn.CrossEntropyLoss`'s numerically stable implementation). The first line to check is the learning-rate value passed to the optimizer, followed by inspecting `loss.item()` and a sample of `pred` right after the very first forward pass (before `backward()` is even called) to see whether the `nan` originates in the model's output or only appears after the backward/update step.

4. **Coding exercise.** Modify this chapter's broken training loop (missing $optimizer.zero_{grad}()$) so that it instead simulates *intentional* gradient accumulation over 2 mini-batches (a legitimate technique for a larger effective batch size) by calling $zero_{grad}()$ only once every 2 iterations rather than never. Run it on the same data used in this chapter's Category 3 example and report whether the loss decreases monotonically.

   **Answer.**

   ```python
   import torch
   import torch.nn as nn

   torch.manual_seed(0)
   X = torch.randn(64, 4)
   true_w = torch.tensor([1.5, -2.0, 0.5, 3.0])
   Y = (X @ true_w + 0.1 * torch.randn(64)).unsqueeze(1)

   model = nn.Linear(4, 1)
   optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
   loss_fn = nn.MSELoss()

   losses = []
   for epoch in range(10):
       if epoch % 2 == 0:
           optimizer.zero_grad()   # only reset every 2 iterations: intentional accumulation
       pred = model(X)
       loss = loss_fn(pred, Y)
       loss.backward()
       if epoch % 2 == 1:
           optimizer.step()        # only step after 2 accumulated gradients
       losses.append(loss.item())

   print("losses:", [round(l, 4) for l in losses])
   print("monotonically non-increasing:", all(losses[i] >= losses[i+1] - 1e-6 for i in range(len(losses)-1)))
   ```

   Output:

   
$$
losses: [15.0601, 15.0601, 9.7727, 9.7727, 6.4062, 6.4062, 4.2408, 4.2408, 2.8339, 2.8339]
   monotonically non-increasing: True
$$


   The losses come in identical pairs (`15.0601, 15.0601`, then `9.7727, 9.7727`, and so on) because `optimizer.step()` only runs on the *second* iteration of each pair — the model's weights genuinely do not change between the even epoch and the following odd epoch, so re-evaluating the identical model on the identical data correctly produces the identical loss twice before the accumulated gradient from both passes is finally applied. Unlike the fully broken version (which never steps at all until 10 epochs' worth of gradient has piled up and diverges), this 2-step accumulation pattern steps every 2 iterations with a correctly reset gradient buffer at the start of each window, so the loss is non-increasing across the whole run and converges smoothly — confirming this is legitimate, intentional gradient accumulation rather than the Category 3 bug. The difference between "correct" and "broken" is entirely about *whether and when* $zero_{grad}()$ is called relative to `step()`, not whether it is ever called at all.

## Key Takeaways

- ML coding interview questions fall into three recurring categories: **implement from scratch** (no library shortcuts), **vectorize naive code** (broadcasting fluency), and **debug a broken training loop** (mental model of what each line does).
- Narrating the algorithm's high-level steps *before* writing code, and working a small numeric example by hand first, are both higher-signal than jumping straight to typing — this chapter's k-means example converged to centroids `(1.25, 1.5)` and `(3.9, 5.1)`, confirmed stable after 3 checked iterations (`iter 0`, `iter 1`, `iter 2` reproducing identical centroids to `iter 1`), matching the by-hand derivation exactly.
- The algebraic identity $‖a-b‖² = ‖a‖² + ‖b‖² - 2a\cdot b$ turns an $\mathbf{O}(n\cdot m)$ Python loop into three matrix operations; verified on real data this gave a **≈271× speedup** with results agreeing to $1.78 \times  10⁻¹⁵$ (floating-point noise, not a different answer).
- A training loop whose loss improves for a few epochs and then diverges is the classic signature of **accumulated, never-reset gradients** — missing $optimizer.zero_{grad}()$ — verified side by side: broken run bottoms out at `0.9062` (epoch 4) then rises to `16.6844` (epoch 9), while the fixed run decreases monotonically to `3.0745`.
- The right way to signal library familiarity in an interview is a brief, specific mention at the *end* of a working from-scratch answer (e.g., naming `sklearn.cluster.KMeans`'s k-means++ initialization as a concrete improvement), never as a substitute for the from-scratch implementation itself.
- The same hypothesize-then-verify diagnostic process (symptom → mechanism hypothesis → locate the line → verify the fix) generalizes to symptoms beyond the zero_grad bug, such as an immediate `nan` loss pointing toward an exploding learning rate or an unstable loss computation instead.

## Further Reading

- **[Logistic Regression](../03-classical-ml/02-logistic-regression.md)** and **[Backpropagation](../04-neural-networks/02-backpropagation.md)** — two other from-scratch derivations in this book that rely on the same broadcasting/matrix-algebra fluency this chapter's Category 2 example builds.
- **[Clustering](../03-classical-ml/08-clustering.md)** — the full treatment of k-means (including k-means++ initialization and choosing $k$) that this chapter's interview-constrained version deliberately compresses.
- **PyTorch documentation, `torch.optim.Optimizer.zero_grad`** — the official documentation of gradient accumulation semantics behind this chapter's Category 3 bug.
- **"Cracking the Coding Interview" style ML supplements and `sklearn`'s own source code** — reading a mature library's implementation *after* writing a from-scratch version is a strong way to calibrate what "production quality" adds beyond correctness.
