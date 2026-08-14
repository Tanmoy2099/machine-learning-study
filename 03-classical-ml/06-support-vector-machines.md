# Support Vector Machines

## Intuition

Logistic regression draws a line between two classes and asks only that the line get the labels right. Among the infinitely many lines that get the labels right, it has no strong opinion about *which* one. Support vector machines have a very strong opinion, and it is the entire idea of the method: **pick the line that leaves the widest possible empty corridor between the two classes.**

Vladimir Vapnik's own metaphor is a street. The decision boundary is the centre line; the two classes are the buildings on either side. Of all the ways to lay a street between the buildings, lay the **widest** one. A wide street means every training point sits comfortably far from the boundary, so a new point has to be badly displaced before it lands on the wrong side. Narrow streets are fragile; wide streets are robust.

**A concrete miniature.** Six points in the plane, three of each class:

| point | `x₁` | `x₂` | class |
|---|---|---|---|
| A | 2 | 2 | **+1** |
| B | 3 | 3 | **+1** |
| C | 2 | 3 | **+1** |
| D | 0 | 0 | **−1** |
| E | 1 | 0 | **−1** |
| F | 0 | 1 | **−1** |

Sketch these on paper. The positives sit up and to the right, the negatives down and to the left, and any line running north-west to south-east separates them. Now ask the SVM question: which separating line has the most clearance?

Look only at the points nearest the gap. On the positive side the closest point to the negatives is **A = (2,2)** — B and C are further out. On the negative side, **E = (1,0)** and **F = (0,1)** are tied for closest, and D = (0,0) is behind them. Everything else is irrelevant. The widest street runs between A on one kerb and the E–F pair on the other, and the centre line is $x₁ + x₂ = 2.5$.

These three points — **A, E and F** — are the **support vectors**. Delete B, C and D from the dataset and refit: you get the identical model. Move B from (3,3) to (10,10) and the model does not budge. Move A by one step and the model moves with it. This is the property that makes SVMs distinctive: **the solution depends on a handful of boundary cases and ignores the rest of the data entirely.** A logistic regression fit shifts a little when *any* point moves, because every point contributes to its loss. An SVM's fit shifts only when a support vector moves.

**Two more ideas complete the method.** Real data is rarely separable, so the **soft margin** lets points sit inside the street — or even on the wrong side — for a price, controlled by a knob called $\mathbf{C}$. And real boundaries are rarely straight, so the **kernel trick** computes the model *as if* the data had been mapped into a much richer, higher-dimensional space where it is separable, without ever building that space. The kernel trick is one of the most elegant ideas in machine learning, and it is worth the effort to understand properly.

## The Math

### Deriving the Margin

**Step 1: write the boundary.** A hyperplane in $d$ dimensions is the set of points satisfying $\mathbf{w}\cdot \mathbf{x} + b = 0$, where $\mathbf{w}$ is a $d$-vector of weights and $b$ a scalar offset. In 2D this is a line; in 3D a plane. The dot product $\mathbf{w}\cdot \mathbf{x} = w₁x₁ + w₂x₂ + ... + w_d x_d$ is the one from [Linear Algebra](../01-math-foundations/01-linear-algebra.md), and the classifier is $f(\mathbf{x}) = sign(\mathbf{w}\cdot \mathbf{x} + b)$.

**Step 2: $\mathbf{w}$ points perpendicular to the boundary.** Take any two points $x_a$ and $x_b$ on the hyperplane. Both satisfy $\mathbf{w}\cdot \mathbf{x} + b = 0$, so subtracting gives $\mathbf{w}\cdot (x_a - x_b) = 0$. The vector $x_a - x_b$ lies *along* the hyperplane, and its dot product with $\mathbf{w}$ is zero, so **$\mathbf{w}$ is orthogonal to every direction inside the hyperplane** — it is the normal vector. This is why $\mathbf{w}$ is the direction "across the street".

**Step 3: measure distance to the boundary.** The perpendicular distance from any point $\mathbf{x}$ to the hyperplane is $|\mathbf{w}\cdot \mathbf{x} + b| / ||\mathbf{w}||$, where $||\mathbf{w}|| = \\sqrt {\mathbf{w}\cdot \mathbf{w}} $. The numerator says how far $\mathbf{x}$ is from satisfying the equation; dividing by $\|\mathbf{w}\|$ converts that into units of actual Euclidean distance, because $\mathbf{w}/\|\mathbf{w}\|$ is the unit normal.

**Step 4: kill the scale ambiguity.** Here is the subtlety. The hyperplanes $\mathbf{w}\cdot \mathbf{x} + b = 0$ and $2w\cdot \mathbf{x} + 2b = 0$ are *the same set of points*, so `(w, b)` is only defined up to a positive multiple. We use that freedom to fix a convention: **rescale `(w, b)` so that the closest points on each side satisfy $|\mathbf{w}\cdot \mathbf{x} + b| = 1$ exactly.** This is called the **canonical form**, and it is a normalization, not an assumption — it costs nothing.

**Step 5: read off the margin.** Under that convention, the closest point on each side is at distance $|±1| / ||\mathbf{w}|| = 1/||\mathbf{w}||$ from the boundary. The street has two kerbs, one on each side, so the full width is


$$
margin = 2 / \|\mathbf{w}\|
$$


**Step 6: turn it into an optimization.** Maximizing $2/\|\mathbf{w}\|$ means minimizing $\|\mathbf{w}\|$, and minimizing $\|\mathbf{w}\|$ is the same as minimizing $½\|\mathbf{w}\|^2$ (squaring is monotone on non-negative numbers; the `½` and the square make the derivative clean and the problem convex). Every point must stay off the street and on its own side, which the canonical form expresses as $yᵢ(\mathbf{w}\cdot xᵢ + b) \geq  1$ for every `i`, using labels $\mathbf{y} ∈ {-1, +1}$. The **hard-margin SVM** is therefore:


$$
minimize   ½ \|\mathbf{w}\|^2        over \mathbf{w}, b
subject to yᵢ (\mathbf{w} \cdot  xᵢ + b) \geq  1\quad \text{for} \quad every training point i
$$


Note what the constraint says: $yᵢ(\mathbf{w}\cdot xᵢ + b) \geq  1$ is not just "classify correctly" (which would be $> 0$); it is "classify correctly **with at least one unit of confidence**". That extra demand is the whole difference between an SVM and a perceptron. The quantity $yᵢ(\mathbf{w}\cdot xᵢ + b)$ appears constantly and has a name — the **functional margin** of point `i`.

**Worked example on the six points.** Let us solve the miniature from the Intuition by hand.

**Step 1:** From the sketch, the support vectors are A = (2,2) with $\mathbf{y} = +1$, and E = (1,0), F = (0,1) with $\mathbf{y} = -1$. By the symmetry of E and F about the line $x₁ = x₂$, the normal vector must be $\mathbf{w} = (c, c)$ for some $c > 0$.

**Step 2:** Impose the canonical form on the support vectors. Each must have functional margin exactly 1:
- Point A: $+1 \cdot  (2c + 2c + b) = 1$, i.e. $4c + b = 1$.
- Point E: $-1 \cdot  (1c + 0c + b) = 1$, i.e. $c + b = -1$.

**Step 3:** Subtract the second from the first: $3c = 2$, so $c = 2/3 = 0.6667$. Substituting back, $b = -1 - 2/3 = -5/3 = -1.6667$.

**Step 4:** So $\mathbf{w} = (0.6667, 0.6667)$ and $b = -1.6667$. The boundary $(2/3)(x₁ + x₂) = 5/3$ simplifies to $x₁ + x₂ = 2.5$, exactly as claimed.

**Step 5:** Compute $||\mathbf{w}|| = \\sqrt {(2/3} ² + (2/3)²) = (2/3)\\sqrt {2}  = 0.942809$. The margin is $2/0.942809 = 2.121320$, which is $3/\\sqrt {2} $ — sensible, since the two kerbs are $x₁ + x₂ = 1$ and $x₁ + x₂ = 4$, three units apart along a diagonal.

**Step 6:** Verify the constraints for all six points. Compute $f(\mathbf{x}) = (2/3)(x₁ + x₂) - 5/3$ and then $\mathbf{y}\cdot f(\mathbf{x})$:

| point | class | $x₁+x₂$ | $f(\mathbf{x})$ | $\mathbf{y}\cdot f(\mathbf{x})$ | distance to boundary | support vector? |
|---|---|---|---|---|---|---|
| A (2,2) | +1 | 4 | +1.0000 | **1.0000** | 1.0607 | **YES** |
| B (3,3) | +1 | 6 | +2.3333 | 2.3333 | 2.4749 | no |
| C (2,3) | +1 | 5 | +1.6667 | 1.6667 | 1.7678 | no |
| D (0,0) | −1 | 0 | −1.6667 | 1.6667 | 1.7678 | no |
| E (1,0) | −1 | 1 | −1.0000 | **1.0000** | 1.0607 | **YES** |
| F (0,1) | −1 | 1 | −1.0000 | **1.0000** | 1.0607 | **YES** |

Every $\mathbf{y}\cdot f(\mathbf{x}) \geq  1$ ✓, so the solution is feasible. Exactly three points achieve equality, and those are the support vectors. Note that all three sit at distance $1.0607 = 1/||\mathbf{w}||$ from the boundary — half the margin — which is the geometric meaning of the canonical form.

**Step 7:** The objective value is $½||\mathbf{w}||² = ½ \cdot  (8/9) = 4/9 = 0.4444$. Any other separating line has a larger $½\|\mathbf{w}\|^2$, i.e. a narrower street.

### The Dual and Why Only Support Vectors Matter

The problem above has inequality constraints, so it is solved with **Lagrange multipliers**: attach a multiplier $\alpha ᵢ \geq  0$ to each constraint and convert to an equivalent problem in the $\alpha $s alone, called the **dual**. Two named results govern this — the **Karush-Kuhn-Tucker (KKT) conditions** and **strong duality for convex problems**. We will state what they give us and not prove them (see Further Reading).

The dual solution has three properties worth memorizing:

**1. $\mathbf{w}$ is a weighted sum of the training points.** $\mathbf{w} = \sum ᵢ \alpha ᵢ yᵢ xᵢ$. The model is literally built out of the data.

**2. $\alpha ᵢ = 0$ for every non-support-vector.** This is KKT **complementary slackness**: either the constraint is tight ($yᵢf(xᵢ) = 1$, the point is on the kerb) or its multiplier is zero. Points strictly outside the margin contribute *nothing*. **This is the formal statement of "only the boundary cases matter".**

**3. The multipliers balance:** $\sum ᵢ \alpha ᵢ yᵢ = 0$. Positive and negative support vectors carry equal total weight.

**Worked example, continued.** For our six points the solver returns $\alpha _A = 4/9 = 0.4444$, $\alpha _E = \alpha _F = 2/9 = 0.2222$, and $\alpha _B = \alpha _C = \alpha _D = 0$. Check the three properties:

- **Property 1:** $\mathbf{w} = (4/9)(2,2) - (2/9)(1,0) - (2/9)(0,1) = (8/9 - 2/9, 8/9 - 2/9) = (6/9, 6/9) = (2/3, 2/3)$ ✓ — exactly the $\mathbf{w}$ derived geometrically.
- **Property 2:** B, C and D have $\alpha  = 0$, so deleting them changes nothing ✓.
- **Property 3:** $\sum \alpha ᵢyᵢ = 0.4444 - 0.2222 - 0.2222 = 0$ ✓. The single positive support vector carries as much weight as the two negative ones combined, which is why the boundary sits where it does.

The dual has one more consequence, and it is the one that makes kernels possible: **the dual objective and the prediction rule involve the training points only through dot products $xᵢ \cdot  xⱼ$.** Prediction becomes $f(\mathbf{x}) = \sum ᵢ \alpha ᵢ yᵢ (xᵢ \cdot  \mathbf{x}) + b$. Nothing in the algorithm ever needs a coordinate — only pairwise similarities. Hold that thought.

### Hinge Loss and the Soft Margin

Real data overlaps, and when it does the hard-margin problem has **no feasible solution at all** — there is no `(w, b)` satisfying every constraint, and the optimizer simply fails. The fix is to allow violations at a price.

**Step 1: introduce slack.** Give each point a slack variable $\xi ᵢ \geq  0$ and relax its constraint to $yᵢ(\mathbf{w}\cdot xᵢ + b) \geq  1 - \xi ᵢ$. Now a point may sit inside the street ($0 < \xi ᵢ \leq  1$) or on the wrong side entirely ($\xi ᵢ > 1$).

**Step 2: charge for slack.** Add the total slack to the objective, scaled by a constant $\mathbf{C} > 0$:


$$
minimize   ½ \|\mathbf{w}\|^2  +  \mathbf{C} \cdot  \sum ᵢ \xi ᵢ
subject to yᵢ (\mathbf{w} \cdot  xᵢ + b) \geq  1 - \xi ᵢ   and   \xi ᵢ \geq  0
$$


**Step 3: eliminate the slack variables.** At the optimum each `ξᵢ` is as small as its constraints allow. Rearranging gives $\xi ᵢ \geq  1 - yᵢ(\mathbf{w}\cdot xᵢ + b)$ and $\xi ᵢ \geq  0$, so the smallest legal value is


$$
\xi ᵢ = max(0, 1 - yᵢ (\mathbf{w} \cdot  xᵢ + b))
$$


**Step 4: recognize the loss.** That expression is the **hinge loss**. Substituting it back turns the constrained problem into an unconstrained one that can be attacked with plain gradient descent:


$$
J(\mathbf{w}, b) = ½ \|\mathbf{w}\|^2  +  \mathbf{C} \cdot  \sum ᵢ max(0, 1 - yᵢ f(xᵢ))
$$


which is exactly the "regularizer + loss" shape of [Logistic Regression](02-logistic-regression.md) with L2 penalty — the *only* difference is the loss function. Logistic regression uses $\log (1 + e^{-\mathbf{y} f})$, which is positive everywhere and so keeps nudging even points it already classifies confidently; hinge loss is **exactly zero** once $\mathbf{y} f(\mathbf{x}) \geq  1$ and so stops caring. That flat region is the mathematical source of sparsity in the support vectors.

**Reading the hinge, region by region.**

| condition | meaning | hinge value |
|---|---|---|
| $\mathbf{y} f(\mathbf{x}) \geq  1$ | correct, at or beyond the kerb | **0** |
| $0 < \mathbf{y} f(\mathbf{x}) < 1$ | correct, but inside the street | between 0 and 1 |
| $\mathbf{y} f(\mathbf{x}) = 0$ | exactly on the boundary | 1 |
| $\mathbf{y} f(\mathbf{x}) < 0$ | **misclassified** | greater than 1, growing linearly |

**Worked example: hinge loss on seven points.** Keep $\mathbf{w} = (2/3, 2/3)$ and $b = -5/3$ from before, so $f(\mathbf{x}) = (2/3)(x₁ + x₂) - 5/3$, and evaluate the hinge for the six original points plus a new one.

**Step 1:** Point A (2,2), $\mathbf{y} = +1$. $f = (2/3)(4) - 5/3 = 8/3 - 5/3 = 1$. Then $\mathbf{y} f = 1$, so $hinge = max(0, 1 - 1) = 0$. On the kerb, free.

**Step 2:** Point B (3,3), $\mathbf{y} = +1$. $f = (2/3)(6) - 5/3 = 4 - 5/3 = 7/3 = 2.3333$. $\mathbf{y} f = 2.3333$, $hinge = max(0, 1 - 2.3333) = max(0, -1.3333) = 0$. Beyond the kerb, still free — and note that pushing B further out earns **nothing**. Confidence past the margin is not rewarded.

**Step 3:** Point D (0,0), $\mathbf{y} = -1$. $f = 0 - 5/3 = -1.6667$. $\mathbf{y} f = (-1)(-1.6667) = 1.6667$, $hinge = 0$. Correct with room to spare.

**Step 4:** A new point G = (1.5, 1.5) labelled $+1$. $f = (2/3)(3) - 5/3 = 2 - 5/3 = 1/3 = 0.3333$. $\mathbf{y} f = 0.3333$, which is positive (correct side) but below 1, so $hinge = 1 - 0.3333 = 0.6667$. **A margin violator: classified correctly, but standing in the street, and it pays.**

**Step 5:** A new point H = (1, 1) labelled $+1$. $f = (2/3)(2) - 5/3 = 4/3 - 5/3 = -1/3 = -0.3333$. $\mathbf{y} f = -0.3333$, negative, so H is **misclassified**. $hinge = 1 - (-0.3333) = 1.3333$ — above 1, as the table predicts.

**Step 6:** Total hinge over `{A, B, C, D, E, F, G, H}` is $0 + 0 + 0 + 0 + 0 + 0 + 0.6667 + 1.3333 = 2.0000$, so the objective at $\mathbf{C} = 1$ is $\mathbf{J} = 0.4444 + 1(2.0000) = 2.4444$. Whether that is the *best* achievable $J$ depends on $\mathbf{C}$, which is the next question.

### The $\mathbf{C}$ Parameter

$\mathbf{C}$ is the exchange rate between margin width and training errors, and it is the single most important hyperparameter of an SVM.

- **Small $\mathbf{C}$** — slack is cheap. The optimizer buys a wide margin and pays for the violations. Many support vectors, a smooth simple boundary, **high bias, low variance.** $\mathbf{C} \rightarrow  0$ degenerates to $\mathbf{w} \rightarrow  0$: an infinitely wide margin that classifies nothing.
- **Large $\mathbf{C}$** — slack is expensive. The optimizer contorts the boundary to eliminate violations. Few support vectors, a wiggly boundary, **low bias, high variance.** $\mathbf{C} \rightarrow  ∞$ recovers the hard-margin SVM, which fails outright if the data is not separable.

This is the [bias-variance tradeoff](../02-ml-foundations/03-bias-variance-overfitting.md) with an unusual sign convention worth committing to memory: **$\mathbf{C}$ is an *inverse* regularization strength.** Large $\mathbf{C}$ means *less* regularization. It behaves like $1/\lambda $ in ridge regression, and interview candidates get this backwards constantly.

**Worked example: computing the crossover $\mathbf{C}$ by hand.** Take the six points and add one **outlier**: I = (1.4, 0.6) labelled $+1$, which sits deep in negative territory. Two candidate hyperplanes:

**Candidate 1 — "ignore the outlier".** Keep $\mathbf{w} = (2/3, 2/3)$, $b = -5/3$.

**Step 1:** All six original points still have hinge 0. For the outlier, $x₁ + x₂ = 2.0$, so $f = (2/3)(2) - 5/3 = 4/3 - 5/3 = -1/3$. With $\mathbf{y} = +1$, $\mathbf{y} f = -0.3333$, so $hinge = 1.3333$. The outlier is misclassified.

**Step 2:** $½||\mathbf{w}||² = 4/9 = 0.4444$. So $J₁ = 0.4444 + \mathbf{C}(1.3333)$.

**Candidate 2 — "accommodate the outlier".** Squeeze the boundary down to $x₁ + x₂ = 1.5$ by taking $\mathbf{w} = (2, 2)$, $b = -3$.

**Step 3:** Check the functional margins. $f(1,0) = 2 - 3 = -1$ so $\mathbf{y} f = 1$ ✓ (on the kerb). $f(0,1) = -1$, $\mathbf{y} f = 1$ ✓. $f(1.4, 0.6) = 2(2.0) - 3 = +1$, $\mathbf{y} f = 1$ ✓ (on the other kerb). $f(2,2) = 8 - 3 = 5$, $\mathbf{y} f = 5$ ✓. $f(0,0) = -3$, $\mathbf{y} f = 3$ ✓. **Every point satisfies the constraint, so the total hinge is exactly 0.**

**Step 4:** $||\mathbf{w}|| = 2\\sqrt {2}  = 2.8284$, so the margin is $2/2.8284 = 0.7071$ — barely a third of Candidate 1's 2.1213. And $½||\mathbf{w}||² = ½(8) = 4.0$. So $J₂ = 4.0 + \mathbf{C}(0) = 4.0$, independent of $\mathbf{C}$.

**Step 5:** Find where the two are equal: $0.4444 + 1.3333C = 4.0$ gives $\mathbf{C} = 3.5556/1.3333 = 8/3 = 2.6667$.

**Step 6:** Read the answer. For $\mathbf{C} < 8/3$ the wide margin wins and the SVM **deliberately misclassifies the outlier**. For $\mathbf{C} > 8/3$ the narrow margin wins and the SVM **contorts itself to get every point right**. Sanity check the endpoints: at $\mathbf{C} = 1$, $J₁ = 1.7778$ versus $J₂ = 4.0000$ — wide wins. At $\mathbf{C} = 10$, $J₁ = 13.7778$ versus $J₂ = 4.0000$ — narrow wins. ✓

A real solver is not restricted to two candidates and interpolates smoothly between them. Fitting $sklearn.svm.SVC(kernel="linear")$ on these seven points confirms the picture:

| $\mathbf{C}$ | $\mathbf{w}$ | $b$ | margin $2/‖\mathbf{w}‖$ | total hinge | $½‖\mathbf{w}‖^2$ | objective $J$ | # SV |
|---|---|---|---|---|---|---|---|
| 0.01 | (0.0440, 0.0460) | 0.7520 | **31.4192** | 5.5948 | 0.0020 | 0.0580 | 6 |
| 0.1 | (0.4000, 0.4000) | −1.0000 | 3.5355 | 2.4000 | 0.1600 | 0.4000 | 6 |
| 1 | (0.6670, 0.6660) | −1.6663 | 2.1219 | 1.3339 | 0.4444 | 1.7783 | 4 |
| 2 | (1.0000, 1.0000) | −2.0000 | 1.4142 | 1.0000 | 1.0000 | 3.0000 | 3 |
| 3 | (1.5000, 1.5000) | −2.5000 | 0.9428 | 0.5000 | 2.2500 | 3.7500 | 3 |
| 10 | (2.0004, 2.0004) | −3.0005 | **0.7070** | 0.0000 | 4.0016 | 4.0016 | 3 |
| 1000 | (2.0004, 2.0004) | −3.0005 | 0.7070 | 0.0000 | 4.0016 | 4.0016 | 3 |

At $\mathbf{C} = 0.01$ the margin is a preposterous 31.4 units wide and half the points are misclassified. At $\mathbf{C} = 1$ the solver reproduces the hand-derived wide solution exactly ($\mathbf{w} = (0.667, 0.666)$, $b = -1.666$). By $\mathbf{C} = 10$ it has locked onto the narrow solution $\mathbf{w} = (2,2)$, $b = -3$ with zero hinge, and further increases change nothing because there is nothing left to buy. **Note also the support-vector count: 6 at $\mathbf{C} = 0.01$, 3 at $\mathbf{C} = 10$.** Low $\mathbf{C}$ widens the street, which sweeps more points into it, and every point inside the street is a support vector.

### The Kernel Trick

Some datasets have no linear boundary in any coordinate system you would think to write down. The canonical example is **XOR**: four points, `(1,1)` and $(-1,-1)$ positive, $(1,-1)$ and $(-1,1)$ negative. Try to separate them with a straight line and you will fail, because you always fail — the classes alternate around the origin.

**Step 1: the fix in principle.** Map each point into a higher-dimensional space with a function $\phi (\mathbf{x})$, and look for a linear boundary *there*. A hyperplane in the big space corresponds to a curved boundary back in the original one. For XOR, add a single coordinate `x₁x₂`: it equals $+1$ for both positives and $-1$ for both negatives, and now a plane at $x₁x₂ = 0$ separates them trivially.

**Step 2: the problem with doing that literally.** Useful maps blow up fast. The degree-2 polynomial map on $d$ features produces $O(d^2)$ features; degree 3 produces $O(d^3)$. On 1,000 features, a degree-3 map is roughly 167 million dimensions. Computing $\phi (\mathbf{x})$ explicitly for every point is hopeless, and storing $\mathbf{w}$ in that space is worse.

**Step 3: the trick.** Recall the dual: the algorithm touches the data **only through dot products**. So in the mapped space it needs only $\phi (xᵢ) \cdot  \phi (xⱼ)$. If there is a cheap function $\mathbf{K}$ with


$$
\mathbf{K}(a, b) = \phi (a) \cdot  \phi (b)
$$


then we can compute every quantity the algorithm needs **without ever evaluating $\phi$**. $\mathbf{K}$ is called a **kernel**, and this substitution is the kernel trick. The prediction rule becomes


$$
f(\mathbf{x}) = \sum ᵢ \alpha ᵢ yᵢ \mathbf{K}(xᵢ, \mathbf{x}) + b
$$


summed only over the support vectors, since every other $\alpha ᵢ$ is zero.

**Step 4: which functions are valid kernels?** Exactly those whose kernel matrix $Kᵢⱼ = \mathbf{K}(xᵢ, xⱼ)$ is symmetric positive semi-definite for every finite set of inputs. That criterion is **Mercer's condition**, and it guarantees a corresponding feature map $\phi$ exists. We take it on faith (see Further Reading); in practice you use one of the standard kernels, which are all known to satisfy it.

**Worked example: the polynomial kernel, both ways.** Take $\mathbf{K}(a, b) = (a\cdot b + 1)²$ on 2-D inputs, with $a = (1, 2)$ and $b = (3, 1)$.

**Step 1 — the cheap route.** $a\cdot b = (1)(3) + (2)(1) = 3 + 2 = 5$. Then $\mathbf{K}(a,b) = (5 + 1)² = 6² = 36$. That is **two multiplications and one squaring, entirely in 2-D.**

**Step 2 — the expensive route, to see what it corresponds to.** Expanding $(a₁b₁ + a₂b₂ + 1)²$ and matching terms shows the implied feature map is 6-dimensional:


$$
\phi (\mathbf{x}) = ( 1,  \\sqrt {2} \cdot x₁,  \\sqrt {2} \cdot x₂,  x₁^2,  x₂^2,  \\sqrt {2} \cdot x₁x₂ )
$$


**Step 3 — map both points.**
- $\phi (a) = (1, \\sqrt {2} \cdot 1, \\sqrt {2} \cdot 2, 1², 2², \\sqrt {2} \cdot 1\cdot 2) = (1, 1.4142, 2.8284, 1, 4, 2.8284)$
- $\phi (b) = (1, \\sqrt {2} \cdot 3, \\sqrt {2} \cdot 1, 3², 1², \\sqrt {2} \cdot 3\cdot 1) = (1, 4.2426, 1.4142, 9, 1, 4.2426)$

**Step 4 — take the 6-D dot product, term by term.**

| coordinate | $\phi (a)ᵢ$ | $\phi (b)ᵢ$ | product |
|---|---|---|---|
| `1` | 1.0000 | 1.0000 | 1 |
| $\\sqrt {2}  x₁$ | 1.4142 | 4.2426 | 6 |
| $\\sqrt {2}  x₂$ | 2.8284 | 1.4142 | 4 |
| $x₁^2$ | 1.0000 | 9.0000 | 9 |
| $x₂^2$ | 4.0000 | 1.0000 | 4 |
| $\\sqrt {2}  x₁x₂$ | 2.8284 | 4.2426 | 12 |
| | | **sum** | **36** |

**Step 5 — compare.** Both routes give **36**. The kernel got there with three arithmetic operations in 2-D; the explicit map needed six multiplications in 6-D plus the cost of constructing $\phi$. On 1,000 features at degree 3 the same identity saves a factor of roughly 100,000. **That is the trick: the same answer, at the cost of the original dimension.**

**Worked example: XOR solved by that kernel.** Apply the map above to the four XOR points and look only at the last coordinate, $\\sqrt {2}  x₁x₂$:

| point | class | `x₁x₂` | $\\sqrt {2}  x₁x₂$ |
|---|---|---|---|
| (1, 1) | **+1** | +1 | **+1.4142** |
| (−1, −1) | **+1** | +1 | **+1.4142** |
| (1, −1) | **−1** | −1 | **−1.4142** |
| (−1, 1) | **−1** | −1 | **−1.4142** |

In that one coordinate the classes are perfectly separated by the threshold 0. Setting $\mathbf{w}$ to have a single non-zero entry $1/\\sqrt {2} $ in that slot and $b = 0$ gives every point a functional margin of exactly $(1/\\sqrt {2} )(1.4142) = 1$, so $||\mathbf{w}|| = 1/\\sqrt {2}  = 0.7071$ and the margin in feature space is $2/0.7071 = 2.8284$. A perfectly comfortable linear separation — in a space we never built. Back in the original plane, that hyperplane is the curve $x₁x₂ = 0$, i.e. the two coordinate axes: a genuinely non-linear boundary.

### The Standard Kernels

| kernel | formula | hyperparameters | shape of the boundary |
|---|---|---|---|
| **linear** | $\mathbf{K}(a,b) = a\cdot b$ | — | a hyperplane |
| **polynomial** | $\mathbf{K}(a,b) = (\gamma  a\cdot b + r)^d$ | $d$, $\gamma$, $r$ (`coef0`) | polynomial surfaces of degree $d$ |
| **RBF / Gaussian** | $\mathbf{K}(a,b) = \exp (-\gamma  ||a - b||²)$ | $\gamma$ | arbitrarily flexible, locally smooth |
| **sigmoid** | $\mathbf{K}(a,b) = \tanh (\gamma  a\cdot b + r)$ | $\gamma$, $r$ | rarely useful; not always PSD |

The **RBF kernel** is the default and deserves its own reading. It is a *similarity* measure: it equals 1 when $a = b$ and decays toward 0 as the points separate. With $\gamma  = 0.5$, two points at squared distance 5 have $\mathbf{K} = e^{-2.5} = 0.0821$, and at squared distance 25, $\mathbf{K} = e^{-12.5} = 0.0000037$ — effectively invisible to each other. So $f(\mathbf{x}) = \sum  \alpha ᵢ yᵢ \mathbf{K}(xᵢ, \mathbf{x}) + b$ is a vote among the support vectors, weighted by how close each is to $\mathbf{x}$. **This makes an RBF-SVM a close cousin of [k-nearest neighbours](03-k-nearest-neighbors.md)** — a distance-weighted vote — except that the "neighbours" are a learned, sparse subset and the weights are optimized rather than uniform.

$\gamma$ controls the reach of each support vector:

- **Small $\gamma$** — every point influences everything, the boundary is nearly linear, **high bias**.
- **Large $\gamma$** — influence decays within a tiny radius, each support vector carves out its own island around itself, and the model memorizes the training set. **High variance, and the classic SVM overfitting failure.**

The RBF map is *infinite-dimensional* (its Taylor expansion never terminates), which is the most striking demonstration of the trick: $\mathbf{w}$ cannot be written down at all, yet $f(\mathbf{x})$ is computed in a few dozen distance evaluations. $\mathbf{C}$ and $\gamma$ interact strongly and must always be tuned **jointly**, on a log grid, by cross-validation.

## Where This Is Used in Machine Learning

**Text classification before deep learning — and still, at small scale.** Linear SVMs on TF-IDF vectors were the state of the art for spam filtering, sentiment analysis and topic classification for roughly fifteen years, and they remain an excellent choice when you have a few thousand labelled documents. Text is high-dimensional and sparse, which is precisely the regime where a *linear* SVM shines: with 50,000 features and 2,000 examples the data is almost certainly separable, margin maximization is the right inductive bias, and `LinearSVC` fits in milliseconds. Reach for a transformer when you have the data and the budget; reach for an SVM when you have 500 emails and an afternoon.

**Bioinformatics and small-`n`, large-$d$ problems.** Gene-expression classification is the textbook case: 20,000 genes, 100 patients. Most models drown; SVMs handle it because the complexity of the solution is governed by the margin rather than by the dimension. The related field of **string kernels** and **graph kernels** lets an SVM operate directly on protein sequences or molecular graphs — objects with no natural vector representation at all — by defining a similarity function and never leaving kernel space. This is the kernel trick doing something no other classical model can.

**Image classification before convolutional networks.** The winning pipeline of the late 2000s was hand-designed features (SIFT, HOG) followed by an RBF-SVM. **HOG + linear SVM** was the standard pedestrian detector and still ships in OpenCV. Deep learning replaced the feature-engineering half of that pipeline; the classifier half was never the bottleneck.

**One-class SVM for anomaly detection.** A variant learns a boundary around the *normal* data with no negative examples at all, and flags anything outside it. `sklearn.svm.OneClassSVM` is a standard baseline for novelty detection, though isolation forests now often beat it.

**Support vector regression (SVR).** The same machinery with an **ε-insensitive loss** — zero error inside a tube of width $\epsilon $ around the prediction, linear penalty outside. It inherits the sparsity (only points outside the tube are support vectors) and the kernels, and it is genuinely useful for small, smooth, non-linear regression problems.

**Where SVMs are the wrong choice.** Training is roughly $O(n^2)$ to $O(n^3)$ in the number of examples for kernel SVMs, so beyond about 100,000 rows they become impractical — this is the single biggest reason they lost ground. They produce no calibrated probabilities natively ($probability=True$ runs an expensive internal cross-validated Platt scaling, and its output can even disagree with `predict`). They require careful feature scaling. They are multi-class only by one-vs-one or one-vs-rest wrappers. And on large tabular datasets, [gradient-boosted trees](05-ensemble-methods.md) beat them on accuracy while training far faster and needing no scaling. On tabular data of any size, try trees first.

**The idea outlived the model, though.** Hinge loss and margin maximization are alive and well: multi-class hinge loss was the default in early deep-learning courses, "large-margin" losses (ArcFace, CosFace) dominate face recognition, and the phrase "maximize the margin" is still the cleanest one-line explanation of why a classifier generalizes.

## Diagrams

**Diagram 1: the maximum-margin hyperplane and its support vectors.** The six-point example, with the numbers derived by hand above.

```mermaid
flowchart TD
    D["THE DATA (6 points, 2 features)<br/>POSITIVE: A(2,2)  B(3,3)  C(2,3)<br/>NEGATIVE: D(0,0)  E(1,0)  F(0,1)<br/>Infinitely many lines separate these.<br/>Which one should we pick?"]
    D --> Q["SVM'S ANSWER: the one with the<br/>WIDEST EMPTY CORRIDOR ('street')<br/>between the two classes."]
    Q --> GEO["THE GEOMETRY<br/>boundary:      w.x + b = 0<br/>positive kerb: w.x + b = +1<br/>negative kerb: w.x + b = -1<br/>distance from a kerb to the centre = 1/||w||<br/>so total street width = 2/||w||<br/>MAXIMIZE 2/||w||  &lt;=&gt;  MINIMIZE 0.5||w||^2"]
    GEO --> SOL["THE SOLUTION, BY HAND<br/>w = (2/3, 2/3),  b = -5/3<br/>boundary:      x1 + x2 = 2.5<br/>positive kerb: x1 + x2 = 4<br/>negative kerb: x1 + x2 = 1<br/>||w|| = 0.942809<br/>MARGIN = 2/0.942809 = 2.121320"]
    SOL --> SV["SUPPORT VECTORS: y*f(x) = 1 exactly<br/>A(2,2) +1  f=+1.0000  dist 1.0607  ON THE KERB<br/>E(1,0) -1  f=-1.0000  dist 1.0607  ON THE KERB<br/>F(0,1) -1  f=-1.0000  dist 1.0607  ON THE KERB<br/>dual multipliers: aA=4/9, aE=aF=2/9<br/>check sum(a*y) = 4/9 - 2/9 - 2/9 = 0"]
    SOL --> NSV["NOT SUPPORT VECTORS: y*f(x) &gt; 1<br/>B(3,3)  y*f = 2.3333  dist 2.4749<br/>C(2,3)  y*f = 1.6667  dist 1.7678<br/>D(0,0)  y*f = 1.6667  dist 1.7678<br/>dual multipliers all EXACTLY ZERO"]
    NSV --> DEL["CONSEQUENCE: DELETE B, C and D<br/>and refit -- you get the IDENTICAL model.<br/>Move B from (3,3) to (10,10) -- nothing changes.<br/>Move A by one step -- the model moves with it.<br/>The fit depends on BOUNDARY CASES ONLY.<br/>(Contrast logistic regression, where every<br/>point contributes to the loss forever.)"]
    SV --> DEL
```

**Diagram 2: the kernel trick — linearly inseparable becomes separable.** The XOR problem and the degree-2 polynomial kernel.

```mermaid
flowchart TD
    XOR["BEFORE: the XOR problem in 2-D<br/>POSITIVE: (1,1) and (-1,-1)<br/>NEGATIVE: (1,-1) and (-1,1)<br/>The classes ALTERNATE around the origin.<br/>NO straight line separates them. None.<br/>A linear SVM scores 50% -- pure chance."]
    XOR --> IDEA["THE IDEA: map to a richer space where a<br/>LINEAR boundary exists, then a hyperplane<br/>THERE is a curved boundary HERE."]
    IDEA --> MAP["THE EXPLICIT MAP for K(a,b) = (a.b + 1)^2<br/>phi(x) = (1, sqrt2 x1, sqrt2 x2,<br/>          x1^2, x2^2, sqrt2 x1x2)<br/>2 dimensions become 6."]
    MAP --> AFTER["AFTER: look at the LAST coordinate alone<br/>(1,1)   -&gt; sqrt2 x1x2 = +1.4142   POSITIVE<br/>(-1,-1) -&gt; sqrt2 x1x2 = +1.4142   POSITIVE<br/>(1,-1)  -&gt; sqrt2 x1x2 = -1.4142   NEGATIVE<br/>(-1,1)  -&gt; sqrt2 x1x2 = -1.4142   NEGATIVE<br/>SEPARABLE by the threshold 0.<br/>||w|| = 1/sqrt2, margin = 2.8284<br/>Back in 2-D this curve is x1*x2 = 0."]
    IDEA --> COST["BUT BUILDING phi IS HOPELESS AT SCALE<br/>degree 2 on d features -&gt; O(d^2) dims<br/>degree 3 on 1000 features -&gt; ~167,000,000 dims<br/>You cannot store phi(x), let alone w."]
    COST --> TRICK["THE TRICK: the DUAL touches the data<br/>ONLY through dot products x_i . x_j.<br/>So replace every dot product with<br/>K(a,b) = phi(a) . phi(b)<br/>and NEVER EVALUATE phi AT ALL.<br/>f(x) = sum_i a_i y_i K(x_i, x) + b"]
    TRICK --> NUM["VERIFIED NUMERICALLY, a=(1,2) b=(3,1)<br/>EXPENSIVE: phi(a).phi(b) in 6-D<br/>  1 + 6 + 4 + 9 + 4 + 12 = 36<br/>CHEAP: a.b = 5, then (5+1)^2 = 36<br/>SAME ANSWER, 2-D arithmetic.<br/>Valid kernels = those with a PSD kernel<br/>matrix (Mercer's condition)."]
    NUM --> KER["THE STANDARD KERNELS<br/>linear      a.b<br/>polynomial  (gamma a.b + r)^d<br/>RBF         exp(-gamma ||a-b||^2)   &lt;- the default<br/>RBF's feature space is INFINITE-dimensional,<br/>so w cannot be written down at all --<br/>yet f(x) costs a few dozen distances.<br/>MEASURED on noisy moons: linear 0.8500,<br/>poly d=3 0.8667, RBF 0.8833."]
```

**Diagram 3: the $\mathbf{C}$ parameter and its effect on the margin.** The seven-point outlier example, with the crossover computed exactly.

```mermaid
flowchart TD
    P["THE SETUP: the six separable points<br/>PLUS one outlier I = (1.4, 0.6) labelled +1,<br/>sitting deep inside negative territory.<br/>Hard margin is now a BAD idea."]
    P --> OBJ["THE SOFT-MARGIN OBJECTIVE<br/>J = 0.5||w||^2 + C * sum_i xi_i<br/>where xi_i = max(0, 1 - y_i f(x_i))<br/>          = the HINGE LOSS.<br/>C is the exchange rate between<br/>MARGIN WIDTH and TRAINING ERRORS."]
    OBJ --> C1["CANDIDATE 1: IGNORE THE OUTLIER<br/>w = (2/3, 2/3), b = -5/3<br/>boundary x1 + x2 = 2.5<br/>margin 2.1213 (WIDE)<br/>outlier: y*f = -0.3333 -&gt; MISCLASSIFIED<br/>hinge total = 1.3333<br/>J1 = 0.4444 + 1.3333 C"]
    OBJ --> C2["CANDIDATE 2: ACCOMMODATE IT<br/>w = (2, 2), b = -3<br/>boundary x1 + x2 = 1.5<br/>margin 0.7071 (NARROW)<br/>every point has y*f &gt;= 1<br/>hinge total = 0<br/>J2 = 4.0 + 0 = 4.0, whatever C is"]
    C1 --> X["CROSSOVER: set J1 = J2<br/>0.4444 + 1.3333 C = 4.0<br/>C = 3.5556 / 1.3333 = 8/3 = 2.6667<br/>C = 1  -&gt; J1 = 1.7778 &lt; J2 = 4.0  WIDE WINS<br/>C = 10 -&gt; J1 = 13.7778 &gt; J2 = 4.0  NARROW WINS"]
    C2 --> X
    X --> LOW["SMALL C: slack is CHEAP<br/>margin 31.42 at C = 0.01<br/>6 of 7 points are support vectors<br/>3 training errors, smooth boundary<br/>HIGH BIAS, LOW VARIANCE<br/>C -&gt; 0 gives w -&gt; 0: infinite margin,<br/>classifies nothing."]
    X --> HIGH["LARGE C: slack is EXPENSIVE<br/>margin 0.7070 at C = 10, and frozen after<br/>3 support vectors, 0 training errors<br/>contorted boundary<br/>LOW BIAS, HIGH VARIANCE<br/>C -&gt; infinity recovers the HARD margin,<br/>which FAILS OUTRIGHT if inseparable."]
    LOW --> MEAS["MEASURED SWEEP (linear SVC, 7 points)<br/>C=0.01  margin 31.4192  hinge 5.5948  6 SV<br/>C=0.1   margin  3.5355  hinge 2.4000  6 SV<br/>C=1     margin  2.1219  hinge 1.3339  4 SV<br/>C=2     margin  1.4142  hinge 1.0000  3 SV<br/>C=10    margin  0.7070  hinge 0.0000  3 SV<br/>Fewer support vectors as C rises, because<br/>a narrower street contains fewer points."]
    HIGH --> MEAS
    MEAS --> WARN["THE TRAP TO REMEMBER<br/>C is an INVERSE regularization strength.<br/>Large C = LESS regularization.<br/>It behaves like 1/lambda in ridge.<br/>With an RBF kernel, C and gamma interact<br/>and MUST be tuned jointly on a log grid.<br/>MEASURED on noisy moons, RBF:<br/>C=1 g=100 -&gt; train 0.9861, test 0.8000."]
```

## From-Scratch Implementation

A soft-margin linear SVM trained by **subgradient descent** on $\mathbf{J}(\mathbf{w},b) = ½||\mathbf{w}||² + \mathbf{C}\cdot \sum  max(0, 1 - yᵢf(xᵢ))$. Hinge loss has a kink at $\mathbf{y} f = 1$ where the derivative does not exist, so we take a *subgradient*: the term contributes $-\mathbf{C} yᵢ xᵢ$ when the point is violating and nothing when it is not. A decaying step size is what turns an oscillating subgradient method into a converging one — the same lesson as in [Optimization Basics](../01-math-foundations/04-optimization-basics.md).

```python
import numpy as np

# A linear SVM trained by SUBGRADIENT DESCENT on the soft-margin objective
#     J(w, b) = 0.5 * ||w||^2 + C * sum_i max(0, 1 - y_i (w . x_i + b))
# NumPy only -- no ML libraries.


class LinearSVM:
    """Soft-margin linear SVM, minimized by subgradient descent on hinge loss."""

    def __init__(self, C=1.0, lr=0.005, n_epochs=20000, decay=0.01):
        self.C, self.lr, self.n_epochs, self.decay = C, lr, n_epochs, decay

    def objective(self, X, y):
        """Return (J, per-point hinge losses)."""
        hinge = np.maximum(0.0, 1.0 - y * (X @ self.w + self.b))
        return 0.5 * self.w @ self.w + self.C * hinge.sum(), hinge

    def fit(self, X, y, trace=()):
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        for t in range(self.n_epochs):
            # Hinge is non-differentiable at the kink, so we take a SUBgradient.
            # A decaying step size is what makes subgradient descent converge
            # rather than oscillate around the optimum forever.
            eta = self.lr / (1.0 + self.decay * t)
            violating = y * (X @ self.w + self.b) < 1.0   # non-zero hinge loss
            # d/dw [0.5||w||^2] = w  ; d/dw [C * (1 - y(w.x+b))] = -C*y*x
            grad_w = self.w - self.C * (y[violating] @ X[violating])
            grad_b = -self.C * y[violating].sum()
            self.w -= eta * grad_w
            self.b -= eta * grad_b
            if t + 1 in trace:
                J, hinge = self.objective(X, y)
                print(f"  epoch {t + 1:6d}: J = {J:8.4f}   "
                      f"w = [{self.w[0]:6.4f} {self.w[1]:6.4f}]   b = {self.b:8.4f}   "
                      f"hinge sum = {hinge.sum():7.4f}   "
                      f"margin = {self.margin_width():.4f}")
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1.0, -1.0)

    def margin_width(self):
        return 2.0 / np.linalg.norm(self.w)

    def support_vectors(self, X, y, tol=1e-2):
        """Points on or inside the margin: y*f(x) <= 1. Only these matter."""
        return np.where(y * self.decision_function(X) <= 1.0 + tol)[0]


# ----- 1. reproduce the six-point example worked by hand ---------------------
X = np.array([[2., 2.], [3., 3.], [2., 3.], [0., 0.], [1., 0.], [0., 1.]])
y = np.array([1., 1., 1., -1., -1., -1.])

print("six hand-worked points, C = 10 (data is separable, so this is hard margin):")
svm = LinearSVM(C=10.0).fit(X, y, trace=(1, 10, 100, 1000, 20000))

print(f"\n  learned  w = [{svm.w[0]:.4f} {svm.w[1]:.4f}]  b = {svm.b:.4f}  "
      f"margin = {svm.margin_width():.4f}")
print(f"  by hand  w = [{2/3:.4f} {2/3:.4f}]  b = {-5/3:.4f}  "
      f"margin = {2/np.linalg.norm([2/3, 2/3]):.4f}")

print("\n  point       y     f(x)    y*f(x)    hinge   support vector?")
for xi, yi in zip(X, y):
    f = float(svm.decision_function(xi[None])[0])
    print(f"  ({xi[0]:.0f}, {xi[1]:.0f})     {yi:+.0f}  {f:+8.4f}  {yi*f:8.4f}  "
          f"{max(0.0, 1 - yi*f):7.4f}   {'YES' if yi*f <= 1.01 else 'no'}")

# ----- 2. one outlier, and the effect of C -----------------------------------
Xo = np.vstack([X, [1.4, 0.6]])
yo = np.append(y, 1.0)
print("\nsame six points PLUS an outlier at (1.4, 0.6) labelled +1:")
print(f"{'C':>8} {'w1':>8} {'w2':>8} {'b':>9} {'margin':>8} {'hinge':>8}"
      f" {'0.5|w|^2':>9} {'J':>9} {'#SV':>5} {'train err':>10}")
for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
    m = LinearSVM(C=C, lr=0.002, n_epochs=40000, decay=0.005).fit(Xo, yo)
    J, hinge = m.objective(Xo, yo)
    print(f"{C:8.2f} {m.w[0]:8.4f} {m.w[1]:8.4f} {m.b:9.4f} "
          f"{m.margin_width():8.4f} {hinge.sum():8.4f} {0.5*m.w@m.w:9.4f} {J:9.4f} "
          f"{len(m.support_vectors(Xo, yo)):5d} {int(np.sum(m.predict(Xo) != yo)):10d}")

# ----- 3. a realistic noisy problem, train vs test ---------------------------
rng = np.random.default_rng(0)
n = 400
Xb = np.vstack([rng.normal([2.0, 2.0], 1.3, size=(n // 2, 2)),
                rng.normal([-1.0, -1.0], 1.3, size=(n // 2, 2))])
yb = np.append(np.ones(n // 2), -np.ones(n // 2))
perm = rng.permutation(n)
Xb, yb = Xb[perm], yb[perm]
Xtr, ytr, Xte, yte = Xb[:280], yb[:280], Xb[280:], yb[280:]

print("\noverlapping Gaussian blobs, 280 train / 120 test:")
print(f"{'C':>8} {'margin':>9} {'hinge sum':>10} {'#SV':>5} {'SV %':>7} "
      f"{'train acc':>10} {'test acc':>9}")
for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
    m = LinearSVM(C=C, lr=0.0005, n_epochs=20000, decay=0.005).fit(Xtr, ytr)
    _, hinge = m.objective(Xtr, ytr)
    nsv = len(m.support_vectors(Xtr, ytr))
    print(f"{C:8.3f} {m.margin_width():9.4f} {hinge.sum():10.4f} {nsv:5d} "
          f"{100*nsv/len(ytr):6.1f}% {np.mean(m.predict(Xtr) == ytr):10.4f} "
          f"{np.mean(m.predict(Xte) == yte):9.4f}")
```

Output:


$$
six hand-worked points, \mathbf{C} = 10 (data is separable, so this is hard margin):
  epoch      1: J =  36.6063   \mathbf{w} = [0.3000 0.3500]   b =   0.0000   hinge sum =  3.6500   margin = 4.3386
  epoch     10: J =  10.7327   \mathbf{w} = [0.4263 0.5211]   b =  -1.0020   hinge sum =  1.0506   margin = 2.9706
  epoch    100: J =   0.5171   \mathbf{w} = [0.7164 0.7218]   b =  -1.7758   hinge sum =  0.0000   margin = 1.9667
  epoch   1000: J =   0.4515   \mathbf{w} = [0.6735 0.6705]   b =  -1.6838   hinge sum =  0.0000   margin = 2.1046
  epoch  20000: J =   0.4448   \mathbf{w} = [0.6670 0.6669]   b =  -1.6676   hinge sum =  0.0000   margin = 2.1205

  learned  \mathbf{w} = [0.6670 0.6669]  b = -1.6676  margin = 2.1205
  by hand  \mathbf{w} = [0.6667 0.6667]  b = -1.6667  margin = 2.1213

  point       \mathbf{y}     f(\mathbf{x})    \mathbf{y}*f(\mathbf{x})    hinge   support vector?
  (2, 2)     +1   +1.0001    1.0001   0.0000   YES
  (3, 3)     +1   +2.3340    2.3340   0.0000   no
  (2, 3)     +1   +1.6670    1.6670   0.0000   no
  (0, 0)     -1   -1.6676    1.6676   0.0000   no
  (1, 0)     -1   -1.0006    1.0006   0.0000   YES
  (0, 1)     -1   -1.0007    1.0007   0.0000   YES

same six points PLUS an outlier at (1.4, 0.6) labelled +1:
       \mathbf{C}       w1       w2         b   margin    hinge  0.5|\mathbf{w}|^2         J   #SV  train err
    0.01   0.0651   0.0669    0.0212  21.4184   5.9883    0.0044    0.0642     7          3
    0.10   0.2570   0.2045   -0.1273   6.0901   3.9287    0.0539    0.4468     6          2
    1.00   0.7600   0.4801   -1.4801   2.2249   1.4080    0.4040    1.8120     4          1
   10.00   2.0003   2.0001   -3.0002   0.7070   0.0001    4.0008    4.0015     3          0
  100.00   2.0022   2.0024   -3.0041   0.7063   0.0000    4.0092    4.0092     3          0

overlapping Gaussian blobs, 280 train / 120 test:
       \mathbf{C}    margin  hinge sum   #SV    SV %  train acc  test acc
   0.001    9.4873   159.0694   270   96.4%     0.9393    0.9083
   0.010    3.3744    56.6121   110   39.3%     0.9536    0.9500
   0.100    1.8558    32.1789    50   17.9%     0.9536    0.9667
   1.000    1.3817    29.3566    34   12.1%     0.9536    0.9667
  10.000    1.3045    29.2945    31   11.1%     0.9536    0.9667
$$


**Reading the output.** Three blocks, three lessons.

**1. Subgradient descent reproduces the hand derivation.** After 20,000 epochs the solver reports $\mathbf{w} = [0.6670, 0.6669]$ against the hand-derived `[0.6667, 0.6667]`, and $b = -1.6676$ against $-1.6667$ — agreement to three decimal places. The margin is 2.1205 against the exact 2.1213. Watch the trajectory to see *how* it gets there: at epoch 1 the objective is 36.6 with total hinge 3.65 and a nonsensically wide margin of 4.34; by epoch 100 the hinge has already hit **zero** (all six points are correctly classified with room to spare) and from there the only remaining work is shrinking $\|\mathbf{w}\|$ to widen the street, which is why the margin creeps 1.9667 → 2.1046 → 2.1205 while $J$ falls 0.5171 → 0.4515 → 0.4448 toward the exact $4/9 = 0.4444$. **Once the hinge is zero, the SVM is doing nothing but maximizing the margin** — the two halves of the objective visibly take turns.

The per-point table then reproduces Step 6 of the worked example exactly: `(2,2)`, `(1,0)` and `(0,1)` land on $\mathbf{y}\cdot f(\mathbf{x}) = 1.0001, 1.0006, 1.0007$ — the kerb, to within solver tolerance — while `(3,3)`, `(2,3)` and `(0,0)` sit at 2.3340, 1.6670 and 1.6676. **Three support vectors, three passengers.**

**2. $\mathbf{C}$ behaves exactly as the theory says, and the crossover is where it was predicted.** As $\mathbf{C}$ runs from 0.01 to 100, the margin collapses from **21.42 to 0.71**, the total hinge falls from 5.99 to 0.00, the support-vector count drops from 7 to 3, and the training errors go from 3 to 0. The transition happens between $\mathbf{C} = 1$ and $\mathbf{C} = 10$, straddling the hand-computed crossover at $\mathbf{C} = 8/3 = 2.6667$. At $\mathbf{C} = 10$ the solver has found $\mathbf{w} = (2.0003, 2.0001)$, $b = -3.0002$ — the exact narrow candidate $\mathbf{w} = (2,2)$, $b = -3$ from the worked example — and at $\mathbf{C} = 100$ it barely moves, because once the hinge is zero there is nothing more that raising $\mathbf{C}$ can buy. One caveat: at $\mathbf{C} = 1$ the subgradient solution `(0.7600, 0.4801)` is slightly off the true optimum `(0.667, 0.666)` that a proper QP solver finds. The objective is nearly flat there, so the last fraction of a percent is slow to converge — a real reason to use a quadratic-programming solver rather than gradient descent when you can.

**3. On noisy data, the best $\mathbf{C}$ is not the extreme one.** At $\mathbf{C} = 0.001$ the margin is 9.49 wide and **96.4% of the training points are support vectors** — the street is so wide it swallows almost the whole dataset — and test accuracy is the worst in the table at 0.9083. Raising $\mathbf{C}$ narrows the street, sharpens the fit, and test accuracy climbs to 0.9667 by $\mathbf{C} = 0.1$, then plateaus. Note that train accuracy is pinned at 0.9536 from $\mathbf{C} = 0.01$ onward: **the classes genuinely overlap, so the remaining 4.6% of training errors are irreducible and no $\mathbf{C}$ can remove them.** Note too the sparsity: at $\mathbf{C} = 1$, just **34 of 280 points (12.1%)** define the model. Prediction touches only those.

## Library Implementation

`sklearn.svm.SVC` on the $make_{moons}$ dataset — two interleaving crescents with noise, chosen because it is *almost* linearly separable, so linear and RBF kernels can be compared fairly rather than trivially.

```python
import time
import numpy as np
from sklearn.svm import SVC, LinearSVC
from sklearn.datasets import make_moons
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV

X, y = make_moons(n_samples=600, noise=0.30, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0)

# ALWAYS scale before an SVM: the margin is measured in Euclidean distance,
# so a feature with a bigger numeric range silently dominates ||w||.
kernels = {
    "linear   (C=1)":        SVC(kernel="linear", C=1.0),
    "linear   (C=100)":      SVC(kernel="linear", C=100.0),
    "poly d=3 (C=1)":        SVC(kernel="poly", degree=3, C=1.0, gamma="scale"),
    "rbf      (C=0.1)":      SVC(kernel="rbf", C=0.1, gamma="scale"),
    "rbf      (C=1)":        SVC(kernel="rbf", C=1.0, gamma="scale"),
    "rbf      (C=100)":      SVC(kernel="rbf", C=100.0, gamma="scale"),
    "rbf      (C=1, g=100)": SVC(kernel="rbf", C=1.0, gamma=100.0),
}

print(f"{'model':<22} {'train':>7} {'test':>7} {'#SV':>5} {'SV %':>7} {'fit s':>7}")
for name, clf in kernels.items():
    pipe = make_pipeline(StandardScaler(), clf)
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    nsv = int(clf.n_support_.sum())
    print(f"{name:<22} {pipe.score(X_tr, y_tr):7.4f} {pipe.score(X_te, y_te):7.4f} "
          f"{nsv:5d} {100*nsv/len(y_tr):6.1f}% {fit_s:7.3f}")

# --- the kernel trick, verified numerically -------------------------------
print("\nkernel trick check: K(a,b) computed two ways")
s2 = np.sqrt(2.0)
a, b = np.array([1.0, 2.0]), np.array([3.0, 1.0])
phi = lambda x: np.array([1, s2*x[0], s2*x[1], x[0]**2, x[1]**2, s2*x[0]*x[1]])
print(f"  a = {a}, b = {b}")
print(f"  explicit map:  phi(a) = {np.round(phi(a), 4)}")
print(f"                 phi(b) = {np.round(phi(b), 4)}")
print(f"  phi(a) . phi(b)      = {phi(a) @ phi(b):.4f}   (6 multiplications in 6-D)")
print(f"  kernel (a.b + 1)^2   = {(a @ b + 1)**2:.4f}   (2 multiplications in 2-D)")

# --- the XOR problem: no linear separator exists, a kernel fixes it -------
Xx = np.array([[1., 1.], [-1., -1.], [1., -1.], [-1., 1.]])
yx = np.array([1, 1, 0, 0])
print("\nXOR (4 points, provably NOT linearly separable):")
for name, clf in [("linear", SVC(kernel="linear", C=1e6)),
                  ("poly degree 2", SVC(kernel="poly", degree=2, coef0=1.0,
                                        gamma=1.0, C=1e6)),
                  ("rbf", SVC(kernel="rbf", C=1e6, gamma=1.0))]:
    clf.fit(Xx, yx)
    print(f"  {name:<14} train accuracy {clf.score(Xx, yx):.2f}   "
          f"predictions {clf.predict(Xx)}   truth {yx}")

# --- gamma and C: a grid search -------------------------------------------
print("\nRBF test accuracy over the (C, gamma) grid:")
gammas = [0.01, 0.1, 1.0, 10.0, 100.0]
print("      C \\ gamma " + "".join(f"{g:>9}" for g in gammas))
for C in [0.1, 1.0, 10.0, 100.0, 1000.0]:
    row = []
    for g in gammas:
        p = make_pipeline(StandardScaler(),
                          SVC(kernel="rbf", C=C, gamma=g)).fit(X_tr, y_tr)
        row.append(p.score(X_te, y_te))
    print(f"{C:>13}" + "".join(f"{v:9.4f}" for v in row))

grid = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                    {"svc__C": [0.1, 1, 10, 100, 1000],
                     "svc__gamma": [0.01, 0.1, 1, 10, 100]},
                    cv=5).fit(X_tr, y_tr)
print(f"\n5-fold CV best params: {grid.best_params_}")
print(f"  CV score {grid.best_score_:.4f}   held-out test {grid.score(X_te, y_te):.4f}")

# --- how cost scales with n ------------------------------------------------
print("\nfit time vs training-set size (kernel SVMs are super-linear in n):")
print(f"{'n':>7} {'SVC rbf s':>11} {'LinearSVC s':>13}")
for n in [500, 1000, 2000, 4000, 8000]:
    Xn, yn = make_moons(n_samples=n, noise=0.30, random_state=0)
    Xn = StandardScaler().fit_transform(Xn)
    t0 = time.perf_counter(); SVC(kernel="rbf").fit(Xn, yn)
    t_rbf = time.perf_counter() - t0
    t0 = time.perf_counter(); LinearSVC(max_iter=20000).fit(Xn, yn)
    t_lin = time.perf_counter() - t0
    print(f"{n:7d} {t_rbf:11.4f} {t_lin:13.4f}")
```

Output:


$$
model                    train    test   #SV    SV %   fit s
linear   (\mathbf{C}=1)          0.8750  0.8500   121   33.6%   0.001
linear   (\mathbf{C}=100)        0.8778  0.8458   116   32.2%   0.003
poly d=3 (\mathbf{C}=1)          0.8583  0.8667   137   38.1%   0.001
rbf      (\mathbf{C}=0.1)        0.9000  0.8625   183   50.8%   0.001
rbf      (\mathbf{C}=1)          0.9083  0.8708   106   29.4%   0.001
rbf      (\mathbf{C}=100)        0.9389  0.8833    73   20.3%   0.001
rbf      (\mathbf{C}=1, g=100)   0.9861  0.8000   332   92.2%   0.002

kernel trick check: \mathbf{K}(a,b) computed two ways
  a = [1. 2.], b = [3. 1.]
  explicit map:  phi(a) = [1.     1.4142 2.8284 1.     4.     2.8284]
                 phi(b) = [1.     4.2426 1.4142 9.     1.     4.2426]
  phi(a) . phi(b)      = 36.0000   (6 multiplications in 6-D)
  kernel (a.b + 1)^2   = 36.0000   (2 multiplications in 2-D)

XOR (4 points, provably NOT linearly separable):
  linear         train accuracy 0.50   predictions [1 1 1 1]   truth [1 1 0 0]
  poly degree 2  train accuracy 1.00   predictions [1 1 0 0]   truth [1 1 0 0]
  rbf            train accuracy 1.00   predictions [1 1 0 0]   truth [1 1 0 0]

RBF test accuracy over the (\mathbf{C}, gamma) grid:
      \mathbf{C} \ gamma      0.01      0.1      1.0     10.0    100.0
          0.1   0.8458   0.8583   0.8750   0.8917   0.7625
          1.0   0.8583   0.8583   0.8792   0.9000   0.8000
         10.0   0.8542   0.8667   0.8833   0.8667   0.8042
        100.0   0.8542   0.8667   0.8917   0.8417   0.8042
       1000.0   0.8583   0.8833   0.9000   0.8542   0.8042

5-fold CV best params: {'svc__C': 10, 'svc__gamma': 1}
  CV score 0.9222   held-out test 0.8833

fit time vs training-set size (kernel SVMs are super-linear in n):
      n   SVC rbf s   LinearSVC s
    500      0.0011        0.0015
   1000      0.0027        0.0004
   2000      0.0088        0.0005
   4000      0.0345        0.0008
   8000      0.1493        0.0013
$$


**Reading the output.** Five things worth extracting.

**The RBF kernel beats the linear one, but not by a landslide.** Linear $\mathbf{C}=1$ scores 0.8500 on held-out data; RBF $\mathbf{C}=100$ scores **0.8833**. That is a real 3.3-point gain from allowing a curved boundary, and it is exactly the size of gain you should expect on data that is *nearly* linearly separable. The polynomial kernel lands in between at 0.8667. **The lesson is to always fit the linear kernel first**: it is faster, it has one hyperparameter instead of two, and if it is within a point of the RBF you should ship it.

**Overfitting is visible and is caused by `gamma`, not $\mathbf{C}$.** The bottom row, $rbf \mathbf{C}=1, gamma=100$, reaches **train 0.9861 and test 0.8000** — the largest train-test gap in the table and the worst test score. With $\gamma  = 100$, each support vector's influence dies within a radius of about $1/\\sqrt {100}  = 0.1$, so the model builds a tiny island around nearly every training point and generalizes to nothing outside them. The tell is the support-vector count: **332 of 360 training points, 92.2%.** When an SVM keeps more than about half the data as support vectors, `gamma` is too high, $\mathbf{C}$ is too low, or the problem is not learnable — and here it is diagnostic before you ever look at a test score.

**The `(C, γ)` grid shows a diagonal ridge, which is why they must be tuned jointly.** Read across each row and the optimum shifts: at $\mathbf{C} = 0.1$ the best $\gamma$ is 10 (0.8917); at $\mathbf{C} = 1000$ the best $\gamma$ is 1.0 (0.9000). The good cells run along a diagonal — **higher $\mathbf{C}$ prefers lower $\gamma$** — because both parameters increase effective capacity and the model needs a fixed total amount of it. Tuning them one at a time walks along a row or column and misses the ridge. Note also the far-right column: $\gamma  = 100$ is bad at *every* $\mathbf{C}$, from 0.7625 to 0.8042. Some regions of the grid are hopeless regardless of the other knob.

**5-fold cross-validation picks a good but not optimal cell,** landing on $\mathbf{C} = 10, \gamma  = 1$ for a CV score of 0.9222 and a test score of 0.8833, whereas the best test cell in the grid is 0.9000 at $\mathbf{C} = 1000, \gamma  = 1$. That difference is noise on a 240-point test set (one point is 0.0042), and the CV choice is the *honest* one — the grid table above is effectively peeking at the test set, which you must never do when selecting hyperparameters ([Evaluating Models](../02-ml-foundations/04-evaluating-models.md)).

**The scaling wall is real and arrives early.** Going from 500 to 8,000 rows — 16× the data — takes `SVC` from 0.0011s to **0.1493s, a factor of about 136**, consistent with the roughly $O(n^2)$ behaviour of kernel SVMs. `LinearSVC` over the same range goes from 0.0015s to 0.0013s, i.e. it does not care. Extrapolate the RBF curve to a million rows and you are looking at hours. **This one table explains most of why SVMs lost the industry to gradient boosting and neural networks**, and why the practical rule is: linear kernel (or `LinearSVC`) for large `n`, RBF kernel for `n` in the thousands.

Two API notes. $SVC(kernel="linear")$ and `LinearSVC` are *different implementations* — the latter uses `liblinear`, scales far better, and defaults to squared hinge loss and a penalized intercept, so their answers differ slightly. And $gamma="scale"$, the default, sets $\gamma  = 1/(d \cdot  Var(\mathbf{X}))$, which is a sane starting point precisely *because* it adapts to the data's spread — another reason to put `StandardScaler` in the pipeline, as done above and discussed in [Data, Features and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md).

## Exercises

1. **Identify the support vectors by inspection.** You are given this 2-D training set and told the classes are linearly separable.

   | point | `x₁` | `x₂` | class |
   |---|---|---|---|
   | P | 1 | 5 | **+1** |
   | Q | 2 | 4 | **+1** |
   | R | 4 | 6 | **+1** |
   | S | 1 | 1 | **−1** |
   | T | 2 | 2 | **−1** |
   | U | 0 | 3 | **−1** |

   Sketch it. (a) Which points are the support vectors? (b) Find $\mathbf{w}$ and $b$ in canonical form. (c) What is the margin? (d) Which points can you delete without changing the model, and what happens to the model if you move R to (40, 60)?

   **Answer.**

   *(a) By inspection — tentatively.* The positives sit above the negatives. Scanning down from the positive cluster, **Q = (2,4)** looks like the point closest to the negatives — P is further left and R is further up-right. Scanning up from the negatives, **S = (1,1)** and **T = (2,2)** both look close, with U = (0,3) looking further away. But this is exactly the unreliable step the exercise is testing: "looks close" is a judgment about position, not about the actual signed distance $\mathbf{y}\cdot f(\mathbf{x})$, and eyeballing a 2-D scatter plot is a poor substitute for computing it. Treat **P, Q, R, S, T, U** all as candidates until verified below — do not commit to an answer before Step (b)'s numbers are checked in Step (c)'s table.

   *(b) Solving for $\mathbf{w}$ and $b$.* Do not assume $\mathbf{w} = (c, c)$ by symmetry — nothing here guarantees the two classes are mirror images, and assuming it is exactly the mistake that produces a wrong answer. Instead, take three candidates that plausibly bound the street — **Q** from the positive side and **T, U** from the negative side — and impose functional margin exactly 1 on all three, solving for $\mathbf{w} = (w₁, w₂)$ and $b$:
   - Q(2,4), class +1: $2w₁ + 4w₂ + b = 1$
   - T(2,2), class −1: $-(2w₁ + 2w₂ + b) = 1$, i.e. $2w₁ + 2w₂ + b = -1$
   - U(0,3), class −1: $-(3w₂ + b) = 1$, i.e. $3w₂ + b = -1$

   Subtracting the T equation from the U equation: $(2w₁ + 2w₂ + b) - (3w₂ + b) = -1 - (-1) = 0$, so $2w₁ - w₂ = 0$, i.e. $w₂ = 2w₁$. Subtracting the T equation from the Q equation: $2w₂ = 2$, so $w₂ = 1$ and hence $w₁ = 0.5$. From the U equation, $b = -1 - 3(1) = -4$. So **$\mathbf{w} = (0.5, 1)$, $b = -4$**, and the boundary is $0.5x₁ + x₂ = 4$, i.e. $x₁ + 2x₂ = 8$.

   *(c) Margin.* $||\mathbf{w}|| = \\sqrt {0.5² + 1²}  = \\sqrt {1} .25 = 1.1180$, so the margin is $2/1.1180$ = **1.7889**.

   *Verification of all six points* with $f(\mathbf{x}) = 0.5x₁ + x₂ - 4$, confirmed against $sklearn.svm.SVC(kernel="linear", \mathbf{C}=1e6)$ fit on the same six points:

   | point | class | $f(\mathbf{x})$ | $\mathbf{y}\cdot f(\mathbf{x})$ | SV? |
   |---|---|---|---|---|
   | P (1,5) | +1 | 1.5 | 1.5 | no |
   | Q (2,4) | +1 | 1.0 | **1** | **YES** |
   | R (4,6) | +1 | 4.0 | 4.0 | no |
   | S (1,1) | −1 | −2.5 | 2.5 | no |
   | T (2,2) | −1 | −1.0 | **1** | **YES** |
   | U (0,3) | −1 | −1.0 | **1** | **YES** |

   **The point of the exercise.** S looked like a close negative point by eye — it is not; at $\mathbf{y}\cdot f(\mathbf{x}) = 2.5$ it sits well outside the margin. And T and U are *not* symmetric: $T$ has $x₁ + x₂ = 4$ while $U$ has $x₁ + x₂ = 3$ — the two negative-side kerb points are not mirror images of each other, which is exactly why assuming $\mathbf{w} = (c, c)$ fails here. There are **three support vectors: Q, T and U.** Always verify inspection by computing $\mathbf{y}\cdot f(\mathbf{x})$; the eye judges the wrong distance, and it is easy to be wrong in either direction — including a point (S) instead of excluding one, or excluding a point that should be included.

   *(d) Deletion and movement.* **P, R and S** all have $\mathbf{y}\cdot f(\mathbf{x}) > 1$, so those three can be deleted with no effect whatsoever — the model is fully determined by the three support vectors Q, T and U. Moving R from (4,6) to (40,60) gives $f = 0.5(40) + 60 - 4 = 76$, still far outside the margin, so **the model does not change at all** — an SVM is completely insensitive to a point moving *away* from the boundary. Move Q instead and everything shifts, because Q is a support vector.

2. **Hinge loss and the meaning of $\mathbf{C}$.** A linear SVM has learned $\mathbf{w} = (1, 1)$ and $b = -5$ (a different, simpler model than Exercise 1's — do not mix the two up). Compute the hinge loss for these four new points, classify each into one of the four regions from the chapter's table, and then compute the objective $\mathbf{J} = ½||\mathbf{w}||² + \mathbf{C}\cdot \sum \xi $ at $\mathbf{C} = 0.5$ and at $\mathbf{C} = 5$. Finally: if the model could shrink to $\mathbf{w} = (0.5, 0.5)$, $b = -2.5$ at the cost of raising the total hinge to 4.5, at which $\mathbf{C}$ would it prefer to?

   | point | `x₁` | `x₂` | true class |
   |---|---|---|---|
   | V | 3 | 3 | +1 |
   | W | 2.5 | 2.5 | +1 |
   | Y | 1 | 2 | +1 |
   | Z | 4 | 4 | −1 |

   **Answer.**

   *Step 1 — compute $f(\mathbf{x}) = x₁ + x₂ - 5$ and $\mathbf{y}\cdot f(\mathbf{x})$.*
   - V: $f = 6 - 5 = +1$, $\mathbf{y} f = +1$. **On the kerb.** $hinge = max(0, 1 - 1) = 0$.
   - W: $f = 5 - 5 = 0$, $\mathbf{y} f = 0$. **Exactly on the boundary.** $hinge = max(0, 1 - 0) = 1$.
   - Y: $f = 3 - 5 = -2$, $\mathbf{y} f = -2$. **Misclassified.** $hinge = max(0, 1 + 2) = 3$.
   - Z: $f = 8 - 5 = +3$, $\mathbf{y} f = (-1)(3) = -3$. **Misclassified.** $hinge = max(0, 1 + 3) = 4$.

   *Step 2 — total slack.* $\sum \xi  = 0 + 1 + 3 + 4 = 8$.

   *Step 3 — the regularizer.* $½||\mathbf{w}||² = ½(1² + 1²) = 1$.

   *Step 4 — objective at each $\mathbf{C}$.*
   - $\mathbf{C} = 0.5$: $\mathbf{J} = 1 + 0.5(8) = 1 + 4$ = **5**.
   - $\mathbf{C} = 5$: $\mathbf{J} = 1 + 5(8) = 1 + 40$ = **41**.

   Note that only the second term changed; $\mathbf{C}$ scales how loudly the errors shout.

   *Step 5 — compare the shrunken alternative.* $\mathbf{w} = (0.5, 0.5)$ gives $½||\mathbf{w}||² = ½(0.25 + 0.25) = 0.25$, with total hinge 4.5. So $\mathbf{J}' = 0.25 + 4.5C$, against $\mathbf{J} = 1 + 8C$.

   *Step 6 — solve.* $J' < J$ when $0.25 + 4.5C < 1 + 8C$, i.e. $-0.75 < 3.5C$, i.e. $\mathbf{C} > -0.214$. Since $\mathbf{C}$ is required positive, **the shrunken model is better at every legal $\mathbf{C}$** — it has both a smaller norm *and* a smaller hinge, so it dominates outright. The instructive version of this question is when the two terms conflict; here they do not, which is itself the lesson: **check whether a candidate is dominated before you start reasoning about tradeoffs.** (Substitute a hinge of 9.5 instead of 4.5 and the crossover becomes $0.25 + 9.5C = 1 + 8C$, i.e. $\mathbf{C} = 0.5$: below that, prefer the wide margin; above it, prefer the low hinge.)

3. **Kernels, conceptually.** (a) Show by direct expansion that $\mathbf{K}(a,b) = (a\cdot b)²$ on 2-D inputs corresponds to the map $\phi (\mathbf{x}) = (x₁², x₂², \\sqrt {2}  x₁x₂)$, and verify numerically on $a = (1,2)$, $b = (3,1)$. (b) Why is the RBF kernel described as having an infinite-dimensional feature space, and why does that not make it infinitely expensive? (c) You have 200,000 training rows and 30 features. Which kernel should you use, and why is the answer not "whichever cross-validates best"?

   **Answer.**

   *(a)* Expand the kernel directly:

   
$$
(a\cdot b)^2 = (a₁b₁ + a₂b₂)^2
          = a₁^2b₁^2 + 2a₁b₁a₂b₂ + a₂^2b₂^2
          = (a₁^2)(b₁^2) + (\\sqrt {2}  a₁a₂)(\\sqrt {2}  b₁b₂) + (a₂^2)(b₂^2)
$$


   Each of the three terms is a product of a function of `a` alone and the *same* function of $b$, which is exactly a 3-D dot product with $\phi (\mathbf{x}) = (x₁², x₂², \\sqrt {2}  x₁x₂)$. The $\\sqrt {2} $ appears because the cross-term shows up with a coefficient of 2, and $2 = \\sqrt {2}  \cdot  \\sqrt {2} $ distributes it evenly between the two factors.

   *Numerically:* $a\cdot b = 3 + 2 = 5$, so $\mathbf{K} = 25$. And $\phi (a) = (1, 4, 2\\sqrt {2} ) = (1, 4, 2.8284)$, $\phi (b) = (9, 1, 3\\sqrt {2} ) = (9, 1, 4.2426)$. Their dot product is $9 + 4 + 12 = 25$ ✓. (Note this kernel has no $+1$, so it lacks the constant and linear features of $(a\cdot b + 1)²$ — it produces only *homogeneous* degree-2 terms, which is why `coef0` exists in `sklearn`'s polynomial kernel.)

   *(b)* $\exp (-\gamma ||a-b||²)$ factors into $\exp (-\gamma ||a||²)\cdot \exp (-\gamma ||b||²)\cdot \exp (2\gamma  a\cdot b)$, and the last factor's Taylor series $\sum _k (2\gamma  a\cdot b)^k / k!$ never terminates. Each power $k$ contributes the degree-$k$ polynomial features, so the implied $\phi$ contains polynomial terms of *every* degree — an infinite-dimensional space. It is not infinitely expensive because **nothing ever evaluates $\phi$**: training needs only the $n \times  n$ matrix of pairwise kernel values, and prediction needs only $\mathbf{K}(xᵢ, \mathbf{x})$ for each support vector. Both cost the *original* dimension per evaluation. What is genuinely expensive is the $n^2$ in that matrix — the price of kernel SVMs is paid in the number of *examples*, never in the dimension of the feature space.

   *(c)* Use the **linear kernel**, via `LinearSVC` or $SGDClassifier(loss="hinge")$. The reason is not accuracy but tractability: at $n = 200,000$ a kernel SVM must handle a kernel matrix with $4 \times  10¹⁰$ entries, which is roughly 320 GB in float64 — it cannot be stored, and even chunked solvers take hours. "Whichever cross-validates best" is the wrong frame because **cross-validating an RBF-SVM over a `(C, γ)` grid at this scale is itself the thing you cannot afford** — 25 grid cells × 5 folds = 125 fits of a model that takes hours each. If you need non-linearity at this scale, either approximate the kernel explicitly (`Nystroem` or `RBFSampler`, which build a few hundred approximate $\phi$ features and then fit a linear model) or use gradient-boosted trees, which handle 200,000 × 30 in seconds.

4. **Coding exercise: the effect of `gamma` on an RBF-SVM, and the support-vector diagnostic.** Fit RBF-SVMs across a wide `gamma` range on noisy concentric circles. For each, report train and test accuracy, the number of support vectors, and the train-test gap. Confirm that the support-vector fraction predicts overfitting *before* you look at the test set. Then check what a linear kernel does on the same data, and what a polynomial kernel of the right degree does.

   **Answer.**

   ```python
   import numpy as np
   from sklearn.svm import SVC
   from sklearn.datasets import make_circles
   from sklearn.model_selection import train_test_split
   from sklearn.preprocessing import StandardScaler
   from sklearn.pipeline import make_pipeline

   X, y = make_circles(n_samples=600, noise=0.15, factor=0.4, random_state=0)
   X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0)

   print("RBF kernel, C = 1, sweeping gamma:")
   print(f"{'gamma':>9} {'train':>7} {'test':>7} {'gap':>7} {'#SV':>5} {'SV %':>7}")
   for g in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
       clf = SVC(kernel="rbf", C=1.0, gamma=g)
       pipe = make_pipeline(StandardScaler(), clf).fit(X_tr, y_tr)
       tr, te = pipe.score(X_tr, y_tr), pipe.score(X_te, y_te)
       nsv = int(clf.n_support_.sum())
       print(f"{g:9.3f} {tr:7.4f} {te:7.4f} {tr - te:7.4f} "
             f"{nsv:5d} {100 * nsv / len(y_tr):6.1f}%")

   print("\nother kernels on the same data (C = 1):")
   for name, clf in [("linear", SVC(kernel="linear")),
                     ("poly degree 2", SVC(kernel="poly", degree=2, coef0=1.0)),
                     ("poly degree 3", SVC(kernel="poly", degree=3, coef0=1.0)),
                     ("rbf (gamma=scale)", SVC(kernel="rbf"))]:
       pipe = make_pipeline(StandardScaler(), clf).fit(X_tr, y_tr)
       print(f"  {name:<19} train {pipe.score(X_tr, y_tr):.4f}   "
             f"test {pipe.score(X_te, y_te):.4f}   "
             f"#SV {int(clf.n_support_.sum()):3d}")
   ```

   Output:

   
$$
RBF kernel, \mathbf{C} = 1, sweeping gamma:
       gamma   train    test     gap   #SV    SV %
       0.001  0.6333  0.5833  0.0500   360  100.0%
       0.010  0.7000  0.6583  0.0417   360  100.0%
       0.100  0.9861  0.9583  0.0278   127   35.3%
       1.000  0.9833  0.9708  0.0125    63   17.5%
      10.000  0.9917  0.9708  0.0208   167   46.4%
     100.000  1.0000  0.9583  0.0417   329   91.4%
    1000.000  1.0000  0.7125  0.2875   359   99.7%

   other kernels on the same data (\mathbf{C} = 1):
     linear              train 0.6000   test 0.5458   #SV 351
     poly degree 2       train 0.9833   test 0.9667   #SV  45
     poly degree 3       train 0.9861   test 0.9667   #SV  32
     rbf (gamma=scale)   train 0.9833   test 0.9667   #SV  64
$$


   **What to read from it.**

   *The two failure modes sit at opposite ends of the $\gamma$ range, and both show a very high support-vector count — but the story in between is not as tidy as a single sentence would like.* At $\gamma  = 0.001$ the kernel is nearly constant — every point looks almost equally similar to every other — and the model badly underfits: **0.6333 train, 0.5833 test**, all 360 points retained as support vectors. This is *not* the majority-class rate (the classes are an exactly balanced 180/180 split, so chance is 0.50): the model has learned a weak, biased signal — it predicts one class for 252 of the 360 training rows despite the balanced labels — but nowhere near the true circular boundary. At $\gamma  = 1000$ the model scores **1.0000 on train and 0.7125 on test**: it has memorized almost every point as its own island (359 of 360 support vectors) and generalizes far worse than the underfit end, though — notably — not down to chance. The support-vector *count* alone does not distinguish the two failure modes; the train score does: 0.6333 signals underfitting, 1.0000 signals memorizing.

   *The support-vector fraction is a real but noisy predictor of the gap, not a clean one.* Ordered by SV%: 17.5% → gap 0.0125, 35.3% → gap 0.0278, 46.4% → gap 0.0208, 91.4% → gap **0.0417**, 99.7% → gap **0.2875**, 100% ($\gamma =0.01$) → gap 0.0417, 100% ($\gamma =0.001$) → gap 0.0500. The broad pattern holds — the smallest gaps cluster at low-to-moderate SV% and the worst gap (0.2875) sits at the highest SV% — but it is not monotonic: going from 35.3% to 46.4% support vectors the gap actually *shrinks* (0.0278 → 0.0208), and the two 100%-SV rows (the two underfitting $\gamma$ values) have smaller gaps than the 99.7%-SV memorizing row. That is because "nearly every point is a support vector" has two different causes here — a kernel too flat to separate anything, or a kernel so sharp it walls off every point — and they do not produce the same size of train-test gap. **The honest reading: a support-vector fraction above roughly 90% is a reliable red flag worth checking before you touch the test set, but the fraction is not a precise dial on the size of the gap.**

   *The best $\gamma$ is a tie between 1.0 and 10.0 on test accuracy (both 0.9708), and the tie-break matters.* $\gamma  = 1.0$ reaches that score with the smaller gap (0.0125) and far fewer support vectors (17.5% vs. 46.4%) — the safer model of the two, sitting further from the edge. $gamma="scale"$ lands nearby, at test 0.9667 with 17.8% support vectors, which is why it is a sane default: it does not find the single best cell, but it reliably lands in the safe region.

   *The kernel choice matters more than fine-tuning $\gamma$ here, but the linear kernel is not exactly at chance.* The **linear kernel scores 0.5458 on test** (chance is 0.50) — close to useless, because concentric circles are the textbook case with no linear boundary: the classes differ by radius, not by any direction, so a straight line can do only marginally better than guessing on this particular split. A **degree-2 polynomial kernel reaches 0.9667**, essentially matching the best RBF result (0.9708), and that is not a coincidence: the boundary is a circle, $x₁² + x₂² = r²$, which is exactly a degree-2 polynomial, so the degree-2 feature space contains the true boundary. **When you know the shape of the boundary, a matched polynomial kernel is as good as an RBF and easier to reason about.** Degree 3 does no better (0.9667 also) and uses fewer support vectors (32 vs. 45) — extra degree with nothing further to spend it on here.

5. **Compare SVM to logistic regression, precisely.** Both minimize "regularizer + loss on a linear score". (a) Write both objectives and name the only difference. (b) Which points influence each fit? (c) Which gives usable probabilities? (d) You need a binary classifier on 3,000 documents with 40,000 TF-IDF features, and downstream you must threshold at an expected-cost-optimal point. Which do you pick?

   **Answer.**

   *(a) The objectives.* With $f(\mathbf{x}) = \mathbf{w}\cdot \mathbf{x} + b$ and $\mathbf{y} ∈ {-1, +1}$:

   | model | objective |
   |---|---|
   | **L2 logistic regression** | $½‖\mathbf{w}‖² + \mathbf{C} \cdot  \sum ᵢ \log (1 + e^{-yᵢ f(xᵢ)})$ |
   | **Linear SVM** | $½‖\mathbf{w}‖² + \mathbf{C} \cdot  \sum ᵢ max(0, 1 - yᵢ f(xᵢ))$ |

   Identical apart from the loss: **log loss versus hinge loss.** Both are convex, both are upper bounds on the 0/1 error, both use the same L2 regularizer, and `sklearn` even uses the same inverse-strength $\mathbf{C}$ convention for both.

   *(b) Influence.* Hinge loss is **exactly zero** for $\mathbf{y} f(\mathbf{x}) \geq  1$, so points comfortably outside the margin contribute nothing to the gradient and get $\alpha  = 0$ — the SVM fit is determined by support vectors alone. Log loss is **strictly positive everywhere**: a point at $\mathbf{y} f = 10$ still contributes $\log (1 + e^{-10}) = 0.0000454$, small but non-zero, so *every* training point tugs on the logistic fit forever. Practical consequence: **the SVM is more robust to far-away points and more sensitive to points near the boundary.** Adding 10,000 easy examples changes an SVM barely at all and shifts a logistic regression measurably.

   *(c) Probabilities.* Logistic regression, decisively. Its output $\sigma (f(\mathbf{x}))$ is a calibrated probability by construction — that is what maximizing the likelihood *means*. An SVM's $f(\mathbf{x})$ is a signed distance with no probabilistic interpretation; $SVC(probability=True)$ fits a sigmoid to it post hoc (**Platt scaling**) using internal 5-fold cross-validation, which is slow, adds variance, and can produce probabilities that disagree with `predict`. If you need probabilities, do not start with an SVM.

   *(d) The choice: logistic regression** — specifically `LogisticRegression` with L2 and a tuned $\mathbf{C}$. The feature space (40,000 features, 3,000 rows) suits either model equally well and both will score similarly. The deciding requirement is the *threshold at an expected-cost-optimal point*, which requires calibrated probabilities to be meaningful: the optimal threshold for a cost matrix is a statement about $\mathbf{P}(\mathbf{y}=1|\mathbf{x})$, and only the logistic model gives you that natively ([Evaluating Models](../02-ml-foundations/04-evaluating-models.md)). Had the requirement been "maximize accuracy and ship it", `LinearSVC` would be at least as good and typically faster to fit. **Let the downstream decision, not the accuracy table, pick the model.**

## Key Takeaways

- **An SVM picks the separating boundary with the widest margin**, not merely one that classifies correctly. In the six-point worked example the max-margin solution is $\mathbf{w} = (2/3, 2/3)$, $b = -5/3$, boundary $x₁ + x₂ = 2.5$, and margin $2/‖\mathbf{w}‖ = 2.1213$.
- **Margin $= 2/‖\mathbf{w}‖$, derived in six plain steps:** $\mathbf{w}$ is normal to the hyperplane; the distance from a point to it is $|\mathbf{w}\cdot \mathbf{x} + b|/‖\mathbf{w}‖$; rescaling `(w,b)` so the closest points have $|\mathbf{w}\cdot \mathbf{x} + b| = 1$ (the *canonical form*) puts each kerb at $1/‖\mathbf{w}‖$; so maximizing the margin means minimizing $½‖\mathbf{w}‖^2$ subject to $yᵢ(\mathbf{w}\cdot xᵢ + b) \geq  1$.
- **Only the support vectors matter.** In the worked example three of six points had $\mathbf{y}\cdot f(\mathbf{x}) = 1$ exactly and non-zero dual multipliers ($4/9$, $2/9$, $2/9$, summing to zero against their labels); the other three had $\alpha  = 0$ and could be deleted, or moved to (10,10), with **no change to the model whatsoever.**
- **Hinge loss $max(0, 1 - \mathbf{y} f(\mathbf{x}))$ is what makes that happen.** It is exactly zero once a point clears the margin, so confidence beyond the kerb earns nothing. Worked numerically: a point on the kerb scores 0, one at $\mathbf{y} f = 2.3333$ scores 0, one inside the street at $\mathbf{y} f = 0.3333$ scores 0.6667, and a misclassified one at $\mathbf{y} f = -0.3333$ scores 1.3333.
- **The soft-margin objective is $½‖\mathbf{w}‖² + \mathbf{C}\cdot \sum  max(0, 1 - yᵢ f(xᵢ))$** — the same "regularizer + loss" shape as L2 logistic regression, with hinge substituted for log loss. That single substitution is the entire difference between the two models.
- **$\mathbf{C}$ is an *inverse* regularization strength — large $\mathbf{C}$ means less regularization.** Getting this backwards is the most common SVM interview error. In the seven-point outlier example, $\mathbf{C} = 0.01$ gave a margin of **31.42** with 3 training errors, and $\mathbf{C} = 10$ gave a margin of **0.7070** with 0 errors; the exact crossover between the wide ($\mathbf{w} = (2/3,2/3)$, hinge 1.3333) and narrow ($\mathbf{w} = (2,2)$, hinge 0) candidates is at $\mathbf{C} = 8/3 = 2.6667$.
- **The kernel trick replaces every dot product $xᵢ\cdot xⱼ$ with $\mathbf{K}(xᵢ,xⱼ) = \phi (xᵢ)\cdot \phi (xⱼ)$, computing the model in a high-dimensional space without ever constructing it.** Verified: for $a = (1,2)$, $b = (3,1)$ and $\mathbf{K} = (a\cdot b + 1)²$, the explicit 6-D map sums $1 + 6 + 4 + 9 + 4 + 12 = 36$, and the kernel gets 36 from $(5+1)²$ in 2-D. Valid kernels are those satisfying **Mercer's condition** (positive semi-definite kernel matrix).
- **Kernels turn inseparable problems separable.** A linear SVM scores 0.50 on XOR — pure chance — while degree-2 polynomial and RBF kernels both score 1.00. On concentric circles the linear kernel scores **0.5458 (near chance)** and a degree-2 polynomial kernel scores **0.9667**, essentially matching the best RBF result, because the true boundary $x₁² + x₂² = r²$ lives in the degree-2 feature space.
- **`gamma` controls RBF flexibility and is the usual cause of SVM overfitting.** Measured on noisy circles at $\mathbf{C} = 1$: $\gamma  = 0.001$ underfits to 0.6333/0.5833, $\gamma  = 1$ gives 0.9833/0.9708, and $\gamma  = 1000$ gives **1.0000 train / 0.7125 test.** $\mathbf{C}$ and $\gamma$ interact along a diagonal ridge and must be tuned **jointly** on a log grid.
- **The support-vector fraction is a useful but imprecise overfitting diagnostic, computable without a test set.** At 17.5% of training points retained the gap was 1.3 points; at 91.4% it was 4.2 points and at 99.7% it was 28.8 points. Above roughly 90% it is a reliable red flag, but the fraction does not shrink or grow the gap in a clean, monotonic way — two very different failure modes (underfitting and memorizing) can both push the fraction toward 100%.
- **Kernel SVMs scale roughly $O(n^2)$ in the number of examples.** Measured: `SVC(rbf)` went from 0.0011s at n=500 to **0.1493s at n=8,000** (16× data, 136× time) while `LinearSVC` stayed flat at ~0.001s. This is why SVMs lost the industry, and why the rule is **linear kernel for large `n`, RBF for `n` in the thousands.**
- **Always scale features before an SVM.** The margin is a Euclidean distance, so an unscaled large-range feature dominates `‖w‖` and the kernel. Put `StandardScaler` in the pipeline, always.
- **Fit the linear kernel first.** On noisy moons, linear reached 0.8500 and the best RBF 0.8833 — a real but modest 3.3-point gain for two extra hyperparameters and a super-linear fit cost. If linear is within a point, ship linear.
- **SVMs do not give calibrated probabilities.** $probability=True$ fits Platt scaling by internal cross-validation: slow, noisy, and occasionally inconsistent with `predict`. When the downstream decision needs $\mathbf{P}(\mathbf{y}=1|\mathbf{x})$, use logistic regression.

## Further Reading

- **Cortes and Vapnik, "Support-Vector Networks" (*Machine Learning*, 1995)** — the paper that introduced the soft margin and made SVMs practical. Short, clear, and still the best statement of the core idea. Boser, Guyon and Vapnik (COLT 1992) is the earlier paper that introduced the kernel trick.
- **Christopher Burges, "A Tutorial on Support Vector Machines for Pattern Recognition" (*Data Mining and Knowledge Discovery*, 1998)** — the standard tutorial, and the right place to see the Lagrangian, the KKT conditions and Mercer's theorem done properly rather than gestured at. If you want the dual derived line by line, this is the reference.
- **Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, Chapter 12** — SVMs presented as regularized function fitting in a reproducing-kernel Hilbert space, which is the modern framing and makes the connection to ridge regression, splines and Gaussian processes obvious. Free online. Section 12.3.2 on the "SVM as a penalization method" is the single most clarifying page on hinge loss versus log loss.
- **Schölkopf and Smola, *Learning with Kernels* (MIT Press, 2002)** — the book on kernels themselves: Mercer's condition, how to construct valid kernels, string and graph kernels, one-class SVMs and kernel PCA. Read it if you want to use kernels on objects that are not vectors.
- **Chang and Lin, "LIBSVM: A Library for Support Vector Machines" (2011), and the companion "A Practical Guide to Support Vector Classification"** — LIBSVM is the solver underneath `sklearn.svm.SVC`, and the practical guide is a genuinely useful four-page checklist: scale your features, try RBF first, grid-search `(C, γ)` on a log scale. Fan et al., "LIBLINEAR" (JMLR 2008) covers the large-`n` linear solver behind `LinearSVC`.
- **The scikit-learn User Guide, section 1.4 ("Support Vector Machines")** — the practical reference for `SVC`, `LinearSVC`, `SVR` and `OneClassSVM`, including the documentation's own warnings about $probability=True$, the `SVC`-versus-`LinearSVC` differences, and the `Nystroem` / `RBFSampler` kernel approximations for large datasets.
- **Platt, "Probabilistic Outputs for Support Vector Machines" (1999)** — how $probability=True$ actually works, and why its output should be treated with suspicion. Read alongside a modern calibration reference such as Guo et al., "On Calibration of Modern Neural Networks" (ICML 2017).
