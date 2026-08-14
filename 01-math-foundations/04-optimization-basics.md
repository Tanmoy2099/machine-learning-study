# Optimization Basics

## Intuition

The previous three chapters built tools. This one puts them together into the single procedure that trains essentially every model in this book.

Here is the situation. A model is a formula with adjustable knobs — its **parameters**. Turn the knobs one way and the model's predictions get better; turn them another way and they get worse. "Better" and "worse" need to be a number, not a feeling, so we define a **loss function**: a single number measuring how wrong the model currently is, computed by comparing its predictions to the correct answers in the training data. Low loss is good. Zero loss means perfect predictions on the training data.

**Training a model means finding the parameter values that make the loss as small as possible.** That is it. Everything else — architectures, optimizers, learning rate schedules, regularization — is engineering in service of that one sentence.

The obvious approach fails immediately. You cannot try every combination of parameter values: a small neural network has a hundred thousand parameters, each a real number, so the number of combinations is not merely large, it is infinite. You cannot solve for the answer algebraically either — for a handful of simple models (like linear regression) there is an exact formula, but for anything with a nonlinearity in it, no such formula exists.

So we do the foggy-hillside thing from the calculus chapter. Stand somewhere. Feel which way the ground slopes — that is the gradient. Take a small step downhill. Feel again. Step again. Repeat a few thousand times. This is **gradient descent**, and its remarkable property is that it scales: whether you have 2 parameters or 200 billion, each step costs one gradient computation, and the procedure is identical.

Two questions decide whether it works in practice. **How big should each step be?** Too small and training takes forever; too big and you overshoot the valley entirely and end up higher than you started, or spiral off to infinity. That step size is the **learning rate**, and it is the single most important number to get right in any training run. **And are you guaranteed to reach the bottom?** For a nicely bowl-shaped (**convex**) loss, essentially yes. For the wrinkled, multi-valleyed (**non-convex**) losses of deep learning, no — you reach *a* valley, not necessarily *the* valley. Understanding why that is usually fine in practice is part of what separates someone who can train a model from someone who can debug one.

## The Math

### Objective Functions and Loss Functions

An **objective function** is any function you are trying to make as large or as small as possible. When the goal is to minimize it and it measures error, we call it a **loss function** or **cost function**, usually written $L$.

The setup, with every symbol defined:

- $\mathbf{x}$ is an input (one data point), and $\mathbf{y}$ is its correct answer, the **label**.
- $ŷ$ (read "y-hat") is the model's prediction for that input. The hat means "estimated."
- $\mathbf{w}$ denotes the model's parameters — a single number in the simplest case, a vector $\mathbf{w} = [w_1, \dots, w_n]$ in general. The prediction depends on them: $ŷ = f(\mathbf{x}; \mathbf{w})$, read "f of x, parameterized by w."
- $L(w)$ is the loss: one number summarizing how wrong the predictions are across the whole training set, as a function of the parameters.

A concrete example you will meet properly in Part 3, **mean squared error**:


$$
L(\mathbf{w}) = (1/n) \sum _{i=1}^{n} ( y_i - ŷ_i )^2
$$


Reading it with the tools from earlier chapters: for each of the *n* training examples, take the gap between the true answer and the prediction, square it so that overshooting and undershooting are penalized identically and large errors count disproportionately, then average over all examples using the $\sum $ notation from the linear algebra chapter.

The key conceptual move — and it trips up nearly everyone the first time — is that **the loss is a function of the parameters, not of the data**. The data is fixed; you collected it and it is not going to change. What varies, and what we differentiate with respect to, is $\mathbf{w}$. When you picture the loss "landscape," the horizontal axes are parameter values and the vertical axis is the loss.

For this chapter we use a deliberately simple loss so that every number can be checked by hand:


$$
L(\mathbf{w}) = \mathbf{w}^2 - 4w + 5
$$


This has one parameter, *w*, and it is a parabola. Two facts about it will let us verify everything.

**Finding its exact minimum, step by step.**

**Step 1: Complete the square** — rewrite it so the *w* appears only once. We want $(\mathbf{w} - a)² + b$. Expanding $(\mathbf{w} - 2)²$ gives $w² - 4w + 4$, which matches the first two terms.

**Step 2:** Since $w² - 4w = (\mathbf{w} - 2)² - 4$, substitute: $\mathbf{L}(\mathbf{w}) = (\mathbf{w} - 2)² - 4 + 5 = (\mathbf{w} - 2)² + 1$.

**Step 3: Read off the minimum.** A square is never negative, so $(\mathbf{w} - 2)²$ is at least 0, and it equals 0 exactly when $\mathbf{w} = 2$. Therefore the smallest possible loss is $0 + 1 = 1$, achieved at $\mathbf{w} = 2$.

**Step 4: Confirm with calculus.** By the power and sum rules from the calculus chapter, $\mathbf{L}'(\mathbf{w}) = 2w - 4$. Setting the derivative to zero — the flat point — gives $2w - 4 = 0$, so $\mathbf{w} = 2$. And $\mathbf{L}(2) = 4 - 8 + 5 = 1$ ✓. Both routes agree: the true minimum is at $\mathbf{w}* = 2$ with $L = 1$.

Knowing the exact answer in advance is the point: every iteration of gradient descent below can be checked against it.

### Deriving Gradient Descent

**The update rule:**


$$
\mathbf{w} \leftarrow  \mathbf{w} - \alpha  \cdot  \nabla L(\mathbf{w})
$$


or, for a single parameter, $\mathbf{w} ← \mathbf{w} - \alpha  \cdot  \mathbf{L}'(\mathbf{w})$. The arrow means "replace the old value with this new value." The symbol *α* (Greek "alpha") is the **learning rate**, a small positive number you choose — typical values run from 0.0001 to 0.1.

**Derivation, step by step, from the gradient facts established in the calculus chapter.**

**Step 1:** We want to move from our current parameter values to new ones with a lower loss. So we need a direction to move in.

**Step 2:** The calculus chapter established that $\nabla \mathbf{L}(\mathbf{w})$ points in the direction of **steepest ascent** — the direction in which the loss increases fastest — and that its length is that fastest rate of increase.

**Step 3:** We want the loss to go *down*, not up, so we move in the exactly opposite direction: $-\nabla \mathbf{L}(\mathbf{w})$. This is the direction of steepest descent, and no other direction reduces the loss faster per unit of distance travelled.

**Step 4:** But we cannot take an arbitrarily long step in that direction. The gradient describes the slope *at the current point only*; move far enough and the landscape changes, and the direction that was downhill becomes uphill. So the step must be small: multiply by a small positive number *α*.

**Step 5:** Take the step by subtracting it from the current position: $w_{new} = w_{old} - \alpha  \nabla \mathbf{L}(w_{old})$. That is the update rule.

**Step 6:** Notice a useful automatic behavior. The step size is $\alpha $ times the *magnitude* of the gradient, and the gradient magnitude shrinks as you approach a flat minimum. So gradient descent naturally takes big strides when the slope is steep and far from the bottom, and small careful steps as it converges — without any extra machinery.

**Step 7:** Repeat until a stopping condition: the gradient is close to zero, the loss stops improving, or you hit a fixed budget of iterations. Each full pass is called an **iteration**, and when the whole training set is used to compute each gradient — as here — this is **batch gradient descent**.

### A Fully Worked Numeric Example

Minimize $\mathbf{L}(\mathbf{w}) = w² - 4w + 5$ starting from $w₀ = 5$, with learning rate $\alpha  = 0.1$. The gradient is $\mathbf{L}'(\mathbf{w}) = 2w - 4$. We know the answer is $\mathbf{w} = 2$, so we can watch it approach.

**Iteration 0 (starting point).**

**Step 1:** $w₀ = 5$.

**Step 2:** Compute the loss there: $\mathbf{L}(5) = 25 - 20 + 5 = 10$. (Cross-check with the completed square: $(5-2)² + 1 = 9 + 1 = 10$ ✓.) We start 3 units to the right of the minimum, with a loss of 10 versus the best possible 1.

**Iteration 1.**

**Step 1: Compute the gradient at the current point.** $\mathbf{L}'(5) = 2(5) - 4 = 10 - 4 = 6$. It is positive, meaning the loss increases as *w* increases — so we should decrease *w*. The update rule's minus sign handles that automatically.

**Step 2: Compute the step.** $\alpha  \times  gradient = 0.1 \times  6 = 0.6$.

**Step 3: Update.** $w₁ = 5 - 0.6 = 4.4$.

**Step 4: Compute the new loss.** $\mathbf{L}(4.4) = (4.4)² - 4(4.4) + 5 = 19.36 - 17.6 + 5 = 6.76$. (Check: $(4.4-2)² + 1 = 2.4² + 1 = 5.76 + 1 = 6.76$ ✓.) The loss dropped from 10 to 6.76.

**Iteration 2.**

**Step 1: Gradient at $w₁ = 4.4$.** $\mathbf{L}'(4.4) = 2(4.4) - 4 = 8.8 - 4 = 4.8$. Smaller than before — we are on gentler ground now.

**Step 2: Step size.** $0.1 \times  4.8 = 0.48$.

**Step 3: Update.** $w₂ = 4.4 - 0.48 = 3.92$.

**Step 4: New loss.** $(3.92 - 2)² + 1 = 1.92² + 1 = 3.6864 + 1 = 4.6864$.

**Iteration 3.**

**Step 1: Gradient at $w₂ = 3.92$.** $\mathbf{L}'(3.92) = 7.84 - 4 = 3.84$.

**Step 2: Step size.** $0.1 \times  3.84 = 0.384$.

**Step 3: Update.** $w₃ = 3.92 - 0.384 = 3.536$.

**Step 4: New loss.** $(3.536 - 2)² + 1 = 1.536² + 1 = 2.359296 + 1 = 3.359296$.

**Iteration 4.**

**Step 1: Gradient at $w₃ = 3.536$.** $\mathbf{L}'(3.536) = 7.072 - 4 = 3.072$.

**Step 2: Step size.** $0.1 \times  3.072 = 0.3072$.

**Step 3: Update.** $w₄ = 3.536 - 0.3072 = 3.2288$.

**Step 4: New loss.** $(3.2288 - 2)² + 1 = 1.2288² + 1 = 1.50994944 + 1 = 2.50994944$.

**The four iterations in one table:**

| iteration | *w* | gradient $2w-4$ | step $\alpha \cdot grad$ | loss $L(w)$ |
|---|---|---|---|---|
| 0 | 5.0 | 6.0 | 0.6 | 10.0 |
| 1 | 4.4 | 4.8 | 0.48 | 6.76 |
| 2 | 3.92 | 3.84 | 0.384 | 4.6864 |
| 3 | 3.536 | 3.072 | 0.3072 | 3.359296 |
| 4 | 3.2288 | 2.4576 | 0.24576 | 2.50994944 |

**Three things to notice.**

First, *w* is marching steadily from 5 toward the true minimum at 2, and the loss falls every single iteration.

Second, the steps are shrinking — 0.6, then 0.48, then 0.384, then 0.3072 — even though *α* never changed. This is the automatic slowdown from Step 6 of the derivation: the gradient shrinks near the minimum, so the steps do too.

Third, there is an exact pattern here worth extracting, because it explains everything about learning rates. Look at the distance from the minimum, $w_t - 2$: it goes `3, 2.4, 1.92, 1.536, 1.2288`. Each is 0.8 times the previous.

**Deriving that pattern, step by step.**

**Step 1:** The update is $w_{new} = \mathbf{w} - \alpha (2w - 4)$.

**Step 2:** Expand: $w_{new} = \mathbf{w} - 2\alpha \mathbf{w} + 4\alpha $.

**Step 3:** Subtract 2 from both sides to express things as distance from the minimum: $w_{new} - 2 = \mathbf{w} - 2\alpha \mathbf{w} + 4\alpha  - 2$.

**Step 4:** Group the terms: $= (1 - 2\alpha )\mathbf{w} + 4\alpha  - 2 = (1 - 2\alpha )\mathbf{w} - 2(1 - 2\alpha ) = (1 - 2\alpha )(\mathbf{w} - 2)$.

**Step 5:** So each iteration multiplies the distance from the minimum by the fixed factor $(1 - 2\alpha )$. With $\alpha  = 0.1$, that factor is $1 - 0.2 = 0.8$, exactly matching the observed sequence.

**Step 6:** After *t* iterations, $w_t - 2 = (1 - 2\alpha )^t \cdot  (w₀ - 2)$, and the loss is $\mathbf{L}(w_t) = (w_t - 2)² + 1$. This closed form lets us predict any iteration without simulating, and it is what the next section uses to compare learning rates.

### The Learning Rate

The learning rate *α* controls how far each step goes. Because our example has the exact contraction factor $(1 - 2\alpha )$, we can see precisely what different choices do. Convergence happens when the distance shrinks each step, i.e. when $|1 - 2\alpha | < 1$, which works out to $0 < \alpha  < 1$. Outside that range, it diverges.

**Case A: $\alpha  = 0.01$ — too small (undershooting).** The contraction factor is $1 - 0.02 = 0.98$. Re-running the same four iterations from $w₀ = 5$:

**Step 1:** Gradient at 5 is 6, step is $0.01 \times  6 = 0.06$, so $w₁ = 4.94$. Loss: $(2.94)² + 1 = 8.6436 + 1 = 9.6436$.

**Step 2:** Gradient at 4.94 is $9.88 - 4 = 5.88$, step `0.0588`, so $w₂ = 4.8812$. Loss: $(2.8812)² + 1 = 8.30131 + 1 = 9.30131$.

**Step 3:** Gradient at 4.8812 is `5.7624`, step `0.057624`, so $w₃ = 4.823576$. Loss: $(2.823576)² + 1 \approx  7.97258 + 1 = 8.97258$.

**Step 4:** Similarly $w₄ = 4.76710448$, loss $= (2.76710448)² + 1 \approx  8.65687$.

After four iterations we have crawled from 5.0 to 4.767, versus 3.229 with $\alpha  = 0.1$. The loss went from 10 to 8.66 instead of to 2.51. It *is* converging — $0.98^t$ does go to zero — but slowly: reaching within 0.01 of the minimum takes about 283 iterations at $\alpha  = 0.01$ versus about 26 at $\alpha  = 0.1$. In a real training run where each iteration costs a full pass over millions of examples, that difference is the difference between a one-hour job and a twelve-hour job.

**Case B: $\alpha  = 0.5$ — exactly right, for this particular problem.** The contraction factor is $1 - 1 = 0$. From Step 5 above, the distance from the minimum is multiplied by 0, so:

**Step 1:** Gradient at 5 is 6, step is $0.5 \times  6 = 3$, and $w₁ = 5 - 3 = 2$. **One iteration lands exactly on the minimum**, with loss 1.

This is a curiosity of a perfectly quadratic loss with one parameter, not something you can arrange in practice — but it makes the point that the ideal step size depends on the *curvature* of the loss, not just on its slope.

**Case C: $\alpha  = 1.0$ — too large (overshooting without diverging).** The contraction factor is $1 - 2 = -1$. The distance from the minimum keeps its size but flips sign every iteration:

**Step 1:** Gradient at 5 is 6, step is $1.0 \times  6 = 6$, so $w₁ = 5 - 6 = -1$. Loss: $(-1-2)² + 1 = 9 + 1 = 10$ — exactly where we started, but on the other side of the valley.

**Step 2:** Gradient at −1 is $-2 - 4 = -6$, step is $-6$, so $w₂ = -1 - (-6) = 5$. Loss 10 again.

**Step 3:** It now bounces between 5 and −1 forever, never improving. The loss curve in your training logs would be a flat line at 10, which looks like the model "isn't learning" when in fact it is stepping over the answer every single time.

**Case D: $\alpha  = 1.1$ — divergence.** The contraction factor is $1 - 2.2 = -1.2$, whose magnitude exceeds 1, so the distance from the minimum *grows* by 20% each step while flipping sign:

**Step 1:** Gradient at 5 is 6, step is $1.1 \times  6 = 6.6$, so $w₁ = 5 - 6.6 = -1.6$. Loss: $(-3.6)² + 1 = 12.96 + 1 = 13.96$ — *worse* than the starting loss of 10.

**Step 2:** Gradient at −1.6 is $-3.2 - 4 = -7.2$, step is $-7.92$, so $w₂ = -1.6 + 7.92 = 6.32$. Loss: $(4.32)² + 1 = 18.6624 + 1 = 19.6624$.

**Step 3:** Gradient at 6.32 is `8.64`, step `9.504`, so $w₃ = 6.32 - 9.504 = -3.184$. Loss: $(-5.184)² + 1 = 26.874 + 1 = 27.874$.

**Step 4:** $w₄ = 8.2208$, loss $(6.2208)² + 1 = 38.698 + 1 = 39.698$.

The parameter oscillates with growing amplitude and the loss climbs without bound. In a real run this shows up within a few dozen steps as a loss of `inf` or `NaN`, and it is the single most common symptom of a learning rate set too high.

**Summary of all four cases, after 4 iterations from $w₀ = 5$:**

| *α* | factor $1 - 2\alpha$ | `w₄` | $L(w₄)$ | behavior |
|---|---|---|---|---|
| 0.01 | 0.98 | 4.7671 | 8.6569 | converging, far too slowly |
| 0.1 | 0.8 | 3.2288 | 2.5099 | converging at a good rate |
| 0.5 | 0.0 | 2.0 | 1.0 | exact, hit in one step |
| 1.0 | −1.0 | 5.0 | 10.0 | oscillating, no progress ever |
| 1.1 | −1.2 | 8.2208 | 39.698 | diverging |

**Practical guidance.** Start around $\alpha  = 0.01$ (or `0.001` for neural networks) and watch the loss curve. A loss that decreases smoothly means *α* is reasonable. A loss that decreases painfully slowly means increase it, often by a factor of 3 or 10. A loss that jumps around, plateaus at a high value, or goes to `NaN` means decrease it, typically by a factor of 10. Part 5 covers **learning rate schedules**, which start large for fast early progress and shrink over time for careful final convergence, and **adaptive optimizers** like Adam, which effectively maintain a separate learning rate per parameter.

### Gradient Descent With More Than One Parameter

Nothing changes structurally — the gradient is just a vector now, and the update is a vector subtraction (both operations from the linear algebra chapter).

**Worked numeric example.** Minimize $\mathbf{L}(w₁, w₂) = w₁² + 10w₂²$ starting from `(1, 1)` with $\alpha  = 0.04$. The minimum is obviously at `(0, 0)` with loss 0.

**Step 1: Compute the two partial derivatives**, treating the other variable as a constant (calculus chapter): $\partial \mathbf{L}/\partial w₁ = 2w₁$ and $\partial \mathbf{L}/\partial w₂ = 20w₂$.

**Step 2: Evaluate the gradient at (1, 1).** $\nabla \mathbf{L} = [2(1), 20(1)] = [2, 20]$. The loss there is $1 + 10 = 11$.

**Step 3: Scale by the learning rate.** $\alpha  \nabla \mathbf{L} = 0.04 \times  [2, 20] = [0.08, 0.8]$.

**Step 4: Subtract to update.** $w₁ = 1 - 0.08 = 0.92$, and $w₂ = 1 - 0.8 = 0.2$. New loss: $0.92² + 10(0.2²) = 0.8464 + 0.4 = 1.2464$.

**Step 5: Second iteration.** $\nabla \mathbf{L} = [2(0.92), 20(0.2)] = [1.84, 4]$. Step: `[0.0736, 0.16]`. Update: $w₁ = 0.8464$, $w₂ = 0.04$. Loss: $0.71639 + 0.016 = 0.73239$.

**Step 6: Read the behavior off the numbers.** In the `w₂` direction the per-step contraction factor is $1 - \alpha (20) = 1 - 0.8 = 0.2$ — collapsing fast. In the `w₁` direction it is $1 - \alpha (2) = 1 - 0.08 = 0.92$ — barely moving. The same learning rate is aggressive for one parameter and timid for another, because the loss is 10× more curved in `w₂` than in `w₁`. This is called an **ill-conditioned** problem, and it is why raising *α* to speed up `w₁` would make `w₂` oscillate (at $\alpha  = 0.1$, `w₂`'s factor becomes $1 - 2 = -1$, the perpetual-bouncing case). Feature scaling (Part 2), momentum, and Adam (Part 5) all exist to address exactly this.

### Convex and Non-Convex Functions

A function is **convex** if a straight line drawn between any two points on its graph never dips below the graph — the intuitive picture being a single smooth bowl with no bumps. $\mathbf{L}(\mathbf{w}) = w² - 4w + 5$ is convex. So is $|\mathbf{w}|$. So is the loss of linear regression and of logistic regression.

Convexity buys one enormous guarantee, and it is worth stating precisely because so much rests on it:

> **For a convex function, any local minimum is also the global minimum.** There is only one bottom. If gradient descent reaches a flat point, it has reached the best answer available.

This is a **named classical result** of convex optimization theory; we take it as given (see Further Reading for a rigorous treatment). Note it does not promise you get there *quickly* — that still depends on the learning rate — only that there is nowhere wrong to end up.

A **non-convex** function has multiple valleys of differing depths, plateaus, and ridges. The loss surface of any neural network is wildly non-convex, because composing linear layers with nonlinear activations destroys convexity immediately.

The relevant vocabulary, all defined on a loss landscape:

- A **global minimum** is the lowest point anywhere — the best parameters that exist.
- A **local minimum** is a point lower than everything immediately around it, but not necessarily lowest overall. Gradient descent stops here, because the gradient is zero and the update rule produces no movement.
- A **saddle point** is a flat point that is a minimum in some directions and a maximum in others — like the center of a horse saddle, or a mountain pass. The gradient is zero here too, so gradient descent stalls, but this is not a minimum at all.
- A **plateau** is a large nearly-flat region where the gradient is tiny, so progress is glacially slow without being stopped.

**Worked numeric example of a non-convex function.** Let


$$
L(\mathbf{w}) = \mathbf{w}^4 - 4w^2 + \mathbf{w} + 5
$$


**Step 1: Differentiate** using the power and sum rules: $\mathbf{L}'(\mathbf{w}) = 4w³ - 8w + 1$.

**Step 2: Find the flat points** by setting $\mathbf{L}'(\mathbf{w}) = 0$. Solving $4w³ - 8w + 1 = 0$ numerically gives three roots: approximately $\mathbf{w} \approx  -1.4730$, $\mathbf{w} \approx  0.1260$, and $\mathbf{w} \approx  1.3470$.

**Step 3: Evaluate the loss at each.**
- $\mathbf{L}(-1.4730) = (-1.4730)⁴ - 4(-1.4730)² + (-1.4730) + 5 = 4.70769 - 8.67889 - 1.47300 + 5 \approx  -0.4442$.
- $\mathbf{L}(0.1260) = 0.00025 - 0.06350 + 0.12600 + 5 \approx  5.0627$.
- $\mathbf{L}(1.3470) = 3.29205 - 7.25761 + 1.34700 + 5 \approx  2.3814$.

**Step 4: Classify them.** The middle point is a local *maximum* (the loss is higher there than on either side). The outer two are both local minima, but they are not equal: the left one, at $\mathbf{w} \approx  -1.473$ with loss $\approx  -0.444$, is the **global** minimum; the right one, at $\mathbf{w} \approx  1.347$ with loss $\approx  2.381$, is merely a local minimum, about 2.83 units worse.

**Step 5: See how the starting point decides the outcome.** Start gradient descent at $w₀ = 2$: $\mathbf{L}'(2) = 32 - 16 + 1 = 17$, positive, so we move left, toward 1.347 — and we settle in the *worse* valley, because the local maximum at 0.126 acts as a wall we cannot climb. Start instead at $w₀ = -2$: $\mathbf{L}'(-2) = -32 + 16 + 1 = -15$, negative, so we move right, toward −1.473 — the global minimum. **Identical algorithm, identical learning rate, different answer, decided entirely by initialization.** This is why weight initialization (Part 4) is a real design decision and not an afterthought.

**Why deep learning works anyway.** Three empirical observations, stated as the practical folklore they are rather than as theorems:

1. In very high dimensions, true local minima are rare compared to saddle points. For a point to be a local minimum it must curve upward in *every one* of a million directions; for it to be a saddle, it need only curve down in one. Saddles are overwhelmingly more common, and unlike local minima they can be escaped, because there is a downhill direction available — the noise in stochastic gradient descent (Part 4) is usually enough to find it.
2. In large networks, most local minima that do exist turn out to have similar loss values, so landing in one rather than another costs little.
3. The goal is not actually the lowest training loss anyway — it is good performance on unseen data. A parameter setting that perfectly minimizes training loss is often *worse* on new data, a phenomenon called overfitting that Part 2 covers in depth.

So in practice: convexity is a comfort when you have it (linear and logistic regression, support vector machines), and its absence is survivable everywhere else.

## Where This Is Used in Machine Learning

**Training every model in this book.** Linear regression, logistic regression, support vector machines, neural networks, convolutional networks, transformers, and large language models are all trained by computing $\nabla \mathbf{L}(\mathbf{w})$ and applying $\mathbf{w} ← \mathbf{w} - \alpha \nabla \mathbf{L}(\mathbf{w})$. The loss function changes, the model changes, the scale changes; the loop does not.

**Stochastic and mini-batch gradient descent (Part 4).** Computing the gradient over an entire dataset of millions of examples for every single step is prohibitively slow. **Mini-batch gradient descent** estimates the gradient from a small random sample (typically 32 to 512 examples) each step. The estimate is noisy, but it is roughly a thousand times cheaper, and the noise turns out to help escape saddle points. This is what "batch size" means in every training script you will ever read.

**Backpropagation (Part 4).** Gradient descent needs $\nabla \mathbf{L}(\mathbf{w})$. For a deep network, computing it requires the chain rule from the calculus chapter, applied layer by layer from the output backward. Backprop computes the gradient; gradient descent consumes it. They are separate ideas that always appear together.

**Advanced optimizers (Part 5).** **Momentum** accumulates a running average of past gradients so the trajectory builds speed in consistent directions and damps oscillation in inconsistent ones — a direct fix for the ill-conditioned example above. **RMSProp** and **Adam** additionally maintain a per-parameter effective learning rate, which is why Adam is the default optimizer for most deep learning today. All of them are modifications of the update rule derived in this chapter.

**Learning rate schedules and warmup (Parts 5-6).** Large models are typically trained with a learning rate that ramps up over the first few thousand steps (warmup, which avoids the early divergence of Case D) and then decays (cosine or step decay, which gives the careful convergence of a small *α* at the end). Training a large language model without a schedule generally does not work.

**Debugging real training runs (Part 7).** The learning rate cases above map directly onto the loss curves you will stare at: a flat high curve suggests *α* too large (Case C) or a dead network; a slowly declining curve suggests *α* too small (Case A); `NaN` losses mean divergence (Case D) or numerical overflow. Diagnosing these quickly is a large part of practical ML engineering.

**Beyond model training.** Hyperparameter tuning, prompt optimization, neural architecture search, and reinforcement learning from human feedback are all optimization problems too, though they often use methods other than gradient descent because their objectives are not differentiable.

## Diagrams

**Diagram 1: One gradient descent step, and the loop it sits inside.** This is the training loop of every model in this book, with the concrete numbers of Iteration 1 from the worked example.

```mermaid
flowchart TD
    INIT["Initialize parameters<br/>w = 5 (chosen or random)"] --> FWD["FORWARD: compute predictions<br/>and the loss L(w) = w^2 - 4w + 5<br/>L(5) = 10"]
    FWD --> BWD["BACKWARD: compute the gradient<br/>L'(w) = 2w - 4<br/>L'(5) = 6"]
    BWD --> NEG["Negate it: downhill direction is -6"]
    NEG --> SCALE["Scale by the learning rate alpha = 0.1<br/>step = 0.1 x 6 = 0.6"]
    SCALE --> UPD["UPDATE: w = w - alpha x gradient<br/>w = 5 - 0.6 = 4.4"]
    UPD --> CHECK{"Stop?<br/>gradient near zero, loss plateaued,<br/>or iteration budget spent"}
    CHECK -->|"no: loss fell 10 to 6.76, keep going"| FWD
    CHECK -->|"yes"| DONE["Return the final parameters<br/>converging toward w = 2, L = 1"]
```

**Diagram 2: How the learning rate changes the trajectory.** Same loss, same starting point, four different values of *α*.

```mermaid
flowchart TD
    START["Start at w = 5, true minimum at w = 2<br/>Each step multiplies the distance<br/>from the minimum by (1 - 2 alpha)"]
    START --> A["alpha = 0.01<br/>factor 0.98"]
    START --> B["alpha = 0.1<br/>factor 0.8"]
    START --> C["alpha = 1.0<br/>factor -1.0"]
    START --> D["alpha = 1.1<br/>factor -1.2"]
    A --> A1["5.0 to 4.94 to 4.881 to 4.824 to 4.767<br/>TOO SMALL: creeping downhill.<br/>Needs about 283 steps to arrive."]
    B --> B1["5.0 to 4.4 to 3.92 to 3.536 to 3.229<br/>GOOD: steady progress,<br/>steps shrink automatically near the bottom."]
    C --> C1["5.0 to -1.0 to 5.0 to -1.0<br/>TOO LARGE: leaps over the valley,<br/>bounces forever, loss stuck at 10."]
    D --> D1["5.0 to -1.6 to 6.32 to -3.18 to 8.22<br/>DIVERGING: overshoots by more each time,<br/>loss 10 to 13.96 to 19.66 to 27.87 to 39.70,<br/>ends as inf or NaN."]
    A1 --> FIX["Diagnose from the loss curve:<br/>slow decline = raise alpha (x3 or x10)<br/>flat or spiky or NaN = lower alpha (x0.1)"]
    B1 --> FIX
    C1 --> FIX
    D1 --> FIX
```

**Diagram 3: Convex versus non-convex loss surfaces.** A schematic map of what kinds of flat points exist and what gradient descent does at each.

```mermaid
flowchart TD
    Q{"What shape is the loss surface?"}
    Q -->|"CONVEX: a single bowl<br/>e.g. L = w^2 - 4w + 5,<br/>linear and logistic regression"| CVX["Exactly one flat point,<br/>at the bottom"]
    Q -->|"NON-CONVEX: many valleys and ridges<br/>e.g. L = w^4 - 4w^2 + w + 5,<br/>every neural network"| NCV["Several flat points<br/>of different kinds"]
    CVX --> CVX1["GUARANTEE: any local minimum<br/>is THE global minimum.<br/>Wherever you start, you end up<br/>at the same best answer."]
    NCV --> G["GLOBAL MINIMUM<br/>w = -1.473, loss = -0.444<br/>the best answer that exists"]
    NCV --> L["LOCAL MINIMUM<br/>w = 1.347, loss = 2.381<br/>gradient is 0, descent halts here,<br/>but a better valley exists elsewhere"]
    NCV --> SP["SADDLE POINT<br/>a minimum along some directions,<br/>a maximum along others.<br/>Gradient is 0, progress stalls,<br/>but escape is possible"]
    NCV --> PL["PLATEAU<br/>gradient is tiny but nonzero,<br/>training crawls without stopping"]
    G --> WHICH["Which one you reach is decided by<br/>WHERE YOU START: initialization matters.<br/>From w = -2 you reach the global minimum;<br/>from w = +2 you reach the local one."]
    L --> WHICH
    SP --> ESC["In high dimensions saddles vastly<br/>outnumber true local minima, and the<br/>noise in mini-batch gradients usually<br/>shakes the trajectory free of them"]
```

## From-Scratch Implementation

Batch gradient descent in pure Python — no NumPy, no libraries. Every printed number matches the hand computations in The Math section, so this doubles as a check on the arithmetic above.

```python
"""Batch gradient descent from scratch: pure Python, no imports."""


# ---------------------------------------------------------------------------
# The objective and its gradient
# ---------------------------------------------------------------------------

def loss(w):
    """L(w) = w^2 - 4w + 5.  Minimum: L(2) = 1."""
    return w ** 2 - 4 * w + 5


def gradient(w):
    """L'(w) = 2w - 4, by the power and sum rules."""
    return 2 * w - 4


# ---------------------------------------------------------------------------
# The optimizer
# ---------------------------------------------------------------------------

def gradient_descent(loss_fn, grad_fn, w_start, learning_rate,
                     n_iterations=10, tolerance=1e-8, verbose=True):
    """Minimize loss_fn by repeatedly stepping against the gradient.

    Returns (final_w, history) where history is a list of
    (iteration, w, gradient, loss) tuples.

    Bookkeeping convention, matching the table in The Math section: each row
    reports the CURRENT w, the gradient AT that w, and the step that is about
    to be taken FROM it. So row t's gradient is what produces row t+1's w.
    """
    w = w_start

    def report(i, w):
        g = grad_fn(w)                 # which way is uphill, and how steeply
        step = learning_rate * g       # scale it down so we do not overshoot
        if verbose:
            print(f"  {i:>4} {w:>14.8f} {g:>14.8f} {step:>12.8f} {loss_fn(w):>16.8f}")
        return (i, w, g, loss_fn(w)), g, step

    if verbose:
        print(f"  {'iter':>4} {'w':>14} {'gradient':>14} {'step':>12} {'loss':>16}")

    row, g, step = report(0, w)
    history = [row]

    for i in range(1, n_iterations + 1):
        w = w - step                   # move DOWNHILL: subtract
        row, g, step = report(i, w)
        history.append(row)

        # Stop early if the gradient is essentially zero: we are at a flat point.
        if abs(g) < tolerance:
            if verbose:
                print(f"  converged after {i} iterations (gradient below tolerance)")
            break

    return w, history


if __name__ == "__main__":
    print("The true minimum is at w = 2 with loss = 1.\n")

    print("=== alpha = 0.1 : a good learning rate ===")
    gradient_descent(loss, gradient, w_start=5.0, learning_rate=0.1, n_iterations=4)

    print("\n=== alpha = 0.01 : too small, converges too slowly ===")
    gradient_descent(loss, gradient, w_start=5.0, learning_rate=0.01, n_iterations=4)

    print("\n=== alpha = 0.5 : lands exactly on the minimum in one step ===")
    gradient_descent(loss, gradient, w_start=5.0, learning_rate=0.5, n_iterations=2)

    print("\n=== alpha = 1.0 : overshoots and oscillates forever ===")
    gradient_descent(loss, gradient, w_start=5.0, learning_rate=1.0, n_iterations=4)

    print("\n=== alpha = 1.1 : diverges, loss grows without bound ===")
    gradient_descent(loss, gradient, w_start=5.0, learning_rate=1.1, n_iterations=4)

    print("\n=== alpha = 0.1, run to convergence ===")
    final_w, history = gradient_descent(loss, gradient, w_start=5.0,
                                        learning_rate=0.1, n_iterations=100,
                                        verbose=False)
    print(f"  after {len(history) - 1} iterations: w = {final_w:.10f}, "
          f"loss = {loss(final_w):.10f}")
    print("  (true answer: w = 2, loss = 1)")

    # ----------------------------------------------------------------------
    # Two parameters: same algorithm, gradient is now a list
    # ----------------------------------------------------------------------
    print("\n=== Two parameters: L(w1, w2) = w1^2 + 10*w2^2 ===")

    def loss_2d(w):
        return w[0] ** 2 + 10 * w[1] ** 2

    def gradient_2d(w):
        return [2 * w[0], 20 * w[1]]      # the two partial derivatives

    w = [1.0, 1.0]
    alpha = 0.04
    print(f"  {'iter':>4} {'w1':>12} {'w2':>12} {'loss':>14}")
    print(f"  {0:>4} {w[0]:>12.6f} {w[1]:>12.6f} {loss_2d(w):>14.6f}")
    for i in range(1, 6):
        g = gradient_2d(w)
        w = [w[j] - alpha * g[j] for j in range(len(w))]   # vector update
        print(f"  {i:>4} {w[0]:>12.6f} {w[1]:>12.6f} {loss_2d(w):>14.6f}")
    print("  Note w2 collapses fast (factor 0.2 per step) while w1 crawls")
    print("  (factor 0.92 per step): one learning rate, two very different")
    print("  behaviors, because the loss is 10x more curved in w2.")

    # ----------------------------------------------------------------------
    # A non-convex objective: where you start decides where you land
    # ----------------------------------------------------------------------
    print("\n=== Non-convex: L(w) = w^4 - 4w^2 + w + 5 ===")

    def loss_nc(w):
        return w ** 4 - 4 * w ** 2 + w + 5

    def grad_nc(w):
        return 4 * w ** 3 - 8 * w + 1

    for start in [-2.0, 0.0, 2.0, 0.5]:
        final, _ = gradient_descent(loss_nc, grad_nc, start, 0.01,
                                    n_iterations=2000, verbose=False)
        print(f"  start w={start:>5}  ->  final w={final:>9.5f}, "
              f"loss={loss_nc(final):>9.5f}")
    print("  Same algorithm, same learning rate, different answers.")
    print("  The global minimum is near w = -1.47300 with loss -0.44419.")
```

Running this reproduces the tables in The Math section exactly: with $\alpha  = 0.1$ the parameter goes $5 \rightarrow  4.4 \rightarrow  3.92 \rightarrow  3.536 \rightarrow  3.2288$ with losses $10 \rightarrow  6.76 \rightarrow  4.6864 \rightarrow  3.359296 \rightarrow  2.50994944$; with $\alpha  = 1.0$ it bounces between 5 and −1 with the loss pinned at 10; with $\alpha  = 1.1$ the loss climbs $10 \rightarrow  13.96 \rightarrow  19.6624 \rightarrow  27.874 \rightarrow  39.698$. The non-convex run lands at $\mathbf{w} \approx  -1.47300$ (loss $-0.44419$, the global minimum) when started from −2 or 0, and at $\mathbf{w} \approx  1.34700$ (loss `2.38144`) when started from 2 or 0.5 — the worse valley.

## Library Implementation

In practice you never hand-write the update rule. PyTorch computes the gradient for you (autograd, from the calculus chapter) and an optimizer object applies the step. SciPy offers classical optimizers for the non-machine-learning cases.

```python
# pip install torch scipy numpy
import torch
import numpy as np
from scipy.optimize import minimize

# --- The same problem in PyTorch ------------------------------------------
# This is the exact structure of every training loop in Parts 4-6.

w = torch.tensor([5.0], requires_grad=True)     # the parameter to be learned
optimizer = torch.optim.SGD([w], lr=0.1)        # SGD == the update rule above

print(f"{'iter':>4} {'w':>12} {'gradient':>12} {'loss':>12}")
for i in range(5):
    optimizer.zero_grad()                # clear gradients left from last step
    loss = w ** 2 - 4 * w + 5            # FORWARD: compute the loss
    loss.backward()                      # BACKWARD: fills w.grad via chain rule
    print(f"{i:>4} {w.item():>12.6f} {w.grad.item():>12.6f} {loss.item():>12.6f}")
    optimizer.step()                     # UPDATE: w = w - lr * w.grad

# Output matches the hand computation:
#    0     5.000000     6.000000    10.000000
#    1     4.400000     4.800000     6.760000
#    2     3.920000     3.840000     4.686400
#    3     3.536000     3.072000     3.359296
#    4     3.228800     2.457600     2.509949

# zero_grad() is mandatory: PyTorch ACCUMULATES gradients into .grad rather
# than overwriting them. Forgetting it is a classic bug that makes the
# effective learning rate grow every step until training diverges.

# --- Swapping in a better optimizer is a one-line change ------------------
for name, make_opt in [
    ("SGD",          lambda p: torch.optim.SGD(p, lr=0.1)),
    ("SGD+momentum", lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9)),
    ("Adam",         lambda p: torch.optim.Adam(p, lr=0.1)),
]:
    w = torch.tensor([5.0], requires_grad=True)
    opt = make_opt([w])
    for _ in range(50):
        opt.zero_grad()
        (w ** 2 - 4 * w + 5).backward()
        opt.step()
    print(f"{name:>14}: w after 50 steps = {w.item():.6f}   (target 2.0)")

# --- A learning rate schedule ---------------------------------------------
w = torch.tensor([5.0], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.3)
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)  # decay 10%/step
for i in range(10):
    opt.zero_grad()
    (w ** 2 - 4 * w + 5).backward()
    opt.step()
    sched.step()                          # shrink the learning rate
    if i % 3 == 0:
        print(f"step {i}: lr={sched.get_last_lr()[0]:.5f}, w={w.item():.6f}")
# Large steps early for fast progress, small steps later for precision --
# the standard recipe for training large models.

# --- The multi-parameter, ill-conditioned problem -------------------------
w = torch.tensor([1.0, 1.0], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.04)
for _ in range(5):
    opt.zero_grad()
    (w[0] ** 2 + 10 * w[1] ** 2).backward()
    opt.step()
print("SGD on an ill-conditioned loss:", w.detach().numpy())
# [0.659082 0.00032]  <- w1 has barely moved, w2 is essentially done

# --- SciPy, for classical (non-ML) optimization ---------------------------
result = minimize(fun=lambda w: w[0] ** 2 - 4 * w[0] + 5,
                  x0=np.array([5.0]),
                  jac=lambda w: np.array([2 * w[0] - 4]),   # the gradient
                  method="BFGS")
print(result.x, result.fun)     # [2.] 1.0  -- exact, in a handful of steps
# BFGS uses curvature information, so it needs no learning rate at all. It is
# excellent for a few thousand parameters and unusable for a few billion,
# which is why deep learning uses gradient descent variants instead.
```

The important thing to see is that `optimizer.step()` is exactly $\mathbf{w} ← \mathbf{w} - \alpha \nabla \mathbf{L}(\mathbf{w})$ — the three lines $zero_{grad}()$, `backward()`, `step()` are the loop from this chapter, and you will type them in every training script from Part 4 onward.

## Exercises

1. **Two iterations of gradient descent by hand.** Minimize $\mathbf{L}(\mathbf{w}) = 3w² - 12w + 7$ starting from $w₀ = 6$ with $\alpha  = 0.05$. Compute the gradient, the step, the new parameter, and the new loss for two full iterations. Then find the exact minimum algebraically and say how far you got.

   **Answer.**
   **Step 1: Differentiate.** $\mathbf{L}'(\mathbf{w}) = 6w - 12$ (power rule on $3w^2$ gives `6w`; on $-12w$ gives $-12$; the constant 7 gives 0).
   **Step 2: Starting loss.** $\mathbf{L}(6) = 3(36) - 72 + 7 = 108 - 72 + 7$ = **43**.
   **Iteration 1, Step 1:** Gradient: $\mathbf{L}'(6) = 36 - 12$ = **24**.
   **Iteration 1, Step 2:** Step: $0.05 \times  24$ = **1.2**.
   **Iteration 1, Step 3:** Update: $w₁ = 6 - 1.2$ = **4.8**.
   **Iteration 1, Step 4:** New loss: $3(4.8²) - 12(4.8) + 7 = 3(23.04) - 57.6 + 7 = 69.12 - 57.6 + 7$ = **18.52**.
   **Iteration 2, Step 1:** Gradient: $\mathbf{L}'(4.8) = 28.8 - 12$ = **16.8**.
   **Iteration 2, Step 2:** Step: $0.05 \times  16.8$ = **0.84**.
   **Iteration 2, Step 3:** Update: $w₂ = 4.8 - 0.84$ = **3.96**.
   **Iteration 2, Step 4:** New loss: $3(15.6816) - 47.52 + 7 = 47.0448 - 47.52 + 7$ = **6.5248**.
   **Step 5: Exact minimum.** Set $6w - 12 = 0$, so $\mathbf{w}*$ = **2**, and $\mathbf{L}(2) = 12 - 24 + 7$ = **−5**.
   **Step 6: Assessment.** In two iterations the loss fell from 43 to 6.52, and *w* moved from 6 to 3.96 — better than halfway to the target of 2 (distance went from 4 to 1.96). The contraction factor here is $1 - \alpha (6) = 1 - 0.3 = 0.7$ per step, and indeed $4 \times  0.7 = 2.8$ (giving $w₁ = 4.8$) and $2.8 \times  0.7 = 1.96$ (giving $w₂ = 3.96$) ✓.

2. **Diagnosing a learning rate.** For the loss in Exercise 1, the per-step contraction factor is $1 - 6\alpha $. (a) For which values of *α* does gradient descent converge? (b) What value converges fastest, and why? (c) Describe what you would see in the loss curve for $\alpha  = 1/3$ and for $\alpha  = 0.4$.

   **Answer.**
   (a) Convergence requires the distance to the minimum to shrink each step: $|1 - 6\alpha | < 1$. That means $-1 < 1 - 6\alpha  < 1$. The right inequality gives $\alpha  > 0$; the left gives $6\alpha  < 2$, so $\alpha  < 1/3$. Therefore **$0 < \alpha  < 1/3$**.
   (b) Fastest is $\alpha  = 1/6$, which makes the factor $1 - 1 = 0$ — the distance is multiplied by zero, so it **reaches the exact minimum in a single step**. Note the pattern: the ideal *α* is 1 divided by the second derivative ($\mathbf{L}''(\mathbf{w}) = 6$ here), which is a measure of the loss's curvature. Steeper curvature needs a smaller learning rate.
   (c) At $\alpha  = 1/3$ the factor is exactly $-1$: the parameter bounces between two points equidistant from the minimum forever, and the **loss curve is a perfectly flat horizontal line** at its initial value — easy to misread as "the model isn't learning" when the real cause is overshooting. At $\alpha  = 0.4$ the factor is $1 - 2.4 = -1.4$, whose magnitude exceeds 1, so it **diverges**: the loss grows roughly by a factor of $1.4² \approx  1.96$ each step, reaching `inf` and then `NaN` within a few dozen iterations.

3. **Convex versus non-convex, and why initialization matters.** Consider $\mathbf{L}(\mathbf{w}) = w⁴ - 4w² + \mathbf{w} + 5$ from The Math section, whose flat points are near $\mathbf{w} \approx  -1.473$ (loss ≈ −0.444), $\mathbf{w} \approx  0.126$ (loss ≈ 5.063), and $\mathbf{w} \approx  1.347$ (loss ≈ 2.381). (a) Classify each flat point. (b) If you run gradient descent from $w₀ = 3$, where does it end up, and is that the best answer? (c) Name two practical techniques that mitigate this problem, and explain in one sentence why deep networks with millions of parameters suffer from it less than this one-parameter example suggests.

   **Answer.**
   (a) $\mathbf{w} \approx  -1.473$ is the **global minimum** (lowest loss anywhere, −0.444). $\mathbf{w} \approx  1.347$ is a **local minimum** — lower than its immediate neighbors but about 2.83 worse than the global one. $\mathbf{w} \approx  0.126$ is a **local maximum**: the loss is higher there than on either side, so gradient descent flees it rather than settling. All three have zero gradient, which shows that "gradient is zero" alone does not tell you what kind of point you are at.
   (b) $\mathbf{L}'(3) = 4(27) - 24 + 1 = 108 - 24 + 1 = 85$, strongly positive, so the first step moves left. It keeps descending until the gradient hits zero at $\mathbf{w} \approx  1.347$, and stops. **That is the local minimum, not the global one** — it is stuck, because reaching the better valley would require climbing over the local maximum at 0.126, and gradient descent never moves uphill.
   (c) Practical mitigations: **random restarts** (run training from several different random initializations and keep the best result), and **stochastic/mini-batch gradient descent** whose gradient noise can jog the trajectory out of shallow traps; **momentum**, which carries velocity through small bumps, and **learning rate warmup/decay** schedules also help. Why high dimensions help: for a point to be a genuine local minimum, the loss must curve upward in *every one* of the millions of parameter directions simultaneously; if even one direction curves down, it is a saddle point with an escape route available. Such unanimous upward curvature is vanishingly unlikely, so high-dimensional loss surfaces are dominated by escapable saddle points rather than by traps.

4. **Conceptual: reading a loss curve.** For each observed training behavior, name the most likely cause and the fix. (a) The loss decreases smoothly for 100 steps then suddenly becomes `NaN`. (b) The loss drops from 2.3 to 2.29 over 10,000 steps and stops there. (c) The loss oscillates up and down between 1.8 and 2.4 without trending down. (d) The training loss goes to near zero but the validation loss rises.

   **Answer.**
   (a) Almost always the learning rate is slightly too large: the run was marginally stable until it hit a steeper region of the loss surface, where one big step launched the parameters far out, and the loss overflowed to infinity and then `NaN`. Fix: lower *α* by roughly 10×, add gradient clipping (cap the gradient's L2 norm, using the norm from the linear algebra chapter), and check for numerically unstable operations like $\log (0)$ or division by a near-zero value.
   (b) The learning rate is far too small (Case A), or the gradients are vanishing (the sigmoid-derivative problem from the calculus chapter). Note that 2.3 is suspicious in itself: $ln(10) \approx  2.303$ is exactly the cross-entropy loss of a 10-class classifier that is guessing uniformly, meaning the model has learned nothing at all. Fix: raise *α* by 3-10×, verify the gradients are not near zero, check the data is actually reaching the model, and switch to ReLU-family activations.
   (c) The learning rate is too large but not catastrophically so (between Case C and Case D) — each step overshoots the valley. It can also mean the batch size is too small, making the gradient estimate noisy. Fix: lower *α*, raise the batch size, or add momentum to average out the oscillation.
   (d) Not an optimization problem at all — this is **overfitting**. The model is memorizing training examples rather than learning generalizable patterns, so it is succeeding at exactly the objective you specified while failing at the one you wanted. Fix: regularization (the L1/L2 norms from the linear algebra chapter), more data, a smaller model, dropout, or early stopping. Part 2 covers this in full.

5. **Coding exercise.** Implement $gradient_{descent}_with_{history}(grad_{fn}, w_{start}, alpha, n_{iters})$ in pure Python, then write $find_{stable}_learning_{rates}(alphas)$ that runs it for several learning rates on $\mathbf{L}(\mathbf{w}) = w² - 4w + 5$ from $w₀ = 5$ and classifies each run as `"converged"`, `"oscillating"`, or `"diverged"` based on the observed loss history — not by using the $(1 - 2\alpha )$ formula, which will not exist for a real model. Test on `[0.001, 0.01, 0.1, 0.5, 0.9, 1.0, 1.1, 2.0]`.

   **Answer.**

   ```python
   def loss(w):
       return w ** 2 - 4 * w + 5

   def grad(w):
       return 2 * w - 4


   def gradient_descent_with_history(grad_fn, w_start, alpha, n_iters):
       w = w_start
       history = [w]
       for _ in range(n_iters):
           w = w - alpha * grad_fn(w)
           if abs(w) > 1e10:          # bail out before overflowing to inf
               break
           history.append(w)
       return history


   def classify_run(losses, tol=1e-9):
       """Classify a run from its loss history alone."""
       if losses[-1] > losses[0] * 1.01:
           return "diverged"
       # The subtle case is alpha = 1.0, where w bounces 5, -1, 5, -1, ...
       # The LOSS is then a flat line at 10 -- it never changes, so "the loss
       # stopped changing" on its own would wrongly read as converged. The
       # missing test is whether the run ever made any PROGRESS at all.
       improved = losses[-1] < losses[0] - tol
       if not improved:
           # Flat, but flat at the value we started with: every step is being
           # undone by the next one. That is oscillation, not convergence.
           return "oscillating"
       # It did improve. If the loss has also stopped changing, it has settled.
       if abs(losses[-1] - losses[-2]) < tol:
           return "converged"
       # Improving but still moving: also heading for convergence, just not
       # there yet within the iteration budget.
       return "converged"


   def find_stable_learning_rates(alphas, n_iters=200):
       results = {}
       for alpha in alphas:
           history = gradient_descent_with_history(grad, 5.0, alpha, n_iters)
           losses = [loss(w) for w in history]
           verdict = classify_run(losses)
           results[alpha] = verdict
           final_w = history[-1]
           print(f"  alpha={alpha:<6} final w={final_w:>14.6f} "
                 f"final loss={losses[-1]:>14.6f}  -> {verdict}")
       return results


   find_stable_learning_rates([0.001, 0.01, 0.1, 0.5, 0.9, 1.0, 1.1, 2.0])
   ```

   Expected results and why each occurs:
   - $\alpha  = 0.001$ — after 200 iterations $\mathbf{w} \approx  4.0102$, loss $\approx  5.0407$. Still descending but nowhere near done; a stricter classifier that required reaching the minimum would call this "too slow." Contraction factor 0.998.
   - $\alpha  = 0.01$ — $\mathbf{w} \approx  2.0528$, loss $\approx  1.0028$. Converging properly, just slowly. Factor 0.98.
   - $\alpha  = 0.1$ — $\mathbf{w} = 2.000000$, loss $= 1.000000$. **Converged.** Factor 0.8.
   - $\alpha  = 0.5$ — $\mathbf{w} = 2.0$ exactly after one step. **Converged.** Factor 0.
   - $\alpha  = 0.9$ — factor $-0.8$: it overshoots past the minimum every step but by a shrinking amount, so it still **converges**, in a zig-zag. This case is instructive: convergence does not require monotone approach.
   - $\alpha  = 1.0$ — factor $-1$: bounces between 5 and −1 forever, loss pinned at 10. **Oscillating.**
   - $\alpha  = 1.1$ — factor $-1.2$: **diverged**, $|\mathbf{w}|$ exceeds 1e10 and the loop bails out.
   - $\alpha  = 2.0$ — factor $-3$: **diverged** far faster.

   The general lesson: for this loss, convergence requires $0 < \alpha  < 1$, and the classifier detects that from the loss history alone. In a real model you have no formula for the stable range, so you run exactly this experiment — a **learning rate sweep** — over a logarithmic grid and pick a value a few times below wherever divergence begins.

6. **Conceptual: why not just solve for the minimum?** For $\mathbf{L}(\mathbf{w}) = w² - 4w + 5$ we found the answer exactly by setting $\mathbf{L}'(\mathbf{w}) = 0$. Explain why that approach is not used to train neural networks, giving two distinct reasons.

   **Answer.**
   **Reason 1: no closed-form solution exists.** Setting the gradient to zero gives a system of equations — one per parameter — and for a neural network those equations are nonlinear (because of the activation functions) and coupled across layers. There is no algebraic formula that solves such a system. Even for the convex case of logistic regression, setting the gradient to zero produces a transcendental equation with no closed form, which is why logistic regression is *also* trained by gradient descent despite having a single global optimum.
   **Reason 2: the scale is prohibitive even when a formula does exist.** Linear regression *does* have a closed form, $\mathbf{w} = (XᵀX)^(-1)Xᵀy$ from the linear algebra chapter, but it requires inverting a $d \times  d$ matrix where *d* is the number of features. Matrix inversion costs roughly $d^3$ operations, so at $d = 100,000$ that is $10^15$ operations plus a $10^10$-entry matrix that will not fit in memory — and it fails outright if any features are collinear, since the matrix is then singular. Gradient descent, by contrast, costs one gradient evaluation per step, scales linearly in the number of parameters, needs memory proportional to the parameters rather than their square, and tolerates redundant features.
   **A third reason, worth knowing:** solving $\nabla \mathbf{L} = 0$ finds *every* flat point — minima, maxima, and saddles alike — with no indication of which is which, whereas gradient descent moves downhill by construction and can only stop at a minimum or a saddle, never a maximum.

## Key Takeaways

- A **loss function** $L(w)$ measures how wrong a model is, as a function of its **parameters** — not of its data. Training means finding the parameters that minimize it.
- **Gradient descent** is $\mathbf{w} ← \mathbf{w} - \alpha \nabla \mathbf{L}(\mathbf{w})$: compute the gradient, negate it to face downhill, scale it by the learning rate, and subtract. That single line trains every model in this book, from two parameters to two hundred billion.
- Steps automatically shrink near a minimum, because the gradient's magnitude shrinks there. No extra machinery is needed for that.
- The **learning rate** *α* decides everything about the run. Too small: correct but impractically slow. Too large: overshooting, oscillation, or outright divergence to `NaN`. In the worked example, $\mathbf{L}(\mathbf{w}) = w² - 4w + 5$ multiplies the distance to the optimum by $(1 - 2\alpha )$ per step, converging when $0 < \alpha  < 1$, hitting the answer in one step at $\alpha  = 0.5$, oscillating forever at $\alpha  = 1.0$, and diverging at $\alpha  = 1.1$.
- Diagnose *α* from the loss curve: a slow steady decline means raise it; a flat, spiky, or `NaN` curve means lower it.
- With several parameters, nothing changes structurally — the gradient is a vector and the update is a vector subtraction — but a single *α* can be aggressive for one parameter and timid for another when the loss is more curved in some directions than others. That **ill-conditioning** is what feature scaling, momentum, and Adam address.
- A **convex** loss is a single bowl: any local minimum is the global minimum, so where you start does not matter. Linear and logistic regression are convex.
- A **non-convex** loss has several valleys, plus **saddle points** and **plateaus** where the gradient is also zero or near zero. Neural network losses are non-convex, so the starting point (initialization) genuinely changes the outcome. In high dimensions this hurts less than expected: saddle points vastly outnumber true local minima, and mini-batch noise usually escapes them.
- Solving $\nabla \mathbf{L} = 0$ algebraically is not an alternative: for neural networks no closed form exists, and where one does (linear regression) it costs $d^3$ operations and breaks on collinear features.

## Further Reading

- **Stephen Boyd and Lieven Vandenberghe, *Convex Optimization*** (free online) — the standard reference on convexity, including the rigorous version of the "every local minimum is global" result stated without proof in this chapter. Chapters 1-3 and 9 are the relevant ones.
- **Sebastian Ruder, "An Overview of Gradient Descent Optimization Algorithms"** ($ruder.io/optimizing-gradient-descent/$) — a clear, compact survey of momentum, Nesterov acceleration, Adagrad, RMSProp, and Adam, all built on the update rule derived here. The natural next step after this chapter.
- **Goodfellow, Bengio, and Courville, *Deep Learning*, Chapter 8 ("Optimization for Training Deep Models")** — why deep learning optimization differs from classical optimization, including the saddle-point argument and practical learning rate guidance.
- **Kingma and Ba, "Adam: A Method for Stochastic Optimization" (2014)** — the original paper for the optimizer you will use by default in Parts 4-6; readable once this chapter's update rule is familiar.
- **The PyTorch optimization documentation** (`pytorch.org/docs/stable/optim.html`) — the catalog of available optimizers and learning rate schedulers, with the API you will use in every training script from Part 4 onward.
