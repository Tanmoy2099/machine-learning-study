# Logistic Regression

## Intuition

Despite the name, logistic regression is a **classification** algorithm. The name is a historical accident: it regresses (fits a line to) the *log-odds* of a class, and then converts that line into a probability. Once you see that, the name stops being confusing and starts being descriptive.

### Why not just use linear regression?

The obvious idea is to encode the classes as 0 and 1 and fit a line. Here are eight students, $\mathbf{x}$ = hours studied, $\mathbf{y}$ = 1 if they passed:

| Hours | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Passed | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |

Least squares (using the machinery of [Linear Regression](01-linear-regression.md)) gives $ŷ = 0.1905x - 0.3571$, whose predictions are:


$$
\mathbf{x}:  1       2      3      4      5      6      7      8
ŷ: -0.167  0.024  0.214  0.405  0.595  0.786  0.976  1.167
$$


Threshold at 0.5 and it classifies all eight correctly — the boundary sits at exactly $\mathbf{x} = 4.5$. So what is wrong?

**Problem 1: the outputs are not probabilities.** The student who studied 1 hour has a predicted pass "probability" of **−0.167**, and the one who studied 8 hours gets **1.167**. Negative probabilities and probabilities above 1 are meaningless, and there is no threshold or rescaling that fixes it in general, because a line is unbounded — push $\mathbf{x}$ far enough and the prediction goes to ±∞.

**Problem 2: points far from the boundary drag the line around.** Add one more student who studied **20 hours** and passed. This example is not just correct under the old model, it is *emphatically* correct — and yet re-fitting gives $ŷ = 0.0583x + 0.1930$, whose decision boundary has moved from 4.5 out to **5.27**. The five-hour student, who genuinely passed, is now predicted at 0.484 and classified as a failure. **Adding a correctly-classified, obviously-true example broke the model.** Least squares is trying to make $ŷ$ numerically close to 20's target of 1, and the only way to do that with a line is to flatten it, which sacrifices the students near the boundary — the only ones the decision actually depends on.

Both problems have one root cause: squared error measures the distance from a *number*, but classification does not care how far past the boundary a confident correct prediction lands. We need an output that is squashed into `[0, 1]` and a loss that stops rewarding extra confidence once a point is already right.

### The fix, in two moves

**Move 1: squash the output.** Keep the linear part — compute a score $\mathbf{z} = wᵀx$, exactly as in linear regression — but then pass it through the **sigmoid** function $\sigma (\mathbf{z}) = 1/(1 + e^{-\mathbf{z}})$, which maps all of $(-∞, ∞)$ onto `(0, 1)`, is smooth, and gives $\sigma (0) = 0.5$. Now the output is a legitimate probability, $\mathbf{z} = 0$ is the decision boundary, and large $|\mathbf{z}|$ means confident.

**Move 2: change the loss.** Squared error on a sigmoid output is nearly flat when the model is confidently *wrong* (the sigmoid saturates, so the gradient vanishes and learning stalls), and it is also non-convex in $\mathbf{w}$. The replacement is **binary cross-entropy** (also called log loss): $-\log (p)$ if the true label is 1, $-\log (1 - p)$ if it is 0. Its shape is what makes it right: predicting 0.99 when the truth is 1 costs 0.01, predicting 0.5 costs 0.69, and predicting 0.01 costs **4.6** — the penalty for confident error grows without bound, so a badly wrong prediction always produces a strong gradient.

### The other reading: log-odds

There is a second way into the same model, and it is the one that explains the name. Define the **odds** of an event with probability $p$ as $p/(1 - p)$. A probability of 0.8 is odds of 4 (four to one on). Odds live in `(0, ∞)`, which is better than `(0, 1)` but still not the whole line. Take the logarithm and you get the **log-odds** or **logit**, $\log (p/(1 - p))$, which ranges over all of $(-∞, ∞)$.

Logistic regression is then simply: **fit a linear model to the log-odds.**


$$
\log (p/(1 - p)) = wᵀx
$$


Solve that for $p$ and the sigmoid falls out — it is derived below. This reading is why coefficients are interpreted the way they are in medicine and credit: $w₁ = 0.7$ means each additional unit of `x₁` multiplies the odds by $e^0.7 \approx  2.0$, i.e. doubles them.

Logistic regression is not a toy. It is the default baseline for binary classification everywhere, it is what a great many production ranking and click-prediction systems actually run at the final layer, and — because a neural network's classification head is exactly a softmax over a linear layer, trained with exactly cross-entropy — everything here is reused unchanged in Part 4.

## The Math

### The Sigmoid Function

**Deriving it from the log-odds assumption.**

**Step 1: state the modelling assumption.** The log-odds of the positive class is a linear function of the features:


$$
\log (p/(1 - p)) = \mathbf{z},    where \mathbf{z} = wᵀx
$$


**Step 2: exponentiate both sides** to remove the logarithm.


$$
p/(1 - p) = e^\mathbf{z}
$$


**Step 3: clear the denominator.** Multiply both sides by $(1 - p)$:


$$
p = e^\mathbf{z}(1 - p) = e^\mathbf{z} - p\cdot e^\mathbf{z}
$$


**Step 4: collect the $p$ terms** on the left:


$$
p + p\cdot e^\mathbf{z} = e^\mathbf{z}   ⟹   p(1 + e^\mathbf{z}) = e^\mathbf{z}
$$


**Step 5: solve for $p$.**


$$
p = e^\mathbf{z}/(1 + e^\mathbf{z})
$$


**Step 6: divide numerator and denominator by $e^\mathbf{z}$** to reach the standard form:


$$
p = 1/(e^{-\mathbf{z}} + 1) = \sigma (\mathbf{z})
$$


So the sigmoid is not an arbitrary squashing function someone picked because it looked S-shaped. It is *forced* by the assumption that the log-odds are linear.

**Worked example: computing sigmoid values.** These six numbers are worth memorizing; they let you sanity-check any logistic model in your head.

| z | e^{−z} | 1 + e^{−z} | σ(z) = 1/(1 + e^{−z}) | reading |
|---|---|---|---|---|
| −4 | 54.598 | 55.598 | **0.0180** | confidently class 0 |
| −2 | 7.389 | 8.389 | **0.1192** | probably class 0 |
| −1 | 2.7183 | 3.7183 | **0.2689** | leaning class 0 |
| 0 | 1.000 | 2.000 | **0.5000** | on the boundary |
| 1 | 0.3679 | 1.3679 | **0.7311** | leaning class 1 |
| 2 | 0.1353 | 1.1353 | **0.8808** | probably class 1 |
| 4 | 0.0183 | 1.0183 | **0.9820** | confidently class 1 |

Working $\sigma (2)$ fully by hand: $e^{-2} = 0.135335$, so the denominator is `1.135335`, and $1/1.135335 = 0.880797$.

Three properties fall straight out of the table.

- **Symmetry:** $\sigma (-\mathbf{z}) = 1 - \sigma (\mathbf{z})$. Check: $\sigma (-2) = 0.1192$ and $1 - \sigma (2) = 1 - 0.8808 = 0.1192$ ✓. This means "probability of class 0 at score $\mathbf{z}$" equals "probability of class 1 at score $-\mathbf{z}$", which is why one weight vector suffices for two classes.
- **Saturation:** past about $|\mathbf{z}| = 5$ the output is pinned at 0 or 1 and the curve is flat. Flat means near-zero derivative, which will matter enormously for deep networks (see [Activation Functions](../04-neural-networks/03-activation-functions.md)).
- **Steepest at the boundary:** the curve changes fastest at $\mathbf{z} = 0$, exactly where the decision is most uncertain and the model should be most sensitive.

**The derivative of the sigmoid**, which the gradient derivation needs.

**Step 1:** Write $\sigma (\mathbf{z}) = (1 + e^{-\mathbf{z}})^{-1}$ and apply the chain rule for the power $-1$:


$$
\sigma '(\mathbf{z}) = -1\cdot (1 + e^{-\mathbf{z}})^{-2} \cdot  d/dz(1 + e^{-\mathbf{z}})
$$


**Step 2:** The inner derivative is $d/dz(1 + e^{-\mathbf{z}}) = -e^{-\mathbf{z}}$. The two minus signs cancel:


$$
\sigma '(\mathbf{z}) = e^{-\mathbf{z}}/(1 + e^{-\mathbf{z}})^2
$$


**Step 3:** Split the fraction deliberately into two familiar pieces:


$$
\sigma '(\mathbf{z}) = [1/(1 + e^{-\mathbf{z}})] \cdot  [e^{-\mathbf{z}}/(1 + e^{-\mathbf{z}})]
$$


**Step 4:** The first bracket is $\sigma (\mathbf{z})$. The second is $1 - \sigma (\mathbf{z})$, because $1 - 1/(1+e^{-\mathbf{z}}) = e^{-\mathbf{z}}/(1+e^{-\mathbf{z}})$. Therefore:


$$
\sigma '(\mathbf{z}) = \sigma (\mathbf{z})(1 - \sigma (\mathbf{z}))
$$


**Worked example:** at $\mathbf{z} = 2$, $\sigma  = 0.8808$, so $\sigma ' = 0.8808 \times  0.1192 = 0.10499$. At $\mathbf{z} = 0$, $\sigma ' = 0.5 \times  0.5 = 0.25$ — the maximum possible slope. At $\mathbf{z} = 6$, $\sigma  = 0.99753$ and $\sigma ' = 0.00246$, forty times smaller than at the origin. That collapse is the vanishing-gradient problem in miniature.

### The Hypothesis and the Decision Boundary

Putting the pieces together, the logistic regression model is:


$$
\mathbf{P}(\mathbf{y} = 1 | \mathbf{x}) = \sigma (wᵀx) = 1/(1 + e^{-wᵀx})
\mathbf{P}(\mathbf{y} = 0 | \mathbf{x}) = 1 - \sigma (wᵀx)
$$


with the bias folded into $\mathbf{w}$ via the constant-1 feature, exactly as in the previous chapter.

To get a *label* you threshold. Predict class 1 when $p \geq  0.5$. Since $\sigma (\mathbf{z}) \geq  0.5$ precisely when $\mathbf{z} \geq  0$, the rule simplifies dramatically:


$$
predict 1  ⟺  wᵀx \geq  0
$$


The set $wᵀx = 0$ is the **decision boundary**, and this is the key structural fact about logistic regression: **the boundary is a straight line** (a plane in 3D, a hyperplane in general). The sigmoid bends the *probabilities* but it cannot bend the *boundary*. Logistic regression is a linear classifier, and it cannot solve XOR any more than a straight line can separate the corners of a square by colour. The standard escapes are the same as for linear regression: add polynomial or interaction features, or move to a model with a nonlinear boundary (trees, kernel SVMs, neural nets).

**Worked example: reading a boundary off the weights.** Suppose a two-feature model has $\mathbf{w} = [-13.10, 2.275, 2.142]$ (bias, then two weights — these are the actual numbers the from-scratch code below converges to).

**Step 1:** The boundary is where the score is zero: $-13.10 + 2.275x₁ + 2.142x₂ = 0$.

**Step 2:** Solve for `x₂` to get it in line form: $x₂ = (13.10 - 2.275x₁)/2.142 = 6.115 - 1.062x₁$.

**Step 3:** Sanity-check a point. At $\mathbf{x} = (3, 3)$: $\mathbf{z} = -13.10 + 2.275(3) + 2.142(3) = -13.10 + 6.825 + 6.426 = 0.151$. That is barely positive, so $\sigma (0.151) = 0.538$ — this point sits almost exactly on the boundary, which is right, because it is midway between the two class centres at `(2,2)` and `(4,4)`.

**Step 4:** Check a confident point. At $\mathbf{x} = (4.5, 4)$: $\mathbf{z} = -13.10 + 10.2375 + 8.568 = 5.706$, so $p = \sigma (5.706) = 0.9967$. Far past the boundary, confidently class 1.

Note the **magnitude** of the weights encodes confidence, not just direction. Scaling $\mathbf{w}$ by 10 leaves the boundary unchanged (the line $wᵀx = 0$ is the same line) but pushes every probability toward 0 or 1. This is why unregularized logistic regression on perfectly separable data diverges: it can always reduce the loss further by scaling $\mathbf{w}$ up, so the weights grow without bound.

### Binary Cross-Entropy Loss

**Where the loss comes from (the intuitive argument).** We want a loss that is small when the model assigns high probability to the *correct* label and large otherwise. For a single example, the probability the model assigns to what actually happened is:


$$
\mathbf{P}(observed label) = p   if \mathbf{y} = 1,      1 - p   if \mathbf{y} = 0
$$


Both cases can be written in one expression by using the labels as exponents — since $\mathbf{y}$ is 0 or 1, one factor is always raised to the power 0 and becomes 1:


$$
\mathbf{P}(observed label) = p^\mathbf{y} (1 - p)^{1-\mathbf{y}}
$$


Across `n` independent examples, the probability of observing the whole dataset is the product of these. A good model makes that product large. Products of many small numbers underflow and are awkward to differentiate, so take a logarithm, which turns products into sums and is monotone (so it does not move the maximum). Finally, negate it, because optimizers minimize by convention. The result is the **binary cross-entropy**:


$$
BCE(\mathbf{w}) = -(1/n) \sum ᵢ [ yᵢ \log  pᵢ + (1 - yᵢ) \log (1 - pᵢ) ]
$$


This is the "maximum likelihood" route stated informally; the formal treatment is in the Further Reading. The intuition alone is enough: **the loss is the negative log-probability the model assigned to the truth.** Assign probability 1 to the truth and the loss is $-\log  1 = 0$. Assign probability 0 and it is $+∞$.

**Worked example: computing BCE for three predictions.**

| Sample | true $\mathbf{y}$ | predicted $p$ | which term is active | loss |
|---|---|---|---|---|
| A | 1 | 0.9 | $-\log (0.9)$ | 0.1054 |
| B | 1 | 0.5 | $-\log (0.5)$ | 0.6931 |
| C | 0 | 0.8 | $-\log (1 - 0.8) = -\log (0.2)$ | 1.6094 |

**Step 1: sample A** — confident and correct. $-ln(0.9) = 0.10536$. Small, as it should be.

**Step 2: sample B** — a coin flip. $-ln(0.5) = 0.69315$. This number, $\ln  2$, is the loss of a model that has learned nothing, and it is the benchmark every binary classifier's loss curve should start at and immediately fall below. If your training loss hovers at 0.693, your model is outputting 0.5 for everything.

**Step 3: sample C** — confident and *wrong*. The true label is 0, so the active term is $-\log (1 - p) = -ln(0.2) = 1.60944$. Note it is more than double the coin-flip penalty; had the model said 0.99, the loss would have been $-ln(0.01) = 4.605$.

**Step 4: average.** $(0.10536 + 0.69315 + 1.60944)/3 = 2.40795/3 = 0.80265$.

The mean loss of 0.803 is *worse* than the 0.693 of always predicting 0.5, driven entirely by sample C. That is the intended behaviour: **cross-entropy punishes confident mistakes far more harshly than it rewards confident successes**, which is exactly what you want from a model whose probabilities you intend to act on.

### The Gradient

The remarkable fact about logistic regression is that although the model is nonlinear, its gradient comes out looking exactly like linear regression's.

**Step 1: name the pieces of the chain.** For one example: $\mathbf{z} = wᵀx$, then $p = \sigma (\mathbf{z})$, then $\mathbf{L} = -[\mathbf{y} \log  p + (1 - \mathbf{y}) \log (1 - p)]$. We want $\partial \mathbf{L}/\partial \mathbf{w}$, and the chain rule says $\partial \mathbf{L}/\partial \mathbf{w} = (\partial \mathbf{L}/\partial p)(\partial p/\partial \mathbf{z})(\partial \mathbf{z}/\partial \mathbf{w})$.

**Step 2: differentiate the loss with respect to $p$.** Using $d(\log  \mathbf{u})/du = 1/\mathbf{u}$:


$$
\partial L/\partial p = -\mathbf{y}/p + (1 - \mathbf{y})/(1 - p)
$$


The second term is positive because differentiating $\log (1 - p)$ brings out a factor of $-1$, which cancels the leading minus.

**Step 3: differentiate the sigmoid**, using the result derived above:


$$
\partial p/\partial \mathbf{z} = p(1 - p)
$$


**Step 4: multiply the two and watch the cancellation.**


$$
\partial L/\partial \mathbf{z} = [-\mathbf{y}/p + (1 - \mathbf{y})/(1 - p)] \cdot  p(1 - p)
      = -\mathbf{y}(1 - p) + (1 - \mathbf{y})p
$$


The $p$ in the first denominator cancels the $p$ in $p(1-p)$; the $(1 - p)$ in the second denominator cancels likewise.

**Step 5: expand and simplify.**


$$
\partial L/\partial \mathbf{z} = -\mathbf{y} + yp + p - yp = p - \mathbf{y}
$$


Everything collapses to $p - \mathbf{y}$: **the prediction minus the truth**, the plain residual.

**Step 6: attach the last link of the chain.** Since $\mathbf{z} = wᵀx$, $\partial \mathbf{z}/\partial wⱼ = xⱼ$, so for one example $\partial \mathbf{L}/\partial wⱼ = (p - \mathbf{y})xⱼ$. Averaging over the dataset and stacking into a vector:


$$
\nabla BCE(\mathbf{w}) = (1/n) Xᵀ(p - \mathbf{y})
$$


**Step 7: compare to linear regression.** There the gradient was $(2/n)Xᵀ(Xw - \mathbf{y})$. Here it is $(1/n)Xᵀ(\sigma (Xw) - \mathbf{y})$. **The same formula, with the predictions computed differently** (and a factor of 2 absorbed by the different loss convention). This is not a coincidence — it is a property of the family of models these both belong to — and it is why the same optimizer code trains both. The update rule is:


$$
\mathbf{w} \leftarrow  \mathbf{w} - \alpha (1/n)Xᵀ(\sigma (Xw) - \mathbf{y})
$$


There is no closed-form solution here; unlike least squares, setting this gradient to zero gives a transcendental system with no algebraic answer, so iteration is the *only* option. The good news is that BCE is convex in $\mathbf{w}$, so there is a single global minimum and gradient descent will find it.

**Worked example: two gradient descent steps.** Four students, $\mathbf{x}$ = hours studied, $\mathbf{y}$ = passed. Data: $\mathbf{x} = [1, 2, 3, 4]$, $\mathbf{y} = [0, 1, 1, 1]$. Start at $w₁ = 0, b = 0$, learning rate $\alpha  = 0.5$.

**Step 1: initial predictions.** With both parameters zero, $\mathbf{z} = 0$ for every student, so $p = \sigma (0) = 0.5$ across the board.

**Step 2: initial loss.** Every example contributes $-\log (0.5) = 0.6931$, so $BCE = 0.6931$. The uninformed baseline, as expected.

**Step 3: residuals.** $p - \mathbf{y} = [0.5 - 0, 0.5 - 1, 0.5 - 1, 0.5 - 1] = [0.5, -0.5, -0.5, -0.5]$.

**Step 4: gradient of the bias.** The bias's feature is always 1, so $\partial \mathbf{L}/\partial b = (1/4)(0.5 - 0.5 - 0.5 - 0.5) = (1/4)(-1.0) = -0.25$.

**Step 5: gradient of the weight.** Weight the residuals by $\mathbf{x}$: $\partial \mathbf{L}/\partial w₁ = (1/4)(0.5(1) - 0.5(2) - 0.5(3) - 0.5(4)) = (1/4)(0.5 - 1 - 1.5 - 2) = (1/4)(-4) = -1.0$.

**Step 6: update.** $b = 0 - 0.5(-0.25) = 0.125$ and $w₁ = 0 - 0.5(-1.0) = 0.5$. Both increase, because three of four students passed and the passers studied more.

**Step 7: recompute.** Scores $\mathbf{z} = 0.125 + 0.5x$ are `0.625, 1.125, 1.625, 2.125`, giving $p = 0.6514, 0.7549, 0.8355, 0.8933$. Losses: $-ln(1 - 0.6514) = 1.0537$ for the first (true label 0), then $-ln(0.7549) = 0.2812$, $-ln(0.8355) = 0.1797$, $-ln(0.8933) = 0.1128$. Mean: $1.6274/4 = 0.4069$. Down from 0.6931 ✓.

**Step 8: one more round.** New residuals $p - \mathbf{y} = [0.6514, -0.2451, -0.1645, -0.1067]$, so $\partial \mathbf{L}/\partial b = (1/4)(0.1351) = 0.0338$ and $\partial \mathbf{L}/\partial w₁ = (1/4)(0.6514 - 0.4902 - 0.4935 - 0.4268) = (1/4)(-0.7591) = -0.1898$. Updating: $b = 0.125 - 0.5(0.0338) = 0.1081$, $w₁ = 0.5 - 0.5(-0.1898) = 0.5949$. Loss falls to 0.3917. Notice the bias gradient has flipped sign — the first step raised it slightly too far — while the weight keeps growing, because the model is still not confident enough about the student who failed.

### Multi-Class: Softmax

Sigmoid handles two classes. For $\mathbf{K}$ classes, give each class its own weight vector $w_k$, producing $\mathbf{K}$ scores (**logits**) $z_k = w_kᵀx$, and convert the whole vector of scores into a probability distribution with the **softmax**:


$$
\text{softmax} (\mathbf{z})_k = e^{z_k} / \sum ⱼ e^{z_j}
$$


**Why this formula.** We need $\mathbf{K}$ numbers that are all positive and sum to 1. Exponentiating makes everything positive while preserving order (larger logit → larger probability), and dividing by the total forces the sum to 1. That is the whole design. It is called *soft*max because it is a smoothed version of "put all the probability on the largest logit": as you scale the logits up, softmax approaches a hard argmax; as you scale them down toward zero, it approaches the uniform distribution.

Softmax with $\mathbf{K} = 2$ reduces exactly to the sigmoid, so this is a genuine generalization rather than a different model.

The loss generalizes too. **Categorical cross-entropy** is again the negative log-probability of the true class — but since the true label puts all its mass on one class, only one term survives:


$$
L = -\log (p_{correct} class)
$$


**Worked example: softmax on three classes.** A model classifying an image as {cat, dog, bird} outputs logits $\mathbf{z} = [2.0, 1.0, 0.1]$, and the true label is **cat** (index 0).

**Step 1: exponentiate each logit.**

- $e^{2.0} = 7.3891$
- $e^{1.0} = 2.7183$
- $e^{0.1} = 1.1052$

**Step 2: sum them.** $7.3891 + 2.7183 + 1.1052 = 11.2126$.

**Step 3: divide each by the sum.**

- cat: $7.3891/11.2126 = 0.6590$
- dog: $2.7183/11.2126 = 0.2424$
- bird: $1.1052/11.2126 = 0.0986$

**Step 4: check.** $0.6590 + 0.2424 + 0.0986 = 1.0000$ ✓, all positive ✓, ordering preserved ✓.

**Step 5: compute the loss.** True class is cat, so $\mathbf{L} = -ln(0.6590) = 0.4170$. Had the truth been bird, the loss would have been $-ln(0.0986) = 2.3170$ — over five times larger, on the same forward pass.

**Step 6: note the gap-not-magnitude property.** The gap between the cat and dog logits is $2.0 - 1.0 = 1.0$, and $e^1 = 2.718$, so cat is 2.718 times as probable as dog: $0.6590/0.2424 = 2.718$ ✓. Softmax depends only on the *differences* between logits, not their absolute values. Adding 100 to every logit changes nothing.

**Step 7: the numerical-stability trick.** $e^{1000}$ overflows to infinity in float64, and then $inf/inf = NaN$, killing training. Because softmax is invariant to a constant shift, every real implementation first subtracts the maximum logit: here $\mathbf{z} - max(\mathbf{z}) = [0, -1, -1.9]$, giving $e^{...} = [1, 0.3679, 0.1496]$, sum `1.5175`, and $1/1.5175 = 0.6590$ — the identical answer, with no term ever exceeding 1. Always do this.

## Where This Is Used in Machine Learning

**The universal classification baseline.** Every binary classification project starts here, for the same reason regression projects start with a linear fit: it trains in seconds, needs no tuning, provides calibrated-ish probabilities, and the coefficients tell you which features matter. A model that cannot beat logistic regression on held-out AUC does not justify its serving cost.

**The output layer of essentially every neural network.** A classification network is a stack of nonlinear layers followed by — a linear layer and a softmax, trained with cross-entropy. That final block is this chapter, unchanged. When Part 4 talks about the "classification head", it means logistic/softmax regression sitting on top of learned features instead of raw ones. Even a language model's next-token prediction is a softmax over a vocabulary-sized logit vector.

**Click-through-rate and ranking at scale.** Ads and feed ranking systems have historically been dominated by logistic regression on enormous sparse feature sets — hundreds of millions of one-hot features, trained with `SGD` or FTRL. It stays competitive because the calibration is good, the model is inspectable, latency is a single dot product, and updating it online is trivial. Modern systems replace or augment it with deep models but usually keep a logistic layer at the top.

**Medicine, credit, and anywhere odds ratios are the currency.** "This risk factor multiplies the odds of the outcome by $e^{\mathbf{w}}$" is a sentence clinicians and regulators can audit. The Framingham risk score and most credit scorecards are logistic regressions in disguise.

**Calibrating other models.** **Platt scaling** — fitting a one-feature logistic regression to another model's raw scores — is the standard way to convert an SVM's uncalibrated margins or a boosted tree's scores into usable probabilities. See `sklearn.calibration.CalibratedClassifierCV`.

**Threshold selection in production.** Because logistic regression outputs a probability rather than a label, the operating threshold is a separate business decision made *after* training — raise it for precision, lower it for recall. This is the mechanism behind the ROC and precision-recall curves in [Evaluating Models](../02-ml-foundations/04-evaluating-models.md), and it is why the probabilistic output matters even when you only need a yes/no answer.

## Diagrams

**Diagram 1: the sigmoid curve, region by region.** Traces $\mathbf{z}$ from strongly negative to strongly positive, with the actual computed values and what each region means for learning.

```mermaid
flowchart TD
    Z["INPUT SCORE z = w-transpose x<br/>ranges over all of minus-infinity to plus-infinity"]
    Z --> A["z = -4<br/>e^-z = 54.598<br/>sigma = 0.0180"]
    Z --> B["z = -1<br/>e^-z = 2.7183<br/>sigma = 0.2689"]
    Z --> C["z = 0<br/>e^-z = 1.0000<br/>sigma = 0.5000"]
    Z --> D["z = +1<br/>e^-z = 0.3679<br/>sigma = 0.7311"]
    Z --> E["z = +4<br/>e^-z = 0.0183<br/>sigma = 0.9820"]
    A --> LSAT["LEFT SATURATION<br/>output pinned near 0<br/>slope = 0.0177, nearly flat<br/>gradient almost vanishes"]
    B --> SLOPE["THE STEEP MIDDLE<br/>slope = 0.1966 at z = -1<br/>maximum slope 0.25 at z = 0<br/>this is where learning happens"]
    C --> BOUND["THE DECISION BOUNDARY<br/>sigma = 0.5 exactly when z = 0<br/>so 'predict class 1' is just 'z >= 0'<br/>-- a LINEAR rule in x"]
    D --> SLOPE
    E --> RSAT["RIGHT SATURATION<br/>output pinned near 1<br/>slope = 0.0177<br/>extra confidence costs almost nothing"]
    LSAT --> PROPS["PROPERTIES<br/>symmetry: sigma(-z) = 1 - sigma(z)<br/>derivative: sigma' = sigma (1 - sigma)<br/>output always strictly between 0 and 1"]
    BOUND --> PROPS
    RSAT --> PROPS
```

**Diagram 2: the decision boundary in 2D feature space.** The fitted model from the code below, $\mathbf{z} = -13.10 + 2.275x₁ + 2.142x₂$, and what the sign of $\mathbf{z}$ means for four specific points.

```mermaid
flowchart LR
    subgraph MODEL["Fitted model"]
        W["z = -13.10 + 2.275 x1 + 2.142 x2<br/><br/>BOUNDARY: z = 0<br/>x2 = 6.115 - 1.062 x1<br/>a STRAIGHT LINE, always"]
    end
    W --> P1["point (2.0, 2.0)<br/>z = -13.10 + 4.55 + 4.28 = -4.27<br/>sigma = 0.014"]
    W --> P2["point (3.0, 3.0)<br/>z = -13.10 + 6.83 + 6.43 = +0.15<br/>sigma = 0.538"]
    W --> P3["point (4.5, 4.0)<br/>z = -13.10 + 10.24 + 8.57 = +5.71<br/>sigma = 0.997"]
    W --> P4["point (2.5, 3.5)<br/>z = -13.10 + 5.69 + 7.50 = +0.09<br/>sigma = 0.522"]
    P1 --> C0["CLASS 0 SIDE (z negative)<br/>far from the line = confident<br/>this point is 4.27 units of score<br/>into class-0 territory"]
    P2 --> MID["ON THE LINE (z near 0)<br/>the model is guessing.<br/>These are the only points whose<br/>labels actually pin down the boundary."]
    P4 --> MID
    P3 --> C1["CLASS 1 SIDE (z positive)"]
    MID --> LIMIT["LIMITATION: the boundary can only ever<br/>be a line / plane / hyperplane.<br/>XOR-shaped data is unlearnable.<br/>Fix: add x1*x2 and squared features,<br/>or use a nonlinear model."]
    C0 --> SCALE["Scaling all weights by 10 leaves the<br/>LINE unchanged but pushes every<br/>probability to 0 or 1. This is why<br/>separable data makes weights diverge<br/>without regularization."]
    C1 --> SCALE
```

**Diagram 3: the softmax computation, end to end.** The three-class worked example, with the stability shift shown as the branch that real code takes.

```mermaid
flowchart TD
    X["Input features x"] --> L0["logit for CAT<br/>z0 = w0-transpose x = 2.0"]
    X --> L1["logit for DOG<br/>z1 = w1-transpose x = 1.0"]
    X --> L2["logit for BIRD<br/>z2 = w2-transpose x = 0.1"]
    L0 --> SHIFT["STABILITY STEP (always do this)<br/>subtract max(z) = 2.0<br/>shifted logits: 0.0, -1.0, -1.9<br/>softmax is unchanged by a constant shift"]
    L1 --> SHIFT
    L2 --> SHIFT
    SHIFT --> E0["exp(0.0) = 1.0000"]
    SHIFT --> E1["exp(-1.0) = 0.3679"]
    SHIFT --> E2["exp(-1.9) = 0.1496"]
    E0 --> SUM["SUM = 1.5175<br/>(unshifted it would be 11.2126;<br/>same ratios, no overflow risk)"]
    E1 --> SUM
    E2 --> SUM
    SUM --> P0["P(cat) = 1.0000 / 1.5175 = 0.6590"]
    SUM --> P1["P(dog) = 0.3679 / 1.5175 = 0.2424"]
    SUM --> P2["P(bird) = 0.1496 / 1.5175 = 0.0986"]
    P0 --> CHK["CHECK: 0.6590 + 0.2424 + 0.0986 = 1.0000<br/>all strictly positive, order preserved"]
    P1 --> CHK
    P2 --> CHK
    CHK --> LOSS["CROSS-ENTROPY: only the TRUE class counts<br/>true = cat: L = -ln(0.6590) = 0.4170<br/>true = bird: L = -ln(0.0986) = 2.3170<br/>same forward pass, 5.6x the loss"]
    LOSS --> GRAD["GRADIENT is again just p - y<br/>with y the one-hot true label:<br/>[0.6590-1, 0.2424-0, 0.0986-0]<br/>= [-0.3410, +0.2424, +0.0986]<br/>push the true logit up, the others down"]
```

## From-Scratch Implementation

Logistic regression by gradient descent in NumPy. Note the numerically stable sigmoid and the clipped logarithm — both are the difference between code that works and code that produces `NaN` on real data.

```python
import numpy as np

rng = np.random.default_rng(0)

# --- two Gaussian blobs in 2D: class 0 near (2,2), class 1 near (4,4) ---
n_per = 100
X0 = rng.normal([2.0, 2.0], 0.8, size=(n_per, 2))
X1 = rng.normal([4.0, 4.0], 0.8, size=(n_per, 2))
X_raw = np.vstack([X0, X1])
y = np.concatenate([np.zeros(n_per), np.ones(n_per)])

X = np.column_stack([np.ones(len(X_raw)), X_raw])   # bias column, shape (200, 3)


def sigmoid(z):
    """Numerically stable logistic function, elementwise."""
    out = np.empty_like(z, dtype=float)
    pos, neg = z >= 0, z < 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[neg])                 # for z < 0, exp(z) never overflows
    out[neg] = ez / (1.0 + ez)
    return out


def bce_loss(y, p, eps=1e-12):
    """Mean binary cross-entropy; eps keeps log(0) from becoming -inf."""
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit(X, y, lr=0.5, epochs=2000):
    w = np.zeros(X.shape[1])
    history = []
    for _ in range(epochs):
        p = sigmoid(X @ w)
        history.append((bce_loss(y, p), w.copy()))
        grad = (1.0 / len(y)) * (X.T @ (p - y))     # the entire derivation, one line
        w = w - lr * grad
    return w, history


w, history = fit(X, y)

print("epoch      loss        b       w1       w2")
for e in [0, 1, 10, 100, 500, 1999]:
    loss, w_at = history[e]
    print(f"{e:5d}  {loss:8.4f}  {w_at[0]:7.4f}  {w_at[1]:7.4f}  {w_at[2]:7.4f}")

probs = sigmoid(X @ w)
pred = (probs >= 0.5).astype(int)
print(f"\nfinal weights: b = {w[0]:.4f}, w1 = {w[1]:.4f}, w2 = {w[2]:.4f}")
print(f"training accuracy: {np.mean(pred == y):.4f}")
print(f"final loss       : {bce_loss(y, probs):.4f}")

# the decision boundary is  b + w1*x1 + w2*x2 = 0  ->  x2 = -(b + w1*x1)/w2
print(f"boundary line: x2 = {-w[1] / w[2]:.4f} * x1 + {-w[0] / w[2]:.4f}")

# predict a couple of specific points
for point in ([2.0, 2.0], [3.0, 3.0], [4.5, 4.0]):
    z = w[0] + w[1] * point[0] + w[2] * point[1]
    print(f"point {point}: z = {z:7.4f}, P(class 1) = {sigmoid(np.array([z]))[0]:.4f}")
```

Output:

```
epoch      loss        b       w1       w2
    0    0.6931   0.0000   0.0000   0.0000
    1    0.7202   0.0000   0.2446   0.2347
   10    0.6226  -0.6741   0.1440   0.0203
  100    0.2861  -3.9743   0.8118   0.6274
  500    0.1614  -8.5163   1.5398   1.3725
 1999    0.1272  -13.0983   2.2747   2.1421

final weights: b = -13.0999, w1 = 2.2749, w2 = 2.1423
training accuracy: 0.9500
final loss       : 0.1272
boundary line: x2 = -1.0619 * x1 + 6.1147
point [2.0, 2.0]: z = -4.2654, P(class 1) = 0.0139
point [3.0, 3.0]: z =  0.1519, P(class 1) = 0.5379
point [4.5, 4.0]: z =  5.7066, P(class 1) = 0.9967
```

**Reading the output.**

- **Epoch 0's loss is exactly 0.6931** = $\ln  2$, because all weights are zero so every prediction is 0.5. That is the number to look for at the start of any binary classifier's training log.
- **Epoch 1's loss went *up*, to 0.7202.** The first step raised `w1` and `w2` without yet moving the bias (the residuals happened to sum to zero at initialization), so the model became confidently wrong about the class-0 blob before the bias caught up. A single step of increase early in training is normal; a sustained increase means the learning rate is too high.
- **The weights keep growing and never settle** — the bias marches from −0.67 to −13.10 and is still moving at epoch 2000. This is the divergence discussed above: the two blobs are almost perfectly separable, and once every point is on the correct side, the loss can always be reduced a little more by scaling $\mathbf{w}$ up to sharpen the probabilities. The *boundary* has essentially converged (its slope hovers near −1, the correct answer by symmetry for two blobs on the diagonal); only the confidence keeps inflating. Adding an L2 penalty stops this, which is precisely why scikit-learn regularizes by default.
- **Accuracy is 95%, not 100%**, because the blobs overlap — with standard deviation 0.8 and centres $\\sqrt {8}  \approx  2.83$ apart, some class-0 points genuinely land on class-1's side. No linear boundary can do better here, and a model that got 100% would be memorizing noise.

## Library Implementation

The same problem in scikit-learn, plus the multi-class softmax case.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix

rng = np.random.default_rng(0)                 # same seed, same two blobs
n_per = 100
X = np.vstack([rng.normal([2.0, 2.0], 0.8, size=(n_per, 2)),
               rng.normal([4.0, 4.0], 0.8, size=(n_per, 2))])
y = np.concatenate([np.zeros(n_per), np.ones(n_per)])

# C is the INVERSE regularization strength; large C = almost no penalty,
# which is what makes this comparable to the unregularized from-scratch fit.
model = LogisticRegression(C=1e6, max_iter=10000)
model.fit(X, y)

b = model.intercept_[0]
w1, w2 = model.coef_[0]
print(f"weights: b = {b:.4f}, w1 = {w1:.4f}, w2 = {w2:.4f}")
print(f"boundary line: x2 = {-w1 / w2:.4f} * x1 + {-b / w2:.4f}")

probs = model.predict_proba(X)[:, 1]           # column 1 = P(class 1)
pred = model.predict(X)
print(f"accuracy   : {accuracy_score(y, pred):.4f}")
print(f"log loss   : {log_loss(y, probs):.4f}")
print("confusion matrix [[TN FP] [FN TP]]:")
print(confusion_matrix(y, pred))

for point in ([2.0, 2.0], [3.0, 3.0], [4.5, 4.0]):
    p1 = model.predict_proba([point])[0, 1]
    print(f"point {point}: P(class 1) = {p1:.4f}")

# --- default regularization, for contrast ------------------------------
reg = LogisticRegression().fit(X, y)           # C = 1.0 by default
print(f"\ndefault C=1.0: b = {reg.intercept_[0]:.4f}, "
      f"w1 = {reg.coef_[0][0]:.4f}, w2 = {reg.coef_[0][1]:.4f}")
print(f"accuracy {accuracy_score(y, reg.predict(X)):.4f}, "
      f"log loss {log_loss(y, reg.predict_proba(X)[:, 1]):.4f}")

# --- multi-class softmax on three blobs --------------------------------
rng2 = np.random.default_rng(1)
Xm = np.vstack([rng2.normal([0.0, 0.0], 0.7, size=(60, 2)),
                rng2.normal([3.0, 0.0], 0.7, size=(60, 2)),
                rng2.normal([1.5, 3.0], 0.7, size=(60, 2))])
ym = np.repeat([0, 1, 2], 60)
multi = LogisticRegression(max_iter=1000).fit(Xm, ym)
print(f"\nmulti-class: coef_ shape {multi.coef_.shape} (one weight row per class)")
print(f"accuracy: {accuracy_score(ym, multi.predict(Xm)):.4f}")
print("P(class) for the point (1.5, 1.0):",
      np.round(multi.predict_proba([[1.5, 1.0]])[0], 4))
```

Output:

```
weights: b = -17.8482, w1 = 3.0277, w2 = 2.9613
boundary line: x2 = -1.0224 * x1 + 6.0272
accuracy   : 0.9450
log loss   : 0.1203
confusion matrix [[TN FP] [FN TP]]:
[[95  5]
 [ 6 94]]
point [2.0, 2.0]: P(class 1) = 0.0028
point [3.0, 3.0]: P(class 1) = 0.5296
point [4.5, 4.0]: P(class 1) = 0.9995

default C=1.0: b = -12.9951, w1 = 2.2370, w2 = 2.1237
accuracy 0.9450, log loss 0.1277

multi-class: coef_ shape (3, 2) (one weight row per class)
accuracy: 0.9889
P(class) for the point (1.5, 1.0): [0.2448 0.522  0.2332]
```

**Reading the output, and one honest discrepancy.**

The **boundary lines agree closely** — from scratch $x₂ = -1.0619x₁ + 6.1147$, from sklearn $x₂ = -1.0224x₁ + 6.0272$ — even though the raw weights differ a lot ($-13.10, 2.27, 2.14$ versus $-17.85, 3.03, 2.96$). That is the scaling degeneracy again: sklearn's LBFGS solver simply got further along the same divergent path than 2000 steps of plain gradient descent did, inflating the weights by roughly the same factor across the board. Compare `sklearn`'s nearly-unregularized run to its **default $\mathbf{C}=1.0$ run** and you see the from-scratch numbers almost exactly ($-12.995, 2.237, 2.124$ versus $-13.100, 2.275, 2.142$): a weak L2 penalty and an early-stopped gradient descent land in the same place, for essentially the same reason.

The **training accuracies differ slightly** — 0.9500 from scratch, 0.9450 from sklearn — because the two boundaries, though nearly parallel, are not identical, and a handful of points sit within the sliver between them. Do not read that 0.005 as meaning one model is better; on a 200-point training set it is one point, well inside noise, and neither number is a held-out estimate anyway.

The **multi-class** block shows what softmax regression looks like in practice: $coef_$ gains a row per class, $predict_{proba}$ returns a full distribution, and the test point `(1.5, 1.0)` — which sits roughly in the middle of the three blob centres, slightly nearest the one at `(3,0)` — comes back as `[0.245, 0.522, 0.233]`, appropriately uncertain rather than confidently anything.

Two parameters worth knowing: $class_{weight}="balanced"$ reweights the loss for imbalanced data, and $penalty="l1"$ with $solver="liblinear"$ or `"saga"` gives sparse, feature-selecting coefficients. Always standardize features first — with regularization on, unstandardized features are penalized in proportion to their arbitrary units.

## Exercises

1. **Hand-compute sigmoid values and cross-entropy losses.** For each example below, compute $\mathbf{z} = wᵀx$, then $p = \sigma (\mathbf{z})$, then the binary cross-entropy contribution. Use $\mathbf{w} = [b, w₁] = [-1.5, 0.75]$ (bias first). Finally average the three losses.

   | Example | x₁ | true y |
   |---|---|---|
   | A | 4 | 1 |
   | B | 1 | 0 |
   | C | 2 | 1 |

   **Answer.**

   *Example A.* $\mathbf{z} = -1.5 + 0.75(4) = -1.5 + 3.0 = 1.5$. Then $e^{-1.5} = 0.22313$, so $p = 1/1.22313 = 0.81757$. True label is 1, so $\mathbf{L} = -ln(0.81757) = 0.20141$.

   *Example B.* $\mathbf{z} = -1.5 + 0.75(1) = -0.75$. Then $e^{0.75} = 2.11700$, so $p = 1/(1 + 2.11700) = 1/3.11700 = 0.32082$. True label is 0, so the active term is $-ln(1 - p) = -ln(0.67918) = 0.38687$.

   *Example C.* $\mathbf{z} = -1.5 + 0.75(2) = 0$. So $p = 0.5$ exactly — the model is on the fence. True label is 1, so $\mathbf{L} = -ln(0.5) = 0.69315$.

   *Average.* $(0.20141 + 0.38687 + 0.69315)/3 = 1.28143/3 = 0.42714$.

   Sanity checks: the decision boundary is at $\mathbf{z} = 0$, i.e. $x₁ = 1.5/0.75 = 2$, so examples with $x₁ > 2$ are predicted positive. All three examples are classified correctly (A is 0.818 ≥ 0.5 ✓, B is 0.321 < 0.5 ✓, C is exactly on the boundary), yet the mean loss of 0.4271 is well above zero — cross-entropy keeps pushing even after accuracy is perfect, which is exactly why unregularized logistic regression on separable data lets its weights run away.

2. **Explain, with a specific number, why squared error is a bad loss for a sigmoid output.** Compare the gradient magnitude of squared error against cross-entropy for a *confidently wrong* prediction: true label $\mathbf{y} = 1$, score $\mathbf{z} = -6$.

   **Answer.** At $\mathbf{z} = -6$, $\sigma (-6) = 1/(1 + e^{6}) = 1/404.43 = 0.002473$. The model is asserting with 99.75% confidence that this class-1 example is class 0 — about as wrong as it is possible to be, so we want a large gradient.

   *Cross-entropy.* We derived $\partial \mathbf{L}/\partial \mathbf{z} = p - \mathbf{y} = 0.002473 - 1 = -0.99753$. Essentially the maximum possible magnitude. Learning proceeds at full speed.

   *Squared error.* $\mathbf{L} = (p - \mathbf{y})²$, so $\partial \mathbf{L}/\partial p = 2(p - \mathbf{y}) = -1.99505$, and by the chain rule $\partial \mathbf{L}/\partial \mathbf{z} = 2(p - \mathbf{y})\cdot \sigma '(\mathbf{z}) = 2(p - \mathbf{y})p(1 - p)$. Here $\sigma '(-6) = 0.002473 \times  0.997527 = 0.0024669$, so $\partial \mathbf{L}/\partial \mathbf{z} = -1.99505 \times  0.0024669 = -0.004921$.

   The cross-entropy gradient is $0.99753/0.004921 \approx  203$ times larger. Squared error multiplies by $\sigma '$, which collapses toward zero exactly in the saturated region where the model is most confidently wrong — so the worse the mistake, the *slower* it is corrected. Cross-entropy's $-\log $ is designed so that its $1/p$ factor cancels the $p(1 - p)$ from the sigmoid, leaving the clean $p - \mathbf{y}$. (Squared error on a sigmoid is also non-convex in $\mathbf{w}$, adding local minima to the list of problems.)

3. **Softmax with a temperature, by hand.** Given logits $\mathbf{z} = [3.0, 1.0, 0.0]$, compute the softmax probabilities (a) as given, and (b) after dividing every logit by a temperature $T = 3$. Explain the effect, and state what happens as $\mathbf{T} \rightarrow  0$ and $\mathbf{T} \rightarrow  ∞$.

   **Answer.**

   *(a) $T = 1$.* Shift by the max first: $\mathbf{z} - 3 = [0, -2, -3]$. Exponentials: $e^0 = 1$, $e^{-2} = 0.135335$, $e^{-3} = 0.049787$. Sum $= 1.185122$. Probabilities: $1/1.185122 = 0.84379$, $0.135335/1.185122 = 0.11420$, $0.049787/1.185122 = 0.04201$. Check: $0.84379 + 0.11420 + 0.04201 = 1.00000$ ✓.

   *(b) $T = 3$.* Scaled logits are `[1.0, 0.3333, 0.0]`. Shift by the max: $[0, -0.66667, -1.0]$. Exponentials: `1`, $e^{-0.66667} = 0.513417$, $e^{-1} = 0.367879$. Sum $= 1.881296$. Probabilities: `0.53155`, `0.27291`, `0.19555`.

   *Effect.* Raising the temperature flattens the distribution: the top class fell from 0.844 to 0.532 and the bottom rose from 0.042 to 0.196 (0.04201 to 0.19555). The *ordering* is untouched — temperature never changes which class is the argmax — but the confidence is. As $\mathbf{T} \rightarrow  0$ the logit differences are amplified without bound and softmax approaches a **hard argmax**, putting probability 1 on the largest logit; as $\mathbf{T} \rightarrow  ∞$ all scaled logits approach 0 and softmax approaches the **uniform distribution** $[1/3, 1/3, 1/3]$. This is exactly the temperature knob used when sampling from language models (Part 6): low temperature gives deterministic, repetitive text; high temperature gives varied and eventually incoherent text.

4. **Coding exercise: implement softmax regression from scratch** for $\mathbf{K}$ classes, train it on three 2D Gaussian blobs by gradient descent, and confirm that it reproduces $sklearn.linear_{model}.LogisticRegression$'s accuracy. Use the stable softmax (subtract the row max) and the categorical cross-entropy gradient $(1/n)Xᵀ(\mathbf{P} - \mathbf{Y})$ where $\mathbf{Y}$ is the one-hot label matrix.

   **Answer.**

   ```python
   import numpy as np
   from sklearn.linear_model import LogisticRegression

   rng = np.random.default_rng(1)
   Xr = np.vstack([rng.normal([0.0, 0.0], 0.7, size=(60, 2)),
                   rng.normal([3.0, 0.0], 0.7, size=(60, 2)),
                   rng.normal([1.5, 3.0], 0.7, size=(60, 2))])
   y = np.repeat([0, 1, 2], 60)
   n, K = len(y), 3
   X = np.column_stack([np.ones(n), Xr])          # (180, 3) with bias column
   Y = np.eye(K)[y]                               # one-hot targets, (180, 3)

   def softmax(Z):
       """Row-wise stable softmax: subtract each row's max before exponentiating."""
       Z = Z - Z.max(axis=1, keepdims=True)
       E = np.exp(Z)
       return E / E.sum(axis=1, keepdims=True)

   W = np.zeros((X.shape[1], K))                  # one weight COLUMN per class
   lr = 0.5
   for epoch in range(3000):
       P = softmax(X @ W)
       if epoch in (0, 10, 100, 1000, 2999):
           loss = -np.mean(np.log(P[np.arange(n), y]))
           acc = np.mean(P.argmax(axis=1) == y)
           print(f"epoch {epoch:5d}  loss {loss:.4f}  accuracy {acc:.4f}")
       W -= lr * (X.T @ (P - Y)) / n              # same gradient shape as binary

   P = softmax(X @ W)
   print(f"\nfrom scratch accuracy: {np.mean(P.argmax(axis=1) == y):.4f}")
   print("P for the point (1.5, 1.0):", np.round(softmax(np.array([[1.0, 1.5, 1.0]]) @ W)[0], 4))

   sk = LogisticRegression(max_iter=1000).fit(Xr, y)
   print(f"sklearn accuracy     : {sk.score(Xr, y):.4f}")
   print("P for the point (1.5, 1.0):", np.round(sk.predict_proba([[1.5, 1.0]])[0], 4))
   ```

   Output:

   
$$
epoch     0  loss 1.0986  accuracy 0.3333
   epoch    10  loss 0.3136  accuracy 0.9500
   epoch   100  loss 0.0789  accuracy 0.9889
   epoch  1000  loss 0.0302  accuracy 0.9833
   epoch  2999  loss 0.0212  accuracy 0.9944

   from scratch accuracy: 0.9944
   \mathbf{P}\quad \text{for} \quad the point (1.5, 1.0): [0.0523 0.8221 0.1256]
   sklearn accuracy     : 0.9889
   \mathbf{P}\quad \text{for} \quad the point (1.5, 1.0): [0.2448 0.522  0.2332]
$$


   What to notice. The epoch-0 loss is $ln 3 = 1.0986$, the $\mathbf{K}$-class analogue of $\ln  2$ — with all weights zero, softmax returns $[1/3, 1/3, 1/3]$ and the loss is $-ln(1/3)$. Accuracy at that point is 0.3333, i.e. chance. Both implementations then reach essentially the same accuracy (0.9944 from scratch, 0.9889 from sklearn: one misclassified training point versus two, out of 180), and they agree on the argmax class for the ambiguous test point — which is the confirmation that the from-scratch gradient $(1/n)Xᵀ(\mathbf{P} - \mathbf{Y})$ is correct.

   Two details deserve attention. First, **accuracy is not monotone in the loss**: it goes 0.9889 at epoch 100, *down* to 0.9833 at epoch 1000, then up to 0.9944 at 2999, while the loss falls steadily from 0.0789 to 0.0212. Cross-entropy is a smooth surrogate for accuracy, not accuracy itself, and improving one can briefly hurt the other. Never diagnose a training run from accuracy alone. Second, the *probabilities* at the ambiguous point differ sharply — `[0.052, 0.822, 0.126]` from scratch versus `[0.245, 0.522, 0.233]` from sklearn. The from-scratch model is unregularized and has spent 3000 steps inflating its weights, so it is far more confident; sklearn's default $\mathbf{C}=1.0$ L2 penalty keeps the weights small and the probabilities humble. Since this point genuinely sits between the three blob centres, sklearn's hedged answer is the better-calibrated one — a concrete illustration that **the same argmax can come with wildly different confidence, and regularization is what governs it.**

## Key Takeaways

- **Logistic regression is classification, not regression.** Linear regression fails at it for two reasons: its outputs leave `[0, 1]` (the 8-student example predicted −0.167 and 1.167), and correctly-classified points far from the boundary drag the line — one extra 20-hour passing student moved the boundary from 4.5 to 5.27 and broke a previously-correct prediction.
- **The sigmoid $\sigma (\mathbf{z}) = 1/(1 + e^{-\mathbf{z}})$ is forced, not chosen.** Assume the log-odds $\log (p/(1-p))$ are linear in $\mathbf{x}$, solve for $p$, and the sigmoid drops out. Memorize $\sigma (0)=0.5$, $\sigma (1)=0.731$, $\sigma (2)=0.881$, $\sigma (4)=0.982$, and the symmetry $\sigma (-\mathbf{z}) = 1 - \sigma (\mathbf{z})$.
- **$\sigma '(\mathbf{z}) = \sigma (\mathbf{z})(1 - \sigma (\mathbf{z}))$**, maximal at 0.25 when $\mathbf{z} = 0$ and collapsing to near zero in the saturated tails. That collapse is why sigmoid activations cause vanishing gradients in deep networks, and why squared error is the wrong loss here.
- **Binary cross-entropy is the negative log-probability assigned to the truth:** $-(1/n)\sum [\mathbf{y} \log  p + (1-\mathbf{y}) \log (1-p)]$. A confident correct prediction (0.9 when $\mathbf{y}=1$) costs 0.105; a coin flip costs $ln 2 = 0.693$; a confident error (0.8 when $\mathbf{y}=0$) costs 1.609. Confident mistakes are punished without bound.
- **$ln 2 = 0.6931$ is the loss of a model that has learned nothing**, and $\ln  \mathbf{K}$ is its $\mathbf{K}$-class equivalent. Every binary training log should start there and fall.
- **The gradient collapses to $\nabla \mathbf{L} = (1/n)Xᵀ(p - \mathbf{y})$** — prediction minus truth, weighted by the features — identical in form to linear regression's. The $1/p$ in the log's derivative exactly cancels the $p(1-p)$ from the sigmoid. There is no closed-form solution, but the loss is convex, so gradient descent always finds the global minimum.
- **The decision boundary $wᵀx = 0$ is always a hyperplane.** The sigmoid bends probabilities, not boundaries. XOR is unlearnable without added features. Weight *magnitude* controls confidence and does not move the boundary, which is why separable data makes unregularized weights diverge — visible in the from-scratch run where the bias was still marching past −13 at epoch 2000.
- **Softmax generalizes sigmoid to $\mathbf{K}$ classes:** $e^{z_k}/\sum ⱼe^{z_j}$, positive by exponentiation and summing to 1 by normalization. On logits `[2.0, 1.0, 0.1]` it gives `[0.659, 0.242, 0.099]`. It depends only on logit *differences*, so **always subtract the max before exponentiating** or you will get `NaN` on large logits.
- **Always regularize in practice.** sklearn's default $\mathbf{C}=1.0$ (an L2 penalty) is what stops the weight divergence, and in the worked comparison it landed within 1% of the from-scratch answer. Standardize features first, since the penalty is applied to raw coefficient magnitudes.
- **This chapter is the classification head of every neural network.** A linear layer plus softmax plus cross-entropy, with the gradient $p - \mathbf{y}$, is exactly what sits on top of a ResNet or a transformer. Part 4 changes what feeds *into* it, not what it is.

## Further Reading

- **Gareth James et al., *An Introduction to Statistical Learning*, Chapter 4** — logistic regression with the odds-ratio interpretation done carefully, plus LDA and QDA as the generative alternatives to this chapter's discriminative approach. Free online.
- **Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, Chapter 4.4** — the same model with the full maximum-likelihood development and the Newton-Raphson (IRLS) solver that classical statistics packages use instead of gradient descent. This is where to look if you want the likelihood argument made rigorous rather than intuitive. Free online.
- **Andrew Ng's Machine Learning course, the logistic regression week** — the clearest available walkthrough of why squared error fails on a sigmoid and how the cross-entropy gradient ends up identical to linear regression's. Ng derives every step at a pace this chapter compresses.
- **The scikit-learn User Guide, section 1.1.11 ("Logistic regression")** — which solver to use for which penalty and dataset size (`lbfgs`, `liblinear`, `saga`, $newton-cholesky$), how $\mathbf{C}$ and $class_{weight}$ interact, and the multinomial-versus-one-vs-rest distinction.
- **The scikit-learn documentation on probability calibration (`sklearn.calibration`)** — Platt scaling and isotonic regression, i.e. how a logistic regression is bolted onto other models to turn their scores into probabilities, with reliability diagrams for checking whether it worked.
- **Chris Bishop, *Pattern Recognition and Machine Learning*, Chapter 4.3** — logistic regression as a member of the generalized linear model family, why the loss is convex, and the connection between the softmax and the exponential family. The reference for readers who want the structural reason the gradients of linear and logistic regression look the same.
