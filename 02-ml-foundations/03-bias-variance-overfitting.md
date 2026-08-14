# Bias, Variance, and Overfitting

## Intuition

Chapter 1 stated the central substitution of supervised learning: you want to minimize the **risk** $R(f)$ — expected error on data you have never seen — but you can only compute the **empirical risk** `R̂(f)`, the average error on your training data, so you minimize that instead and hope the two track each other.

This chapter is about when the hope fails, and it fails in two opposite ways.

Picture a student preparing for an exam using a book of 50 practice problems with worked answers.

**Student A** skims the book once, decides "most answers seem to be around 40," and answers 40 to everything. They score badly on the practice problems and badly on the exam. Their method was too crude to capture the actual pattern. This is **underfitting**, and the model is said to have **high bias** — it is systematically wrong in the same direction regardless of which practice book you hand it.

**Student B** memorizes all 50 problems and their answers, character by character, including the typo in problem 17 and the fact that three answers happened to be 42. They score 100% on the practice problems. On the exam, which contains different problems, they score 30%. Their method captured the pattern *and* the accidents. This is **overfitting**, and the model has **high variance** — hand it a different practice book and it would have memorized a completely different, equally arbitrary set of facts.

**Student C** works through the problems, extracts the underlying methods, ignores the typo, and scores 85% on both the practice problems and the exam. This is the target.

The essential asymmetry: **Student A's failure is visible on the practice problems; Student B's is not.** Underfitting announces itself — training error is high, and you can see it immediately. Overfitting is invisible from the training data alone, because by definition the overfitted model has *excellent* training error. That is the entire reason Chapter 2 insisted on holding data out before doing anything else. Without a held-out set you cannot distinguish Student B from Student C, and you will ship Student B.

The dial you are turning is **model complexity** — how flexible the family of candidate functions is. Too little flexibility, and the model cannot represent the truth (bias). Too much, and it fits the noise as eagerly as the signal (variance). This is the **bias-variance tradeoff**, and every technique in the rest of this book — regularization, dropout, early stopping, ensembling, data augmentation, choosing a network depth — is a way of positioning yourself on that dial.

One caveat before starting, so you are not surprised later. The classical U-shaped picture in this chapter is exactly right for the classical models of Part 3 and for anything with a few dozen parameters. Very large modern neural networks behave stranger — test error can drop again after the model becomes large enough to interpolate the training data perfectly (**double descent**), and enormous language models are trained with essentially one pass over their data, so "overfitting" in the classic sense barely arises. The concepts here remain the right vocabulary; the U-shape is a good default, not a law.

## The Math

### Training Error, Test Error, and the Generalization Gap

Three quantities, defined precisely, using the mean squared error from [Optimization Basics](../01-math-foundations/04-optimization-basics.md):


$$
training error   E_{train} = (1/n_{train}) \sum _{i in train} (yᵢ - f(xᵢ))^2
test error       E_{test}  = (1/n_{test})  \sum _{i in test}  (yᵢ - f(xᵢ))^2
generalization gap        = E_{test} - E_{train}
$$


The diagnostic table is short enough to memorize, and it is the first thing to compute whenever a model disappoints:

| $E_{train}$ | $E_{test}$ | Diagnosis | What to do |
|-----------|----------|-----------|------------|
| high | high (similar) | **Underfitting** (high bias) | more complexity: more features, bigger model, train longer, less regularization |
| low | high (much bigger) | **Overfitting** (high variance) | less complexity: more data, more regularization, smaller model, early stopping |
| low | low | **Good fit** | ship it |
| high | low | Something is broken | check for a leaked test set, a mismatched split, or dropout/augmentation active at train time only |

Note that "high" and "low" are relative to an irreducible floor, discussed next, and to the performance you actually need.

### The Bias-Variance Decomposition (Named, Not Proved)

Fix a single test input `x₀`. Imagine repeating the entire experiment many times: each time you draw a fresh training set from the same distribution, fit your model on it, and record its prediction at `x₀`. Because each training set differs, so does each prediction. You now have a *distribution of predictions* at `x₀`, and you can ask about its center and its spread.

The **bias-variance decomposition** — a classical result, stated here without proof per this book's rigor policy — says the expected squared error at `x₀` splits into exactly three non-negative pieces:


$$
E[(y₀ - f̂(x₀))^2]  =  Bias[f̂(x₀)]^2  +  Var[f̂(x₀)]  +  \sigma ^2
$$


with each term meaning:

- **Bias** $= \mathbf{E}[f̂(x₀)] - f(x₀)$: how far the *average* prediction over all possible training sets lands from the truth. This is systematic error — the part your model type cannot represent no matter how much data you give it. A straight line fitting a curve has bias everywhere.
- **Variance** $= \mathbf{E}[(f̂(x₀) - \mathbf{E}[f̂(x₀)])²]$: how much the prediction bounces around its own average as the training set changes. This is sensitivity to the particular sample you happened to draw.
- **σ² (irreducible error / Bayes error)**: the variance of the noise in $\mathbf{y}$ itself. If two identical inputs can have different labels — two houses with identical listed features sell for different prices — no model can be right about both. This term is a floor. No amount of data, model capacity, or cleverness removes it, and a model claiming to beat it is leaking.

Both $Bias^2$ and `Var` are non-negative, so $E_{test} \geq  \sigma ²$ always. The expectation $\mathbf{E}[\cdot ]$ here is over training sets, in the sense of [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md).

**The tradeoff.** As model complexity rises, bias falls (a more flexible family can get closer to the truth on average) and variance rises (a more flexible family reacts more to the particular sample). Their sum is typically U-shaped, and **the minimum of the sum is generally not where either term alone is smallest.** That is why "make the model as accurate as possible on the training data" is the wrong objective, and it is the single most important idea in this chapter.

**Worked numeric illustration.** Suppose the true value at a test point `x₀` is $f(x₀) = 9$, and the noise has variance $\sigma ² = 1$. We train three models — simple, medium, and complex — each on three different training sets drawn from the same source, and record the prediction at `x₀`:

| Model | Predictions across the 3 training sets | Average prediction |
|-------|---------------------------------------|--------------------|
| Simple (degree 1) | 5.2, 4.8, 5.0 | 5.0 |
| Medium (degree 4) | 8.0, 9.0, 8.5 | 8.5 |
| Complex (degree 15) | 12.0, 6.0, 9.0 | 9.0 |

**Step 1: Bias of the simple model.** Average prediction minus truth: $5.0 - 9 = -4.0$. So $Bias² = (-4.0)² = 16.0$. This model is systematically 4 units low, every single time — that is what "systematic" means.

**Step 2: Variance of the simple model.** Deviations from its own average 5.0: $+0.2, -0.2, 0.0$. Squares: `0.04, 0.04, 0.00`, summing to `0.08`. Variance $= 0.08/3 \approx  0.0267$. Barely moves.

**Step 3: Expected test error of the simple model.** $16.0 + 0.0267 + 1 = 17.0267$. Dominated entirely by bias — this is textbook underfitting.

**Step 4: Bias of the complex model.** $9.0 - 9 = 0$, so $Bias² = 0$. On average it is exactly right. This is genuinely appealing and genuinely misleading.

**Step 5: Variance of the complex model.** Deviations from 9.0: $+3, -3, 0$. Squares: `9, 9, 0`, summing to `18`. Variance $= 18/3 = 6.0$. Enormous.

**Step 6: Expected test error of the complex model.** $0 + 6.0 + 1 = 7.0$. Better than the simple model, but its error is almost entirely variance — textbook overfitting. Notice you would never see this from any single run: on the training set that produced the prediction 9.0 the model looks perfect.

**Step 7: Bias of the medium model.** $8.5 - 9 = -0.5$, so $Bias² = 0.25$. Slightly low.

**Step 8: Variance of the medium model.** Deviations from 8.5: $-0.5, +0.5, 0.0$. Squares: `0.25, 0.25, 0.00`, summing to `0.5`. Variance $= 0.5/3 \approx  0.1667$.

**Step 9: Expected test error of the medium model.** $0.25 + 0.1667 + 1 = 1.4167$. **The winner by a wide margin**, and it is the model with neither the smallest bias nor the smallest variance.

**Step 10: Read the table.**

| Model | Bias² | Variance | σ² | Expected test error |
|-------|-------|----------|-----|--------------------|
| Simple | 16.00 | 0.027 | 1.0 | **17.027** |
| Medium | 0.25 | 0.167 | 1.0 | **1.417** ← best |
| Complex | 0.00 | 6.000 | 1.0 | **7.000** |

The complex model has zero bias and is still nearly five times worse than the medium one. Accepting a little bias bought a huge reduction in variance. Every regularization technique in this book is an instance of exactly that trade.

### Making It Concrete: Polynomial Regression

A polynomial of degree $d$ fits the model


$$
f̂(\mathbf{x}) = w₀ + w₁x + w₂x^2 + \dots + w_d \mathbf{x}^d
$$


which has $d + 1$ parameters. Degree is a clean complexity dial: degree 1 is a straight line, degree 15 has 16 free parameters and can wiggle through almost anything.

**Why high degree overfits, step by step.**

**Step 1:** A polynomial of degree $d$ can pass exactly through any $d + 1$ points in general position. This is a fact about polynomial interpolation, and it means that with 20 training points, a degree-19 polynomial can achieve *exactly zero* training error.

**Step 2:** Zero training error means the curve passes through every noisy observation — including the noise. The noise is, by definition, not reproducible; a different sample of the same process gives different noise.

**Step 3:** To thread every point, the curve must swing violently between them. Its coefficients become enormous and alternate in sign, so that huge positive and negative terms nearly cancel at the training points and catastrophically fail to cancel between them.

**Step 4:** Therefore the prediction between training points — which is all a test point ever is — is wild. Training error goes to zero while test error explodes. **Large coefficients are the fingerprint of overfitting**, and that observation is precisely what regularization exploits.

**Worked numeric example.** Twenty training points sampled from $\mathbf{y} = sin(1.5\pi \mathbf{x}) + noise$ with noise standard deviation 0.3, $\mathbf{x}$ uniform on `[0, 1]`; 100 test points from the same process. Fitting polynomials of increasing degree by least squares gives:

| Degree | Params | Train MSE | Test MSE | Test/Train | Verdict |
|--------|--------|-----------|----------|-----------|---------|
| 0 | 1 | 0.3487 | 0.6251 | 1.8 | badly underfit (a flat line) |
| 1 | 2 | 0.1770 | 0.3256 | 1.8 | underfit |
| **2** | **3** | **0.0631** | **0.1247** | **2.0** | **best test error** |
| 3 | 4 | 0.0304 | 0.1263 | 4.2 | essentially tied; slightly worse |
| 4 | 5 | 0.0288 | 0.1347 | 4.7 | starting to overfit |
| 5 | 6 | 0.0252 | 0.1858 | 7.4 | overfitting |
| 6 | 7 | 0.0221 | 0.2657 | 12.0 | overfitting |
| 8 | 9 | 0.0192 | 0.5794 | 30.1 | badly overfitting |
| 12 | 13 | 0.0111 | 0.6745 | 61.0 | badly overfitting |
| 15 | 16 | **0.0032** | **73.4877** | 22851 | catastrophic |

**Step 1: Read the training column.** It decreases monotonically, from 0.3487 down to 0.0032. It always will — a degree-$d$ polynomial family contains every degree-$(d-1)$ polynomial as a special case, so the best degree-$d$ fit can never be worse on the training data than the best degree-$(d-1)$ fit. **Training error therefore contains no information about which degree to pick.**

**Step 2: Read the test column.** It falls from 0.6251 to a minimum of 0.1247 at degree 2, then rises, gently at first and then explosively. That is the U-shape of the bias-variance sum, measured rather than asserted.

**Step 3: Locate the regimes.** Degrees 0-1 are the bias-dominated left arm; both errors are high and close together. Degree 2 is the sweet spot. Degrees 5 and up are the variance-dominated right arm; training error keeps falling while test error climbs.

**Step 4: Quantify the gap.** At degree 1 the test error is 1.8× the training error. At degree 15 it is 22,851×. The ratio $E_{test}/E_{train}$ is a serviceable overfitting meter.

**Step 5: Note the floor.** The noise standard deviation is 0.3, so $\sigma ² = 0.09$. The best achievable test MSE is about 0.09, and the best model reached 0.1247 — within about 0.035 of the floor. This tells you the remaining headroom is small, which is exactly the kind of thing you want to know before spending three weeks on a better model.

**Step 6: A numerical footnote worth knowing.** The degree-15 test error of 73.5 comes from `numpy.polyfit`. Fitting the same degree-15 model through scikit-learn's `PolynomialFeatures` + `LinearRegression` gives a train MSE of 0.0149 and a test MSE of 1.4797 — same qualitative story, wildly different magnitude. Neither is wrong: with 20 points and 16 parameters the design matrix is so ill-conditioned that the answer depends on the solver's internals. **Severe overfitting and severe numerical instability arrive together**, and a model whose fitted coefficients change by orders of magnitude when you switch libraries is telling you something about itself.

### Regularization

**The idea.** Step 4 of the overfitting derivation identified large coefficients as the fingerprint of a wildly oscillating fit. So add a term to the loss that penalizes large coefficients, and the optimizer will only pay that price when the data really demands it.


$$
L_{regularized}(\mathbf{w}) = L_{data}(\mathbf{w}) + \lambda  \cdot  penalty(\mathbf{w})
$$


$\lambda  \geq  0$ is the **regularization strength**, a hyperparameter you tune on the validation set. At $\lambda  = 0$ you recover the unregularized model. As $\lambda  \rightarrow  ∞$ all weights are driven to zero and the model predicts a constant.

The two standard penalties, using the norms from [Linear Algebra](../01-math-foundations/01-linear-algebra.md):

- **L2 / ridge:** $penalty = ||\mathbf{w}||₂² = \sum  wⱼ²$. Shrinks all weights smoothly toward zero; none reach zero exactly.
- **L1 / lasso:** $penalty = ||\mathbf{w}||₁ = \sum  |wⱼ|$. Drives some weights to *exactly* zero, so it performs feature selection as a side effect.

Both are implemented in Part 3 (ridge and lasso regression) and reappear as weight decay in Part 4.

**Derivation: ridge regression on a one-parameter model.**

Model $ŷ = wx$, with squared-error loss plus an L2 penalty:

**Step 1: Write the objective.** $\mathbf{L}(\mathbf{w}) = \sum ᵢ (yᵢ - \mathbf{w} xᵢ)² + \lambda w²$.

**Step 2: Differentiate.** By the chain rule from [Calculus](../01-math-foundations/02-calculus.md), the derivative of $(yᵢ - \mathbf{w} xᵢ)²$ with respect to $\mathbf{w}$ is $2(yᵢ - \mathbf{w} xᵢ)\cdot (-xᵢ)$. The derivative of $\lambda w²$ is $2\lambda \mathbf{w}$. So
$\mathbf{L}'(\mathbf{w}) = -2 \sum ᵢ xᵢ(yᵢ - \mathbf{w} xᵢ) + 2\lambda \mathbf{w}$.

**Step 3: Expand the sum.** $\mathbf{L}'(\mathbf{w}) = -2 \sum  xᵢyᵢ + 2w \sum  xᵢ² + 2\lambda \mathbf{w}$.

**Step 4: Set the derivative to zero** (the flat-point condition from Part 1) and divide by 2:
$-\sum  xᵢyᵢ + \mathbf{w} \sum  xᵢ² + \lambda \mathbf{w} = 0$.

**Step 5: Solve for $\mathbf{w}$.** $\mathbf{w}(\sum  xᵢ² + \lambda ) = \sum  xᵢyᵢ$, so


$$
w_{ridge} = (\sum  xᵢyᵢ) / (\sum  xᵢ^2 + \lambda )
$$


**Step 6: Interpret.** The unregularized solution is the $\lambda  = 0$ case, $w_{OLS} = \sum xy / \sum x²$. Regularization adds $\lambda $ to the denominator, so


$$
w_{ridge} = w_{OLS} \cdot  ( \sum xᵢ^2 / (\sum xᵢ^2 + \lambda ) )
$$


— the OLS answer multiplied by a **shrinkage factor** strictly between 0 and 1. The weight is always pulled toward zero, never past it, and never all the way there for finite $\lambda $. Note also that $\lambda $ competes against $\sum xᵢ²$, which grows with the number of data points: with lots of data the same $\lambda $ regularizes less. That is the formal version of "more data reduces overfitting."

**Worked numeric example.** Data: $\mathbf{x} = [1, 2, 3]$, $\mathbf{y} = [2, 4, 6]$ (so the true relationship is exactly $\mathbf{y} = 2x$, with no noise).

**Step 1: Compute $\sum  xᵢyᵢ$.** $1(2) + 2(4) + 3(6) = 2 + 8 + 18 = 28$.

**Step 2: Compute $\sum  xᵢ²$.** $1 + 4 + 9 = 14$.

**Step 3: $\lambda  = 0$.** $\mathbf{w} = 28/(14 + 0) = 28/14 = 2.000$. The exact truth, as expected with noiseless data.

**Step 4: $\lambda  = 7$.** $\mathbf{w} = 28/(14 + 7) = 28/21 \approx  1.333$. Shrinkage factor $14/21 \approx  0.667$.

**Step 5: $\lambda  = 14$.** $\mathbf{w} = 28/(14 + 14) = 28/28 = 1.000$ — exactly half the true value. Shrinkage factor $14/28 = 0.5$. The rule of thumb falls out: **$\lambda $ equal to $\sum xᵢ²$ halves the weight.**

**Step 6: $\lambda  = 126$.** $\mathbf{w} = 28/140 = 0.200$. Shrinkage factor $14/140 = 0.1$.

**Step 7: The tradeoff, made numeric.** With $\lambda  = 14$ the fitted model is $ŷ = \mathbf{x}$, which predicts `1, 2, 3` against true values `2, 4, 6`. Training MSE $= ((2-1)² + (4-2)² + (6-3)²)/3 = (1 + 4 + 9)/3 = 14/3 \approx  4.667$, versus 0 at $\lambda  = 0$. **Regularization always makes training error worse.** Here, with noiseless data, that is pure loss — there was no noise to protect against, so the correct $\lambda $ is 0. On noisy data the same shrinkage that costs you 4.667 in training error can buy back far more in test error, and only the validation set can tell you which situation you are in.

**Derivation: why L1 produces exact zeros.** Replace the penalty with $\lambda |\mathbf{w}|$ and repeat.

**Step 1:** $\mathbf{L}(\mathbf{w}) = \sum  (yᵢ - \mathbf{w} xᵢ)² + \lambda |\mathbf{w}|$. The absolute value is not differentiable at $\mathbf{w} = 0$, which is precisely why the behavior differs.

**Step 2:** For $\mathbf{w} > 0$, $d|\mathbf{w}|/dw = 1$, so $\mathbf{L}'(\mathbf{w}) = -2\sum xy + 2w\sum x² + \lambda $. Setting it to zero gives $\mathbf{w} = (\sum xy - \lambda /2)/\sum x²$, valid only while that expression stays positive.

**Step 3:** The L2 penalty's derivative was $2\lambda \mathbf{w}$, which *vanishes* as $\mathbf{w} \rightarrow  0$ — the pull toward zero weakens as you approach zero, so you never arrive. The L1 penalty's derivative is the *constant* $\lambda $, which does not weaken. That constant pull is what pushes weights the last stretch to exactly zero.

**Step 4: Numerically, with $\sum xy = 28$ and $\sum x² = 14$.** At $\lambda  = 20$: $\mathbf{w} = (28 - 10)/14 = 18/14 \approx  1.286$. At $\lambda  = 40$: $\mathbf{w} = (28 - 20)/14 = 8/14 \approx  0.571$. At $\lambda  = 56$: $\mathbf{w} = (28 - 28)/14 = 0$ — **exactly zero**, and for every $\lambda  > 56$ it stays exactly zero. Compare L2, which at $\lambda  = 56$ gives $28/70 = 0.4$, still nonzero, and which never reaches zero for any finite $\lambda $.

**Step 5: The practical consequence.** L1 on a 10,000-feature model typically returns a few hundred nonzero weights and a **sparse, interpretable** model. L2 returns 10,000 small weights and usually slightly better predictions. Elastic Net uses both penalties at once. Note the prerequisite from Chapter 2: penalties compare weights across features, so **features must be scaled first**, or you penalize a dollars-denominated feature differently from the same feature in thousands of dollars.

### Learning Curves

A **learning curve** plots training and validation error against the *number of training examples* (as opposed to the complexity curve above, which varies model capacity at fixed `n`). Fit the model on 10 examples, then 20, then 50, and so on, recording both errors each time. The shape diagnoses your situation and — crucially — tells you whether collecting more data will help.

**Step 1: What the training curve does.** It starts very low (fitting 5 points is easy for almost any model) and rises as `n` grows, because more points are harder to fit simultaneously. It plateaus.

**Step 2: What the validation curve does.** It starts high (a model fit on 5 points generalizes badly) and falls as `n` grows. It plateaus.

**Step 3: The two plateaus and the gap between them are the diagnosis.**

- **High bias / underfitting:** both curves converge quickly to a *high* error and sit almost on top of each other. The model is at its ceiling. **More data will not help at all** — you are already at the plateau, and adding examples to a model that cannot represent the pattern changes nothing. Increase capacity instead.
- **High variance / overfitting:** training error stays low, validation error stays much higher, and a wide gap persists but is still visibly narrowing at the right-hand edge. **More data will help**, and the slope of the validation curve tells you roughly how much.
- **Good fit:** both curves converge to a low error with a small gap, and the validation curve has flattened.

**Step 4: The decision this actually drives.** "Should we spend $200k labeling more data?" is answered by whether the validation curve is still descending at your current `n`. If it flattened at $n = 5,000$ and you have 50,000 examples, more data is wasted money and the problem is model capacity or feature quality.

**Step 5: A related but distinct curve.** Plotting training and validation error against *training epochs* for a neural network gives the same shape in time: validation error falls, bottoms out, then rises as the model begins memorizing. Stopping at the bottom is **early stopping**, the cheapest regularizer there is, and it is used in essentially every deep learning run in Parts 4-6.

## Where This Is Used in Machine Learning

**The train/test gap is the first diagnostic in every project.** Before tuning anything, print both numbers. The four-row table above tells you which half of the possible fixes to ignore, and it routinely saves days — adding regularization to an underfitting model makes it worse, and people do this constantly.

**Every classical model in Part 3 has an explicit complexity dial**, and tuning it is tuning bias against variance: polynomial degree, $k$ in k-nearest-neighbors (small $k$ = high variance; $k = n$ = maximal bias), tree depth and minimum-samples-per-leaf, the number of trees and learning rate in gradient boosting, $\mathbf{C}$ in an SVM (which is an inverse regularization strength).

**Ensembles are a direct exploitation of the decomposition.** Averaging many high-variance, low-bias models reduces variance without touching bias — that is precisely what **bagging** and **random forests** do (Part 3). **Boosting** attacks the other term, combining many high-bias weak learners to reduce bias. Knowing which term a method targets tells you when to reach for it.

**Deep learning is largely a regularization toolkit** (Parts 4-5). Weight decay is L2. Dropout randomly zeroes activations to prevent co-adaptation. Batch normalization adds noise that regularizes. Data augmentation manufactures new training examples to move you rightward along the learning curve. Early stopping is Step 5 above. Every one of these is a bias-variance intervention.

**Fine-tuning a large language model on a small dataset (Part 6) is the overfitting problem in its most acute form**: billions of parameters, perhaps a thousand examples. The whole field of parameter-efficient fine-tuning — LoRA and its relatives — is a capacity-control response, freezing most parameters so only a few million can move.

**In interviews (Part 8), "your training accuracy is 99% and your test accuracy is 70% — what do you do?" is a standard question.** The expected answer is the diagnosis, then the ranked fixes: more data first if the learning curve says it will help, then regularization, then a smaller model, then better features. Being able to say *why* each fix targets variance rather than bias is what distinguishes a strong answer.

## Diagrams

**The same 20 noisy points, fit three ways.** Read down each column: the complexity dial changes only the fitted curve, not the data.

```mermaid
flowchart TD
    D["The same 20 training points<br/>sampled from y = sin(1.5 pi x) + noise"]

    D --> U["<b>UNDERFIT</b> - degree 1<br/>a straight line through a curve"]
    D --> G["<b>GOOD FIT</b> - degree 2<br/>follows the curve, ignores the wiggles"]
    D --> O["<b>OVERFIT</b> - degree 15<br/>threads every single point exactly"]

    U --> U1["train MSE 0.1770<br/>test MSE 0.3256"]
    G --> G1["train MSE 0.0631<br/>test MSE 0.1247"]
    O --> O1["train MSE 0.0032<br/>test MSE 73.49"]

    U1 --> U2["High BIAS, low variance<br/>systematically wrong<br/>in the same way every time"]
    G1 --> G2["Balanced<br/>near the noise floor<br/>(sigma squared = 0.09)"]
    O1 --> O2["Low bias, high VARIANCE<br/>huge alternating coefficients;<br/>a different sample gives a<br/>completely different curve"]

    U2 --> U3["FIX: add capacity<br/>higher degree, more features,<br/>less regularization"]
    G2 --> G3["FIX: nothing. Ship it."]
    O2 --> O3["FIX: remove capacity<br/>more data, regularization,<br/>lower degree, early stopping"]

    style U1 fill:#ffe6cc
    style G1 fill:#d5e8d4
    style O1 fill:#f8cecc
```

**Bias, variance, and their sum as model complexity increases.** The minimum of the total is to the *left* of where bias bottoms out — the whole point of the tradeoff.

```mermaid
xychart-beta
    title "Error vs model complexity (polynomial degree)"
    x-axis "polynomial degree" [0, 1, 2, 3, 4, 5, 6, 8, 12, 15]
    y-axis "mean squared error" 0 --> 0.70
    line "test error (bias^2 + var + noise)" [0.6251, 0.3256, 0.1247, 0.1263, 0.1347, 0.1858, 0.2657, 0.5794, 0.6745, 0.6900]
    line "training error (falls forever)" [0.3487, 0.1770, 0.0631, 0.0304, 0.0288, 0.0252, 0.0221, 0.0192, 0.0111, 0.0032]
```

Training error (lower line) decreases monotonically and never turns around, which is why it can never select a degree. Test error (upper line) is U-shaped, bottoming at degree 2. Left of the minimum, error is dominated by **bias**; right of it, by **variance**. The degree-15 test error is truncated at 0.69 here so the rest of the curve stays visible — its actual value is 73.5.

**Learning curves: does more data help?** Two scenarios, same axes.

```mermaid
xychart-beta
    title "Error vs training-set size (high variance: gap still closing)"
    x-axis "number of training examples" [10, 20, 50, 100, 200, 500, 1000]
    y-axis "error" 0 --> 0.60
    line "validation error" [0.55, 0.44, 0.33, 0.26, 0.21, 0.17, 0.15]
    line "training error" [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
```

A wide gap that is still narrowing at the right-hand edge: **more data will help**. Compare the high-bias case, where both curves meet quickly at a high value and flatten — there the same $200k spent on labeling buys nothing, and the money should go to features or capacity instead.

**How to diagnose and what to do about it.** The whole chapter as a decision procedure.

```mermaid
flowchart TD
    S["Model trained.<br/>Compute E_train and E_test."]
    S --> Q1{"Is E_train<br/>acceptably low?"}

    Q1 -->|"No - both errors high"| UF["<b>UNDERFITTING</b><br/>high bias"]
    Q1 -->|"Yes"| Q2{"Is E_test close<br/>to E_train?"}

    Q2 -->|"No - big gap"| OF["<b>OVERFITTING</b><br/>high variance"]
    Q2 -->|"Yes"| Q3{"Is E_test near the<br/>irreducible floor<br/>sigma squared?"}

    Q3 -->|"Yes"| DONE["<b>DONE</b><br/>you are at the noise limit;<br/>only better DATA can help now"]
    Q3 -->|"No"| BOTH["Both bias and variance<br/>are contributing.<br/>Improve features."]

    UF --> UFA["Add capacity: higher degree,<br/>deeper net, more features<br/>Reduce lambda<br/>Train longer<br/>NOT more data - check the<br/>learning curve first"]

    OF --> OFQ{"Is the learning curve's<br/>validation error still<br/>falling at your n?"}
    OFQ -->|"Yes"| MORE["Get more data<br/>(or augment it)"]
    OFQ -->|"No"| REG["Increase lambda<br/>Smaller model<br/>Dropout / early stopping<br/>Feature selection<br/>Ensemble (bagging)"]

    style UF fill:#ffe6cc
    style OF fill:#f8cecc
    style DONE fill:#d5e8d4
```

## From-Scratch Implementation

Polynomial fitting with `numpy.polyfit`, which exposes the mechanism rather than hiding it: you can print the coefficients and watch them explode.

```python
import numpy as np
import warnings
warnings.filterwarnings("ignore")          # polyfit warns about ill-conditioning

rng = np.random.default_rng(0)

def true_function(x):
    return np.sin(1.5 * np.pi * x)

# 20 noisy training points, 100 noisy test points, same process
NOISE_SD = 0.3
x_train = np.sort(rng.uniform(0, 1, 20))
y_train = true_function(x_train) + rng.normal(0, NOISE_SD, 20)
x_test = np.sort(rng.uniform(0, 1, 100))
y_test = true_function(x_test) + rng.normal(0, NOISE_SD, 100)


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def fit_and_score(degree):
    coeffs = np.polyfit(x_train, y_train, degree)          # least squares
    train = mse(y_train, np.polyval(coeffs, x_train))
    test = mse(y_test, np.polyval(coeffs, x_test))
    return coeffs, train, test


print(f"irreducible error floor: sigma^2 = {NOISE_SD ** 2:.4f}\n")
print(f"{'deg':>4} {'params':>7} {'train MSE':>11} {'test MSE':>11} "
      f"{'ratio':>10} {'max |coef|':>12}")
print("-" * 60)

results = {}
for d in [0, 1, 2, 3, 4, 5, 6, 8, 12, 15]:
    coeffs, tr, te = fit_and_score(d)
    results[d] = (tr, te)
    print(f"{d:>4} {d + 1:>7} {tr:>11.4f} {te:>11.4f} "
          f"{te / tr:>10.1f} {np.abs(coeffs).max():>12.1f}")

best = min(results, key=lambda d: results[d][1])
print(f"\nbest degree by TEST error: {best}  (test MSE {results[best][1]:.4f})")
print(f"best degree by TRAIN error: "
      f"{min(results, key=lambda d: results[d][0])}  <- always the largest degree,")
print("   which is why training error can never be used to choose complexity.")

# Look at WHY degree 15 fails: the coefficients themselves
print("\ndegree 2 coefficients (highest power first):")
print(np.round(fit_and_score(2)[0], 3))
print("\ndegree 15 coefficients:")
print(np.array2string(fit_and_score(15)[0], precision=1, suppress_small=False))
print("\nHuge alternating coefficients that nearly cancel at the training points")
print("and fail to cancel between them. That is the overfitting mechanism, and")
print("shrinking these numbers is exactly what regularization does.")
```

Output:


$$
irreducible error floor: sigma^2 = 0.0900

 deg  params   train MSE    test MSE      ratio   max |coef|
------------------------------------------------------------
   0       1      0.3487      0.6251        1.8          0.0
   1       2      0.1770      0.3256        1.8          1.3
   2       3      0.0631      0.1247        2.0          4.4
   3       4      0.0304      0.1263        4.2         18.9
   4       5      0.0288      0.1347        4.7         10.5
   5       6      0.0252      0.1858        7.4        155.4
   6       7      0.0221      0.2657       12.0        648.3
   8       9      0.0192      0.5794       30.1      26426.1
  12      13      0.0111      0.6745       61.0   14250971.5
  15      16      0.0032     73.4877    22851.2 28859339719.1

best degree by TEST error: 2  (test MSE 0.1247)
best degree by TRAIN error: 15  <- always the largest degree,
   which is why training error can never be used to choose complexity.

degree 2 coefficients (highest power first):
[-4.399  2.732  0.24 ]

degree 15 coefficients:
[ 4.2e+08 -3.2e+09  1.1e+10 -2.2e+10  2.9e+10 -2.7e+10  1.8e+10 -8.8e+09
  3.1e+09 -7.6e+08  1.3e+08 -1.4e+07  9.1e+05 -2.8e+04  3.6e+02 -8.1e-01]
$$


Read the last column. As the degree grows the largest coefficient goes from 0.03 to 28.9 *billion*. That number *is* the overfitting, and the degree-15 coefficient list shows the mechanism explicitly: the terms alternate in sign and reach $2.9 \times  10¹⁰$, so at any training point a $+2.9 \times  10¹⁰$ contribution is cancelled almost exactly by a $-2.7 \times  10¹⁰$ one. Move a hairsbreadth off a training point and the cancellation fails, because $x¹^5$ changes far faster than $\mathbf{x}^2$, and the prediction detonates. Compare degree 2, whose three coefficients are $-4.399, 2.732, 0.240$ — all small, all doing honest work. Everything called "regularization" in this book is some way of preventing that last column from growing.

## Library Implementation

The same experiment via `Pipeline` + `PolynomialFeatures` + `LinearRegression`, then the fix: `Ridge` on the same degree-15 model.

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import validation_curve, learning_curve

rng = np.random.default_rng(0)
f = lambda x: np.sin(1.5 * np.pi * x)

x_train = np.sort(rng.uniform(0, 1, 20)); y_train = f(x_train) + rng.normal(0, 0.3, 20)
x_test = np.sort(rng.uniform(0, 1, 100)); y_test = f(x_test) + rng.normal(0, 0.3, 100)
X_train, X_test = x_train.reshape(-1, 1), x_test.reshape(-1, 1)

# --- 1. The complexity sweep --------------------------------------------
print(f"{'deg':>4} {'train MSE':>11} {'test MSE':>11}")
for d in [1, 2, 4, 15]:
    model = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(X_train, y_train)
    tr = mean_squared_error(y_train, model.predict(X_train))
    te = mean_squared_error(y_test, model.predict(X_test))
    print(f"{d:>4} {tr:>11.4f} {te:>11.4f}")

# --- 2. Regularization rescues the over-complex model --------------------
print(f"\nDegree 15 with ridge (L2). alpha is sklearn's name for lambda.")
print(f"{'alpha':>10} {'train MSE':>11} {'test MSE':>11}")
for alpha in [0.0, 1e-6, 1e-3, 1.0]:
    last = LinearRegression() if alpha == 0 else Ridge(alpha=alpha)
    model = make_pipeline(PolynomialFeatures(15), last).fit(X_train, y_train)
    tr = mean_squared_error(y_train, model.predict(X_train))
    te = mean_squared_error(y_test, model.predict(X_test))
    print(f"{alpha:>10} {tr:>11.4f} {te:>11.4f}")

# --- 3. L1 vs L2: sparsity ----------------------------------------------
# Scale first -- penalties are meaningless on unscaled features (Chapter 2).
ridge = make_pipeline(PolynomialFeatures(15), StandardScaler(),
                      Ridge(alpha=0.1)).fit(X_train, y_train)
lasso = make_pipeline(PolynomialFeatures(15), StandardScaler(),
                      Lasso(alpha=0.01, max_iter=100000)).fit(X_train, y_train)
print("\nnonzero coefficients out of 16:")
print("  ridge (L2):", int(np.sum(np.abs(ridge[-1].coef_) > 1e-8)))
print("  lasso (L1):", int(np.sum(np.abs(lasso[-1].coef_) > 1e-8)),
      " <- L1 zeroes features outright")

# --- 4. validation_curve does the complexity sweep for you --------------
degrees = np.arange(1, 11)
tr_scores, va_scores = validation_curve(
    make_pipeline(PolynomialFeatures(), LinearRegression()),
    X_train, y_train,
    param_name="polynomialfeatures__degree", param_range=degrees,
    cv=5, scoring="neg_mean_squared_error")
print("\ndegree | CV validation MSE (5-fold)")
for d, s in zip(degrees, -va_scores.mean(axis=1)):
    print(f"{d:>6} | {s:.4f}")

# --- 5. learning_curve answers 'would more data help?' -------------------
# Needs a bigger pool: a learning curve is meaningless if every point on it
# has fewer examples than the model has parameters.
x_big = rng.uniform(0, 1, 300); y_big = f(x_big) + rng.normal(0, 0.3, 300)
sizes, tr_lc, va_lc = learning_curve(
    make_pipeline(PolynomialFeatures(9), LinearRegression()),
    x_big.reshape(-1, 1), y_big,
    train_sizes=[20, 40, 80, 160, 240], cv=5,
    scoring="neg_mean_squared_error")
print("\n n_train | train MSE | validation MSE |    gap")
for n, a, b in zip(sizes, -tr_lc.mean(axis=1), -va_lc.mean(axis=1)):
    print(f"{n:>8} | {a:>9.4f} | {b:>14.4f} | {b - a:>8.4f}")
```

Key output:


$$
deg   train MSE    test MSE
   1      0.1770      0.3256
   2      0.0631      0.1247
   4      0.0288      0.1347
  15      0.0149      1.4797

Degree 15\quad \text{with} \quad ridge (L2). alpha is sklearn's name\quad \text{for} \quad lambda.
     alpha   train MSE    test MSE
       0.0      0.0149      1.4797
     1e-06      0.0219      0.4527
     0.001      0.0269      0.2214
       1.0      0.1104      0.2015

nonzero coefficients out of 16:
  ridge (L2): 15
  lasso (L1): 3  <- L1 zeroes features outright

 n_{train} | train MSE | validation MSE |    gap
      20 |    0.0410 |         0.2620 |   0.2210
      40 |    0.0573 |         0.1205 |   0.0632
      80 |    0.0708 |         0.0931 |   0.0223
     160 |    0.0787 |         0.0860 |   0.0073
     240 |    0.0805 |         0.0852 |   0.0047
$$


This is the chapter's thesis in eight numbers. The degree-15 model is hopeless unregularized: test MSE 1.4797, over eleven times worse than the degree-2 model. Adding an L2 penalty of $\alpha  = 0.001$ cuts test error to 0.2214 — a 6.7× improvement — at the cost of *raising* training error from 0.0149 to 0.0269. **You paid in training error and were repaid many times over in test error.** That is regularization, and it is why "minimize training error" is never the objective.

Note also that $\alpha  = 1.0$ is starting to over-regularize: training error has climbed to 0.1104, worse than the unregularized degree-2 model, and test error has stopped improving meaningfully. $\alpha $ is itself a bias-variance dial and has its own U-shape, which is what $validation_{curve}$ in step 4 is for.

The L1-versus-L2 comparison shows the sparsity difference directly: on the same 16 polynomial features, ridge keeps 15 nonzero coefficients while lasso keeps 3. Lasso did not merely shrink the other 13 — it set them to exactly zero and removed those features from the model.

Finally, read the learning curve. Training error *rises* (0.0410 → 0.0805) as more examples must be fit at once, validation error *falls* (0.2620 → 0.0852), and the gap collapses from 0.2210 to 0.0047. Both curves have converged to roughly 0.08, just above the noise floor of $\sigma ² = 0.09$ — so this model at $n = 240$ is neither overfitting nor underfitting, and **collecting a 400th example would be wasted money.** That is a decision the error numbers alone could never have supported.

## Exercises

1. **Diagnose each model.** For each train/test error pair, classify as underfitting, overfitting, well-fit, or broken, and give the single highest-value next action. Assume the irreducible error floor is $\sigma ² = 0.05$ and errors are MSE.
   (a) train 0.42, test 0.45 &nbsp; (b) train 0.004, test 0.61 &nbsp; (c) train 0.06, test 0.08 &nbsp; (d) train 0.31, test 0.09 &nbsp; (e) train 0.02, test 0.24, and the validation learning curve is still descending steeply at the current 800 examples &nbsp; (f) train 0.02, test 0.24, and the validation learning curve flattened at 2,000 examples (you have 50,000).

   **Answer.**
   (a) **Underfitting.** Both errors are high (roughly 8× the noise floor) and nearly equal, so the gap is negligible and the model is at its representational ceiling. **Action: add capacity** — higher-degree features, a deeper model, better features, or less regularization. Do *not* collect more data; a model that cannot represent the pattern will not represent it better with more examples.
   (b) **Overfitting, severely.** Training error is below the noise floor of 0.05, which is the definitive tell: the model is fitting noise, since no honest model can beat $\sigma ²$. The ratio is 152×. **Action: reduce capacity** — regularize, shrink the model, get more data.
   (c) **Well-fit.** Test error 0.08 against a floor of 0.05 leaves only 0.03 of reducible error, and the gap is 0.02. There is little headroom left; further modeling effort has poor expected return. **Action: ship it**, and if you need better, attack the floor itself with better features or cleaner labels.
   (d) **Broken.** Test error should not be dramatically *below* training error. Likely causes, in order of frequency: dropout or data augmentation active during training but not evaluation (which inflates measured training error and is benign); a test set that is easier than the training set because the split was not random; or an outright bug such as evaluating on the wrong array. **Action: audit the pipeline before interpreting any number.**
   (e) **Overfitting, and more data is the right fix.** The still-descending validation curve is direct evidence that the model is data-limited. **Action: collect or augment data**, which reduces variance without giving up any capacity — strictly better than regularizing if you can afford it.
   (f) **Overfitting, and more data is the wrong fix.** Identical errors to (e), opposite action: the curve flattened at 2,000 examples, so examples 2,001 through 50,000 are already contributing nothing. **Action: regularize, shrink the model, or select features.** This pair is the point of the exercise — the error numbers alone cannot distinguish (e) from (f); only the learning curve can.

2. **Ridge arithmetic and the shrinkage factor.** Data $\mathbf{x} = [2, 4, 6, 8]$, $\mathbf{y} = [5, 9, 14, 18]$, model $ŷ = wx$. (a) Compute $\sum xy$ and $\sum x²$. (b) Find $\mathbf{w}$ for $\lambda  = 0, 30, 120$. (c) State the shrinkage factor in each case. (d) What $\lambda $ reduces $\mathbf{w}$ to one quarter of the OLS value? (e) You now have 400 data points instead of 4, drawn from the same process. What happens to the effect of $\lambda  = 30$, and what does that say about the relationship between data volume and regularization?

   **Answer.**
   **Step 1: (a) $\sum xy$.** $2(5) + 4(9) + 6(14) + 8(18) = 10 + 36 + 84 + 144$ = **274**.
   **Step 2: $\sum x²$.** $4 + 16 + 36 + 64$ = **120**.
   **Step 3: (b) $\lambda  = 0$.** $\mathbf{w} = 274/120$ = **2.2833** — the OLS solution.
   **Step 4: $\lambda  = 30$.** $\mathbf{w} = 274/(120 + 30) = 274/150$ = **1.8267**.
   **Step 5: $\lambda  = 120$.** $\mathbf{w} = 274/(120 + 120) = 274/240$ = **1.1417**, exactly half of 2.2833 ✓ — confirming the rule that $\lambda  = \sum x²$ halves the weight.
   **Step 6: (c) Shrinkage factors.** $\sum x²/(\sum x² + \lambda )$: at $\lambda  = 0$ it is $120/120$ = **1.000** (no shrinkage); at $\lambda  = 30$, $120/150$ = **0.800**; at $\lambda  = 120$, $120/240$ = **0.500**. Check: $2.2833 \times  0.8 = 1.8267$ ✓ and $2.2833 \times  0.5 = 1.1417$ ✓.
   **Step 7: (d)** We need $120/(120 + \lambda ) = 0.25$, so $120 + \lambda  = 480$, giving $\lambda $ = **360**. Verify: $274/480 = 0.5708$, and $2.2833/4 = 0.5708$ ✓. The general rule: to keep a fraction $c$ of the OLS weight, set $\lambda  = \sum x²(1 - c)/c$.
   **Step 8: (e)** With 100× as many points from the same process, $\sum x²$ grows roughly 100-fold to about 12,000. The shrinkage factor becomes $12000/12030$ ≈ **0.9975** — $\lambda  = 30$ now shrinks the weight by a quarter of one percent instead of 20%, essentially no regularization at all. **The data term scales with `n` while the penalty term does not**, so the same $\lambda $ regularizes progressively less as data accumulates. Two consequences: $\lambda $ must be re-tuned whenever the dataset size changes materially, and "more data" and "more regularization" are genuinely interchangeable defenses against variance — which is why libraries often normalize the loss by `n` so that $\lambda $ retains a stable meaning.

3. **Read three learning curves.** For each, say whether the problem is bias or variance, whether more data helps, and what you would do next.
   (a) Training error rises from 0.02 to 0.31 and validation falls from 0.36 to 0.33 as `n` goes 50 → 5,000; the two curves are 0.02 apart at the end and flat.
   (b) Training error rises from 0.001 to 0.01 and validation falls from 0.50 to 0.28 over the same range, still visibly descending; the final gap is 0.27.
   (c) Both curves fall together to 0.06 and 0.07 and flatten; the known noise floor is 0.05.

   **Answer.**
   (a) **High bias / underfitting.** The signature is convergence of the two curves to a *high* common value, with no gap left to close. **More data will not help** — the model has already extracted everything it can represent, and adding examples to a saturated model changes nothing. **Next:** increase capacity (more features, higher-degree terms, a bigger model), reduce regularization, or engineer better features. Note the training error *rising* to 0.31 is not a failure: it is the model correctly refusing to fit 5,000 points it cannot represent.
   (b) **High variance / overfitting.** Near-zero training error, a persistent 0.27 gap, and — the decisive detail — a validation curve still falling at $n = 5,000$. **More data will help**, and the residual slope estimates how much: extrapolating the trend suggests another few thousand examples buys real improvement. **Next:** get more data or augment it, since that reduces variance at no cost in capacity. If data is unavailable, regularize, shrink the model, or ensemble.
   (c) **Neither — you are done.** Validation error 0.07 against a floor of 0.05 leaves 0.02 of reducible error; the gap is 0.01. Both curves have flattened, so neither more data nor more capacity has anything left to give. **Next:** stop modeling. Any further improvement has to come from attacking the floor itself — better features, more precise measurements, cleaner labels — or from accepting the performance and shipping. Recognizing this state is worth as much as any modeling skill: it is the difference between a project that ends and one that consumes a quarter for a 0.3% gain.

4. **Why does regularization work, mechanically?** (a) In the polynomial example, degree 15's largest coefficient was about 28.9 billion while degree 2's was 4.4. Explain why huge coefficients and overfitting arrive together. (b) Explain why the L2 penalty never sets a weight exactly to zero but the L1 penalty does, in terms of the two penalties' derivatives. (c) Why must features be scaled before applying either penalty? (d) Give a value of $\lambda $ that is too large, and describe what you would observe.

   **Answer.**
   (a) A degree-15 polynomial fit to 20 noisy points must pass very near each one, which means the curve has to reverse direction repeatedly over a short interval. Producing that many turns requires the high-power terms to be large enough to dominate locally. At the training points those enormous positive and negative terms very nearly cancel; a small step away from a training point destroys the cancellation, because $x¹^5$ changes much faster than $\mathbf{x}^2$, and the prediction flies off. So huge coefficients are not a symptom that accompanies overfitting — they are the *mechanism* of it. Penalizing coefficient magnitude therefore attacks the cause directly.
   (b) The L2 penalty $\lambda w²$ has derivative $2\lambda \mathbf{w}$, which is proportional to $\mathbf{w}$ and therefore **vanishes as $\mathbf{w} \rightarrow  0$**. The restoring force weakens exactly as the weight approaches zero, so the weight approaches zero asymptotically and never arrives — an infinitesimal amount of data evidence is enough to keep it slightly nonzero. The L1 penalty $\lambda |\mathbf{w}|$ has derivative $±\lambda $, a **constant** that does not weaken near zero. Whenever the data's pull $|\sum xy|$ is smaller than that constant pull $\lambda /2$, the optimum is exactly $\mathbf{w} = 0$. In the worked example this happened at $\lambda  \geq  56$, and the coefficient stayed at exactly 0 for every larger $\lambda $.
   (c) Both penalties sum functions of the raw weight values, so they treat all weights as if they were on the same scale. But if feature A is measured in dollars and feature B in millions of dollars, the weight needed to express the same relationship differs by a factor of a million — and the penalty would crush A's weight while barely touching B's. The penalty would then be selecting features by their unit of measurement rather than their usefulness. Standardizing every feature to mean 0 and standard deviation 1 (Chapter 2) makes the weights comparable and the penalty meaningful. Note that the intercept is conventionally left unpenalized, since shrinking it would bias predictions toward zero for no reason.
   (d) Any $\lambda $ large enough that the shrinkage factor approaches 0 — in the worked example, $\lambda  = 10,000$ gives $\mathbf{w} = 28/10014 \approx  0.0028$, essentially zero. **What you would observe: training error and validation error both high and nearly equal**, rising together as $\lambda $ increases — the classic underfitting signature, produced deliberately. This is why $\lambda $ is tuned on a validation set over a logarithmic grid ($1e-4, 1e-3, ..., 1e2$) and why the resulting validation curve is itself U-shaped: too little regularization gives variance, too much gives bias, and you want the bottom.

5. **Coding exercise.** Implement $bias_{variance}_experiment(degree, n_{trials}, n_{train})$ that empirically estimates squared bias, variance, and total error at a fixed test point by (i) drawing $n_{trials}$ fresh training sets, (ii) fitting a degree-`degree` polynomial model on each, (iii) recording the prediction at the test point, and (iv) computing the decomposition. Run it for polynomial degrees 1, 3, and 12 and examine how bias and variance move as degree increases.

   **Answer.**

   ```python
   import numpy as np
   import warnings
   warnings.filterwarnings("ignore")

   TRUE = lambda x: np.sin(1.5 * np.pi * x)
   NOISE_SD = 0.3
   X0 = 0.35                                  # the fixed test point


   def make_training_set(rng, n_train):
       x = rng.uniform(0, 1, n_train)
       y = TRUE(x) + rng.normal(0, NOISE_SD, n_train)
       return x, y


   def bias_variance_experiment(degree, n_trials=400, n_train=20, seed=0):
       """Estimate Bias^2, Variance and total expected error at X0."""
       rng = np.random.default_rng(seed)
       preds = np.empty(n_trials)
       for t in range(n_trials):
           x, y = make_training_set(rng, n_train)
           coeffs = np.polyfit(x, y, degree)      # a fresh fit on a fresh sample
           preds[t] = np.polyval(coeffs, X0)

       mean_pred = preds.mean()
       bias_sq = (mean_pred - TRUE(X0)) ** 2      # (average prediction - truth)^2
       variance = preds.var()                     # spread around its OWN average
       noise = NOISE_SD ** 2                      # the irreducible floor
       return {
           "mean_pred": mean_pred,
           "bias_sq": bias_sq,
           "variance": variance,
           "noise": noise,
           "total": bias_sq + variance + noise,
       }


   print(f"true value at x0={X0}: {TRUE(X0):.4f}   noise floor sigma^2 = "
         f"{NOISE_SD ** 2:.4f}\n")
   print(f"{'deg':>4} {'mean pred':>10} {'bias^2':>9} {'variance':>10} "
         f"{'noise':>8} {'total':>9}")
   print("-" * 54)
   for d in [1, 3, 12]:
       r = bias_variance_experiment(d)
       print(f"{d:>4} {r['mean_pred']:>10.4f} {r['bias_sq']:>9.4f} "
             f"{r['variance']:>10.4f} {r['noise']:>8.4f} {r['total']:>9.4f}")
   ```

   Output (exact digits depend on the seed; the pattern does not):

   
$$
true value at x0=0.35: 0.9969   noise floor sigma^2 = 0.0900

    deg  mean pred    bias^2   variance    noise     total
   ------------------------------------------------------
      1     0.5134    0.2338     0.0269   0.0900    0.3507
      3     0.9881    0.0001     0.0179   0.0900    0.1080
     12     1.0606    0.0041     5.8808   0.0900    5.9748
$$


   **What to read from it.** The degree-1 model's average prediction is 0.5134 against a true value of 0.9969 — it is systematically about 0.48 too low, every time, giving $Bias² = (0.5134 - 0.9969)² = 0.2338$. Bias² then collapses by more than a thousandfold to 0.0001 at degree 3, because a cubic can bend to follow a sine curve. Variance moves the other way: $0.0269 \rightarrow  0.0179 \rightarrow  5.8808$. At degree 12 the variance is 219× the degree-1 value, because a 13-parameter polynomial fit to 20 points reacts violently to whichever 20 points it happened to receive. Their sum is U-shaped and minimized at degree 3 (total 0.1080) — 55× better than degree 12 — and the `noise` column never moves: $\sigma ² = 0.09$ is a floor no degree can cross, and degree 3's total of 0.1080 is only 0.018 above it.
   Two honest caveats. First, degree 12's bias² of 0.0041 is *larger* than degree 3's 0.0001, so bias is not perfectly monotone here. That is estimation noise, not a real effect: with variance of 5.88 spread over only 400 trials, the standard error of the mean prediction is about $\\sqrt {5.88/400}  \approx  0.12$, so a bias² estimate of 0.0041 (a bias of 0.064) is statistically indistinguishable from zero. Reading small bias differences off a high-variance model requires far more trials. Second, the whole experiment is **impossible in real life** — it requires drawing 400 independent training sets and knowing the true function. That is exactly why you use a held-out test set, which estimates the *sum* of the three terms without needing to separate them.

## Key Takeaways

- **Underfitting** = high training error *and* high test error; the model is too simple to represent the pattern. **Overfitting** = low training error and much higher test error; the model fit the noise. Only a held-out set distinguishes them, because overfitting is invisible from training data by definition.
- The diagnostic table is the first thing to compute on any disappointing model: both high → add capacity; big gap → remove capacity; both low → done; test below train → your pipeline is broken.
- The **bias-variance decomposition** (a named classical result, stated without proof here) splits expected squared error into $Bias² + Variance + \sigma ²$. Bias is systematic error from an inadequate model family; variance is sensitivity to which training sample you drew; $\sigma ²$ is irreducible noise that no model can beat.
- **The best model is generally neither the lowest-bias nor the lowest-variance one.** In the worked example, models with $Bias² = 16.0 / 0.25 / 0.00$ and $Var = 0.03 / 0.17 / 6.00$ gave total errors of 17.03, **1.42**, and 7.00 — the middle model wins despite having nonzero bias.
- **Training error decreases monotonically with model complexity and can never be used to choose it.** In the polynomial experiment, degree 15 had the best training MSE (0.0032) and a test MSE of 73.5; degree 2 had the best test MSE (0.1247).
- Overfitting's mechanism is **enormous coefficients**: in the same experiment the largest fitted coefficient grew from 0.03 at degree 0 to 2.9 x 10^10 at degree 15. Regularization attacks that mechanism directly.
- **Regularization** adds $\lambda  \cdot  penalty(\mathbf{w})$ to the loss. **L2/ridge** gives $\mathbf{w} = \sum xy/(\sum x² + \lambda )$ — the OLS weight times a shrinkage factor $\sum x²/(\sum x² + \lambda )$ strictly between 0 and 1, so weights shrink but never reach zero. **L1/lasso** has a constant-magnitude derivative and therefore sets weights to *exactly* zero, doing feature selection for free.
- Regularization **always makes training error worse** and is worth it only because it makes test error better. In the library example, $\alpha  = 0.001$ on the degree-15 model raised training MSE from 0.0149 to 0.0269 and cut test MSE from 1.4797 to 0.2214.
- Because $\sum x²$ grows with `n` while $\lambda $ does not, the same $\lambda $ regularizes less as you collect more data — the formal statement of "more data reduces overfitting." Features must be scaled before any penalty, or the penalty selects features by their units.
- **Learning curves** (error versus training-set size) answer the question more data cannot answer any other way: if the validation curve is still descending, collect more data; if it has flattened, do not — fix capacity or features instead.
- The classical U-shape is the right default but not a law. Very large modern networks exhibit **double descent**, and models trained for a single pass over enormous corpora (Part 6) barely overfit at all.

## Further Reading

- **Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 7 ("Model Assessment and Selection")** — the formal derivation of the bias-variance decomposition this chapter only names, plus AIC, BIC, and the effective-degrees-of-freedom view of regularization. Free online.
- **James, Witten, Hastie, and Tibshirani, *An Introduction to Statistical Learning*, Chapters 2 and 6** — the same material at roughly this book's level, with excellent plots of the U-shaped test-error curve and of ridge/lasso coefficient paths as $\lambda $ varies. Free online, and the natural next read.
- **Andrew Ng, *Machine Learning Yearning*, Parts II-III** — the practical decision procedure for bias-versus-variance diagnosis on real projects, including how to compare against human-level performance to estimate the irreducible floor. No math; pure judgment.
- **Belkin, Hsu, Ma, and Mandal, "Reconciling Modern Machine Learning Practice and the Bias-Variance Trade-off" (PNAS, 2019)** — the double-descent paper, showing test error falling again past the interpolation threshold. Read it after this chapter so you know where the classical picture stops applying.
- **Trevor Hastie et al., "Statistical Learning with Sparsity"** — book-length treatment of the L1 penalty, why it produces exact zeros, and the geometry behind it. Free online; go here if the L1-versus-L2 distinction still feels like a rule rather than a consequence.
