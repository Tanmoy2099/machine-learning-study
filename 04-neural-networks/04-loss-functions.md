# Loss Functions

## Intuition

Every network trained so far in this book — the perceptron, the 2-2-1 MLP of Chapters 1 and 2 — needed a number that says "how wrong is this prediction," because gradient descent has nothing to descend without one. [Linear Regression](../03-classical-ml/01-linear-regression.md) picked mean squared error; [Logistic Regression](../03-classical-ml/02-logistic-regression.md) picked binary cross-entropy. Neither chapter dwelt on *why* those particular formulas, versus some other measure of wrongness, because the choice mattered less there than the mechanics of fitting. In a neural network the loss function matters enormously, because it is the *only* channel through which the entire multi-layer machinery of Chapters 1–3 receives feedback about what to change. Backpropagation faithfully propagates whatever gradient the loss hands it — a loss that saturates, that ignores outliers, or that assumes the wrong output structure will quietly cripple training no matter how well-designed the network architecture is.

This chapter treats loss functions as first-class design decisions rather than defaults. It generalizes binary cross-entropy to more than two classes (**categorical cross-entropy**), derives it step by step on a worked 3-class example; introduces **Huber loss** as an explicit compromise between MSE's sensitivity to outliers and MAE's insensitivity to them, worked on data that actually contains an outlier so the difference is visible in real numbers rather than asserted; and closes with a direct mapping from task type to recommended loss, because "which loss do I use" is one of the first architectural decisions in any real training pipeline.

## The Math

### Recap: MSE and Binary Cross-Entropy, Generalized

**Mean squared error**, from [Linear Regression](../03-classical-ml/01-linear-regression.md), for predictions `ŷᵢ` and targets `yᵢ` over `n` examples:


$$
MSE = (1/n) \sum ᵢ (ŷᵢ - yᵢ)^2
$$


**Binary cross-entropy**, from [Logistic Regression](../03-classical-ml/02-logistic-regression.md), for a predicted probability `pᵢ` and a binary label `yᵢ ∈ {0,1}`:


$$
BCE = -(1/n) \sum ᵢ [yᵢ \log (pᵢ) + (1-yᵢ) \log (1-pᵢ)]
$$


Both formulas were originally derived from maximum likelihood: MSE falls out of assuming Gaussian-distributed noise around the true value; BCE falls out of treating the label as a Bernoulli draw with success probability $p$. Nothing about that derivation is specific to a linear model — a neural network's output layer sits in exactly the same place a linear or logistic regression's output sat, so both losses transfer over unchanged. What *is* new in this chapter is what happens when the output is not one number or one probability, but a whole probability distribution over more than two classes.

### Categorical Cross-Entropy

**Setup.** A $\mathbf{K}$-class classification network's output layer produces a **softmax** distribution $p = (p₁, ..., p_K)$, $\sum ₖ pₖ = 1$, $pₖ \geq  0$. The true label is one-hot: $\mathbf{y} = (y₁,...,y_K)$ with $y_c = 1$ for the true class $c$ and `0` elsewhere.

**Step 1: start from the same maximum-likelihood argument as binary cross-entropy.** The probability the model assigns to the *observed* label, under a categorical (multi-class Bernoulli) distribution, is $\prod ₖ pₖ^{yₖ}$ — because $yₖ = 0$ for every class except the true one $c$, every factor except $pc^{1} = pc$ collapses to $pₖ^0 = 1$. So the likelihood of one example reduces to `pc`, the probability the model placed on the class that actually occurred.

**Step 2: take the negative log-likelihood**, exactly as in binary cross-entropy (turns the product over examples into a sum, and flips maximization into the minimization convention optimizers use):


$$
L = -\log (pc) = -\sum ₖ yₖ \log (pₖ)
$$


The sum form and the single-term form are identical because $yₖ = 0$ zeroes out every term except the true class.

**Step 3: average over `n` examples.**


$$
Categorical Cross-Entropy = -(1/n) \sum ᵢ \sum ₖ yᵢₖ \log (pᵢₖ)
$$


**Step 4: sanity-check against binary cross-entropy.** For $\mathbf{K}=2$ with $p = (p, 1-p)$ and $\mathbf{y} = (\mathbf{y}, 1-\mathbf{y})$, this reduces to $-[\mathbf{y} \log  p + (1-\mathbf{y}) \log (1-p)]$ — exactly the binary cross-entropy formula above. Categorical cross-entropy is the strict generalization, not a different idea.

**Worked example.** Two examples pass through a 3-class softmax output.

- Example 1: softmax output $p = (0.70, 0.20, 0.10)$, true class is class 1 (index 0), so $\mathbf{y} = (1,0,0)$.
  Only the class-1 term survives: $L₁ = -\log (0.70) = 0.356675$.
- Example 2: softmax output $p = (0.10, 0.30, 0.60)$, true class is class 3 (index 2), so $\mathbf{y} = (0,0,1)$.
  Only the class-3 term survives: $L₂ = -\log (0.60) = 0.510826$.

**Step 5: average.** $Mean CE = (0.356675 + 0.510826) / 2 = 0.433750$ (verified by direct computation below).

**Step 6: read the shape of the penalty.** Example 1's model put 70% of its probability mass on the correct class and paid `0.357`. Example 2's model put only 60% on the correct class — still the plurality, still a "correct" prediction if you threshold at the argmax — and paid a larger `0.511`, because cross-entropy penalizes the *gap between confidence and certainty*, not just whether the argmax happened to be right. A model that is right but unsure is charged more than a model that is right and sure, which is exactly the training signal you want: it keeps pushing weights to sharpen correct-but-uncertain predictions even after they would already be scored "correct" by accuracy.

### Huber Loss

**Setup.** MSE and MAE (mean absolute error, $(1/n)\sum |ŷᵢ-yᵢ|$) sit at two extremes for how a loss treats a badly-wrong prediction (an **outlier** in the residuals): MSE squares the residual, so one huge miss dominates the entire average; MAE takes the absolute value, so every miss — huge or tiny — contributes at a rate strictly proportional to its size, with no extra penalty for being *very* wrong. Huber loss is the compromise: quadratic (like MSE) for small residuals, where squaring is harmless and gives a smooth, well-behaved gradient; linear (like MAE) for large residuals, where MSE's squaring would let one outlier dominate the entire loss.

**Formula**, with a threshold hyperparameter $\delta$ and residual $r = ŷ - \mathbf{y}$:


$$
Huber(r) = 0.5\cdot r^2                 if |r| \leq  \delta 
         = \delta \cdot (|r| - 0.5\cdot \delta )        if |r| > \delta
$$


**Step 1: confirm the two pieces meet smoothly at $r = \delta $.** The quadratic piece at $r=\delta $ gives $0.5\delta ^2$. The linear piece at $r=\delta $ gives $\delta (\delta  - 0.5\delta ) = \delta \cdot 0.5\delta  = 0.5\delta ²$. They agree — Huber loss has no jump discontinuity at the boundary, and (though not proven here) its derivative is also continuous there, which matters for gradient-based optimizers.

**Step 2: derivative (needed for the gradient).** For $|r| \leq  \delta $: $d(0.5r²)/dr = r$ (linear in the residual, like MSE's gradient — shrinks toward zero as the prediction gets closer). For $|r| > \delta$: $d(\delta |r| - 0.5\delta ²)/dr = \delta \cdot sign(r)$ (constant magnitude $\delta$, like MAE's gradient — does not grow no matter how wrong the prediction is).

**Worked example, with $\delta  = 1.0$.** Five predictions, one containing an outlier:

| `i` | $\mathbf{y}$ | $ŷ$ | residual $r = ŷ-\mathbf{y}$ | $\|r\|$ | regime | Huber(r) |
|---|---|---|---|---|---|---|
| 1 | 3.0 | 2.5 | −0.5 | 0.5 ≤ 1 | quadratic | 0.5·0.5² = 0.125 |
| 2 | −0.5 | 0.0 | 0.5 | 0.5 ≤ 1 | quadratic | 0.5·0.5² = 0.125 |
| 3 | 2.0 | 2.0 | 0.0 | 0.0 ≤ 1 | quadratic | 0.000 |
| 4 | 7.0 | 8.0 | 1.0 | 1.0 ≤ 1 | quadratic (boundary) | 0.5·1.0² = 0.500 |
| 5 | 4.0 | 20.0 | 16.0 | 16 > 1 | linear | 1.0·(16−0.5) = 15.500 |

**Step 3: aggregate all three losses on the same data** (verified by direct computation below):

- $MSE = mean(0.25, 0.25, 0, 1, 256) = 51.5$
- $MAE = mean(0.5, 0.5, 0, 1, 16) = 3.6$
- $Huber(\delta =1) = mean(0.125, 0.125, 0, 0.5, 15.5) = 3.25$

**Step 4: read the comparison.** The one outlier (example 5, residual `16`) contributes `256` to MSE's sum — over 99% of MSE's total — and it alone inflates the reported MSE far above what the other four, well-fit predictions would suggest. MAE reports `3.6`, treating the outlier's contribution (`16`) as merely proportional, same rate as everywhere else. Huber lands at `3.25`, between the two, because the outlier is charged at the *linear* rate $\delta \cdot (|r|-0.5\delta ) = 15.5$ rather than the quadratic rate that would give $0.5\times 16² = 128$ for that one point — Huber caps how much one bad point can dominate the total, while the four inliers are still scored quadratically, preserving MSE's smooth, well-conditioned gradient exactly where the model is already close.

**Step 5: same data without the outlier, for contrast.** Replace prediction 5 with $ŷ=4.5$ (residual `0.5`, no longer an outlier): $MSE = 0.35$, $MAE = 0.5$, $Huber = 0.175$. With no outlier present, all three measures agree in relative order and stay small — the divergence between them in Step 3 was caused entirely by that one point, which is exactly the property Huber loss is designed to control.

### Which Loss for Which Task

| Task | Recommended loss | Why |
|---|---|---|
| Regression, clean targets | MSE | Smooth gradient everywhere, standard choice, penalizes large errors more (often desirable). |
| Regression, outlier-prone targets | Huber (or MAE) | Caps the influence any single bad label or noisy measurement can have on training. |
| Binary classification | Binary cross-entropy | Matches the Bernoulli likelihood of a `{0,1}` label; unbounded penalty for confident wrong answers ([Logistic Regression](../03-classical-ml/02-logistic-regression.md) works this out numerically). |
| Multi-class classification (single correct label per example) | Categorical cross-entropy | Direct generalization of BCE to a $\mathbf{K}$-way softmax; this chapter's derivation above. |
| Multi-label classification (multiple correct labels per example) | Binary cross-entropy applied independently per label | Each label is its own yes/no decision; softmax's "probabilities sum to 1 across classes" assumption is wrong when more than one label can be true at once. |

## Where This Is Used in Machine Learning

Every classification network trained in this book from here on — convolutional image classifiers and transformer-based language models alike (Parts 5 and 6) — uses categorical cross-entropy (often via `nn.CrossEntropyLoss`, which fuses softmax and cross-entropy into one numerically stable operation) as its training loss, because "predict a distribution over $\mathbf{K}$ outcomes, one of which is true" is the shared shape of image classification, part-of-speech tagging, and next-token prediction in a language model alike — a language model's vocabulary-sized softmax over 50,000+ tokens is categorical cross-entropy at a much larger $\mathbf{K}$ (Part 6). Huber loss (or its close relative, the smooth L1 loss) appears throughout object detection (Part 5) for bounding-box coordinate regression, precisely because a handful of mislabeled or oddly-shaped training boxes should not be allowed to dominate the loss the way they would under raw MSE. The choice-of-loss table above is a decision every practitioner makes explicitly when defining a training pipeline in [Practical ML Engineering](../07-practical-ml-engineering/), and it is a favorite interview question ([ML Interviews and Systems](../08-ml-interviews-and-systems/)) precisely because getting it wrong (e.g., MSE on a classification task, or softmax cross-entropy on a multi-label problem) silently produces a model that trains "successfully" toward the wrong objective.

## Diagrams

```mermaid
flowchart TB
    subgraph Data["5 points, one outlier (residual = 16)"]
        direction LR
        P1["r=-0.5"] --- P2["r=0.5"] --- P3["r=0"] --- P4["r=1.0"] --- P5["r=16 (outlier)"]
    end
    Data --> MSE_["MSE = 51.5<br/>dominated by outlier: 256/5 of total"]
    Data --> MAE_["MAE = 3.6<br/>outlier counted at same linear rate as all"]
    Data --> HUB["Huber(delta=1) = 3.25<br/>outlier capped at linear rate, inliers stay quadratic"]
```

```mermaid
flowchart LR
    C1["p_true = 0.99<br/>loss = -log(0.99) = 0.010"] --> C2["p_true = 0.70<br/>loss = -log(0.70) = 0.357"]
    C2 --> C3["p_true = 0.50<br/>loss = -log(0.50) = 0.693"]
    C3 --> C4["p_true = 0.20<br/>loss = -log(0.20) = 1.609"]
    C4 --> C5["p_true = 0.05<br/>loss = -log(0.05) = 2.996"]
    C1 -.->|"loss rises steeply as confidence in the TRUE class drops"| C5
```

```mermaid
flowchart TD
    T["What is the task?"] --> R["Regression<br/>(predict a real number)"]
    T --> B["Binary classification<br/>(one of 2 classes)"]
    T --> M["Multi-class classification<br/>(one of K classes, mutually exclusive)"]
    T --> ML["Multi-label classification<br/>(any subset of K labels)"]
    R --> R1["Clean targets: MSE"]
    R --> R2["Outlier-prone targets: Huber or MAE"]
    B --> B1["Binary Cross-Entropy"]
    M --> M1["Categorical Cross-Entropy<br/>(softmax + CE)"]
    ML --> ML1["Binary Cross-Entropy per label<br/>(independent sigmoids)"]
```

## From-Scratch Implementation

MSE, binary cross-entropy, categorical cross-entropy, and Huber loss, each verified against the worked examples above.

```python
import numpy as np


def mse(y_true, y_pred):
    return np.mean((y_pred - y_true) ** 2)


def mae(y_true, y_pred):
    return np.mean(np.abs(y_pred - y_true))


def binary_cross_entropy(y_true, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))


def categorical_cross_entropy(y_true_onehot, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    per_example = -np.sum(y_true_onehot * np.log(p), axis=1)
    return np.mean(per_example)


def huber(y_true, y_pred, delta=1.0):
    r = y_pred - y_true
    abs_r = np.abs(r)
    quadratic = 0.5 * r ** 2
    linear = delta * (abs_r - 0.5 * delta)
    return np.where(abs_r <= delta, quadratic, linear)


# --- categorical cross-entropy worked example ---
p_batch = np.array([[0.70, 0.20, 0.10],
                     [0.10, 0.30, 0.60]])
y_batch = np.array([[1, 0, 0],
                     [0, 0, 1]])
print("per-example CE:", -np.sum(y_batch * np.log(p_batch), axis=1))
print("mean categorical CE:", categorical_cross_entropy(y_batch, p_batch))

# --- Huber vs MSE vs MAE on outlier data ---
y_true = np.array([3.0, -0.5, 2.0, 7.0, 4.0])
y_pred = np.array([2.5, 0.0, 2.0, 8.0, 20.0])
print("\nresiduals:", y_pred - y_true)
print("MSE:", mse(y_true, y_pred))
print("MAE:", mae(y_true, y_pred))
print("Huber per-element (delta=1.0):", huber(y_true, y_pred, delta=1.0))
print("Huber mean:", np.mean(huber(y_true, y_pred, delta=1.0)))

# same data, outlier replaced
y_pred_no_outlier = np.array([2.5, 0.0, 2.0, 8.0, 4.5])
print("\nwithout outlier -- MSE:", mse(y_true, y_pred_no_outlier),
      "MAE:", mae(y_true, y_pred_no_outlier),
      "Huber:", np.mean(huber(y_true, y_pred_no_outlier, delta=1.0)))

# --- binary cross-entropy recap ---
y_b = np.array([1, 0, 1, 1, 0])
p_b = np.array([0.9, 0.1, 0.8, 0.4, 0.3])
print("\nbinary cross-entropy:", binary_cross_entropy(y_b, p_b))
```

Output:


$$
per-example CE: [0.35667494 0.51082562]
mean categorical CE: 0.4337502838523616

residuals: [-0.5  0.5  0.   1.  16. ]
MSE: 51.5
MAE: 3.6
Huber per-element (delta=1.0): [ 0.125  0.125  0.     0.5   15.5  ]
Huber mean: 3.25

without outlier -- MSE: 0.35 MAE: 0.5 Huber: 0.175

binary cross-entropy: 0.34136605168854994
$$


## Library Implementation

`torch.nn.MSELoss`, `BCELoss`, `CrossEntropyLoss`, and `HuberLoss` compared to the NumPy versions above. `CrossEntropyLoss` expects raw logits, not softmax probabilities — it applies $log_{\text{softmax} }$ internally — so to compare against the categorical-cross-entropy worked example (which specifies softmax *outputs* directly), the equivalent logits are recovered via $\log (p)$ (since $\text{softmax} (\log  p) = p$ exactly when $p$ already sums to 1).

```python
import torch
import torch.nn as nn

y_true = torch.tensor([3.0, -0.5, 2.0, 7.0, 4.0])
y_pred = torch.tensor([2.5, 0.0, 2.0, 8.0, 20.0])
print("MSE:", nn.MSELoss()(y_pred, y_true).item())
print("MAE (L1Loss):", nn.L1Loss()(y_pred, y_true).item())
print("Huber (delta=1.0):", nn.HuberLoss(delta=1.0)(y_pred, y_true).item())

y_b = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0])
p_b = torch.tensor([0.9, 0.1, 0.8, 0.4, 0.3])
print("BCE:", nn.BCELoss()(p_b, y_b).item())

p = torch.tensor([[0.70, 0.20, 0.10], [0.10, 0.30, 0.60]])
y = torch.tensor([0, 2])  # class indices, not one-hot
logits = torch.log(p)  # recover logits s.t. softmax(logits) == p
print("CrossEntropyLoss (from recovered logits):", nn.CrossEntropyLoss()(logits, y).item())
```

Output:


$$
MSE: 51.5
MAE (L1Loss): 3.5999999046325684
Huber (delta=1.0): 3.25
BCE: 0.3413660526275635
CrossEntropyLoss (from recovered logits): 0.4337502717971802
$$


Every value matches the NumPy computation to within float32/float64 rounding — `MSELoss`, `L1Loss`, `HuberLoss`, `BCELoss`, and `CrossEntropyLoss` implement exactly the formulas derived above; `CrossEntropyLoss`'s internal $log_{\text{softmax} }$ is why logits, not probabilities, are its expected input.

## Exercises

1. **Categorical cross-entropy by hand.** A 4-class softmax outputs $p = (0.10, 0.60, 0.05, 0.25)$. The true label is class 2 (index 1). Compute the categorical cross-entropy loss.
   **Answer:** Only the true-class term survives: $\mathbf{L} = -\log (p₂) = -\log (0.60) = 0.510826$.

2. **Huber regime check.** With $\delta  = 0.5$, is a residual of $r = 0.3$ scored quadratically or linearly? What about $r = 0.8$? Compute both losses.
   **Answer:** $|0.3| = 0.3 \leq  0.5 = \delta $, so it is in the quadratic regime: $Huber = 0.5\times 0.3² = 0.045$. $|0.8| = 0.8 > 0.5 = \delta $, so it is in the linear regime: $Huber = \delta (|r|-0.5\delta ) = 0.5\times (0.8-0.25) = 0.5\times 0.55 = 0.275$.

3. **Choosing a loss.** A model predicts house prices, and the training data contains a handful of luxury mansions whose prices are 50–100x the median. Which loss — MSE, MAE, or Huber — would you recommend, and why, in terms of what happened in the worked example above?
   **Answer:** Huber (or MAE). The mansions are exactly the kind of outlier that made MSE jump from `3.25` (Huber) to `51.5` in the worked example — under MSE, the model's training signal would be dominated by fitting the handful of mansions well, at the expense of accuracy on the typical house, since their squared residuals vastly outweigh everyone else's. Huber keeps the smooth, well-conditioned quadratic gradient for the typical (well-fit) houses while capping how much the mansions can dominate the total loss.

4. **Coding exercise.** Using the $categorical_{cross}_entropy$ function from From-Scratch Implementation, compute the loss for a batch of 3 examples with softmax outputs $p = [[0.9,0.05,0.05],[0.34,0.33,0.33],[0.02,0.03,0.95]]$ and true classes `[0, 1, 2]` (as one-hot). Report the per-example losses and the mean, and explain in one sentence why example 2's loss is much larger than the others.
   **Answer:** Run: `y = np.eye(3)[[0,1,2]]`, `p = np.array([[0.9,0.05,0.05],[0.34,0.33,0.33],[0.02,0.03,0.95]])`, $categorical_{cross}_entropy(\mathbf{y}, p)$.

   
$$
per-example: [-\log (0.9), -\log (0.33), -\log (0.95)] = [0.105361, 1.108663, 0.051293]
   mean: 0.421772
$$

   Example 2's loss (`1.108663`) is far larger than examples 1 and 3 because the model actually gets this one wrong: with $p = [0.34, 0.33, 0.33]$ the argmax is index 0, not the true class (index 1), so this is a genuine misclassification, not just low confidence on a correct call — and cross-entropy correctly reflects that with a much higher loss than the confident, correct predictions in examples 1 and 3.

## Key Takeaways

- **Categorical cross-entropy** generalizes binary cross-entropy to $\mathbf{K}$ classes: because the true label is one-hot, the loss collapses to $-\log (p_{true}-class)$ — the negative log-probability the model assigned to what actually happened. Verified: two softmax outputs gave per-example losses `0.356675` and `0.510826`, mean `0.433750`.
- **Huber loss** interpolates between MSE (quadratic, sensitive to outliers) and MAE (linear, robust to outliers) via a threshold $\delta$: quadratic for $|r| \leq  \delta $, linear beyond it. On outlier-containing data, $MSE=51.5$, $Huber(\delta =1)=3.25$, $MAE=3.6$ — the outlier's residual of `16` inflated MSE far more than it inflated Huber or MAE.
- Cross-entropy losses punish confident wrongness (and reward, only weakly, confident correctness) without bound; this is what keeps training pressure alive even on examples a model already classifies correctly but with low confidence.
- Task type dictates loss family: regression → MSE/Huber/MAE, binary classification → BCE, multi-class (mutually exclusive) → categorical cross-entropy, multi-label → per-label BCE. Using the wrong family (e.g., softmax cross-entropy on a multi-label problem) trains toward the wrong notion of "correct" even if the code runs without error.
- `torch.nn.CrossEntropyLoss` takes raw logits, not softmax probabilities, and applies $log_{\text{softmax} }$ internally for numerical stability — a common source of bugs when porting a from-scratch implementation into PyTorch.

## Further Reading

- **Huber, "Robust Estimation of a Location Parameter" (Annals of Mathematical Statistics, 1964)** — the original paper introducing what is now called Huber loss, in the context of robust statistics rather than deep learning.
- **Goodfellow, Bengio, and Courville, *Deep Learning* (2016), Chapter 5 and Chapter 6** — the standard reference on loss functions as maximum-likelihood estimators, connecting the MSE/cross-entropy choices to the assumed output distribution.
- **The [Logistic Regression](../03-classical-ml/02-logistic-regression.md) chapter of this book** — the binary cross-entropy derivation this chapter's categorical generalization builds on directly.
- **PyTorch documentation for `torch.nn.CrossEntropyLoss`** — details the fused $log_{\text{softmax} }$ + negative log-likelihood implementation and its numerical-stability rationale.
