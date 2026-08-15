# What Is Machine Learning

## Intuition

Part 1 gave you the mathematical machinery: vectors and dot products, derivatives and gradients, probability and expectation, and gradient descent. This chapter tells you what that machinery is *for*.

Start with how software normally works. Someone wants a program that flags spam email. A programmer sits down, thinks hard about spam, and writes rules:

```
if subject contains "FREE MONEY": flag as spam
if sender is not in contacts and body has more than 5 links: flag as spam
if body contains "click here to claim": flag as spam
```

This works, briefly. Then spammers write "FR33 M0NEY" and the first rule is dead. The programmer adds a rule. Spammers add a space: "F R E E   M O N E Y". Another rule. Within a year the file has four thousand rules, nobody understands their interactions, and it still misses most spam. The fundamental problem is not that the programmer is bad at writing rules. It is that **the knowledge required to write the rules does not exist in the programmer's head in the first place.** You "know" spam when you see it, but you cannot articulate the rule you are using, because you are not using a rule — you are using a lifetime of accumulated examples.

Machine learning inverts the arrangement. Instead of writing the rules, you collect the examples — a hundred thousand emails, each labeled *spam* or *not spam* — and you write a program that **searches for the rules itself**. The programmer's job shifts from "state the pattern" to "define a family of candidate patterns, define what makes one candidate better than another, and let an optimizer find the best one." That optimizer is gradient descent from the previous chapter, and "what makes one candidate better" is the loss function.

Here is the shift in one sentence:

> **Traditional programming takes data and rules and produces answers. Machine learning takes data and answers and produces rules.**

That is the whole idea. Everything else in this book is a variation on it: different families of candidate rules (linear models, trees, neural networks, transformers), different definitions of "better" (squared error, cross-entropy, reward), and different search procedures (closed-form solutions, gradient descent, tree splitting).

Three consequences follow immediately, and they explain most of what makes ML feel unfamiliar to a programmer.

**The output is not correct, it is *accurate*.** A sorting function is either right or wrong, and you can prove which. A spam classifier is right 98.3% of the time on data it has never seen, and there is no proof, only measurement. This is why Part 2 spends an entire chapter on measurement.

**The behavior lives in the data, not the code.** Two teams running identical code on different datasets get models that behave completely differently. When a model misbehaves, the bug is usually in the data — mislabeled examples, a missing group of users, a feature that leaked the answer — not in the algorithm. Debugging ML is mostly debugging data.

**A model can be right on the examples you gave it and wrong on everything else.** A model with enough capacity can memorize the training set perfectly and learn nothing generalizable. Guarding against this is the central discipline of the field, and it gets its own chapter (Chapter 3 of this part).

## The Math

### The Learning Problem, Stated Precisely

Every supervised learning problem has the same four pieces.

- **An input space $\mathbf{X}$.** The set of things you can be shown. For spam, each input is a vector $\mathbf{x} \in \mathbb{R}^d$ of *d* numbers extracted from an email. The vector notation is exactly the one from [Linear Algebra](../01-math-foundations/01-linear-algebra.md).
- **An output space $\mathbf{Y}$.** The set of possible answers. For spam, $\mathbf{Y} = \{0, 1\}$. For house prices, $\mathbf{Y} = \mathbb{R}$.
- **An unknown target relationship.** There is some true pattern connecting inputs to outputs. Nature does not hand it to you; you only see samples from it. Formally there is a probability distribution $\mathbf{P}(\mathbf{x}, \mathbf{y})$ over input-output pairs, in the sense of [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md), and your data is a sample drawn from it.
- **A training set.** $\mathbf{D} = {(x₁, y₁), (x₂, y₂), ..., (x_n, y_n)}$ — *n* examples, each an input paired with its correct output. `n` is the number of examples; $d$ is the number of features per example.

Your job is to produce a **model** — a function $f: \mathbf{X} \rightarrow  \mathbf{Y}$ — that predicts well on *new* inputs drawn from the same distribution, not merely on the *n* you were given. Written out, you want to make the **expected loss on unseen data** small:


$$
R(f) = E_{(\mathbf{x},\mathbf{y}) ~ \mathbf{P}} [ loss(f(\mathbf{x}), \mathbf{y}) ]
$$


read "the expectation, over pairs drawn from $\mathbf{P}$, of the loss between the prediction and the truth." $\mathbf{E}[\cdot ]$ is the expectation from Part 1. This quantity is called the **risk** or **generalization error**, and here is the catch that defines the entire field: **you cannot compute it**, because you do not have $\mathbf{P}$, only *n* samples from it. So you compute the thing you *can* compute, the **empirical risk** — the average loss on the data you actually have:


$$
R̂(f) = (1/n) \sum _{i=1}^{n} loss(f(xᵢ), yᵢ)
$$


and you minimize *that*, hoping it tracks the thing you actually care about. This substitution is called **empirical risk minimization**, and it is the engine of supervised learning. Chapter 3 of this part is entirely about when the hope is justified and when it is not.

One more piece: you do not search over *all* functions $f$. That search would be hopeless, and would always return a lookup table that memorizes the training set. You restrict the search to a **hypothesis space $H$** — a family of candidate functions with a fixed shape and adjustable parameters. Choosing $H$ is choosing your model type.


$$
f* = argmin_{f ∈ H} R̂(f)
$$


"argmin" means "the argument that minimizes" — not the smallest loss value, but the *f* that achieves it.

### The Three Kinds of Learning

**Supervised learning.** Every training example carries a label. $\mathbf{D} = {(xᵢ, yᵢ)}$. You are learning the map from inputs to known answers. Splits into:
- **Classification** — $\mathbf{Y}$ is a finite set of categories. Predict *which one*. Example: given an email's features, output spam or not-spam. Two categories is **binary classification**; more is **multiclass**.
- **Regression** — $\mathbf{Y} = ℝ$, a continuous number. Predict *how much*. Example: given a house's square footage, bedrooms, and ZIP code, output its sale price in dollars.

The distinction matters practically because it changes the loss function (squared error for regression, cross-entropy for classification), the output layer of a network, and every evaluation metric.

**Unsupervised learning.** No labels. $\mathbf{D} = {xᵢ}$ only. You are looking for structure. Example task: given the purchase histories of a million customers with no labels at all, group them into segments that behave similarly (**clustering**). Other examples: reducing 500 features to 2 for plotting while preserving structure (**dimensionality reduction**, which is what eigenvectors from Part 1 are for), and flagging the 0.1% of credit-card transactions that look unlike everything else (**anomaly detection**).

**Reinforcement learning.** No fixed dataset at all. An **agent** takes **actions** in an **environment**, the environment returns a **reward** signal and a new **state**, and the agent must learn a **policy** — a mapping from states to actions — that maximizes total reward over time. Example task: a program learns to play chess by playing millions of games against itself, receiving +1 for a win and −1 for a loss, with no instruction about what a good move looks like. The defining difficulty is **delayed credit assignment**: the losing move was probably on move 12, but the only feedback arrives on move 50.

A useful test for which one you have: *Do you have the right answers written down?* If yes, supervised. If you have data but no answers, unsupervised. If the answers only emerge from interacting with a world that reacts to you, reinforcement.

### A Complete Learned Model: The Nearest-Mean Classifier

To make "learned rather than hand-coded" concrete, here is a full model you can compute by hand.

**The idea.** For each class, compute the average of all its training points — its **centroid**. To classify a new point, assign it to whichever centroid is nearer.

**The parameters** are the centroids $\mu ₀$ and $\mu ₁$. They are not chosen by a human; they are *computed from the data*. That is what makes this learning.

**Derivation 1: why the mean is the right centroid.**

We want the single point $c$ that is closest, on average, to all the points of one class. Formalize "closest on average" as minimizing the total squared distance:

**Step 1:** Write the objective. For class points $x₁, ..., x_m$, define $\mathbf{J}(c) = \sum _{i=1}^{m} ||xᵢ - c||²$, where $||\cdot ||$ is the Euclidean norm from Part 1. We minimize $J$ over $c$.

**Step 2:** Work one coordinate at a time. Squared Euclidean distance is a sum over coordinates, so $\mathbf{J}(c) = \sum _j \sum _i (x_{ij} - c_j)²$, and each coordinate $c_j$ appears in only its own inner sum. So we can minimize each coordinate separately.

**Step 3:** Differentiate with respect to $c_j$, using the chain rule from [Calculus](../01-math-foundations/02-calculus.md). The derivative of $(x_{ij} - c_j)²$ with respect to $c_j$ is $2(x_{ij} - c_j)\cdot (-1) = -2(x_{ij} - c_j)$. Summing: $\partial \mathbf{J}/\partial c_j = -2 \sum _i (x_{ij} - c_j)$.

**Step 4:** Set it to zero, which is the flat-point condition from the optimization chapter: $\sum _i (x_{ij} - c_j) = 0$, so $\sum _i x_{ij} = m\cdot c_j$.

**Step 5:** Solve: $c_j = (1/m) \sum _i x_{ij}$ — the average of coordinate *j*. Since this holds for every coordinate, $c = (1/m) \sum _i xᵢ$, **the mean**. And the second derivative is $+2m > 0$, so this is a minimum, not a maximum.

So "take the average" is not an arbitrary choice; it is the exact minimizer of total squared distance.

**Derivation 2: the decision rule is secretly a straight line.**

Predict class 1 when the point is nearer to $\mu ₁$ than to $\mu ₀$. Distances are non-negative, so comparing distances is the same as comparing squared distances, which avoids square roots:

**Step 1:** The rule is: predict 1 if $||\mathbf{x} - \mu ₁||² < ||\mathbf{x} - \mu ₀||²$.

**Step 2:** Expand each side using $||a - b||² = ||a||² - 2(a\cdot b) + ||b||²$, the dot-product expansion from Part 1:
$||\mathbf{x}||² - 2(\mathbf{x}\cdot \mu ₁) + ||\mu ₁||² < ||\mathbf{x}||² - 2(\mathbf{x}\cdot \mu ₀) + ||\mu ₀||²$.

**Step 3:** The term $\|\mathbf{x}\|^2$ appears identically on both sides, so it cancels. This is the key move — the answer does not depend on how far the point is from the origin:
$-2(\mathbf{x}\cdot \mu ₁) + ||\mu ₁||² < -2(\mathbf{x}\cdot \mu ₀) + ||\mu ₀||²$.

**Step 4:** Gather the $\mathbf{x}$ terms on the left and the constants on the right:
$2(\mathbf{x}\cdot \mu ₀) - 2(\mathbf{x}\cdot \mu ₁) < ||\mu ₀||² - ||\mu ₁||²$, i.e. $-2 \mathbf{x}\cdot (\mu ₁ - \mu ₀) < ||\mu ₀||² - ||\mu ₁||²$.

**Step 5:** Divide by −2, flipping the inequality because we divided by a negative:
$\mathbf{x}\cdot (\mu ₁ - \mu ₀) > (||\mu ₁||² - ||\mu ₀||²) / 2$.

**Step 6:** Define $\mathbf{w} = \mu ₁ - \mu ₀$ and $b = -(||\mu ₁||² - ||\mu ₀||²)/2$. The rule becomes:

```
predict class 1  ⟺  w·x + b > 0
```

That is a **linear classifier**: a weight vector, a bias, a dot product, and a sign test. The same form you will meet again as logistic regression, as a support vector machine, and as a single neuron in Part 4. The geometry is worth holding onto: $\mathbf{w} = \mu ₁ - \mu ₀$ is the arrow pointing from one class's center to the other's, and the decision boundary is the perpendicular bisector of the segment joining the two centroids.

### Worked Numeric Example

Eight training emails, two features each: $\mathbf{x} = [exclamation marks, links]$.

| Email | Exclamations | Links | Label |
|-------|-------------|-------|-------|
| 1 | 5 | 3 | spam (1) |
| 2 | 7 | 2 | spam (1) |
| 3 | 6 | 4 | spam (1) |
| 4 | 8 | 3 | spam (1) |
| 5 | 1 | 0 | ham (0) |
| 6 | 0 | 1 | ham (0) |
| 7 | 2 | 1 | ham (0) |
| 8 | 1 | 2 | ham (0) |

**Step 1: Compute the spam centroid.** Exclamations: $(5 + 7 + 6 + 8)/4 = 26/4 = 6.5$. Links: $(3 + 2 + 4 + 3)/4 = 12/4 = 3.0$. So $\mu ₁ = [6.5, 3.0]$.

**Step 2: Compute the ham centroid.** Exclamations: $(1 + 0 + 2 + 1)/4 = 4/4 = 1.0$. Links: $(0 + 1 + 1 + 2)/4 = 4/4 = 1.0$. So $\mu ₀ = [1.0, 1.0]$.

Training is now finished. The learned parameters are those four numbers.

**Step 3: Classify a new email $\mathbf{x} = [4, 2]$ by distances.**
Squared distance to $\mu ₁$: $(4 - 6.5)² + (2 - 3.0)² = (-2.5)² + (-1)² = 6.25 + 1 = 7.25$.
Squared distance to $\mu ₀$: $(4 - 1)² + (2 - 1)² = 9 + 1 = 10$.
Since $7.25 < 10$, the point is nearer the spam centroid → **predict spam**.

**Step 4: Convert to the linear form and check the two answers agree.**
$\mathbf{w} = \mu ₁ - \mu ₀ = [6.5 - 1, 3.0 - 1] = [5.5, 2.0]$.
$||\mu ₁||² = 6.5² + 3.0² = 42.25 + 9 = 51.25$.
$||\mu ₀||² = 1² + 1² = 2$.
$b = -(51.25 - 2)/2 = -49.25/2 = -24.625$.

**Step 5: Score $\mathbf{x} = [4, 2]$ with the linear rule.**
$\mathbf{w}\cdot \mathbf{x} = 5.5(4) + 2.0(2) = 22 + 4 = 26$. Then $\mathbf{w}\cdot \mathbf{x} + b = 26 - 24.625 = 1.375 > 0$ → **spam** ✓, same verdict.
The consistency check from the derivation: the score should equal half the difference of squared distances. $(10 - 7.25)/2 = 2.75/2 = 1.375$ ✓ — exactly the score computed.

**Step 6: A second point, $\mathbf{x} = [2, 2]$.**
To $\mu ₁$: $(2-6.5)² + (2-3)² = 20.25 + 1 = 21.25$. To $\mu ₀$: $(2-1)² + (2-1)² = 1 + 1 = 2$. Nearer ham → **predict ham**.
Linear check: $\mathbf{w}\cdot \mathbf{x} + b = 5.5(2) + 2(2) - 24.625 = 11 + 4 - 24.625 = -9.625 < 0$ → ham ✓. And $(2 - 21.25)/2 = -19.25/2 = -9.625$ ✓.

**Step 7: The point where the hand-written rule and the learned model disagree.** Take $\mathbf{x} = [5, 1]$ — five exclamation marks but only one link.
The plausible hand-written rule "spam if exclamations ≥ 3 **and** links ≥ 2" says: $5 \geq  3$ ✓ but $1 \geq  2$ ✗ → **ham**.
The learned model: to $\mu ₁$: $(5-6.5)² + (1-3)² = 2.25 + 4 = 6.25$. To $\mu ₀$: $(5-1)² + (1-1)² = 16 + 0 = 16$. Nearer spam → **spam**.
Linear check: $5.5(5) + 2(1) - 24.625 = 27.5 + 2 - 24.625 = 4.875 > 0$ ✓, and $(16 - 6.25)/2 = 9.75/2 = 4.875$ ✓.

The disagreement is the whole point of the chapter. The hand-written rule uses a hard AND, so a single unmet condition vetoes everything. The learned model **weights** the evidence: exclamations carry weight 5.5, links only 2.0, because the training data showed exclamations separate the classes more sharply (the class means differ by 5.5 there and only 2.0 in links). Nobody told it that. It fell out of the arithmetic on the examples.

## Where This Is Used in Machine Learning

The framing in this chapter is not preliminary throat-clearing; every later part is an instance of it.

**The empirical-risk-minimization template is universal.** Linear and logistic regression (Part 3), decision trees and ensembles (Part 3), every neural network (Parts 4-5), and the pretraining of large language models (Part 6) are all "choose a hypothesis space, define a loss, minimize the average loss on the training data." When you meet a new model, ask those three questions and you will have understood it structurally before seeing a single equation.

**Supervised versus unsupervised decides your whole project plan.** Labels are the expensive part of machine learning. A team that discovers in month three that its labels do not exist has lost the quarter. This is why **self-supervised** learning — inventing labels from the data's own structure, such as "predict the next word given the previous words" — was the unlock for large language models: it turned the entire internet into a labeled dataset without a single human annotator (Part 6).

**Classification versus regression selects your loss and metrics.** It determines whether you use cross-entropy or squared error, whether the network's last layer is a softmax or a single linear unit, and whether you report accuracy and F1 or RMSE. Chapter 4 of this part covers both metric families.

**The nearest-mean classifier is a real ancestor, not a toy.** Its decision rule $\mathbf{w}\cdot \mathbf{x} + b > 0$ is the form of logistic regression, linear SVMs, and one artificial neuron. Its "assign to the nearest centroid, recompute centroids" loop is exactly the k-means clustering algorithm in Part 3. And the special case where you keep every training point instead of averaging them is k-nearest-neighbors.

**The workflow section below is the actual job.** Interview questions at the level this book targets are far more often "how would you set up this problem, and how would you know if it worked" than "derive the gradient of this loss." Part 8 returns to the workflow as an interview framework.

## Diagrams

**Traditional programming versus machine learning.** Note that the boxes are the same, the arrows are reversed, and the human's role moves.

```mermaid
flowchart LR
    subgraph TP["Traditional Programming"]
        direction LR
        A1["Data<br/>(emails)"] --> C1["Program<br/>(hand-written rules)"]
        B1["Rules<br/>written by a human"] --> C1
        C1 --> D1["Answers<br/>(spam / not spam)"]
    end

    subgraph ML["Machine Learning"]
        direction LR
        A2["Data<br/>(emails)"] --> C2["Learning algorithm<br/>(optimizer)"]
        B2["Answers<br/>(labels: spam / not spam)"] --> C2
        C2 --> D2["Rules<br/>(learned model parameters)"]
        D2 --> E2["Answers for<br/>NEW emails"]
    end

    TP -.->|"the human supplies the rules"| ML
```

**The taxonomy of learning types.** The branching question at each node is what kind of feedback signal you have.

```mermaid
flowchart TD
    R["Machine Learning<br/><i>learn a mapping from data</i>"]
    R --> S["Supervised<br/>every example has a label<br/>data: (x, y) pairs"]
    R --> U["Unsupervised<br/>no labels at all<br/>data: x only"]
    R --> RL["Reinforcement<br/>no dataset; an environment<br/>that returns rewards"]

    S --> SC["Classification<br/>y is a category<br/><i>ex: is this email spam?</i>"]
    S --> SR["Regression<br/>y is a number<br/><i>ex: what will this house sell for?</i>"]

    U --> UC["Clustering<br/><i>ex: group 1M customers<br/>into behavioral segments</i>"]
    U --> UD["Dimensionality reduction<br/><i>ex: compress 500 features<br/>to 2 for plotting</i>"]
    U --> UA["Anomaly detection<br/><i>ex: flag unusual<br/>credit-card charges</i>"]

    RL --> RP["Policy learning<br/><i>ex: learn chess from<br/>self-play, +1 win / -1 loss</i>"]

    style S fill:#d5e8d4
    style U fill:#dae8fc
    style RL fill:#ffe6cc
```

**The end-to-end ML workflow.** The loops matter more than the boxes: real projects spend most of their time going backwards.

```mermaid
flowchart TD
    P["1 - Frame the problem<br/>What is x? What is y?<br/>What does success mean?"]
    D["2 - Collect data<br/>gather examples and labels"]
    F["3 - Build features<br/>clean, impute, scale, encode<br/><i>(Chapter 2)</i>"]
    SP["4 - Split the data<br/>train / validation / test<br/><i>(Chapter 2)</i>"]
    M["5 - Choose a model<br/>pick the hypothesis space H"]
    T["6 - Train<br/>minimize empirical risk<br/><i>(gradient descent, Part 1)</i>"]
    E["7 - Evaluate<br/>accuracy, F1, RMSE, ...<br/><i>(Chapter 4)</i>"]
    DEP["8 - Deploy<br/>serve predictions to users"]
    MON["9 - Monitor<br/>watch for drift and decay"]

    P --> D --> F --> SP --> M --> T --> E
    E -->|"good enough"| DEP --> MON
    E -->|"underfitting:<br/>too simple"| M
    E -->|"overfitting:<br/>memorizing"| F
    E -->|"not enough signal<br/>in the data"| D
    MON -->|"performance decays<br/>as the world changes"| D

    style E fill:#fff2cc
    style MON fill:#f8cecc
```

## From-Scratch Implementation

The same 2-feature dataset, classified twice: once with hand-coded rules, once with a learned nearest-mean model. No ML libraries — NumPy is used only for arrays and arithmetic.

```python
import numpy as np

# ----------------------------------------------------------------------
# The dataset: [exclamation marks, links], label 1 = spam, 0 = ham
# ----------------------------------------------------------------------
X = np.array([
    [5, 3], [7, 2], [6, 4], [8, 3],      # spam
    [1, 0], [0, 1], [2, 1], [1, 2],      # ham
], dtype=float)
y = np.array([1, 1, 1, 1, 0, 0, 0, 0])


# ----------------------------------------------------------------------
# APPROACH 1: traditional programming. A human states the rule.
# ----------------------------------------------------------------------
def rule_based_classifier(x):
    """Hand-written rule. No data was consulted to produce this function --
    it came out of a programmer's intuition about spam."""
    exclamations, links = x
    if exclamations >= 3 and links >= 2:
        return 1
    return 0


# ----------------------------------------------------------------------
# APPROACH 2: machine learning. The rule is computed from the data.
# ----------------------------------------------------------------------
def fit_nearest_mean(X, y):
    """'Training': the parameters are the per-class centroids."""
    classes = np.unique(y)
    centroids = {c: X[y == c].mean(axis=0) for c in classes}
    return centroids


def predict_nearest_mean(centroids, x):
    """Assign x to whichever centroid is nearer (squared distance)."""
    best_class, best_dist = None, float("inf")
    for c, mu in centroids.items():
        diff = x - mu
        d2 = float(diff @ diff)          # squared Euclidean norm
        if d2 < best_dist:
            best_class, best_dist = c, d2
    return best_class


def to_linear_form(centroids):
    """Convert the centroids into the equivalent w, b of  w.x + b > 0.
    This is Derivation 2 from The Math, in code."""
    mu0, mu1 = centroids[0], centroids[1]
    w = mu1 - mu0
    b = -(mu1 @ mu1 - mu0 @ mu0) / 2.0
    return w, b


# ----------------------------------------------------------------------
# Run both and compare
# ----------------------------------------------------------------------
centroids = fit_nearest_mean(X, y)
print("Learned ham  centroid mu0 =", centroids[0])   # [1.  1. ]
print("Learned spam centroid mu1 =", centroids[1])   # [6.5 3. ]

w, b = to_linear_form(centroids)
print(f"Equivalent linear model: w = {w}, b = {b}")  # w = [5.5 2. ], b = -24.625

print("\n  point     rule-based   nearest-mean   linear score")
for point in ([4, 2], [2, 2], [5, 1], [3, 5], [0, 0]):
    p = np.array(point, dtype=float)
    r = rule_based_classifier(p)
    m = predict_nearest_mean(centroids, p)
    score = float(w @ p + b)
    flag = "   <-- DISAGREE" if r != m else ""
    print(f"  {str(point):9s} {r:^10d}   {m:^12d}   {score:+8.3f}{flag}")

# Sanity check: the two formulations of the learned model must agree everywhere.
for point in ([4, 2], [2, 2], [5, 1], [3, 5], [0, 0]):
    p = np.array(point, dtype=float)
    d1 = float((p - centroids[1]) @ (p - centroids[1]))
    d0 = float((p - centroids[0]) @ (p - centroids[0]))
    assert abs((d0 - d1) / 2 - (w @ p + b)) < 1e-9      # the identity from Step 5
print("\nDistance form and linear form agree exactly.")

# Training accuracy of each approach
rule_acc = np.mean([rule_based_classifier(x) for x in X] == y)
nm_acc = np.mean([predict_nearest_mean(centroids, x) for x in X] == y)
print(f"Training accuracy -- rule: {rule_acc:.2f}, nearest-mean: {nm_acc:.2f}")
```

Output:

```text
Learned ham  centroid mu0 = [1. 1.]
Learned spam centroid mu1 = [6.5 3. ]
Equivalent linear model: \mathbf{w} = [5.5 2. ], b = -24.625

  point     rule-based   nearest-mean   linear score
  [4, 2]        1             1           +1.375
  [2, 2]        0             0           -9.625
  [5, 1]        0             1           +4.875   <-- DISAGREE
  [3, 5]        1             1           +1.875
  [0, 0]        0             0          -24.625

Distance form and linear form agree exactly.
Training accuracy -- rule: 1.00, nearest-mean: 1.00
```


Both approaches get all 8 training emails right, so on the training set they look identical. They differ on `[5, 1]`, an email the training set never contained. **The models are only distinguishable on data they have not seen** — which is the reason the next chapter insists on holding data out.

## Library Implementation

The same idea with scikit-learn. `NearestCentroid` is literally the nearest-mean classifier; $KNeighborsClassifier(n_{neighbors}=1)$ is the memorize-every-point variant, useful for contrast.

```python
import numpy as np
from sklearn.neighbors import NearestCentroid, KNeighborsClassifier

X = np.array([[5, 3], [7, 2], [6, 4], [8, 3],
              [1, 0], [0, 1], [2, 1], [1, 2]], dtype=float)
y = np.array([1, 1, 1, 1, 0, 0, 0, 0])

# --- The same nearest-mean model, one line to train ----------------------
nc = NearestCentroid().fit(X, y)
print("sklearn centroids:\n", nc.centroids_)
# [[1.  1. ]      <- class 0 (ham)
#  [6.5 3. ]]     <- class 1 (spam)   -- identical to the from-scratch values

# --- 1-NN: keep every training point instead of averaging them -----------
knn = KNeighborsClassifier(n_neighbors=1).fit(X, y)

test = np.array([[4, 2], [2, 2], [5, 1], [3, 5], [0, 0]], dtype=float)
print("\n point      NearestCentroid   1-NN")
for p, a, b in zip(test, nc.predict(test), knn.predict(test)):
    print(f" {str(p.astype(int).tolist()):9s} {a:^17d} {b:^6d}")

# Every sklearn estimator shares the same three-method interface:
#   .fit(X, y)      learn parameters from data
#   .predict(X)     produce labels for new inputs
#   .score(X, y)    default metric (accuracy for classifiers)
print("\ntraining accuracy:", nc.score(X, y), knn.score(X, y))
```

Output:

```text
sklearn centroids:
 [[1.  1. ]
 [6.5 3. ]]

 point      NearestCentroid   1-NN
 [4, 2]            1            1
 [2, 2]            0            0
 [5, 1]            1            1
 [3, 5]            1            1
 [0, 0]            0            0

training accuracy: 1.0 1.0
```


Two things to notice. The centroids match the hand computation exactly — the library is doing the arithmetic from The Math, nothing more. And 1-NN agrees with nearest-centroid on all five test points here, but the two models are genuinely different: nearest-centroid compresses each class to a single point and is therefore always a straight-line boundary, while 1-NN keeps all *n* points and can carve out arbitrarily jagged regions. That difference in flexibility is exactly the bias-variance story of Chapter 3.

The `fit`/`predict`/`score` interface is worth memorizing now. Every one of the roughly two hundred estimators in scikit-learn exposes it, which is why swapping a logistic regression for a gradient-boosted tree is usually a one-line change.

## Exercises

1. **Classify each scenario as supervised (say classification or regression), unsupervised, or reinforcement learning, and state what one training example consists of.**
   (a) Predict tomorrow's electricity demand in megawatts from the last 30 days of demand and weather.
   (b) A warehouse robot learns to stack boxes; it gets +10 when a box lands stably and −5 when one falls.
   (c) From 50,000 news articles with no tags, group them into topics nobody specified in advance.
   (d) Given 200,000 chest X-rays each marked by a radiologist as *pneumonia* or *normal*, flag new X-rays.
   (e) From 10 million credit-card transactions, none labeled, identify the few hundred that look nothing like the rest.
   (f) Predict which of 12 support-ticket queues a new ticket should be routed to, using 3 years of tickets with their historical routing.

   **Answer.**
   (a) **Supervised, regression.** One example: $\mathbf{x}$ = a window of past demand and weather readings, $\mathbf{y}$ = the next day's demand in MW (a continuous number). Note the labels come free from history — you simply wait a day.
   (b) **Reinforcement learning.** There is no dataset of correct arm trajectories. One "example" is a transition: state, action taken, reward received, next state. The credit-assignment problem is live here — the box fell because of a grip chosen several actions ago.
   (c) **Unsupervised, clustering.** One example: $\mathbf{x}$ = an article's feature vector, with no $\mathbf{y}$. You will get groups, but nothing guarantees the groups match categories a human would name; interpreting the clusters is a separate manual job.
   (d) **Supervised, binary classification.** One example: $\mathbf{x}$ = an X-ray image, $\mathbf{y}$ ∈ {pneumonia, normal}. Note the labels are radiologist *opinions*, so the model's ceiling is human agreement, not ground truth.
   (e) **Unsupervised, anomaly detection.** One example: $\mathbf{x}$ = a transaction's features, no $\mathbf{y}$. If you *did* have confirmed-fraud labels this would become supervised classification — and the availability of labels, not the business problem, is what decides.
   (f) **Supervised, multiclass classification** (12 classes). One example: $\mathbf{x}$ = the ticket text and metadata, $\mathbf{y}$ = the queue it was eventually handled by. Watch for label noise: historical routing includes mistakes and re-routes, so the labels are imperfect.

2. **Reframe a hand-written rule as a learning problem.** A team ships this fraud rule: `flag if amount > $500 AND country != home_country AND hour is between 1am and 5am`. It catches 40% of fraud with a 3% false-positive rate, and needs constant manual tuning. Describe the ML reformulation: what is $\mathbf{x}$, what is $\mathbf{y}$, what is $H$, where does the training data come from, and name two things that will go wrong.

   **Answer.**
   **$\mathbf{x}$:** a feature vector per transaction — amount, hours since last transaction, distance from the last transaction's location, merchant category, card age, count of transactions in the past hour, whether the country matches the home country, local hour encoded so 11pm and 1am are near each other, and so on. Notice the hand-written rule uses three features; the learned model can use three hundred.
   **$\mathbf{y}$:** 1 if the transaction was later confirmed fraudulent, 0 otherwise. Binary classification.
   **$H$:** start with logistic regression (Part 3) for an interpretable linear baseline; gradient-boosted trees are the industry default for this kind of tabular problem.
   **Training data:** historical transactions joined against chargeback and fraud-investigation records. The labels arrive from the dispute process, typically 30-90 days after the transaction.
   **What goes wrong, 1 — extreme class imbalance.** Fraud is well under 1% of transactions, so a model predicting "never fraud" scores over 99% accuracy and is worthless. Chapter 4 covers precision, recall, and why accuracy is the wrong metric here.
   **What goes wrong, 2 — label delay and feedback loops.** Recent transactions have no labels yet, so your training data is always stale. Worse, transactions the current system blocked never happened, so you never learn whether they were fraudulent — the model's own decisions censor its future training data. Third candidate: **leakage**, where a feature like `was_manually_reviewed` encodes the answer and produces a model that is superb offline and useless in production.

3. **Compute a nearest-mean classifier by hand.** Training data, features $[height_{cm}, weight_{kg}]$: class A = `(150, 50)`, `(160, 60)`, `(170, 55)`; class B = `(180, 85)`, `(190, 95)`, `(185, 90)`. (a) Find both centroids. (b) Classify `(175, 70)` using squared distances. (c) Find the equivalent $\mathbf{w}$ and $b$ and verify the score matches half the difference of squared distances.

   **Answer.**
   **(a) Step 1 — centroid A.** Heights: $(150 + 160 + 170)/3 = 480/3 = 160$. Weights: $(50 + 60 + 55)/3 = 165/3 = 55$. So $\mu _A = [160, 55]$.
   **Step 2 — centroid B.** Heights: $(180 + 190 + 185)/3 = 555/3 = 185$. Weights: $(85 + 95 + 90)/3 = 270/3 = 90$. So $\mu _B = [185, 90]$.
   **(b) Step 3 — squared distance to A.** $(175 - 160)² + (70 - 55)² = 15² + 15² = 225 + 225 = 450$.
   **Step 4 — squared distance to B.** $(175 - 185)² + (70 - 90)² = (-10)² + (-20)² = 100 + 400 = 500$.
   **Step 5 — decide.** $450 < 500$, so the point is nearer A → **predict class A**. It is close: 450 versus 500 is a margin of only 10%, so this point sits near the boundary and a slightly different training sample could flip it.
   **(c) Step 6 — weights.** Treating B as the positive class: $\mathbf{w} = \mu _B - \mu _A = [185 - 160, 90 - 55] = [25, 35]$.
   **Step 7 — bias.** $||\mu _B||² = 185² + 90² = 34225 + 8100 = 42325$. $||\mu _A||² = 160² + 55² = 25600 + 3025 = 28625$. So $b = -(42325 - 28625)/2 = -13700/2 = -6850$.
   **Step 8 — score.** $\mathbf{w}\cdot \mathbf{x} = 25(175) + 35(70) = 4375 + 2450 = 6825$. Score $= 6825 - 6850 = -25$. Negative → class A ✓, consistent with (b).
   **Step 9 — verify the identity.** Half the difference of squared distances (distance to A minus distance to B) is $(450 - 500)/2 = -25$ ✓. Exact match.
   **Note:** $\mathbf{w} = [25, 35]$ gives weight to both features, but centimeters and kilograms are not comparable units — a 1 kg change counts more than a 1 cm change purely because of how the numbers happen to be scaled. This is precisely why the next chapter standardizes features before any distance-based model.

4. **Why the training set cannot tell you which model is better.** In the from-scratch section, the rule-based classifier and the learned classifier both scored 100% on all 8 training emails, yet disagreed on `[5, 1]`. (a) Explain why perfect training accuracy carries almost no information here. (b) Describe the smallest experiment that *would* tell you which model is better. (c) Give a rule-based classifier that scores 100% on these 8 emails and is obviously useless.

   **Answer.**
   (a) With 8 training points in a 2-dimensional space, the two classes are far apart and enormously many decision boundaries separate them perfectly. Training accuracy only checks agreement on those 8 points, so it cannot distinguish between boundaries that agree there and diverge everywhere else. Training accuracy measures *fit*, not *generalization*; it is an upper bound on real performance and often a wildly loose one.
   (b) Collect a fresh set of emails that neither model has seen, label them, and compare accuracy on those. That is the **test set**, and holding one out before you start is the single most important procedural habit in machine learning. Formally: `R̂` on held-out data is an unbiased estimate of $R$, whereas `R̂` on the training data is biased downward because you chose the model to make it small.
   (c) A lookup table: `if x is exactly one of the 8 training points, return its stored label; otherwise return 0`. It scores 100% on training data and its predictions on anything new are pure noise. This is **memorization** in its purest form, and it is the failure mode Chapter 3 is about. Every model sits on a spectrum between "too rigid to fit the data" and "flexible enough to memorize it."

5. **Coding exercise.** Implement $\texttt{nearest\_mean\_fit}(\mathbf{X}, \mathbf{y})$ and $\texttt{nearest\_mean\_predict}(\texttt{centroids}, \mathbf{X})$ in pure Python (lists, no NumPy), and a `decision_boundary_points(centroids, x_range)` helper that returns points on the boundary line so you could plot it. Then use them to show that adding one extreme outlier to a class visibly moves the boundary. Explain why this happens.

   **Answer.**

   ```python
   def nearest_mean_fit(X, y):
       """X: list of feature lists. y: list of labels. Returns {label: centroid}."""
       sums, counts = {}, {}
       for xi, yi in zip(X, y):
           if yi not in sums:
               sums[yi] = [0.0] * len(xi)
               counts[yi] = 0
           for j, v in enumerate(xi):
               sums[yi][j] += v
           counts[yi] += 1
       return {c: [s / counts[c] for s in sums[c]] for c in sums}


   def nearest_mean_predict(centroids, X):
       out = []
       for xi in X:
           best_c, best_d = None, float("inf")
           for c, mu in centroids.items():
               d = sum((a - b) ** 2 for a, b in zip(xi, mu))
               if d < best_d:
                   best_c, best_d = c, d
           out.append(best_c)
       return out


   def linear_form(centroids):
       mu0, mu1 = centroids[0], centroids[1]
       w = [a - b for a, b in zip(mu1, mu0)]
       n1 = sum(v * v for v in mu1)
       n0 = sum(v * v for v in mu0)
       return w, -(n1 - n0) / 2.0


   def decision_boundary_points(centroids, x_range):
       """Solve w0*x + w1*y + b = 0 for y at each x."""
       w, b = linear_form(centroids)
       if abs(w[1]) < 1e-12:
           return []                       # vertical boundary; no y = f(x) form
       return [(x, -(w[0] * x + b) / w[1]) for x in x_range]


   X = [[5, 3], [7, 2], [6, 4], [8, 3], [1, 0], [0, 1], [2, 1], [1, 2]]
   y = [1, 1, 1, 1, 0, 0, 0, 0]

   c1 = nearest_mean_fit(X, y)
   print("clean centroids:", c1, "->", linear_form(c1))
   print("boundary:", decision_boundary_points(c1, [0, 2, 4, 6]))
   print("predict [5,1]:", nearest_mean_predict(c1, [[5, 1]]))

   # Now add one extreme ham email with a huge exclamation count
   X2 = X + [[30, 1]]
   y2 = y + [0]
   c2 = nearest_mean_fit(X2, y2)
   print("\nwith outlier:", c2, "->", linear_form(c2))
   print("predict [5,1]:", nearest_mean_predict(c2, [[5, 1]]))
   print("predict [7,2]:", nearest_mean_predict(c2, [[7, 2]]))  # a TRAINING spam point
   ```

   Output:

   ```text
clean centroids: {1: [6.5, 3.0], 0: [1.0, 1.0]} -> ([5.5, 2.0], -24.625)
   boundary: [(0, 12.3125), (2, 6.8125), (4, 1.3125), (6, -4.1875)]
   predict [5,1]: [1]

   with outlier: {1: [6.5, 3.0], 0: [6.8, 1.0]} -> ([-0.3, 2.0], -2.005)
   predict [5,1]: [0]
   predict [7,2]: [0]
   ```


   (Python will actually print $-0.2999999999999998$ and $-2.0050000000000026$; those are floating-point rounding artifacts of the exact values $-0.3$ and $-2.005$, shown rounded here.)

   **Why, step by step.**
   **Step 1 — the centroid moves.** The ham centroid becomes $[(1+0+2+1+30)/5, (0+1+1+2+1)/5] = [34/5, 5/5] = [6.8, 1.0]$. One point among five drags the mean 5.8 units, almost on top of the spam centroid at `[6.5, 3.0]`. Because the mean minimizes *squared* distance (Derivation 1), a point ten times as far away exerts a hundred times the pull — the mean is not robust to outliers.
   **Step 2 — the weight flips sign.** $\mathbf{w} = \mu ₁ - \mu ₀ = [6.5 - 6.8, 3.0 - 1.0] = [-0.3, 2.0]$. The exclamation weight has gone from $+5.5$ to $-0.3$: the model now believes *more* exclamation marks make an email slightly *less* spammy.
   **Step 3 — check the bias.** $||\mu ₁||² = 51.25$ as before; $||\mu ₀||² = 6.8² + 1² = 46.24 + 1 = 47.24$. So $b = -(51.25 - 47.24)/2 = -4.01/2 = -2.005$.
   **Step 4 — `[5, 1]` flips to ham.** Squared distance to $\mu ₁$ is still `6.25`; to $\mu ₀$ it is now $(5 - 6.8)² + (1 - 1)² = 3.24$. Nearer ham. Score check: $-0.3(5) + 2(1) - 2.005 = -1.5 + 2 - 2.005 = -1.505$, and $(3.24 - 6.25)/2 = -1.505$ ✓.
   **Step 5 — the model now gets its own training data wrong.** For `[7, 2]`, a labeled spam email: distance to $\mu ₁$ is $(7-6.5)² + (2-3)² = 0.25 + 1 = 1.25$; to $\mu ₀$ it is $(7-6.8)² + (2-1)² = 0.04 + 1 = 1.04$. Since $1.04 < 1.25$, it predicts **ham** — wrong on a point it was trained on.
   The practical lessons: distance-based models need outlier screening, the median is a robust alternative to the mean, and a model that misclassifies its own training data is a signal to inspect the data before touching the algorithm.

## Key Takeaways

- **Traditional programming = data + rules → answers. Machine learning = data + answers → rules.** ML is for problems where a human can recognize the right answer but cannot write down the rule that produces it.
- Supervised learning has the same four pieces every time: an input space, an output space, a training set of `(x, y)` pairs, and a hypothesis space $H$ of candidate functions.
- You want to minimize the **risk** $R(f)$, the expected loss on unseen data, but you cannot compute it. So you minimize the **empirical risk** `R̂(f)`, the average loss on your training data, and hope the two track each other. That gap is the subject of Chapter 3.
- **Supervised**: labeled examples. **Unsupervised**: unlabeled data, find structure. **Reinforcement**: no dataset, an environment returning rewards. The test is whether you have the right answers written down, and whether the world reacts to your choices.
- **Classification** predicts a category; **regression** predicts a number. The choice determines your loss function, your output layer, and every metric you report.
- The **nearest-mean classifier** trains by averaging each class's points. Deriving its rule shows that "assign to the nearer centroid" is exactly $\mathbf{w}\cdot \mathbf{x} + b > 0$ with $\mathbf{w} = \mu ₁ - \mu ₀$ — a linear classifier, the same form as logistic regression and a single neuron.
- Worked numbers to remember: with $\mu ₁ = [6.5, 3]$ and $\mu ₀ = [1, 1]$, you get $\mathbf{w} = [5.5, 2]$ and $b = -24.625$, and the score $\mathbf{w}\cdot \mathbf{x} + b$ always equals half the difference of the squared distances.
- **Perfect training accuracy means almost nothing.** Two models can agree on every training point and disagree on new ones; only held-out data distinguishes them.
- The ML workflow — frame, collect, feature-engineer, split, model, train, evaluate, deploy, monitor — loops backwards far more than it runs forwards. Most real work happens in the data and evaluation steps, not the model step.

## Further Reading

- **Tom Mitchell, *Machine Learning* (1997), Chapter 1** — the source of the standard definition ("a program learns from experience E with respect to task T and performance measure P if its performance at T, as measured by P, improves with E"). Still the cleanest one-page framing of the field.
- **Pedro Domingos, "A Few Useful Things to Know About Machine Learning" (CACM, 2012)** — a short, free paper that compresses a decade of hard-won practitioner wisdom into twelve lessons, including "it's generalization that counts" and "more data beats a cleverer algorithm." Read it after finishing Part 2.
- **Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 2** — the formal treatment of the learning problem, risk, and the connection between nearest-centroid, k-NN, and linear methods. Free online from Stanford. Mathematically heavier than this book, but Chapter 2 is readable once Part 1 is done.
- **Andrew Ng, *Machine Learning Yearning*** (free) — not about algorithms at all; about the workflow diagram in this chapter, especially how to decide what to fix when a model underperforms. Short chapters, no math.
- **Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., free online), Chapter 1** — the proper treatment of the third learning type, which this book otherwise only touches in Part 6 when covering RLHF.
