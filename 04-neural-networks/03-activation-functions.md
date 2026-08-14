# Activation Functions

## Intuition

Chapter 1 introduced the sigmoid function as "a smoothed-out step function" without asking a more basic question: why does the network need any nonlinear function there at all? Why not just stack more `Linear` layers directly, one after another, and skip the $\sigma (\cdot )$ wrapping entirely? The answer turns out to be an exact, checkable algebraic fact rather than a vague intuition: **stacking purely linear layers, no matter how many, produces something that is still just one linear layer.** Depth without nonlinearity buys nothing. This chapter proves that claim directly, and then surveys the activation functions that fix it — sigmoid, tanh, ReLU, and Leaky ReLU — deriving each one's derivative from scratch, because it is precisely those derivatives that backpropagation (Chapter 2) multiplies together on every backward pass.

That last point matters more than it sounds: the choice of activation function is really a choice about what backpropagation's chain-rule products look like. Sigmoid's derivative is bounded above by `0.25`, and multiplying several such numbers together during backpropagation through a deep network shrinks the gradient toward zero — the **vanishing gradient problem**, which for decades made networks deeper than a handful of layers nearly untrainable. This chapter ends by illustrating that shrinkage numerically, and explains why ReLU, whose derivative is either exactly `0` or exactly `1`, largely sidesteps it — a design argument, grounded entirely in the calculus from the previous two chapters, for why modern networks default to ReLU-family activations rather than sigmoid.

## The Math

### Why Nonlinearity Is Necessary

**Step 1: write two stacked linear layers.** Layer 1 maps $\mathbf{x} \rightarrow  h = W₁x + b₁$. Layer 2 maps $h \rightarrow  o = W₂h + b₂$. Composing them:


$$
o = W₂(W₁x + b₁) + b₂
$$


**Step 2: expand using the distributive property of matrix multiplication.**


$$
o = W₂W₁x + W₂b₁ + b₂
$$


**Step 3: name the combined terms.** Let $W_{eq} = W₂W₁$ (a matrix product — still just a matrix) and $b_{eq} = W₂b₁ + b₂$ (a matrix-vector product plus a vector — still just a vector). Then:


$$
o = \mathbf{W}_{{eq}}\cdot \mathbf{x} + b_{eq}
$$


**Step 4: read off the conclusion.** This is exactly the form of a *single* linear layer applied directly to $\mathbf{x}$. No matter how many linear layers are stacked — two, ten, a thousand — the composition collapses algebraically into one matrix $W_{eq}$ and one bias $b_{eq}$. Depth adds more parameters to *fit* $W_{eq}$ and $b_{eq}$, but it does not enlarge the *class* of functions the network can represent beyond what a single linear layer can already represent: an affine map. A "deep" purely-linear network is exactly as expressive as [Linear Regression](../03-classical-ml/01-linear-regression.md) — which, notably, cannot solve XOR either (Chapter 1), for exactly the reason a single perceptron cannot.

**Numeric check.** With `W₁` a random $3\times 2$ matrix, $b₁ ∈ ℝ^3$, `W₂` a random $2\times 3$ matrix, $b₂ ∈ ℝ^2$, and any input $\mathbf{x} ∈ ℝ^2$: computing `o` by running the two layers in sequence versus computing $o = (W₂W₁)\mathbf{x} + (W₂b₁+b₂)$ in one shot agree to floating-point precision ($max |difference| \approx  4\times 10⁻¹⁶$, i.e. exactly equal up to rounding) — confirmed by direct computation in the From-Scratch Implementation section. **The fix is to insert a nonlinear function $f$ between the layers: $h = f(W₁x + b₁)$, $o = W₂h + b₂$.** Now `o` is *not* expressible as any single affine map of $\mathbf{x}$ in general, because $f$ is not linear, and the network can represent genuinely curved decision boundaries — exactly what let Chapter 1's MLP solve XOR.

### Sigmoid

**Formula:** $\sigma (\mathbf{z}) = 1 / (1 + e^{-\mathbf{z}})$.

**Step 1: derivative, via the quotient/chain rule** (worked in full in [Calculus](../01-math-foundations/02-calculus.md); repeated here for completeness). Write $\sigma (\mathbf{z}) = (1+e^{-\mathbf{z}})^{-1}$. By the chain rule, $d\sigma /dz = -(1+e^{-\mathbf{z}})^{-2} \cdot  (-e^{-\mathbf{z}}) = e^{-\mathbf{z}} / (1+e^{-\mathbf{z}})²$.

**Step 2: rewrite in terms of $\sigma $ itself.** Since $e^{-\mathbf{z}} = (1+e^{-\mathbf{z}}) - 1$, split the fraction:


$$
\sigma '(\mathbf{z}) = [1/(1+e^{-\mathbf{z}})] \cdot  [e^{-\mathbf{z}}/(1+e^{-\mathbf{z}})] = \sigma (\mathbf{z}) \cdot  [1 - \sigma (\mathbf{z})]
$$


using $e^{-\mathbf{z}}/(1+e^{-\mathbf{z}}) = 1 - 1/(1+e^{-\mathbf{z}}) = 1 - \sigma (\mathbf{z})$. So $\sigma '(\mathbf{z}) = \sigma (\mathbf{z})(1-\sigma (\mathbf{z}))$ — the exact formula already used in Chapter 2's backward pass.

**Step 3: numeric evaluation.**

| $\mathbf{z}$ | $\sigma (\mathbf{z})$ | $\sigma '(\mathbf{z}) = \sigma (\mathbf{z})(1-\sigma (\mathbf{z}))$ |
|---|---|---|
| −2 | 0.119203 | 0.104994 |
| −1 | 0.268941 | 0.196612 |
| 0  | 0.500000 | 0.250000 |
| 1  | 0.731059 | 0.196612 |
| 2  | 0.880797 | 0.104994 |

**Step 4: key properties.** Output range `(0, 1)` — convenient for interpreting as a probability, which is why logistic regression and binary classification output layers still use it. The derivative peaks at exactly `0.25` when $\mathbf{z}=0$ and decays toward `0` as $|\mathbf{z}|$ grows in either direction — sigmoid **saturates** at both tails, and a saturated neuron has an almost-flat output, so its gradient is almost zero, which is the seed of the vanishing-gradient problem below.

### Tanh

**Formula:** $\tanh (\mathbf{z}) = (e^\mathbf{z} - e^{-\mathbf{z}}) / (e^\mathbf{z} + e^{-\mathbf{z}})$.

**Step 1: relationship to sigmoid.** $\tanh (\mathbf{z}) = 2\sigma (2z) - 1$ (stated without re-deriving; it is a rescaling of sigmoid to range $(-1, 1)$ instead of `(0, 1)`, verified numerically below).

**Step 2: derivative, via the sigmoid relationship from Step 1.** Differentiate $\tanh (\mathbf{z}) = 2\sigma (2z) - 1$ directly, applying the chain rule to the inner `2z` and Sigmoid's Step 2 result $\sigma '(\mathbf{u}) = \sigma (\mathbf{u})(1-\sigma (\mathbf{u}))$:


$$
d/dz [2\sigma (2z) - 1] = 2 \cdot  \sigma '(2z) \cdot  d/dz[2z] = 2 \cdot  \sigma (2z)(1-\sigma (2z)) \cdot  2 = 4\sigma (2z)(1-\sigma (2z))
$$


**Step 3: rewrite $4\sigma (2z)(1-\sigma (2z))$ in terms of $\tanh (\mathbf{z})$.** From Step 1, $\sigma (2z) = [\tanh (\mathbf{z})+1]/2$, so $1-\sigma (2z) = [1-\tanh (\mathbf{z})]/2$. Substituting:


$$
4 \cdot  [\tanh (\mathbf{z})+1]/2 \cdot  [1-\tanh (\mathbf{z})]/2 = [\tanh (\mathbf{z})+1]\cdot [1-\tanh (\mathbf{z})] = 1 - \tanh ^2(\mathbf{z})
$$


using the difference-of-squares identity $(a+1)(1-a) = 1-a²$. So:


$$
\tanh '(\mathbf{z}) = 1 - \tanh ^2(\mathbf{z})
$$


confirming the same result the quotient rule gives on $sinh(\mathbf{z})/cosh(\mathbf{z}) = (e^\mathbf{z}-e^{-\mathbf{z}})/(e^\mathbf{z}+e^{-\mathbf{z}})$ directly.

**Step 4: numeric evaluation.**

| $\mathbf{z}$ | $\tanh (\mathbf{z})$ | $\tanh '(\mathbf{z}) = 1-tanh²(\mathbf{z})$ |
|---|---|---|
| −2 | −0.964028 | 0.070651 |
| −1 | −0.761594 | 0.419974 |
| 0  | 0.000000 | 1.000000 |
| 1  | 0.761594 | 0.419974 |
| 2  | 0.964028 | 0.070651 |

**Step 5: why tanh over sigmoid.** Tanh is **zero-centered** (output range $(-1,1)$ straddles 0), which tends to make gradient descent in the layer that follows better-behaved — sigmoid's always-positive output means every weight in the next layer receives gradients that are all the same sign, which slows convergence (this effect is discussed further in Chapter 6 of this part on regularization and training dynamics). Tanh's peak derivative is `1.0` at $\mathbf{z}=0$, four times sigmoid's `0.25` — a real improvement — but it still saturates in both tails almost identically to sigmoid (compare $\tanh '(2)=0.0707$ to $\sigma '(2)=0.1050$; both are small), so it does not solve vanishing gradients, only reduces it somewhat.

### ReLU (Rectified Linear Unit)

**Formula:** $\text{ReLU} (\mathbf{z}) = max(0, \mathbf{z})$.

**Step 1: derivative.** For $\mathbf{z} > 0$, $\text{ReLU} (\mathbf{z}) = \mathbf{z}$, so $\text{ReLU} '(\mathbf{z}) = 1$. For $\mathbf{z} < 0$, $\text{ReLU} (\mathbf{z}) = 0$ (a constant), so $\text{ReLU} '(\mathbf{z}) = 0$. At exactly $\mathbf{z}=0$ the function has a sharp corner and is technically non-differentiable; frameworks conventionally define $\text{ReLU} '(0) = 0$ (some define it as 1; the choice almost never matters in practice since landing on exactly $\mathbf{z}=0$ has probability zero with continuous-valued inputs).


$$
ReLU'(\mathbf{z}) = 1 if \mathbf{z} > 0, else 0
$$


**Step 2: numeric evaluation.**

| $\mathbf{z}$ | `ReLU(z)` | `ReLU'(z)` |
|---|---|---|
| −2 | 0 | 0 |
| −1 | 0 | 0 |
| 0  | 0 | 0 |
| 1  | 1 | 1 |
| 2  | 2 | 1 |

**Step 3: why this matters for depth.** Where $\mathbf{z}>0$, the derivative is **exactly 1** — not less than 1, not approaching 1, exactly 1. A chain-rule product of many `1`s does not shrink at all, no matter how many layers deep. This is the central reason ReLU enabled training networks tens or hundreds of layers deep, where sigmoid/tanh-based networks of even ten layers were often untrainable.

**Step 4: the cost.** Where $\mathbf{z}<0$, the derivative is exactly `0` — a neuron whose pre-activation is persistently negative across the whole training set receives *zero* gradient forever, and stops learning entirely. This failure mode is called a **dead ReLU**.

### Leaky ReLU

**Formula:** $LeakyReLU(\mathbf{z}) = \mathbf{z} if \mathbf{z} > 0, else \alpha \mathbf{z}$, with a small constant $\alpha $ (commonly $\alpha  = 0.01$).

**Step 1: derivative.** For $\mathbf{z}>0$: $LeakyReLU'(\mathbf{z}) = 1$ (same as ReLU). For $\mathbf{z}<0$: $LeakyReLU(\mathbf{z}) = \alpha \mathbf{z}$ is linear in $\mathbf{z}$ with slope $\alpha $, so $LeakyReLU'(\mathbf{z}) = \alpha $.


$$
LeakyReLU'(\mathbf{z}) = 1 if \mathbf{z} > 0, else \alpha
$$


**Step 2: numeric evaluation, $\alpha  = 0.01$.**

| $\mathbf{z}$ | `LeakyReLU(z)` | `LeakyReLU'(z)` |
|---|---|---|
| −2 | −0.02 | 0.01 |
| −1 | −0.01 | 0.01 |
| 0  | 0.00 | 0.01 |
| 1  | 1.00 | 1.00 |
| 2  | 2.00 | 1.00 |

**Step 3: why the small negative slope helps.** Unlike ReLU, Leaky ReLU never has an *exactly* zero derivative, so a neuron that drifts into negative pre-activations still receives a (small) gradient and has a path back to being useful — directly fixing the dead-ReLU failure mode from Step 4 above, at the cost of one extra hyperparameter ($\alpha $) and a network that is very slightly more expensive to reason about.

### The Vanishing Gradient Problem, Illustrated

**Step 1: recall the backward-pass recursion from Chapter 2.** Each layer's error signal is $\delta ^(l) = (\mathbf{W}^(l+1))ᵀ \delta ^(l+1) ⊙ f'(\mathbf{z}^(l))$. Every layer contributes a multiplicative factor of $f'(\mathbf{z}^(l))$ to everything that flows through it on the way back to earlier layers. Stack `n` sigmoid layers, and the gradient reaching the first layer carries a product of roughly `n` sigmoid-derivative factors (times weight matrices, which can shrink or grow the signal further, but focus purely on the activation-derivative factors here).

**Step 2: best case for sigmoid.** The largest possible value of $\sigma '(\mathbf{z})$ is `0.25`, attained only at $\mathbf{z}=0$. Even in the best case — every neuron sitting exactly at its most gradient-friendly point — the product across `n` layers is `0.25ⁿ`:

| layers `n` | `0.25ⁿ` |
|---|---|
| 1 | 0.25 |
| 5 | 0.000977 |
| 10 | 0.00000095 |

By 10 layers, even the *best possible* sigmoid gradient has shrunk by a factor of roughly a million. In practice neurons are not all sitting exactly at $\mathbf{z}=0$, so the real shrinkage is typically worse, not better.

**Step 3: a realistic 5-layer example.** Suppose the pre-activations at 5 successive layers happen to be $\mathbf{z} = [0, 0.5, -0.3, 0.2, 1.0]$ (plausible, not carefully chosen for effect). The per-layer sigmoid derivatives are:

| layer | $\mathbf{z}$ | $\sigma '(\mathbf{z})$ |
|---|---|---|
| 1 | 0.0 | 0.250000 |
| 2 | 0.5 | 0.235004 |
| 3 | −0.3 | 0.244458 |
| 4 | 0.2 | 0.247517 |
| 5 | 1.0 | 0.196612 |

**Step 4: multiply them.** $0.250000 \times  0.235004 \times  0.244458 \times  0.247517 \times  0.196612 = 0.000699$ (verified by direct computation below). A gradient signal of magnitude 1 arriving at the output shrinks to about `0.0007` by the time it reaches the first of these 5 layers — even though none of these five $\mathbf{z}$ values is extreme. Add more layers and the shrinkage compounds further, multiplicatively.

**Step 5: why ReLU mitigates this.** Replace every sigmoid in Steps 3–4 with ReLU. Wherever $\mathbf{z}>0$ (three of the five values above: `0.5, 0.2, 1.0`), the local derivative is exactly `1` — no shrinkage at all. Wherever $\mathbf{z}\leq 0$ (the other two), the derivative is `0`, which stops that particular path completely but does not shrink *surviving* paths through neurons that are active. The gradient that does get through a ReLU network arrives at whatever magnitude it started with, rather than being geometrically shrunk at every single layer regardless of which neurons happen to be active — which is why ReLU-family activations, not sigmoid or tanh, are the default choice for hidden layers in deep networks today (sigmoid is still used for output layers producing probabilities, and tanh for specific architectures like some recurrent networks, covered in Part 5).

## Where This Is Used in Machine Learning

Every hidden layer in every network in Parts 5 and 6 of this book makes an explicit choice of activation function, and that choice is a direct application of the trade-offs derived in this chapter: convolutional networks (Part 5) default to ReLU or its variants (Leaky ReLU, GELU) for exactly the vanishing-gradient reasons above; recurrent networks (Part 5) historically leaned on tanh inside their gating mechanisms; transformers (Part 6) use GELU, a smooth ReLU-like function, in their feedforward sublayers. Binary classification output layers (Part 3's logistic regression, and any network's final layer for a yes/no decision) still use sigmoid specifically *because* its `(0,1)` output range and probabilistic interpretation matter more there than its vanishing-gradient behavior, which is only a genuine concern in the many hidden layers a gradient must traverse — not in a single output layer one step from the loss. Batch normalization and residual connections (Chapter 6 of this part, and Part 5) are, historically, direct engineering responses to the same vanishing/exploding gradient phenomenon illustrated numerically here, tackling it by controlling the *scale* of activations and gradients rather than only their functional form.

## Diagrams

```mermaid
flowchart LR
    subgraph Sigmoid["σ(z) range (0,1)"]
        direction LR
        S1["z=-2 → 0.119"] --> S2["z=0 → 0.500"] --> S3["z=2 → 0.881"]
    end
    subgraph Tanh["tanh(z) range (-1,1)"]
        direction LR
        T1["z=-2 → -0.964"] --> T2["z=0 → 0.000"] --> T3["z=2 → 0.964"]
    end
    subgraph ReLU["ReLU(z) range [0,∞)"]
        direction LR
        R1["z=-2 → 0"] --> R2["z=0 → 0"] --> R3["z=2 → 2"]
    end
```

```mermaid
flowchart LR
    subgraph Derivatives["Derivative value at z = -2, 0, 2"]
        direction TB
        DS["sigmoid': 0.105, 0.250, 0.105 (peaks 0.25, decays both sides)"]
        DT["tanh': 0.071, 1.000, 0.071 (peaks 1.0, decays both sides)"]
        DR["ReLU': 0, 0, 1 (flat 0 or flat 1, no decay for z>0)"]
        DL["LeakyReLU': 0.01, 0.01, 1 (like ReLU but never exactly 0)"]
    end
```

```mermaid
flowchart LR
    G0["gradient = 1.0 at output"] -->|"× σ'=0.1966"| G1["layer5: 0.1966"]
    G1 -->|"× σ'=0.2475"| G2["layer4: 0.0487"]
    G2 -->|"× σ'=0.2445"| G3["layer3: 0.0119"]
    G3 -->|"× σ'=0.2350"| G4["layer2: 0.0028"]
    G4 -->|"× σ'=0.2500"| G5["layer1: 0.000699"]
```

## From-Scratch Implementation

Each activation and its derivative, evaluated at $\mathbf{z} = [-2,-1,0,1,2]$; the linear-collapse check; and the 5-layer vanishing-gradient product.

```python
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def dsigmoid(x):
    s = sigmoid(x)
    return s * (1 - s)


def tanh(x):
    return np.tanh(x)


def dtanh(x):
    return 1 - np.tanh(x) ** 2


def relu(x):
    return np.maximum(0, x)


def drelu(x):
    return (x > 0).astype(float)


def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)


def dleaky_relu(x, alpha=0.01):
    return np.where(x > 0, 1.0, alpha)


xs = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
for name, f, df in [("sigmoid", sigmoid, dsigmoid), ("tanh", tanh, dtanh),
                     ("relu", relu, drelu), ("leaky_relu", leaky_relu, dleaky_relu)]:
    print(f"{name:11s} f={np.round(f(xs), 6)}  df={np.round(df(xs), 6)}")

# --- tanh(z) = 2*sigmoid(2z) - 1 check ---
tanh_direct = tanh(xs)
tanh_via_sigmoid = 2 * sigmoid(2 * xs) - 1
print("\ntanh(z) direct:      ", np.round(tanh_direct, 6))
print("2*sigmoid(2z)-1:     ", np.round(tanh_via_sigmoid, 6))
print("max abs difference:", np.max(np.abs(tanh_direct - tanh_via_sigmoid)))

# --- linear-collapse check: two linear layers vs one equivalent layer ---
rng = np.random.default_rng(0)
W1, b1 = rng.normal(size=(3, 2)), rng.normal(size=3)
W2, b2 = rng.normal(size=(2, 3)), rng.normal(size=2)
x = rng.normal(size=2)

out_stacked = W2 @ (W1 @ x + b1) + b2
W_eq, b_eq = W2 @ W1, W2 @ b1 + b2
out_single = W_eq @ x + b_eq
print("\nstacked linear layers:", out_stacked)
print("single equivalent layer:", out_single)
print("max abs difference:", np.max(np.abs(out_stacked - out_single)))

# --- vanishing gradient: product of sigmoid derivatives across 5 layers ---
zs = np.array([0.0, 0.5, -0.3, 0.2, 1.0])
per_layer = dsigmoid(zs)
print("\nper-layer sigmoid derivatives:", np.round(per_layer, 6))
print("product across 5 layers:", np.prod(per_layer))
print("best-case 0.25^5 =", 0.25 ** 5, " 0.25^10 =", 0.25 ** 10)
```

Output:


$$
\text{sigmoid}      f=[0.119203 0.268941 0.5      0.731059 0.880797]  df=[0.104994 0.196612 0.25     0.196612 0.104994]
\tanh         f=[-0.964028 -0.761594  0.        0.761594  0.964028]  df=[0.070651 0.419974 1.       0.419974 0.070651]
\text{relu}         f=[0. 0. 0. 1. 2.]  df=[0. 0. 0. 1. 1.]
leaky_{\text{relu} }  f=[-0.02 -0.01  0.    1.    2.  ]  df=[0.01 0.01 0.01 1.   1.  ]

\tanh (\mathbf{z}) direct:       [-0.964028 -0.761594  0.        0.761594  0.964028]
2*\text{sigmoid} (2z)-1:      [-0.964028 -0.761594  0.        0.761594  0.964028]
max abs difference: 2.220446049250313e-16

stacked linear layers: [-2.77012135 -3.04929793]
single equivalent layer: [-2.77012135 -3.04929793]
max abs difference: 4.440892098500626e-16

per-layer \text{sigmoid}  derivatives: [0.25     0.235004 0.244458 0.247517 0.196612]
product across 5 layers: 0.00069893002207909
best-case 0.25^5 = 0.0009765625  0.25^10 = 9.5367431640625e-07
$$


## Library Implementation

`torch.nn.Sigmoid`, `Tanh`, `ReLU`, and `LeakyReLU`, compared to the NumPy versions above on the same inputs, including gradients via `autograd` (which recomputes exactly the derivatives derived by hand above).

```python
import torch

x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
for name, fn in [("Sigmoid", torch.nn.Sigmoid()), ("Tanh", torch.nn.Tanh()),
                  ("ReLU", torch.nn.ReLU()), ("LeakyReLU", torch.nn.LeakyReLU(0.01))]:
    xi = x.clone().requires_grad_(True)
    y = fn(xi)
    y.sum().backward()
    print(f"{name:11s} f={y.detach().numpy().round(6)}  grad={xi.grad.numpy().round(6)}")
```

Output:


$$
Sigmoid     f=[0.119203 0.268941 0.5      0.731059 0.880797]  grad=[0.104994 0.196612 0.25     0.196612 0.104994]
Tanh        f=[-0.964028 -0.761594  0.        0.761594  0.964028]  grad=[0.070651 0.419974 1.       0.419974 0.070651]
ReLU        f=[0. 0. 0. 1. 2.]  grad=[0. 0. 0. 1. 1.]
LeakyReLU   f=[-0.02 -0.01  0.    1.    2.  ]  grad=[0.01 0.01 0.01 1.   1.  ]
$$


Identical to the NumPy values in every case — `torch.nn.Sigmoid`, `Tanh`, `ReLU`, and `LeakyReLU` implement exactly the formulas derived above, and PyTorch's autograd differentiates them to exactly the closed-form derivatives derived by hand.

## Exercises

1. **Sigmoid by hand.** Compute $\sigma (1)$ and $\sigma '(1)$ by hand, to 4 decimal places.
   **Answer:** $\sigma (1) = 1/(1+e^{-1}) = 1/(1+0.367879) = 1/1.367879 = 0.7311$. $\sigma '(1) = \sigma (1)(1-\sigma (1)) = 0.7311 \times  0.2689 = 0.1966$.

2. **ReLU by hand.** Compute $\text{ReLU} (-3)$, `ReLU(3)`, $\text{ReLU} '(-3)$, and `ReLU'(3)`.
   **Answer:** $\text{ReLU} (-3) = max(0,-3) = 0$. $\text{ReLU} (3) = max(0,3) = 3$. $\text{ReLU} '(-3) = 0$ (input is negative). $\text{ReLU} '(3) = 1$ (input is positive).

3. **Linear-collapse reasoning.** A network has 4 `Linear` layers stacked with no activation function between any of them. How many distinct linear maps (from input to output) can this network represent, expressed as a function of its depth?
   **Answer:** Exactly the same set of linear maps a *single* linear layer can represent — depth contributes nothing to expressiveness here, by the algebra in Step 1–4 of "Why Nonlinearity Is Necessary." Any 4-layer stack collapses to one $W_{eq} = W₄W₃W₂W₁$ and one $b_{eq}$, so the achievable function class is identical to a 1-layer network's, regardless of how many layers (4, 40, or 400) are stacked.

4. **Coding exercise.** Using the vanishing-gradient code from From-Scratch Implementation, compute the product of sigmoid derivatives for 8 layers where every $\mathbf{z} = 0$ (the best possible case for sigmoid), and compare it to the product of ReLU derivatives for the same 8 layers where every $\mathbf{z} = 1$ (i.e., every neuron active). Report both products and explain the difference.
   **Answer:** For sigmoid with all $\mathbf{z}=0$: each layer contributes $\sigma '(0) = 0.25$, so the 8-layer product is $0.25⁸ = 0.0000153$ (verified: $0.25**8 = 1.52587890625e-05$). For ReLU with all $\mathbf{z}=1$ (all neurons active, $\mathbf{z}>0$): each layer contributes $\text{ReLU} '(1) = 1$, so the 8-layer product is $1⁸ = 1$ — no shrinkage whatsoever. Even in sigmoid's most favorable case, an 8-layer gradient shrinks by roughly five orders of magnitude relative to what a comparably-deep ReLU network preserves, which is the numeric heart of why ReLU largely resolved the vanishing-gradient problem for deep feedforward networks.

## Key Takeaways

- Stacking linear layers without a nonlinear activation between them collapses algebraically into a single linear layer — verified exactly, both symbolically and numerically. Nonlinearity is what makes depth meaningful.
- Sigmoid ($\sigma '=\sigma (1-\sigma )$, peak `0.25`) and tanh ($\tanh '=1-tanh²$, peak `1.0`) are smooth and bounded but saturate at both tails, where their derivatives approach zero.
- ReLU (`ReLU'∈{0,1}`) does not shrink gradients for active neurons, enabling much deeper networks, at the cost of neurons that can "die" (permanently zero derivative) if they drift negative.
- Leaky ReLU ($LeakyReLU'∈{\alpha ,1}$) fixes the dead-neuron failure mode by giving negative inputs a small nonzero slope.
- The vanishing gradient problem is a direct, multiplicative consequence of backpropagation's chain rule (Chapter 2): stacking `n` sigmoid layers multiplies `n` factors each at most `0.25`, shrinking gradients exponentially with depth — illustrated here numerically with both a best-case (`0.25ⁿ`) and a realistic 5-layer example (product $\approx 0.0007$).

## Further Reading

- **Nair and Hinton, "Rectified Linear Units Improve Restricted Boltzmann Machines" (ICML 2010)** — one of the papers that popularized ReLU in deep learning.
- **Maas, Hannun, and Ng, "Rectifier Nonlinearities Improve Neural Network Acoustic Models" (ICML 2013)** — introduces Leaky ReLU and studies the dead-ReLU problem directly.
- **Hochreiter, "Untersuchungen zu dynamischen neuronalen Netzen" (Diploma thesis, 1991, in German)**, and **Bengio, Simard, and Frasconi, "Learning Long-Term Dependencies with Gradient Descent is Difficult" (IEEE Trans. Neural Networks, 1994)** — the original identification and analysis of the vanishing (and exploding) gradient problem.
- **Glorot and Bengio, "Understanding the Difficulty of Training Deep Feedforward Neural Networks" (AISTATS 2010)** — connects activation choice and weight initialization to gradient magnitudes across layers, and proposes what is now called Xavier/Glorot initialization.
- **The Calculus chapter of this book, [01-math-foundations/02-calculus.md](../01-math-foundations/02-calculus.md)** — the chain-rule and derivative-of-sigmoid derivations this chapter builds directly on.
