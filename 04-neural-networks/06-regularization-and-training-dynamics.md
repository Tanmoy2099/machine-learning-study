# Regularization and Training Dynamics

## Intuition

A neural network with enough layers and neurons can, in principle, memorize its entire training set — [Bias-Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md) already introduced this as the high-variance end of the bias-variance tradeoff, and every classical model in Part 3 needed some form of regularization to control it. Neural networks, with vastly more parameters than the linear and tree-based models of Part 3, need it more, not less — and they come with a second, distinct problem those earlier models mostly did not face: **training dynamics**. A 50-layer network's gradients must flow backward through 50 multiplicative steps (Chapter 3's vanishing-gradient discussion covered the shrinking direction of this; this chapter covers the growing direction, **exploding gradients**), and a poorly-scaled or poorly-initialized network can fail to train at all — not because it overfits, but because its numbers blow up or vanish before learning happens.

This chapter covers five distinct tools, each solving a different half of "how do I get this specific network to train well and generalize." **L1 and L2 regularization** penalize large weights directly, worked step by step to show exactly how the penalty changes the gradient update. **Dropout** randomly zeroes neurons during training, worked on a concrete small network's forward pass so the exact set of neurons that gets zeroed is visible. **Batch normalization** rescales a layer's activations to have zero mean and unit variance within each batch, worked step by step on 4 numbers. **Early stopping** halts training before overfitting sets in, using the validation curve rather than a fixed penalty term. And **gradient clipping** caps the size of gradients directly, worked on a concrete exploding-gradient example, as training-dynamics insurance against the numeric instability deep networks are prone to.

## The Math

### L1 and L2 Regularization

**Setup.** Take an unregularized loss $L(w)$ (any of Chapter 4's losses). Regularization adds a penalty term proportional to the weights' magnitude, controlled by a hyperparameter $\lambda $ (lambda):


$$
L2 (ridge):  L_{reg}(\mathbf{w}) = L(\mathbf{w}) + (\lambda /2)\cdot \sum ⱼ wⱼ^2
L1 (lasso):  L_{reg}(\mathbf{w}) = L(\mathbf{w}) + \lambda \cdot \sum ⱼ |wⱼ|
$$


(The $\lambda /2$ convention for L2, rather than plain $\lambda $, exists purely so the derivative comes out as a clean $\lambda \mathbf{w}$ rather than $2\lambda \mathbf{w}$ — a cosmetic choice, not a substantive one.)

**Step 1: differentiate the L2 penalty term with respect to one weight `wⱼ`.** $d/dwⱼ [(\lambda /2)wⱼ²] = \lambda wⱼ$. So the total gradient of the regularized loss with respect to `wⱼ` is:


$$
\partial L_{reg}/\partial wⱼ = \partial L/\partial wⱼ + \lambda wⱼ
$$


**Step 2: differentiate the L1 penalty term.** $d/dwⱼ [\lambda |wⱼ|] = \lambda \cdot sign(wⱼ)$ (the derivative of $|wⱼ|$ is $+1$ for $wⱼ>0$ and $-1$ for $wⱼ<0$; at exactly $wⱼ=0$ it is undefined, and frameworks conventionally use `0` there, a detail that rarely matters in practice). So:


$$
\partial L_{reg}/\partial wⱼ = \partial L/\partial wⱼ + \lambda \cdot sign(wⱼ)
$$


**Step 3: write the updated gradient descent rule.** With learning rate $\alpha $:


$$
L2:  wⱼ \leftarrow  wⱼ - \alpha \cdot (\partial L/\partial wⱼ + \lambda wⱼ) = wⱼ(1 - \alpha \lambda ) - \alpha \cdot \partial L/\partial wⱼ
L1:  wⱼ \leftarrow  wⱼ - \alpha \cdot (\partial L/\partial wⱼ + \lambda \cdot sign(wⱼ))
$$


The L2 form, rewritten as $wⱼ(1-\alpha \lambda ) - \alpha \cdot \partial \mathbf{L}/\partial wⱼ$, reveals why L2 is also called **weight decay**: every step first shrinks `wⱼ` by a constant multiplicative factor $(1-\alpha \lambda )$ *before* applying the usual gradient step — every weight decays toward zero a little on every update, regardless of what the loss gradient says, unless the loss gradient actively pushes back.

**Worked example (L2).** $\mathbf{w} = 2.0$, unregularized loss gradient $\partial \mathbf{L}/\partial \mathbf{w} = 0.5$, $\lambda =0.1$, $\alpha =0.1$.

- Penalty gradient: $\lambda \mathbf{w} = 0.1\times 2.0 = 0.2$.
- Total gradient: $0.5 + 0.2 = 0.7$.
- Update: $\mathbf{w} ← 2.0 - 0.1\times 0.7 = 2.0 - 0.07 = 1.93$.

Compare to the unregularized update: $\mathbf{w} ← 2.0 - 0.1\times 0.5 = 1.95$. The L2 penalty pulled the weight down an extra `0.02` beyond what the loss gradient alone would have — a small nudge here, but the same nudge applied every single step, on every weight, compounds into meaningfully smaller weights over a full training run (verified by direct computation below).

**Worked example (L1), same starting point.** Penalty gradient: $\lambda \cdot sign(\mathbf{w}) = 0.1\times sign(2.0) = 0.1$. Total gradient: $0.5+0.1=0.6$. Update: $\mathbf{w} ← 2.0 - 0.1\times 0.6 = 1.94$.

**Step 4: read the qualitative difference.** L2's penalty gradient ($\lambda \mathbf{w} = 0.2$) scales with the weight's *current size* — large weights get pulled down hard, small weights barely at all, so L2 shrinks everything smoothly toward zero without usually reaching exactly zero. L1's penalty gradient ($\lambda \cdot sign(\mathbf{w}) = 0.1$) is the *same size regardless of the weight's magnitude* — it pulls every nonzero weight toward zero at a constant rate, which (though not derived rigorously here) is what causes L1 regularization to actually drive many weights to *exactly* zero, producing sparse weight vectors — the same L1-versus-L2 geometry already discussed in Part 3 for linear models transfers over to neural networks unchanged.

### Dropout

**Idea.** During training, randomly zero out each neuron's output with probability $p$ (the **dropout rate**, commonly `0.2`–`0.5`), independently, on every forward pass. The surviving neurons are rescaled by $1/(1-p)$ (**inverted dropout**) so the expected total signal reaching the next layer stays the same whether or not dropout is active — this is what lets the same network be used at evaluation time with dropout simply turned off, no separate rescaling needed at inference.

**Worked example.** A small network: 3 inputs $\mathbf{x} = [1.0, 0.5, -1.0]$ feed a 4-neuron hidden layer with ReLU, then a 1-neuron output.

**Step 1: forward pass without dropout, hidden pre-activations.** $z₁ = W₁x + b₁ = [1.00, -1.15, 0.20, 0.95]$ (given weights `W₁`, `b₁`).

**Step 2: apply ReLU.** $h = \text{ReLU} (z₁) = [1.00, 0.00, 0.20, 0.95]$ — neuron 2 is already zero because its pre-activation was negative ($-1.15$), independent of any dropout.

**Step 3: apply the dropout mask.** Suppose the random draw, at dropout rate $p=0.5$, zeros neurons 2 and 4 for this particular forward pass: $mask = [1, 0, 1, 0]$.

**Step 4: apply the mask and rescale by $1/(1-p) = 1/(1-0.5) = 2.0$.**


$$
h_{dropped} = h ⊙ mask \times  2.0 = [1.00, 0.00, 0.20, 0.95] ⊙ [1,0,1,0] \times  2.0
          = [1.00, 0.00, 0.20, 0.00] \times  2.0 = [2.00, 0.00, 0.40, 0.00]
$$


**Step 5: propagate through the output layer**, $W₂ = [0.3, -0.6, 0.5, 0.2]$, $b₂=0.05$.

- Without dropout: $output = W₂\cdot h + b₂ = 0.3\times 1.00 + (-0.6)\times 0.00 + 0.5\times 0.20 + 0.2\times 0.95 + 0.05 = 0.64$.
- With dropout: $output = W₂\cdot h_{dropped} + b₂ = 0.3\times 2.00 + (-0.6)\times 0.00 + 0.5\times 0.40 + 0.2\times 0.00 + 0.05 = 0.85$.

(Verified by direct computation below.) **Step 6: read what happened.** Two of the four hidden neurons (2 and 4) contributed nothing to this particular forward pass — neuron 2 because its own pre-activation was already negative, neuron 4 because dropout independently zeroed it. The surviving neurons (1 and 3) had their contribution doubled by the $1/(1-p)$ rescale, which is exactly why the "with-dropout" output (`0.85`) differs from the "without-dropout" output (`0.64`) even though no weight changed — dropout at training time forces the network to not rely on any single neuron (here, neuron 1 or 3 alone) being present on every forward pass, since it might be zeroed on the next one; this is what discourages **co-adaptation** between neurons and acts as an ensemble-like regularizer. At evaluation time, dropout is turned off entirely — every forward pass uses every neuron, and the $1/(1-p)$ rescale during training is precisely what makes that switch consistent, since the expected value of $h ⊙ mask \times  1/(1-p)$ equals $h$ exactly.

### Batch Normalization

**Idea.** Within each mini-batch, normalize a layer's pre-activations to zero mean and unit variance, then apply a learned scale $\gamma$ and shift $\beta $ so the network can undo the normalization if that turns out to be useful.

**Formula**, for a batch of activations $\mathbf{x} = (x₁,...,x_m)$ for one feature/neuron across $m$ examples:


$$
\mu  = (1/m) \sum ᵢ xᵢ                    (batch mean)
\sigma ^2 = (1/m) \sum ᵢ (xᵢ - \mu )^2            (batch variance)
\mathbf{x}̂ᵢ = (xᵢ - \mu ) / \\sqrt {\sigma ^2 + \epsilon }           (normalize)
yᵢ = \gamma \cdot \mathbf{x}̂ᵢ + \beta                       (scale and shift, \gamma ,\beta  learned)
$$


**Worked example.** A batch of 4 activations for one neuron: $\mathbf{x} = [2.0, 4.0, 4.0, 6.0]$.

**Step 1: batch mean.** $\mu  = (2+4+4+6)/4 = 16/4 = 4.0$.

**Step 2: batch variance** (population variance — divide by $m$, not $m-1$, which is the convention batch norm uses). $\sigma ² = [(2-4)² + (4-4)² + (4-4)² + (6-4)²]/4 = [4+0+0+4]/4 = 8/4 = 2.0$.

**Step 3: normalize**, with $\epsilon =10⁻⁵$ for numerical stability: $\\sqrt {2.0+0.00001}  \approx  1.414214$.


$$
\mathbf{x}̂ = (\mathbf{x} - 4.0) / 1.414214 = [(2-4), (4-4), (4-4), (6-4)] / 1.414214
  = [-2, 0, 0, 2] / 1.414214 = [-1.414210, 0, 0, 1.414210]
$$


**Step 4: scale and shift**, with learned $\gamma =1.5$, $\beta =0.5$:


$$
\mathbf{y} = 1.5\times \mathbf{x}̂ + 0.5 = [1.5\times (-1.414210)+0.5, 1.5\times 0+0.5, 1.5\times 0+0.5, 1.5\times 1.414210+0.5]
  = [-1.621315, 0.5, 0.5, 2.621315]
$$


(Verified by direct computation below, including comparison to `torch.nn.BatchNorm1d`.) **Step 5: read what happened.** The raw activations `[2,4,4,6]` had a spread of `4` (min to max) around a mean of `4`; after normalization, `x̂` has exactly zero mean and unit variance *by construction* — this is guaranteed algebraically for every batch, not merely typical. The learned $\gamma$ and $\beta $ then re-scale and re-shift that standardized distribution to whatever the network finds useful; if training discovers $\gamma =1, \beta =0$ is best, batch norm becomes a no-op, so the network never loses expressiveness by including it. What batch norm buys, that this static example cannot show directly, is **consistency of scale across training** — without it, as weights update, the distribution of activations feeding the next layer can drift arbitrarily (**internal covariate shift**, the term from the original batch-norm paper), forcing later layers to constantly re-adapt to a moving target; batch norm keeps that distribution anchored near zero-mean, unit-variance on every batch, layer after layer.

### Early Stopping

**Idea.** Track a model's loss (or another metric) on a held-out validation set, separate from the training set, after every epoch. Training loss decreases monotonically (or close to it) as a network fits the training data ever more closely; validation loss decreases at first, alongside training loss, but eventually starts to *rise* again once the network begins fitting noise specific to the training set rather than the underlying pattern — the same overfitting phenomenon from [Bias-Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md), now observed as it unfolds *during* training rather than as a static train/test comparison. **Early stopping** halts training (or reverts to the best-so-far weights) at the epoch where validation loss is lowest, rather than training to convergence on the training loss alone. It requires no change to the loss function or the model architecture — only a stopping rule based on a curve that is already being tracked in any careful training pipeline — which is why it is often combined freely with L1/L2, dropout, and batch normalization rather than substituting for them.

### Exploding Gradients and Gradient Clipping

**Setup.** Chapter 3 showed that when per-layer gradient factors are all less than 1 (e.g., sigmoid's derivative, bounded by `0.25`), their product across many layers shrinks toward zero — vanishing gradients. The mirror-image failure occurs when per-layer factors are consistently *greater* than 1 (e.g., weight matrices with large eigenvalues, or poorly-initialized weights): the product across layers grows, potentially without bound.

**Step 1: illustrate the growth.** Suppose 5 layers each multiply the backward-flowing gradient signal by a factor of `2` (plausible if each layer's weight matrix has a dominant eigenvalue around `2`):


$$
2 \times  2 \times  2 \times  2 \times  2 = 2^5 = 32
$$


A gradient signal of magnitude `1` at the output balloons to `32` by the time it reaches the first layer. With 20 such layers instead of 5, the factor becomes $2²⁰ = 1,048,576$ — gradients this large produce enormous, destabilizing weight updates, frequently causing the loss to diverge to `NaN` within a few steps rather than merely training slowly (as vanishing gradients do).

**Step 2: gradient clipping — the fix.** Instead of controlling *why* gradients grow (a matter of initialization and architecture, covered further in Part 5), clip the gradient's magnitude directly, after it has been computed, before it is used to update weights. The most common form, **clip by norm**: compute the L2 norm of the entire gradient vector; if it exceeds a threshold $c$, rescale the whole vector down to have norm exactly $c$, preserving its *direction* but capping its *magnitude*.


$$
if ‖g‖ > c:  g \leftarrow  g \times  (c / ‖g‖)
$$


**Worked example.** A 3-parameter gradient vector $g = [3.0, -4.0, 12.0]$, clip threshold $c=5.0$.

**Step 3: compute the norm.** $‖g‖ = \\sqrt {3² + (-4} ² + 12²) = \\sqrt {9+16+144}  = \\sqrt {169}  = 13.0$.

**Step 4: since $13.0 > 5.0$, rescale.** Scale factor: $c/‖g‖ = 5.0/13.0 = 0.384615$.


$$
g_{clipped} = [3.0, -4.0, 12.0] \times  0.384615 = [1.153846, -1.538462, 4.615385]
$$


**Step 5: confirm the new norm.** $‖g_{clipped}‖ = \\sqrt {1.153846² + 1.538462² + 4.615385²}  = \\sqrt {1.331361+2.366864+21.301776}  \approx  \\sqrt {25} .0 = 5.0$ — exactly the threshold, as designed (verified by direct computation below).

**Step 6: read what happened.** Every component of $g$ was scaled down by the *same* factor (`0.384615`), so the direction of the update is unchanged — clipping does not distort *which way* the parameters move, only *how far* in one step, which is precisely why it is safe to apply without redesigning the optimizer: it is a cap on step size, not a change to the direction gradient descent already computed.

## Where This Is Used in Machine Learning

L2 regularization (as $weight_{decay}$ in an optimizer) and dropout are standard components of nearly every deep network trained in Parts 5 and 6, applied by default in most CNN and transformer architectures to control overfitting on the very large parameter counts those models carry. Batch normalization (or its variants — layer normalization, used pervasively in transformers, covered in Part 6) is close to universal in convolutional networks (Part 5) and is the direct engineering fix for the vanishing/exploding gradient problems Chapter 3 and this chapter both illustrate numerically, letting networks train at far greater depth than was practical before its introduction in 2015. Gradient clipping is a near-mandatory component of recurrent network and transformer training (Parts 5 and 6), where gradients accumulated across many time steps or many layers are especially prone to exploding — `torch.nn.utils.clip_grad_norm_`, demonstrated below, is called in nearly every production training loop for these architectures. Early stopping, requiring no architectural change at all, is standard practice in essentially every supervised training pipeline in [Practical ML Engineering](../07-practical-ml-engineering/), typically implemented by checkpointing the model with the best validation metric seen so far.

## Diagrams

```mermaid
flowchart LR
    subgraph L2["L2 penalty: (lambda/2) * w^2"]
        direction LR
        L2A["smooth bowl shape<br/>gradient = lambda*w<br/>scales with weight size"]
    end
    subgraph L1["L1 penalty: lambda * |w|"]
        direction LR
        L1A["V-shaped, sharp corner at 0<br/>gradient = lambda*sign(w)<br/>constant regardless of weight size"]
    end
    L2A -.->|"shrinks weights smoothly toward 0,<br/>rarely exactly 0"| Out1["dense weight vector"]
    L1A -.->|"constant pull can drive weights<br/>to exactly 0"| Out2["sparse weight vector"]
```

```mermaid
flowchart TB
    subgraph Before["Forward pass, dropout OFF"]
        direction LR
        N1["neuron1: 1.00"] --> O1["output: 0.64"]
        N2["neuron2: 0.00 (ReLU killed it)"] --> O1
        N3["neuron3: 0.20"] --> O1
        N4["neuron4: 0.95"] --> O1
    end
    subgraph After["Forward pass, dropout ON (p=0.5, mask=[1,0,1,0])"]
        direction LR
        M1["neuron1: 1.00 -> kept, x2 -> 2.00"] --> O2["output: 0.85"]
        M2["neuron2: 0.00 -> dropped -> 0.00"] --> O2
        M3["neuron3: 0.20 -> kept, x2 -> 0.40"] --> O2
        M4["neuron4: 0.95 -> DROPPED -> 0.00"] --> O2
    end
```

```mermaid
flowchart LR
    X["batch x = [2, 4, 4, 6]"] --> MU["mean = 4.0<br/>var = 2.0"]
    MU --> NORM["normalize:<br/>x_hat = (x-mean)/sqrt(var+eps)<br/>= [-1.414, 0, 0, 1.414]"]
    NORM --> SCALE["scale & shift:<br/>y = gamma*x_hat + beta<br/>gamma=1.5, beta=0.5<br/>y = [-1.621, 0.5, 0.5, 2.621]"]
```

## From-Scratch Implementation

L2 regularization applied to a weight update, and dropout applied as an explicit mask, both on the small worked network above.

```python
import numpy as np


def l2_update(w, grad_loss, lam, lr):
    grad_penalty = lam * w
    total_grad = grad_loss + grad_penalty
    return w - lr * total_grad, grad_penalty, total_grad


def l1_update(w, grad_loss, lam, lr):
    grad_penalty = lam * np.sign(w)
    total_grad = grad_loss + grad_penalty
    return w - lr * total_grad, grad_penalty, total_grad


print("=== L2 vs L1 regularized update ===")
w_new_l2, pen_l2, tot_l2 = l2_update(2.0, 0.5, lam=0.1, lr=0.1)
w_new_l1, pen_l1, tot_l1 = l1_update(2.0, 0.5, lam=0.1, lr=0.1)
print(f"L2: penalty_grad={pen_l2}, total_grad={tot_l2}, w_new={w_new_l2}")
print(f"L1: penalty_grad={pen_l1}, total_grad={tot_l1}, w_new={w_new_l1}")

# --- dropout on the small worked network ---
print("\n=== Dropout on a 3-4-1 network's forward pass ===")
x = np.array([1.0, 0.5, -1.0])
W1 = np.array([
    [0.2, 0.4, -0.5],
    [-0.3, 0.1, 0.8],
    [0.6, -0.2, 0.3],
    [0.1, 0.5, -0.4],
])
b1 = np.array([0.1, -0.1, 0.0, 0.2])
W2 = np.array([0.3, -0.6, 0.5, 0.2])
b2 = 0.05


def relu(z):
    return np.maximum(0, z)


z1 = W1 @ x + b1
h = relu(z1)
print("hidden pre-activations z1:", z1)
print("hidden activations h (post-ReLU):", h)

mask = np.array([1, 0, 1, 0])  # neurons 2 and 4 dropped this forward pass
p_drop = 0.5
h_dropped = h * mask / (1 - p_drop)
print("dropout mask:", mask)
print("h after masking + inverted-dropout scale:", h_dropped)

out_no_dropout = W2 @ h + b2
out_dropout = W2 @ h_dropped + b2
print("output without dropout:", out_no_dropout)
print("output with dropout:", out_dropout)

# --- batch normalization ---
print("\n=== Batch normalization on a batch of 4 activations ===")
batch = np.array([2.0, 4.0, 4.0, 6.0])
mu = np.mean(batch)
var = np.var(batch)
eps = 1e-5
x_hat = (batch - mu) / np.sqrt(var + eps)
gamma, beta = 1.5, 0.5
y = gamma * x_hat + beta
print(f"mean={mu}, var={var}")
print("x_hat:", x_hat)
print("y (scaled and shifted):", y)

# --- gradient clipping ---
print("\n=== Gradient clipping by norm ===")
g = np.array([3.0, -4.0, 12.0])
norm = np.linalg.norm(g)
c = 5.0
g_clipped = g * (c / norm) if norm > c else g
print(f"original grad={g}, norm={norm}")
print(f"clipped grad={g_clipped}, new norm={np.linalg.norm(g_clipped)}")

# --- exploding gradient illustration ---
factors = np.array([2.0] * 5)
print("\nproduct of 5 per-layer factors of 2.0:", np.prod(factors))
```

Output:


$$
=== L2 vs L1 regularized update ===
L2: penalty_{grad}=0.2, total_{grad}=0.7, w_{new}=1.93
L1: penalty_{grad}=0.1, total_{grad}=0.6, w_{new}=1.94

=== Dropout on a 3-4-1 network's forward pass ===
hidden pre-activations z1: [ 1.   -1.15  0.2   0.95]
hidden activations h (post-ReLU): [1.   0.   0.2  0.95]
dropout mask: [1 0 1 0]
h after masking + inverted-dropout scale: [2.  0.  0.4 0. ]
output without dropout: 0.6400000000000001
output with dropout: 0.8500000000000001

=== Batch normalization on a batch of 4 activations ===
mean=4.0, var=2.0
x_{hat}: [-1.41421003  0.          0.          1.41421003]
\mathbf{y} (scaled and shifted): [-1.62131504  0.5         0.5         2.62131504]

=== Gradient clipping by norm ===
original grad=[ 3. -4. 12.], norm=13.0
clipped grad=[ 1.15384615 -1.53846154  4.61538462], new norm=5.000000000000001

product of 5 per-layer factors of 2.0: 32.0
$$


## Library Implementation

`torch.nn.Dropout`, `torch.nn.BatchNorm1d`, $weight_{decay}$ in `torch.optim.SGD`, and `torch.nn.utils.clip_grad_norm_`, each compared to the NumPy computations above.

```python
import torch
import torch.nn as nn

# --- BatchNorm1d, matching the hand computation exactly ---
x = torch.tensor([[2.0], [4.0], [4.0], [6.0]])
bn = nn.BatchNorm1d(1, eps=1e-5, affine=True)
with torch.no_grad():
    bn.weight.fill_(1.5)
    bn.bias.fill_(0.5)
bn.train()
y = bn(x)
print("BatchNorm1d output:", y.flatten().tolist())

# --- Dropout: demonstrates the scale-by-1/(1-p) mechanism ---
torch.manual_seed(1)
h = torch.tensor([1.0, 0.0, 0.2, 0.95])
drop = nn.Dropout(p=0.5)
drop.train()
print("\nDropout(p=0.5), train mode:", drop(h).tolist())
drop.eval()
print("Dropout(p=0.5), eval mode (no-op):", drop(h).tolist())

# --- weight_decay in SGD reproduces the manual L2 update ---
w = torch.tensor([2.0], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.1, weight_decay=0.1)
opt.zero_grad()
loss = 0.5 * w  # constructed so d(loss)/dw = 0.5, matching the hand example
loss.backward()
opt.step()
print("\nSGD w/ weight_decay=0.1, one step from w=2.0, base grad=0.5:", w.item())

# --- gradient clipping ---
p = torch.nn.Parameter(torch.zeros(3))
p.grad = torch.tensor([3.0, -4.0, 12.0])
original_norm = torch.nn.utils.clip_grad_norm_([p], max_norm=5.0)
print("\noriginal grad norm:", original_norm.item())
print("clipped grad:", p.grad.tolist())
```

Output:


$$
BatchNorm1d output: [-1.6213150024414062, 0.5, 0.5, 2.6213150024414062]

Dropout(p=0.5), train mode: [2.0, 0.0, 0.4000000059604645, 1.899999976158142]
Dropout(p=0.5), eval mode (no-op): [1.0, 0.0, 0.20000000298023224, 0.949999988079071]

SGD \mathbf{w}/ weight_{decay}=0.1, one step from \mathbf{w}=2.0, base grad=0.5: 1.9299999475479126
$$



$$
original grad norm: 13.0
clipped grad: [1.153846025466919, -1.538461446762085, 4.615384101867676]
$$


`BatchNorm1d`'s output matches the hand computation to float32 precision. $SGD(weight_{decay}=0.1)$ reproduces `1.93` exactly (up to float32 rounding), confirming weight decay is implemented as the same $\mathbf{w}(1-\alpha \lambda ) - \alpha \cdot \partial \mathbf{L}/\partial \mathbf{w}$ derived above. $clip_{grad}_norm_$ reproduces the hand-clipped gradient exactly. The `Dropout` module's train-mode output happened to zero index 1 (already zero from the input) rather than the exact `[1,0,1,0]` mask used in the hand example — dropout's mask is randomly drawn each call, and this run illustrates the same $1/(1-p)$ scaling mechanism (surviving entries `2.0`, `0.4`, `1.9` are each the input doubled) rather than reproducing the specific mask chosen for the worked example above.

## Exercises

1. **L2 update by hand.** $\mathbf{w} = -1.5$, unregularized loss gradient $\partial \mathbf{L}/\partial \mathbf{w} = -0.3$, $\lambda =0.2$, $\alpha =0.05$. Compute the L2-regularized weight update.
   **Answer:** Penalty gradient: $\lambda \mathbf{w} = 0.2\times (-1.5) = -0.3$. Total gradient: $-0.3 + (-0.3) = -0.6$. Update: $\mathbf{w} ← -1.5 - 0.05\times (-0.6) = -1.5+0.03 = -1.47$.

2. **L1 vs. L2 reasoning.** A weight vector has one large weight ($\mathbf{w}=5.0$) and one small weight ($\mathbf{w}=0.01$), both under the same L1 penalty with $\lambda =0.1$. Compute the L1 penalty gradient for each, and explain why L1's effect on the small weight is proportionally much larger than L2's would be.
   **Answer:** L1 penalty gradient is $\lambda \cdot sign(\mathbf{w}) = 0.1$ for *both* weights, regardless of magnitude — the small weight (`0.01`) receives the exact same absolute pull as the large weight (`5.0`), which is enormous relative to its own size and can push it to exactly zero within a step or two. L2's penalty gradient, $\lambda \mathbf{w}$, would instead be $0.1\times 5.0=0.5$ for the large weight and $0.1\times 0.01=0.001$ for the small one — proportional to each weight's own size, so it barely touches the already-small weight. This asymmetry between "flat" (L1) and "proportional" (L2) pull is exactly why L1 tends to produce sparse weights and L2 does not.

3. **Dropout reasoning.** Using the worked network above ($h = [1.00, 0.00, 0.20, 0.95]$ before dropout), suppose instead the dropout mask is `[0, 1, 1, 1]` (neuron 1 dropped instead of 2 and 4), with $p=0.5$. Compute $h_{dropped}$ and the resulting output using the same $W₂ = [0.3,-0.6,0.5,0.2]$, $b₂=0.05$.
   **Answer:** $h_{dropped} = [1.00,0.00,0.20,0.95] ⊙ [0,1,1,1] \times  2.0 = [0,0.00,0.40,1.90]$. Output: $0.3\times 0 + (-0.6)\times 0 + 0.5\times 0.40 + 0.2\times 1.90 + 0.05 = 0 + 0 + 0.20 + 0.38 + 0.05 = 0.63$.

4. **Coding exercise: gradient clipping.** Given the gradient vector $g = [6.0, 8.0]$ and clip threshold $c=3.0$, write 4 lines of NumPy to compute the clipped gradient and verify its new norm equals $c$.
   **Answer:**
   ```python
   import numpy as np
   g = np.array([6.0, 8.0])
   norm = np.linalg.norm(g)          # 10.0
   g_clipped = g * (3.0 / norm) if norm > 3.0 else g   # [1.8, 2.4]
   print(np.linalg.norm(g_clipped))  # 3.0 (verified)
   ```
   $norm = \\sqrt {36+64}  = \\sqrt {100}  = 10.0$, so scale factor $3.0/10.0=0.3$, giving $g_{clipped}=[1.8, 2.4]$, and $‖g_{clipped}‖ = \\sqrt {1.8²+2.4²}  = \\sqrt {3.24+5.76}  = \\sqrt {9} .0 = 3.0$, exactly the threshold.

## Key Takeaways

- **L2 regularization** adds $\lambda \mathbf{w}$ to every weight's gradient, equivalent to multiplicatively shrinking each weight by $(1-\alpha \lambda )$ every step (**weight decay**) — verified: $\mathbf{w}=2.0$, $\partial \mathbf{L}/\partial \mathbf{w}=0.5$, $\lambda =0.1$, $\alpha =0.1$ gives $w_{new}=1.93$ versus `1.95` unregularized.
- **L1 regularization** adds a constant-magnitude $\lambda \cdot sign(\mathbf{w})$ regardless of weight size, which is why it tends to push small weights to exactly zero (sparsity), unlike L2's proportional pull.
- **Dropout** zeros each neuron independently with probability $p$ during training and rescales survivors by $1/(1-p)$; verified on a 4-neuron hidden layer, dropping 2 of 4 neurons changed the network's output from `0.64` to `0.85` for the same weights and input.
- **Batch normalization** rescales a batch of activations to exactly zero mean and unit variance, then applies learned $\gamma ,\beta $; verified on $\mathbf{x}=[2,4,4,6]$ → $x_{hat}=[-1.414,0,0,1.414]$ → $\mathbf{y}=[-1.621,0.5,0.5,2.621]$ with $\gamma =1.5,\beta =0.5$.
- **Early stopping** halts training at the epoch of best validation performance, requiring no change to the loss or architecture — a free complement to the other four techniques.
- **Exploding gradients** arise from repeated multiplication by per-layer factors greater than 1 (5 layers × factor 2 = `32`×growth); **gradient clipping** caps the gradient's L2 norm at a threshold $c$ while preserving its direction, verified: $[3,-4,12]$ (norm `13.0`) clips to $[1.154,-1.538,4.615]$ (norm exactly `5.0`).

## Further Reading

- **Ioffe and Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift" (ICML 2015)** — the original batch normalization paper.
- **Srivastava, Hinton, Krizhevsky, Sutskever, and Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting" (JMLR 2014)** — the original dropout paper.
- **Pascanu, Mikolov, and Bengio, "On the Difficulty of Training Recurrent Neural Networks" (ICML 2013)** — analyzes exploding gradients and introduces gradient clipping as the standard mitigation, in the context of recurrent networks covered further in Part 5.
- **Tikhonov, "On the Stability of Inverse Problems" (Doklady Akademii Nauk SSSR, 1943)** — the mathematical origin of what became ridge (L2) regularization, cited here for historical grounding only, no proof needed.
- **The [Bias-Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md) chapter of this book** — the overfitting concept that every technique in this chapter addresses from a different angle.
