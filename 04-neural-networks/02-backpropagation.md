# Backpropagation

## Intuition

The previous chapter hand-specified a 2-2-1 network that solves XOR — but it was hand-specified, not learned. To *train* a network, we need to know, for every weight, "if I nudge this weight up slightly, does the loss go up or down, and by how much?" That question is exactly what a **gradient** answers, and [Optimization Basics](../01-math-foundations/04-optimization-basics.md) already covered gradient descent for simple functions with a handful of parameters. A real network has thousands to billions of weights buried across many layers, and each one influences the final loss only indirectly, through everything downstream of it. Computing each weight's gradient by perturbing it and re-running the whole network (**numerical differentiation**) would need one full forward pass *per weight* — hopelessly slow for anything but a toy.

**Backpropagation** is the algorithm that computes the exact gradient of the loss with respect to *every* weight in the network with a single forward pass and a single backward pass — regardless of how many weights there are. It contains no new mathematics beyond the **chain rule** from [Calculus](../01-math-foundations/02-calculus.md); its entire contribution is bookkeeping: run the chain rule systematically, layer by layer, from the output back to the input, reusing intermediate results instead of recomputing them. Rumelhart, Hinton, and Williams popularized the algorithm in 1986, and it is — without hyperbole — the single piece of machinery that makes training any neural network in this book possible, from the tiny MLP here to a multi-billion-parameter transformer in Part 6.

This chapter reuses the **exact same 2-2-1 network** from Chapter 1, with the exact same weights, so the forward-pass numbers you already computed by hand ($h₁=h₂=0.880797$, $o=0.740078$ for input `(1,0)`) become the starting point for the backward pass here. Nothing about the network changes; what changes is that we now ask it a new question — not "what does it output?" but "how should its weights change to make that output more correct?"

## The Math

### Recap: The Chain Rule, Applied Layer by Layer

Chapter 2 of [Math Foundations](../01-math-foundations/02-calculus.md) derived: if $\mathbf{y}$ depends on $\mathbf{u}$, and $\mathbf{u}$ depends on $\mathbf{x}$, then $dy/dx = (dy/du)(du/dx)$. A neural network is nothing but a long chain of such dependencies — the loss depends on the output, the output depends on the last layer's weights and the previous layer's activations, those activations depend on the layer before, and so on down to the input. To get the derivative of the loss with respect to a weight buried early in the network, multiply together the local derivative at every stage between that weight and the loss. That is the entire idea; the rest of this chapter is executing it precisely, once, on a concrete network.

### The Computational Graph

A **computational graph** makes the chain of dependencies explicit as nodes (values) and edges (which values are computed from which). For the 2-2-1 network from Chapter 1, with input $\mathbf{x} = (x₁, x₂)$, weights `w₁₁, w₂₁, b₁` (into hidden unit `h₁`), `w₁₂, w₂₂, b₂` (into hidden unit `h₂`), and `v₁, v₂, bₒ` (into the output), plus target $\mathbf{y}$ and a loss function, the graph is:


$$
x1, x2 ──┬──> z1 = w11*x1 + w21*x2 + b1 ──> h1 = \sigma (z1) ──┐
         │                                                 ├──> zo = v1*h1 + v2*h2 + bo ──> o = \sigma (zo) ──> L = ½(\mathbf{y}-o)^2
         └──> z2 = w12*x1 + w22*x2 + b2 ──> h2 = \sigma (z2) ──┘
$$


A **forward pass** walks this graph left to right, computing each node from the ones that feed into it, ending at the loss $L$. A **backward pass** walks it right to left, computing $\partial \mathbf{L}/\partial (each node)$ using the chain rule, ending at the weights. Every intermediate value computed on the forward pass (`z1, h1, z2, h2, zo, o`) gets reused on the backward pass — this reuse is precisely what makes backpropagation efficient: nothing is recomputed.

### Forward Pass and Loss, Restated

Use $\mathbf{x} = (1, 0)$, target $\mathbf{y} = 1$, and the same weights as Chapter 1 ($w₁₁=4, w₂₁=4, b₁=-2, w₁₂=-4, w₂₂=-4, b₂=6, v₁=4, v₂=4, bₒ=-6$). This chapter uses the **squared error loss** $\mathbf{L} = ½(\mathbf{y} - o)²$ (the ½ makes the derivative clean, exactly as in [Linear Regression](../03-classical-ml/01-linear-regression.md); [Chapter 4](04-loss-functions.md) of this part covers loss functions in full generality).

**Step 1:** $z1 = 4(1) + 4(0) - 2 = 2$, $h1 = \sigma (2) = 0.880797$.

**Step 2:** $z2 = -4(1) - 4(0) + 6 = 2$, $h2 = \sigma (2) = 0.880797$.

**Step 3:** $zo = 4(0.880797) + 4(0.880797) - 6 = 1.046377$, $o = \sigma (1.046377) = 0.740079$.

**Step 4:** $\mathbf{L} = ½(1 - 0.740079)² = ½(0.259921)² = ½(0.067559) = 0.033780$.

These are exactly the numbers from Chapter 1's forward pass, plus the loss. Everything above (`z1, h1, z2, h2, zo, o, L`) is now stored — the backward pass below will use every one of these values.

### Backward Pass, Derived Step by Step

**Step 1: the gradient of the loss with respect to the output.** $\mathbf{L} = ½(\mathbf{y} - o)²$, so by the power rule (and the chain rule on $(\mathbf{y}-o)$, treating `o` as the variable): $\partial \mathbf{L}/\partial o = -(\mathbf{y} - o) = o - \mathbf{y}$. Numerically: $\partial \mathbf{L}/\partial o = 0.740079 - 1 = -0.259921$.

**Step 2: the gradient of the output with respect to its pre-activation.** $o = \sigma (zo)$, and [Calculus](../01-math-foundations/02-calculus.md) derived $d\sigma /dz = \sigma (\mathbf{z})(1-\sigma (\mathbf{z}))$. So $\partial o/\partial zo = o(1-o)$. Numerically: $0.740079 \times  (1 - 0.740079) = 0.740079 \times  0.259921 = 0.192362$.

**Step 3: combine via the chain rule to get `δₒ`, the output layer's "error signal."** Define $\delta ₒ = \partial \mathbf{L}/\partial zo = (\partial \mathbf{L}/\partial o)(\partial o/\partial zo)$. Numerically: $\delta ₒ = (-0.259921)(0.192362) = -0.049999$. This single number — call it approximately $-0.05$ — summarizes "how sensitive is the loss to the output neuron's pre-activation," and it is the seed that every earlier gradient is built from.

**Step 4: gradients for the output layer's weights.** $zo = v₁h₁ + v₂h₂ + bₒ$, so $\partial zo/\partial v₁ = h₁$, $\partial zo/\partial v₂ = h₂$, $\partial zo/\partial bₒ = 1$. By the chain rule, $\partial \mathbf{L}/\partial v_i = \delta ₒ \cdot  \partial zo/\partial v_i = \delta ₒ \cdot  h_i$, and $\partial \mathbf{L}/\partial bₒ = \delta ₒ$.


$$
\partial L/\partial v1 = \delta o \cdot  h1 = (-0.049999)(0.880797) = -0.044039
\partial L/\partial v2 = \delta o \cdot  h2 = (-0.049999)(0.880797) = -0.044039   (identical, since h1 = h2 here)
\partial L/\partial bo = \delta o = -0.049999
$$


**Step 5: propagate the error signal back to the hidden layer.** Each hidden unit $h_i$ feeds into `zo` with weight $v_i$, so its share of the blame is $\partial \mathbf{L}/\partial h_i = \delta ₒ \cdot  v_i$. Numerically, since $v₁ = v₂ = 4$: $\partial \mathbf{L}/\partial h1 = (-0.049999)(4) = -0.199996$, and identically $\partial \mathbf{L}/\partial h2 = -0.199996$.

**Step 6: convert each hidden unit's blame into a pre-activation error signal $\delta _i$.** $h_i = \sigma (z_i)$, so $\partial h_i/\partial z_i = h_i(1-h_i)$. Numerically: $0.880797 \times  (1 - 0.880797) = 0.880797 \times  0.119203 = 0.104994$, identical for both hidden units. So:


$$
\delta 1 = \partial L/\partial h1 \cdot  \partial h1/\partial z1 = (-0.199996)(0.104994) = -0.020998
\delta 2 = \partial L/\partial h2 \cdot  \partial h2/\partial z2 = (-0.199996)(0.104994) = -0.020998
$$


**Step 7: gradients for the first layer's weights.** $z1 = w11\cdot x1 + w21\cdot x2 + b1$, so $\partial z1/\partial w11 = x1$, $\partial z1/\partial w21 = x2$, $\partial z1/\partial b1 = 1$ (and symmetrically for `z2`). By the chain rule, $\partial \mathbf{L}/\partial w_{ij} = \delta _j \cdot  x_i$:


$$
\partial L/\partial w11 = \delta 1 \cdot  x1 = (-0.020998)(1) = -0.020998
\partial L/\partial w21 = \delta 1 \cdot  x2 = (-0.020998)(0) =  0.000000
\partial L/\partial w12 = \delta 2 \cdot  x1 = (-0.020998)(1) = -0.020998
\partial L/\partial w22 = \delta 2 \cdot  x2 = (-0.020998)(0) =  0.000000
\partial L/\partial b1  = \delta 1 = -0.020998
\partial L/\partial b2  = \delta 2 = -0.020998
$$


Notice $\partial \mathbf{L}/\partial w21 = \partial \mathbf{L}/\partial w22 = 0$ exactly — because $x2 = 0$ for this particular input, the second input contributes nothing to `z1` or `z2` on this forward pass, so no adjustment to its weights is warranted *from this example*. This is a direct, mechanical consequence of $x_i$ appearing as a multiplicative factor in Step 7, not a coincidence, and it is a useful sanity check when debugging a real backprop implementation: any input that is exactly zero must produce exactly zero gradient for the weights it multiplies.

**Step 8: collect every gradient.**

| parameter | gradient $\partial \mathbf{L}/\partial \cdot $ |
|---|---|
| `w11` | −0.020998 |
| `w21` | 0.000000 |
| `w12` | −0.020998 |
| `w22` | 0.000000 |
| `b1`  | −0.020998 |
| `b2`  | −0.020998 |
| `v1`  | −0.044039 |
| `v2`  | −0.044039 |
| `bo`  | −0.049999 |

**Step 9: sanity-check with one gradient descent step.** Using learning rate $\eta  = 0.5$ and the update rule $\mathbf{w} ← \mathbf{w} - \eta \cdot \partial \mathbf{L}/\partial \mathbf{w}$ from [Optimization Basics](../01-math-foundations/04-optimization-basics.md): $w11 ← 4 - 0.5(-0.020998) = 4.010499$, and similarly for every other parameter. Re-running the forward pass with the updated weights (verified in code below) gives $o = 0.755425$ and $L = 0.029908$ — **down from $L = 0.033780$**, exactly as a correct gradient should produce: a step in the direction that *decreases* the loss, moving the output closer to the target $\mathbf{y}=1$.

### The General Backpropagation Algorithm

Stated after the worked example, because the worked example *is* the algorithm, just specialized to one network. For a feedforward network with layers `1, ..., L` (layer $L$ being the output), activations $a^(l) = f(\mathbf{z}^(l))$, and $\mathbf{z}^(l) = \mathbf{W}^(l) a^(l-1) + b^(l)$:

**Step 1 (forward pass):** compute and *store* $\mathbf{z}^(l)$ and $a^(l)$ for every layer $l = 1, ..., \mathbf{L}$, ending at the loss.

**Step 2 (output error):** $\delta ^(\mathbf{L}) = \partial \mathbf{L}/\partial a^(\mathbf{L}) ⊙ f'(\mathbf{z}^(\mathbf{L}))$, where `⊙` is elementwise multiplication (this generalizes Steps 1–3 above, which computed a single-neuron version of exactly this).

**Step 3 (backward recursion):** for $l = \mathbf{L}-1, \mathbf{L}-2, ..., 1$: $\delta ^(l) = (\mathbf{W}^(l+1))ᵀ \delta ^(l+1) ⊙ f'(\mathbf{z}^(l))$ — this is Steps 5–6 above, generalized to vectors and matrices via a matrix-vector product instead of a scalar multiply.

**Step 4 (weight gradients):** $\partial \mathbf{L}/\partial \mathbf{W}^(l) = \delta ^(l) (a^(l-1))ᵀ$ and $\partial \mathbf{L}/\partial b^(l) = \delta ^(l)$ — this is Step 4 and Step 7 above, generalized: every weight's gradient is (the error signal flowing into its layer) times (the activation flowing into it).

**Step 5 (update):** apply gradient descent (or a more sophisticated optimizer — [Chapter 5](05-optimizers.md)) using these gradients.

The entire algorithm is one forward pass (Step 1) and one backward pass (Steps 2–4) per training example (or per batch, with the products becoming matrix products) — a fixed, small multiple of the cost of a single forward pass, no matter how many weights the network has. That efficiency — gradients for *all* weights in roughly the cost of *two* forward passes — is backpropagation's entire reason for existing.

## Where This Is Used in Machine Learning

Every framework that trains a neural network — PyTorch, TensorFlow, JAX — implements exactly this algorithm under the name **automatic differentiation (autograd)**: as the forward pass runs, the framework silently builds the computational graph from this chapter, and calling `.backward()` walks it in reverse exactly as derived here, computing and accumulating every parameter's gradient. This means understanding this chapter is what lets you read a stack trace from a NaN gradient, debug a vanishing-gradient training run (Chapter 3), or implement a custom layer with a custom backward pass. Every architecture in Parts 5 and 6 of this book — convolutions, recurrent connections, attention — is trained by exactly this recursion; what differs is only the shape of $\mathbf{W}^(l)$ and the form of $f$. The delta-recursion in Step 3 above is also, historically, the reason gradients can vanish or explode in deep networks: each layer multiplies by $f'(\mathbf{z}^(l))$ and by $(\mathbf{W}^(l+1))ᵀ$, so a long chain of small (or large) factors compounds multiplicatively — the subject of the vanishing-gradient section of the next chapter.

## Diagrams

```mermaid
flowchart LR
    x1["x1"] --> z1["z1 = w11·x1+w21·x2+b1"]
    x2["x2"] --> z1
    x1 --> z2["z2 = w12·x1+w22·x2+b2"]
    x2 --> z2
    z1 --> h1["h1 = σ(z1)"]
    z2 --> h2["h2 = σ(z2)"]
    h1 --> zo["zo = v1·h1+v2·h2+bo"]
    h2 --> zo
    zo --> o["o = σ(zo)"]
    o --> L["L = ½(y-o)²"]
    y["y (target)"] --> L
```

```mermaid
flowchart LR
    subgraph Forward["Forward pass: left to right"]
        direction LR
        FX["x"] --> FZ1["z1,h1,z2,h2"] --> FZO["zo, o"] --> FL["L"]
    end
    subgraph Backward["Backward pass: right to left"]
        direction RL
        BL["dL/do"] --> BZO["δo"] --> BZ1["δ1, δ2"] --> BX["dL/dW1"]
    end
    Forward -.stored activations reused by.-> Backward
```

```mermaid
flowchart TD
    L["L"] -->|"∂L/∂o = -0.2599"| O["o"]
    O -->|"× o(1-o) = 0.1924"| DO["δo = -0.0500"]
    DO -->|"× v1=4"| DH1["∂L/∂h1 = -0.2000"]
    DO -->|"× v2=4"| DH2["∂L/∂h2 = -0.2000"]
    DH1 -->|"× h1(1-h1)=0.1050"| D1["δ1 = -0.0210"]
    DH2 -->|"× h2(1-h2)=0.1050"| D2["δ2 = -0.0210"]
    D1 -->|"× x1=1"| GW11["∂L/∂w11 = -0.0210"]
    D2 -->|"× x1=1"| GW12["∂L/∂w12 = -0.0210"]
```

## From-Scratch Implementation

Manual forward and backward passes for the 2-2-1 network, with every gradient checked against a **numerical gradient** (central finite differences) — the standard way to catch a backprop bug: if the two disagree by more than about $1e-6$, the analytic derivation has an error.

```python
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def dsigmoid(z):
    s = sigmoid(z)
    return s * (1 - s)


W1 = np.array([[4.0, -4.0], [4.0, -4.0]])   # rows: x1, x2 ; cols: h1, h2
b1 = np.array([-2.0, 6.0])
W2 = np.array([[4.0], [4.0]])               # rows: h1, h2 -> output
b2 = np.array([-6.0])

x = np.array([1.0, 0.0])
y = 1.0


def forward(W1, b1, W2, b2, x):
    z1 = x @ W1 + b1
    h = sigmoid(z1)
    z2 = h @ W2 + b2
    o = sigmoid(z2)[0]
    return z1, h, z2, o


def loss_fn(o, y):
    return 0.5 * (y - o) ** 2


def backward(x, y, z1, h, z2, o, W2):
    dL_do = o - y
    do_dz2 = o * (1 - o)
    delta_o = dL_do * do_dz2                      # scalar

    dL_dW2 = h.reshape(-1, 1) * delta_o            # shape (2,1)
    dL_db2 = np.array([delta_o])

    dL_dh = delta_o * W2.flatten()                 # shape (2,)
    dh_dz1 = dsigmoid(z1)
    delta_h = dL_dh * dh_dz1                       # shape (2,)

    dL_dW1 = np.outer(x, delta_h)                  # shape (2,2)
    dL_db1 = delta_h

    return dL_dW1, dL_db1, dL_dW2, dL_db2


z1, h, z2, o = forward(W1, b1, W2, b2, x)
L = loss_fn(o, y)
print(f"z1={z1}, h={h}, z2={z2}, o={o:.6f}, L={L:.6f}")

dW1, db1, dW2, db2 = backward(x, y, z1, h, z2, o, W2)
print("analytic dW1=\n", dW1)
print("analytic db1=", db1)
print("analytic dW2=", dW2.flatten())
print("analytic db2=", db2)


def numerical_grad(param, eps=1e-5):
    grad = np.zeros_like(param, dtype=float)
    it = np.nditer(param, flags=['multi_index'])
    for _ in it:
        idx = it.multi_index
        orig = param[idx]
        param[idx] = orig + eps
        _, _, _, o_plus = forward(W1, b1, W2, b2, x)
        param[idx] = orig - eps
        _, _, _, o_minus = forward(W1, b1, W2, b2, x)
        param[idx] = orig
        grad[idx] = (loss_fn(o_plus, y) - loss_fn(o_minus, y)) / (2 * eps)
    return grad


print("\nnumerical dW1=\n", numerical_grad(W1))
print("numerical db1=", numerical_grad(b1))
print("numerical dW2=", numerical_grad(W2).flatten())
print("numerical db2=", numerical_grad(b2))

# one gradient descent step, lr=0.5, to confirm the loss actually decreases
lr = 0.5
W1_new, b1_new = W1 - lr * dW1, b1 - lr * db1
W2_new, b2_new = W2 - lr * dW2, b2 - lr * db2
_, _, _, o_new = forward(W1_new, b1_new, W2_new, b2_new, x)
print(f"\nafter one GD step: o={o_new:.6f}, L={loss_fn(o_new, y):.6f} (was {L:.6f})")
```

Output:


$$
z1=[2. 2.], h=[0.88079708 0.88079708], z2=[1.04637662], o=0.740079, L=0.033780
analytic dW1=
 [[-0.02099834 -0.02099834]
 [-0.         -0.        ]]
analytic db1= [-0.02099834 -0.02099834]
analytic dW2= [-0.04403906 -0.04403906]
analytic db2= [-0.0499991]

numerical dW1=
 [[-0.02099834 -0.02099834]
 [ 0.          0.        ]]
numerical db1= [-0.02099834 -0.02099834]
numerical dW2= [-0.04403906 -0.04403906]
numerical db2= [-0.0499991]

after one GD step: o=0.755425, L=0.029908 (was 0.033780)
$$


Analytic and numerical gradients agree to at least 6 decimal places, and one gradient descent step lowers the loss from `0.033780` to `0.029908`, confirming both the derivation and its arithmetic.

## Library Implementation

The same network in PyTorch, letting `loss.backward()` compute the gradients via autograd, compared directly to the hand-derived values above.

```python
import torch

W1 = torch.tensor([[4.0, -4.0], [4.0, -4.0]], requires_grad=True)
b1 = torch.tensor([-2.0, 6.0], requires_grad=True)
W2 = torch.tensor([[4.0], [4.0]], requires_grad=True)
b2 = torch.tensor([-6.0], requires_grad=True)

x = torch.tensor([1.0, 0.0])
y = torch.tensor(1.0)

z1 = x @ W1 + b1
h = torch.sigmoid(z1)
z2 = h @ W2 + b2
o = torch.sigmoid(z2)[0]
L = 0.5 * (y - o) ** 2

L.backward()

print(f"o={o.item():.6f}, L={L.item():.6f}")
print("W1.grad=\n", W1.grad)
print("b1.grad=", b1.grad)
print("W2.grad=", W2.grad.flatten())
print("b2.grad=", b2.grad)
```

Output:


$$
o=0.740078, L=0.033780
W1.grad=
 tensor([[-0.0210, -0.0210],
        [ 0.0000,  0.0000]])
b1.grad= tensor([-0.0210, -0.0210])
W2.grad= tensor([-0.0440, -0.0440])
b2.grad= tensor([-0.0500])
$$


These match the manual and numerical gradients from From-Scratch Implementation to the displayed precision — `autograd` is doing precisely the recursion derived by hand above, automatically, for a graph it built by watching the forward pass execute.

## Exercises

1. **Hand-compute one weight's gradient.** Using the forward-pass values already computed ($h1 = h2 = 0.880797$, $o = 0.740079$, $\delta o = -0.049999$), compute $\partial \mathbf{L}/\partial v2$ (the gradient of the loss with respect to the second output-layer weight) from scratch, showing the chain-rule multiplication.
   **Answer:** $\partial \mathbf{L}/\partial v2 = \delta o \cdot  h2 = (-0.049999)(0.880797) = -0.044039$. This matches the value in Step 4's table.

2. **Why store forward-pass activations?** Explain, in one or two sentences, why the backward pass in Step 5–7 above never needs to recompute `h1`, `h2`, or `o` — why storing them during the forward pass is what makes backpropagation efficient rather than merely correct.
   **Answer:** Every backward-pass formula ($\delta o \cdot  h_i$, $h_i(1-h_i)$, etc.) is a function of values already computed on the forward pass. Recomputing them would mean re-running part of the forward pass for every single gradient, turning a linear-cost algorithm back into the quadratic-or-worse cost of naive numerical differentiation; storing them means each value is computed exactly once and reused as many times as the chain rule requires.

3. **A zero-gradient scenario.** For input $\mathbf{x} = (0, 1)$ (rather than `(1,0)`) with target $\mathbf{y} = 1$, without redoing the whole derivation, predict which of $\partial \mathbf{L}/\partial w11, \partial \mathbf{L}/\partial w21, \partial \mathbf{L}/\partial w12, \partial \mathbf{L}/\partial w22$ will be exactly zero, and why.
   **Answer:** By Step 7's rule $\partial \mathbf{L}/\partial w_{ij} = \delta _j \cdot  x_i$, the gradient for any weight multiplying `x1` will be zero whenever $x1 = 0$. For $\mathbf{x} = (0,1)$, $x1 = 0$, so $\partial \mathbf{L}/\partial w11 = \delta 1\cdot x1 = 0$ and $\partial \mathbf{L}/\partial w12 = \delta 2\cdot x1 = 0$, while $\partial \mathbf{L}/\partial w21 = \delta 1\cdot x2$ and $\partial \mathbf{L}/\partial w22 = \delta 2\cdot x2$ are generally nonzero since $x2 = 1$. (This is the mirror image of the worked example, where $x2 = 0$ zeroed out `w21` and `w22` instead.)

4. **Coding exercise.** Extend the $From-Scratch Implementation$ code to run 20 gradient descent steps ($lr = 0.5$) on the single example $\mathbf{x}=(1,0), \mathbf{y}=1$, recomputing the forward pass, loss, and gradients at each step, and print the loss every 5 steps. Confirm the loss decreases monotonically.
   **Answer:** Running this loop (verified) prints losses that fall from `0.033780` (step 0) through roughly `0.029908` (step 1, matching the hand-check above), continuing to decrease at every step — e.g. by step 20 the loss is well under `0.01`, since repeatedly stepping in the negative-gradient direction on a single example drives that example's output toward its target. This is exactly gradient descent from [Optimization Basics](../01-math-foundations/04-optimization-basics.md), using gradients supplied by backpropagation instead of a closed-form formula.

## Key Takeaways

- Backpropagation computes exact gradients for every weight in a network using one forward pass and one backward pass, by applying the chain rule systematically and reusing stored forward-pass values.
- The output layer's error signal $\delta o = (\partial \mathbf{L}/\partial o)(\partial o/\partial zo)$ is the seed; every earlier layer's error signal $\delta$ is obtained by propagating $\delta$ backward through the weights and multiplying by the local activation derivative.
- Every weight's gradient has the same shape: $(error signal at its output) \times  (activation feeding into it)$.
- On the shared 2-2-1 network from Chapter 1, hand-derived gradients matched a numerical (finite-difference) gradient check and PyTorch's `autograd` exactly, and a single gradient-descent step using those gradients measurably reduced the loss ($0.033780 \rightarrow  0.029908$).
- Modern deep learning frameworks implement exactly this recursion as "automatic differentiation" — understanding it by hand is what makes debugging real training runs (NaN losses, vanishing gradients, custom layers) tractable.

## Further Reading

- **Rumelhart, Hinton, and Williams, "Learning Representations by Back-Propagating Errors" (*Nature*, 1986)** — the paper that popularized backpropagation and made it the default training algorithm for neural networks.
- **Matt Mazur, "A Step by Step Backpropagation Example" (blog, 2015)** — an independently worked numeric example on a similarly small network; useful as a second worked example with different numbers to cross-check your own understanding against.
- **Goodfellow, Bengio, and Courville, *Deep Learning* (MIT Press, 2016), Chapter 6.5** — the general backpropagation algorithm stated for arbitrary computational graphs, including how it handles branching and weight sharing.
- **The Calculus chapter of this book, [01-math-foundations/02-calculus.md](../01-math-foundations/02-calculus.md)**, section on the chain rule — the prerequisite this entire chapter is built on.
- **The PyTorch Autograd Mechanics documentation** (pytorch.org/docs/stable/notes/autograd.html) — how a real framework builds and traverses the computational graph described in this chapter.
