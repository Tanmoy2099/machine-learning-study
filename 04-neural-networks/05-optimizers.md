# Optimizers

## Intuition

Every gradient descent update so far in this book — [Linear Regression](../03-classical-ml/01-linear-regression.md)'s weight update, [Logistic Regression](../03-classical-ml/02-logistic-regression.md)'s, the backpropagation-computed gradients of Chapter 2 — has used the same rule: compute the gradient, take a step proportional to it, repeat. This plain rule, often called **vanilla SGD** (stochastic gradient descent), has two well-known weaknesses that only become visible on the kind of bumpy, high-dimensional loss surfaces a real neural network produces. First, it has no memory: if the last ten steps all pointed roughly the same direction, plain SGD still recomputes each step from scratch as if it learned nothing from that pattern, so progress along a shallow, consistent slope is needlessly slow. Second, it uses one learning rate for every parameter, even though different weights in a deep network often need very different step sizes — a weight that is updated rarely (in a sparse embedding, say) needs bigger steps than one updated on every single example.

This chapter derives three fixes, each worked step by step on the same toy problem — minimizing `f(w) = w²`, whose gradient is `2w`, chosen precisely because it is simple enough to track every number by hand — so the effect of each idea is visible in the actual arithmetic, not just asserted. **Momentum** adds memory: it accumulates a running "velocity" from past gradients so consistent directions build up speed. **RMSProp** adds per-parameter adaptivity: it divides each parameter's step by a running estimate of that parameter's own gradient magnitude, so noisy or large-magnitude parameters get automatically dampened. **Adam** combines both ideas — momentum's velocity and RMSProp's adaptive scaling — into the optimizer that is, in 2026, still the default first choice for training most neural networks.

## The Math

All three methods are worked on the same running example: minimize `f(w) = w²` (gradient `∇f(w) = 2w`), starting from `w₀ = 5`, with learning rate `α = 0.1` unless stated otherwise. The true minimum is `w=0`, so every method's job is to walk `w` from `5` down toward `0`.

### Plain Gradient Descent, Recap

The update rule from [Optimization Basics](../01-math-foundations/04-optimization-basics.md): `w ← w − α·∇f(w)`. On this problem: `w ← w − α·2w = w(1 − 2α)`. With `α=0.1`: `w ← 0.8w`, so the trajectory is `5, 4, 3.2, 2.56, ...` — steady, geometric decay, but it never "speeds up" even along this perfectly smooth, single-direction slope, because it has no memory of previous steps. After 10 steps, plain GD reaches `w = 5×0.8¹⁰ ≈ 0.537`. Momentum and Adam, worked below, are not faster on *this* simple, well-conditioned toy problem — momentum's own trajectory overshoots past zero before settling, and Adam's normalized step size actually makes it converge more slowly here, only reaching `w≈4.01` after the same 10 steps. Their real advantage is robustness on the much bumpier, badly-conditioned, or sparse-gradient loss surfaces that plain GD struggles with, which a single smooth toy problem like `f(w)=w²` cannot demonstrate.

### Momentum

**Idea.** Keep a running "velocity" `v` that accumulates gradients, weighted so recent gradients count more but older ones don't vanish immediately; move by the velocity, not the raw gradient.

**Formula**, with momentum coefficient `β` (commonly `0.9`):

```
v ← β·v + ∇f(w)
w ← w − α·v
```

**Step 1: initialize.** `v₀ = 0`, `w₀ = 5`, `α = 0.1`, `β = 0.9`.

**Step 2: update 1.** Gradient: `∇f(5) = 2×5 = 10`. Velocity: `v = 0.9×0 + 10 = 10`. Weight: `w = 5 − 0.1×10 = 4.0`.

**Step 3: update 2.** Gradient: `∇f(4.0) = 8.0`. Velocity: `v = 0.9×10 + 8.0 = 17.0` — notice `v` is now *larger* than the current raw gradient (`8.0`), because it carries forward `90%` of the previous step's velocity. Weight: `w = 4.0 − 0.1×17.0 = 2.3`.

**Step 4: update 3.** Gradient: `∇f(2.3) = 4.6`. Velocity: `v = 0.9×17.0 + 4.6 = 19.9`. Weight: `w = 2.3 − 0.1×19.9 = 0.31`.

| step | gradient | velocity `v` | `w` before → after |
|---|---|---|---|
| 1 | 10.0 | 10.0 | 5.0 → 4.0 |
| 2 | 8.0 | 17.0 | 4.0 → 2.3 |
| 3 | 4.6 | 19.9 | 2.3 → 0.31 |

(All values verified by direct computation below.) **Step 5: read the pattern.** Compare `w`'s drop per step: `1.0`, then `1.7`, then `1.99` — each step moves *further* than the last, even though the gradient itself is shrinking (`10 → 8 → 4.6`), because the accumulated velocity keeps growing. This is the entire point of momentum: consistent downhill direction compounds into faster movement, the way a ball rolling downhill picks up speed rather than moving at a fixed rate set only by the local slope. Momentum is also why the trajectory can *overshoot* the minimum and oscillate past it before settling — visible in the 10-step trajectory in From-Scratch Implementation below, where `w` swings negative before damping back toward zero.

### RMSProp

**Idea.** Keep a running average `s` of squared gradients (an estimate of how large this parameter's gradients tend to be), and divide the step by `√s` — parameters with a history of large gradients get their steps shrunk; parameters with small, gentle gradients get relatively larger steps.

**Formula**, with decay `β₂` (commonly `0.9` or `0.999`) and a small `ε` (e.g., `10⁻⁸`) to prevent division by zero:

```
s ← β₂·s + (1−β₂)·(∇f(w))²
w ← w − α·∇f(w) / (√s + ε)
```

**Step 1: initialize.** `s₀=0`, `w₀=5`, `α=0.1`, `β₂=0.9`, `ε=10⁻⁸`.

**Step 2: update 1.** Gradient: `∇f(5)=10`. Squared-gradient average: `s = 0.9×0 + 0.1×10² = 10.0`. `√s = 3.162278`. Step: `0.1×10 / (3.162278+ε) = 0.316228`. Weight: `w = 5 − 0.316228 = 4.683772`.

**Step 3: update 2.** Gradient: `∇f(4.683772) = 9.367544`. `s = 0.9×10.0 + 0.1×9.367544² = 9.0 + 0.1×87.750890 = 17.775089`. `√s = 4.216051`. Step: `0.1×9.367544 / 4.216051 = 0.222188`. Weight: `w = 4.683772 − 0.222188 = 4.461585`.

**Step 4: update 3.** Gradient: `∇f(4.461585)=8.923169`. `s = 0.9×17.775089+0.1×8.923169² = 15.997580+0.1×79.62294=23.959874`. `√s=4.894882`. Step: `0.1×8.923169/4.894882=0.182296`. Weight: `w=4.461585−0.182296=4.279289`.

| step | gradient | `s` | `√s` | step size | `w` before → after |
|---|---|---|---|---|---|
| 1 | 10.0000 | 10.0000 | 3.1623 | 0.3162 | 5.0000 → 4.6838 |
| 2 | 9.3675 | 17.7751 | 4.2161 | 0.2222 | 4.6838 → 4.4616 |
| 3 | 8.9232 | 23.9599 | 4.8949 | 0.1823 | 4.4616 → 4.2793 |

(Verified by direct computation below.) **Step 5: read the pattern.** Compare RMSProp's progress to momentum's on the same problem: after 3 steps momentum reached `w=0.31`, but RMSProp only reached `w≈4.28`. RMSProp's per-parameter normalization is not about *speed* on a single well-behaved parameter like this one — its benefit shows up when different parameters have very different gradient scales, which a single-parameter toy problem cannot demonstrate. What is visible here is the mechanism itself: as `s` (accumulated squared gradient) grows, `√s` grows too, and the *effective* step size `α/√s` shrinks over the three updates — from `0.1/3.16=0.0316` effective multiplier down to `0.1/4.89=0.0204` — automatically decaying the step size as gradient history accumulates, without any manually-scheduled learning-rate decay.

### Adam

**Idea.** Combine momentum's first-moment estimate (running mean of gradients, direction memory) with RMSProp's second-moment estimate (running mean of squared gradients, per-parameter scale), and additionally correct both estimates for the fact that they start at zero and are therefore biased toward zero in the earliest steps.

**Formula**, with `β₁` (commonly `0.9`), `β₂` (commonly `0.999`), `ε=10⁻⁸`, and time step `t` starting at 1:

```
m ← β₁·m + (1−β₁)·∇f(w)              (first moment: momentum)
v ← β₂·v + (1−β₂)·(∇f(w))²           (second moment: RMSProp)
m̂ = m / (1 − β₁ᵗ)                     (bias-corrected first moment)
v̂ = v / (1 − β₂ᵗ)                     (bias-corrected second moment)
w ← w − α·m̂ / (√v̂ + ε)
```

**Why bias correction is needed.** `m` and `v` are both initialized to `0` and updated as exponential moving averages. At `t=1`, `m = (1−β₁)·g₁` — this is a *biased* (too-small) estimate of the true gradient magnitude, since a proper average of one sample should just be that sample, not `(1−β₁)` times it. Dividing by `(1−β₁ᵗ)` exactly corrects this at every step; as `t` grows, `(1−β₁ᵗ) → 1` and the correction fades away, as it should once the moving average has "warmed up."

**Step 1: initialize.** `w₀=5`, `m₀=0`, `v₀=0`, `α=0.1`, `β₁=0.9`, `β₂=0.999`, `ε=10⁻⁸`.

**Step 2: update 1 (`t=1`).**
- Gradient: `g = ∇f(5) = 10`.
- First moment: `m = 0.9×0 + 0.1×10 = 1.0`.
- Second moment: `v = 0.999×0 + 0.001×10² = 0.1`.
- Bias correction: `m̂ = 1.0 / (1−0.9¹) = 1.0/0.1 = 10.0`. `v̂ = 0.1 / (1−0.999¹) = 0.1/0.001 = 100.0`.
- Update: `w = 5 − 0.1×10.0/(√100.0+ε) = 5 − 0.1×10.0/10.0 = 5 − 0.1 = 4.9`.

**Step 3: update 2 (`t=2`).**
- Gradient: `g = ∇f(4.9) = 9.8`.
- First moment: `m = 0.9×1.0 + 0.1×9.8 = 1.88`.
- Second moment: `v = 0.999×0.1 + 0.001×9.8² = 0.0999+0.09604=0.195940`.
- Bias correction: `m̂ = 1.88/(1−0.9²) = 1.88/0.19 = 9.894737`. `v̂ = 0.195940/(1−0.999²) = 0.195940/0.001999 = 98.019010`.
- Update: `w = 4.9 − 0.1×9.894737/(√98.019010+ε) = 4.9 − 0.1×9.894737/9.900455 = 4.9 − 0.099942 = 4.800058`.

| step | `g` | `m` | `v` | `m̂` | `v̂` | `√v̂` | `w` before → after |
|---|---|---|---|---|---|---|---|
| 1 | 10.0000 | 1.0000 | 0.1000 | 10.0000 | 100.0000 | 10.0000 | 5.000000 → 4.900000 |
| 2 | 9.8000 | 1.8800 | 0.1959 | 9.8947 | 98.0190 | 9.9005 | 4.900000 → 4.800058 |

(Verified by direct computation below.) **Step 4: read the pattern.** Notice how close `m̂` stays to the raw gradient `g` (`10.0` vs. `10.0`, `9.895` vs. `9.8`) — bias correction is doing real work in these first two steps, without which `m` alone (`1.0`, `1.88`) would be roughly `10×` too small. The `√v̂` term (`10.0`, `9.9`) normalizes the step so that the effective step size stays close to `α=0.1` times a near-unit-scale direction — Adam's per-update movement here (`0.1`, `0.0999`) is remarkably steady compared to plain gradient descent's (which would take steps of `0.1×10=1.0`, `0.1×9.8=0.98` — ten times larger), because dividing by `√v̂ ≈ |g|` effectively normalizes the gradient's own magnitude out of the step, leaving `α` as the dominant scale.

### Practical Guidance

**Optimizer choice.** Adam (or its weight-decay-corrected variant, AdamW, covered further in Part 6) is the default first choice for most neural network training in 2026 — it converges quickly with minimal tuning, thanks to combining momentum's direction-memory with RMSProp's per-parameter scaling. Plain SGD with momentum, tuned carefully with a learning-rate schedule, still sometimes reaches slightly better final performance for large-scale image classification (a well-known empirical pattern in computer vision), at the cost of more tuning effort. RMSProp alone is now mostly of historical interest, having been folded into Adam.

**Learning rate schedules.** Optimizers above assumed a fixed `α`. In practice `α` is usually *scheduled* to decay over training: **step decay** multiplies `α` by a fixed factor (e.g., `0.1`) every fixed number of epochs, producing a staircase; **cosine annealing** smoothly decays `α` following a cosine curve from an initial value down to (near) zero over training, avoiding step decay's abrupt jumps. Both address the same underlying tension: a larger `α` is needed early in training to make rapid progress across the loss surface, while a smaller `α` is needed late in training to settle precisely into a minimum without oscillating around it — visible already in the momentum trajectory above, where large early steps risk overshooting a minimum that a large fixed `α` would never let the parameter settle into cleanly.

## Where This Is Used in Machine Learning

Every network trained in Parts 5 and 6 of this book — CNNs, RNNs, transformers, and the large language models built from them — is trained with Adam or AdamW as the default optimizer; the moment-accumulation mechanics derived above are exactly what `torch.optim.Adam` executes on every one of a model's millions or billions of parameters, once per step, in parallel. Learning rate schedules combining a **warmup** phase (ramping `α` up from near zero, not covered numerically here but standard in transformer training, Part 6) with cosine decay are the near-universal default for training large models, because both very-early training (before gradient statistics have stabilized) and very-late training (near convergence) behave badly with a constant large `α`. Understanding *why* Adam needs bias correction, and what its `m̂`/`v̂` terms represent, is a frequent interview topic ([ML Interviews and Systems](../08-ml-interviews-and-systems/)) precisely because many practitioners can call `optim.Adam(...)` without being able to explain what it is doing internally.

## Diagrams

```mermaid
flowchart LR
    subgraph GD["Plain Gradient Descent (w0=5, alpha=0.1)"]
        direction LR
        GD1["5.0"] --> GD2["4.0"] --> GD3["3.2"] --> GD4["2.56"]
    end
    subgraph MOM["Momentum (beta=0.9)"]
        direction LR
        M1["5.0"] --> M2["4.0"] --> M3["2.3"] --> M4["0.31"]
    end
    GD4 -.->|"same 3 steps, momentum moves further:<br/>velocity compounds each step"| M4
```

```mermaid
flowchart TB
    G["gradient g_t = 10.0, 9.8, ..."] --> M["first moment m<br/>(momentum: running mean of g)"]
    G --> V["second moment v<br/>(RMSProp: running mean of g^2)"]
    M --> MH["bias-corrected m_hat = m / (1-beta1^t)"]
    V --> VH["bias-corrected v_hat = v / (1-beta2^t)"]
    MH --> UPD["update = alpha * m_hat / (sqrt(v_hat)+eps)"]
    VH --> UPD
    UPD --> W["w <- w - update"]
```

```mermaid
flowchart LR
    subgraph Step["Step decay"]
        direction LR
        S1["alpha=0.1<br/>epochs 0-9"] --> S2["alpha=0.01<br/>epochs 10-19"] --> S3["alpha=0.001<br/>epochs 20-29"]
    end
    subgraph Cosine["Cosine annealing"]
        direction LR
        C1["alpha starts high"] --> C2["smooth cosine decay"] --> C3["alpha approaches ~0"]
    end
```

## From-Scratch Implementation

SGD with momentum and Adam, each implemented from the formulas above and run on `f(w)=w²` for 10 steps, printing the full parameter trajectory. The single-step-by-step numbers from the worked examples are printed first for direct comparison.

```python
import numpy as np


def f_grad(w):
    return 2 * w


def momentum_step(w, v, lr=0.1, beta=0.9):
    g = f_grad(w)
    v = beta * v + g
    w = w - lr * v
    return w, v, g


def rmsprop_step(w, s, lr=0.1, beta2=0.9, eps=1e-8):
    g = f_grad(w)
    s = beta2 * s + (1 - beta2) * g ** 2
    w = w - lr * g / (np.sqrt(s) + eps)
    return w, s, g


def adam_step(w, m, v, t, lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8):
    g = f_grad(w)
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g ** 2
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
    return w, m, v, g


print("=== Momentum, 3 hand-verified steps ===")
w, v = 5.0, 0.0
for step in range(1, 4):
    w, v, g = momentum_step(w, v)
    print(f"step {step}: grad={g:.4f} v={v:.4f} w={w:.4f}")

print("\n=== RMSProp, 3 hand-verified steps ===")
w, s = 5.0, 0.0
for step in range(1, 4):
    w, s, g = rmsprop_step(w, s)
    print(f"step {step}: grad={g:.4f} s={s:.6f} w={w:.6f}")

print("\n=== Adam, 2 hand-verified steps ===")
w, m, v = 5.0, 0.0, 0.0
for t in range(1, 3):
    w, m, v, g = adam_step(w, m, v, t)
    print(f"t={t}: grad={g:.4f} m={m:.4f} v={v:.4f} w={w:.6f}")

print("\n=== 10-step trajectories from w0=5 ===")
w, v = 5.0, 0.0
mom_traj = [w]
for _ in range(10):
    w, v, _ = momentum_step(w, v)
    mom_traj.append(w)
print("momentum:", [round(x, 4) for x in mom_traj])

w, m, v = 5.0, 0.0, 0.0
adam_traj = [w]
for t in range(1, 11):
    w, m, v, _ = adam_step(w, m, v, t)
    adam_traj.append(w)
print("adam:    ", [round(float(x), 4) for x in adam_traj])
```

Output:

```
=== Momentum, 3 hand-verified steps ===
step 1: grad=10.0000 v=10.0000 w=4.0000
step 2: grad=8.0000 v=17.0000 w=2.3000
step 3: grad=4.6000 v=19.9000 w=0.3100

=== RMSProp, 3 hand-verified steps ===
step 1: grad=10.0000 s=10.000000 w=4.683772
step 2: grad=9.3675 s=17.775089 w=4.461585
step 3: grad=8.9232 s=23.959875 w=4.279289

=== Adam, 2 hand-verified steps ===
t=1: grad=10.0000 m=1.0000 v=0.1000 w=4.900000
t=2: grad=9.8000 m=1.8800 v=0.1959 w=4.800058

=== 10-step trajectories from w0=5 ===
momentum: [5.0, 4.0, 2.3, 0.31, -1.543, -2.9021, -3.5449, -3.4144, -2.6141, -1.371, 0.022]
adam:     [5.0, 4.9, 4.8001, 4.7002, 4.6005, 4.501, 4.4017, 4.3026, 4.2039, 4.1056, 4.0076]
```

The momentum trajectory visibly overshoots the minimum (`w=0`) at step 4, swings to `w≈-3.5` by step 6, and oscillates back — exactly the "rolling ball" behavior predicted in Step 5 of the momentum derivation. Adam's trajectory, by contrast, decays smoothly and monotonically toward `0` with no overshoot, because its per-step size is governed by `α` normalized by `√v̂`, which does not build unbounded velocity the way raw momentum does.

## Library Implementation

`torch.optim.SGD(momentum=0.9)` and `torch.optim.Adam` on the identical `f(w)=w²` problem, confirming they reproduce the from-scratch trajectories exactly.

```python
import torch


def run(make_optimizer, steps):
    w = torch.tensor([5.0], requires_grad=True)
    opt = make_optimizer([w])
    traj = [w.item()]
    for _ in range(steps):
        opt.zero_grad()
        loss = w ** 2
        loss.backward()
        opt.step()
        traj.append(w.item())
    return traj


sgd_traj = run(lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9), steps=10)
adam_traj = run(lambda p: torch.optim.Adam(p, lr=0.1, betas=(0.9, 0.999), eps=1e-8), steps=10)

print("SGD+momentum:", [round(x, 4) for x in sgd_traj])
print("Adam:        ", [round(x, 4) for x in adam_traj])
```

Output:

```
SGD+momentum: [5.0, 4.0, 2.3, 0.31, -1.543, -2.9021, -3.5449, -3.4144, -2.6141, -1.371, 0.022]
Adam:         [5.0, 4.9, 4.8001, 4.7002, 4.6005, 4.501, 4.4017, 4.3026, 4.2039, 4.1056, 4.0076]
```

Identical, to four decimal places, to the NumPy trajectories above — `torch.optim.SGD(momentum=0.9)` implements exactly the momentum update derived in this chapter, and `torch.optim.Adam` with PyTorch's default `betas=(0.9,0.999)` and `eps=1e-8` implements exactly the bias-corrected update derived above.

## Exercises

1. **Momentum by hand.** Starting from `w=3`, `v=0`, with `f(w)=w²` (`∇f=2w`), `α=0.1`, `β=0.9`, compute one momentum update.
   **Answer:** `g = 2×3 = 6`. `v = 0.9×0+6 = 6`. `w = 3 − 0.1×6 = 2.4`.

2. **RMSProp by hand.** Starting from `w=2`, `s=0`, with the same `f`, `α=0.1`, `β₂=0.9`, `ε=10⁻⁸`, compute one RMSProp update.
   **Answer:** `g = 2×2 = 4`. `s = 0.9×0 + 0.1×4² = 1.6`. `√s = 1.264911`. `w = 2 − 0.1×4/(1.264911+ε) = 2 − 0.316228 = 1.683772`.

3. **Adam update from given moments (coding exercise).** Given a gradient `g=0.5`, previous moments `m_prev=0.2`, `v_prev=0.1`, at time step `t=3`, with `β₁=0.9`, `β₂=0.999`, `α=0.001`, `ε=10⁻⁸`, compute the bias-corrected `m̂`, `v̂`, and the resulting update `Δw = α·m̂/(√v̂+ε)`. Verify your hand computation by writing 5 lines of Python using `adam_step`-style formulas.
   **Answer:** `m = 0.9×0.2 + 0.1×0.5 = 0.23`. `v = 0.999×0.1 + 0.001×0.5² = 0.10015`. `m̂ = 0.23/(1−0.9³) = 0.23/0.271 = 0.848708`. `v̂ = 0.10015/(1−0.999³) = 0.10015/0.002997 = 33.416739`. `√v̂ = 5.780721`. `Δw = 0.001×0.848708/(5.780721+ε) = 0.00014682`. Verified: running the four-line computation in Python reproduces this to 6 decimal places.

4. **Comparing trajectories.** Looking at the 10-step momentum trajectory in From-Scratch Implementation (`5.0, 4.0, 2.3, 0.31, -1.543, ...`), explain in one or two sentences why momentum overshoots the minimum at `w=0` while Adam's trajectory does not.
   **Answer:** Momentum's velocity `v` keeps accumulating in the same direction as long as the gradient keeps pointing that way, and it has no mechanism to shrink the step size as `w` approaches the minimum — by the time `w` nears `0`, the accumulated velocity from earlier, larger gradients is still large, so the parameter "carries through" the minimum and out the other side, the way a ball rolling downhill carries through the bottom of a valley. Adam's update is normalized by `√v̂`, which tracks the *recent magnitude* of the gradient itself, so as the gradient naturally shrinks near the minimum (`g=2w→0`), Adam's step size shrinks correspondingly instead of continuing to build unchecked speed.

## Key Takeaways

- Plain gradient descent uses no memory of past gradients and one learning rate for all parameters; momentum and adaptive methods each fix one of these limitations.
- **Momentum** accumulates a velocity `v ← β·v + ∇f(w)` and steps by `v` instead of the raw gradient — verified over 3 steps on `f(w)=w²`, `w` moved `5.0 → 4.0 → 2.3 → 0.31`, accelerating as velocity compounded.
- **RMSProp** divides each step by `√s`, a running average of squared gradients, giving each parameter its own effective learning rate — verified over 3 steps, the effective step multiplier shrank from `0.0316` to `0.0204` as `s` accumulated.
- **Adam** combines momentum's first moment `m` with RMSProp's second moment `v`, bias-corrects both (`m̂ = m/(1−β₁ᵗ)`, `v̂ = v/(1−β₂ᵗ)`), and updates by `α·m̂/(√v̂+ε)` — verified over 2 steps by hand, matching `torch.optim.Adam` exactly.
- Momentum can overshoot a minimum and oscillate (visible in its 10-step trajectory going negative); Adam's normalization by recent gradient magnitude prevents unbounded velocity buildup and converges smoothly.
- Adam/AdamW is the default optimizer for most modern neural network training; learning rate schedules (step decay, cosine annealing) still matter on top of the optimizer choice, addressing the need for large early steps and small late steps that no fixed `α` can satisfy.

## Further Reading

- **Kingma and Ba, "Adam: A Method for Stochastic Optimization" (ICLR 2015)** — the original Adam paper, including the bias-correction derivation this chapter works through numerically.
- **Tieleman and Hinton, RMSProp (unpublished, Coursera "Neural Networks for Machine Learning" course, Lecture 6e, 2012)** — the original (informal) presentation of RMSProp.
- **Polyak, "Some Methods of Speeding Up the Convergence of Iteration Methods" (USSR Computational Mathematics and Mathematical Physics, 1964)** — the original "heavy ball" momentum method.
- **Loshchilov and Hutter, "Decoupled Weight Decay Regularization" (ICLR 2019)** — introduces AdamW, which fixes an interaction between Adam and weight decay covered further in Chapter 6 of this part.
- **The [Optimization Basics](../01-math-foundations/04-optimization-basics.md) chapter of this book** — the plain gradient descent derivation this chapter's momentum, RMSProp, and Adam all build on directly.
