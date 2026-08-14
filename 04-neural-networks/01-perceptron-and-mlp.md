# The Perceptron and the Multilayer Perceptron

## Intuition

In 1943, Warren McCulloch and Walter Pitts proposed a wildly simplified model of a biological neuron: it receives several inputs, adds them up with some weighting, and "fires" (outputs a 1) if the weighted sum clears a threshold, or stays silent (outputs a 0) otherwise. In 1958, Frank Rosenblatt turned that idea into a learning algorithm — the **perceptron** — and built it into actual hardware (the "Mark I Perceptron," a room-sized machine of wires and motors that learned to recognize simple shapes from a 20×20 grid of photocells).

Strip away the biology and the perceptron is a linear classifier you already understand from [Logistic Regression](../03-classical-ml/02-logistic-regression.md): compute a weighted sum of the inputs, compare it to a threshold, output one of two classes. The difference from logistic regression is the output rule (a hard 0/1 step rather than a smooth probability) and, more importantly, the **learning rule** — a beautifully simple update that nudges the weights only when the perceptron gets an example wrong, and does nothing when it gets an example right.

The perceptron has a hard ceiling, though, and it was the discovery of that ceiling — publicized by Marvin Minsky and Seymour Papert's 1969 book *Perceptrons* — that nearly ended neural network research for a decade. A single perceptron can only draw a straight line (or, in higher dimensions, a flat hyperplane) between two classes. Some very simple problems have no such line. The canonical example is **XOR** (exclusive or): the four points $(0,0)\rightarrow 0$, $(0,1)\rightarrow 1$, $(1,0)\rightarrow 1$, $(1,1)\rightarrow 0$ cannot be separated by any single straight line, no matter how you draw it — the positive and negative points alternate around the plane.

The fix, obvious in hindsight, is to stack perceptron-like units into layers: an input layer, one or more **hidden layers**, and an output layer. Each hidden unit draws its own line in the input space; the output layer then combines those lines. This is the **multilayer perceptron (MLP)**, and it is the ancestor of every neural network in this book — convolutional networks, recurrent networks, and transformers are all MLPs with extra structure bolted on. This chapter builds the perceptron, proves (by direct algebraic contradiction) that it cannot solve XOR, and then hand-builds a tiny MLP that does.

## The Math

### The Perceptron Model

**Step 1: the weighted sum.** Given an input vector $\mathbf{x} = (x₁, x₂, ..., xₙ)$, the perceptron computes a **pre-activation**


$$
\mathbf{z} = \mathbf{w} \cdot  \mathbf{x} + b = w₁x₁ + w₂x₂ + \dots + wₙxₙ + b
$$


exactly the linear combination from [Linear Algebra](../01-math-foundations/01-linear-algebra.md) and [Linear Regression](../03-classical-ml/01-linear-regression.md). $\mathbf{w}$ is the weight vector, one entry per input; $b$ is the bias, a free constant that shifts the decision boundary off the origin.

**Step 2: the step activation.** The perceptron passes $\mathbf{z}$ through the **Heaviside step function**:


$$
ŷ = 1 if \mathbf{z} \geq  0, else 0
$$


This is the perceptron's activation function — a hard threshold, not a smooth curve. (Chapter 3 of this part covers smooth alternatives; the perceptron predates all of them.)

**Step 3: the geometry.** The set of points where $\mathbf{z} = 0$ is a hyperplane (a line in 2D, a plane in 3D). Points with $\mathbf{z} \geq  0$ are on one side and get classified 1; points with $\mathbf{z} < 0$ are on the other side and get classified 0. $\mathbf{w}$ is the normal vector to that hyperplane, by the same argument given in the [SVM chapter](../03-classical-ml/06-support-vector-machines.md): if $x_a$ and $x_b$ both satisfy $\mathbf{w}\cdot \mathbf{x} + b = 0$, subtracting gives $\mathbf{w}\cdot (x_a - x_b) = 0$, so $\mathbf{w}$ is perpendicular to every direction that lies inside the boundary.

### The Perceptron Learning Rule

**Step 1: define the error.** For a training example `(x, y)` with true label `y ∈ {0, 1}`, run the perceptron to get a prediction $ŷ$. The error is $\mathbf{y} - ŷ$, which takes one of three values:

| $\mathbf{y}$ | $ŷ$ | error $\mathbf{y} - ŷ$ | meaning |
|---|---|---|---|
| 1 | 1 | 0 | correct, no update |
| 0 | 0 | 0 | correct, no update |
| 1 | 0 | +1 | missed a positive — push the boundary toward $\mathbf{x}$ |
| 0 | 1 | −1 | false-positive — push the boundary away from $\mathbf{x}$ |

**Step 2: the update rule.** When the error is nonzero, adjust every weight and the bias:


$$
\mathbf{w} \leftarrow  \mathbf{w} + \eta  (\mathbf{y} - ŷ) \mathbf{x}
b \leftarrow  b + \eta  (\mathbf{y} - ŷ)
$$


$\eta$ (eta) is the **learning rate**, a small positive constant controlling step size (this chapter uses $\eta  = 1$ throughout, the traditional choice for the classic perceptron, which keeps the arithmetic in integers). This is the same quantity other chapters call $\alpha $ — the book uses both symbols for learning rate interchangeably depending on the convention of the source material being followed.

**Step 3: why this rule makes sense.** If the perceptron misses a positive example ($\mathbf{y}=1, ŷ=0$), the rule adds $\eta \cdot \mathbf{x}$ to $\mathbf{w}$. This *increases* $\mathbf{w}\cdot \mathbf{x}$, because $\mathbf{x}\cdot \mathbf{x} = ||\mathbf{x}||² \geq  0$ always, so the next time this exact $\mathbf{x}$ is seen, $\mathbf{z}$ is larger and closer to (or past) the threshold. If the perceptron false-fires on a negative example ($\mathbf{y}=0, ŷ=1$), the rule subtracts $\eta \cdot \mathbf{x}$ from $\mathbf{w}$, decreasing $\mathbf{w}\cdot \mathbf{x}$ for next time. Correct predictions leave the weights untouched — the rule only spends effort on mistakes.

**Step 4: the convergence guarantee.** Named result — the **Perceptron Convergence Theorem** (Rosenblatt 1958, tightened by Novikoff 1962): if the training data is linearly separable, this update rule finds a separating hyperplane in a finite number of updates. If the data is *not* linearly separable, the rule never stops updating. We state this without proof; see Further Reading for the classic geometric argument.

**Worked example: learning the AND gate.** Train a perceptron on

| `x₁` | `x₂` | $\mathbf{y}$ (AND) |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 0 |
| 1 | 0 | 0 |
| 1 | 1 | 1 |

starting from $\mathbf{w} = (0, 0)$, $b = 0$, $\eta  = 1$, sweeping through the four points in order, epoch after epoch.

**Step 1 (epoch 1, point `(0,0)`, y=0):** $\mathbf{z} = 0\cdot 0 + 0\cdot 0 + 0 = 0$. Since $\mathbf{z} \geq  0$, $ŷ = 1$. Error $= 0 - 1 = -1$ — a false positive. Update: $\mathbf{w} ← (0,0) + 1\cdot (-1)\cdot (0,0) = (0,0)$ (unchanged, since $\mathbf{x}=(0,0)$ contributes nothing to the weight update), $b ← 0 + 1\cdot (-1) = -1$.

**Step 2 (epoch 1, point `(1,1)`, y=1):** With $\mathbf{w}=(0,0)$, $b=-1$: $\mathbf{z} = 0+0-1 = -1 < 0$, so $ŷ = 0$. Error $= 1 - 0 = +1$ — a missed positive. Update: $\mathbf{w} ← (0,0) + 1\cdot (1)\cdot (1,1) = (1,1)$, $b ← -1 + 1 = 0$. (The points `(0,1)` and `(1,0)` in between are already correctly classified — $\mathbf{z} = \mathbf{w}\cdot \mathbf{x} + b = -1 < 0$ for both — so they cause no update.)

**Step 3 (epoch 2, point `(0,0)`, y=0):** With $\mathbf{w}=(1,1)$, $b=0$: $\mathbf{z} = 0$, $ŷ = 1$. Error $= -1$. Update: $\mathbf{w}$ unchanged ($\mathbf{x}=(0,0)$), $b ← 0 - 1 = -1$.

Continuing this exact update rule through the remaining points and epochs (verified by running the code in From-Scratch Implementation below), the perceptron converges after **6 full epochs** to $\mathbf{w} = (2, 1)$, $b = -3$. Check that this separates AND correctly:

| point | $\mathbf{z} = 2x₁ + x₂ - 3$ | $ŷ$ | $\mathbf{y}$ |
|---|---|---|---|
| (0,0) | −3 | 0 | 0 ✓ |
| (0,1) | −2 | 0 | 0 ✓ |
| (1,0) | −1 | 0 | 0 ✓ |
| (1,1) | 0 | 1 | 1 ✓ |

All four correct, and no further updates occur — this is what "converged" means for a perceptron.

### Why a Single Perceptron Cannot Solve XOR

**Step 1: write down what a solution would require.** Suppose some `(w₁, w₂, b)` correctly classifies XOR: $(0,0)\rightarrow 0$, $(1,0)\rightarrow 1$, $(0,1)\rightarrow 1$, $(1,1)\rightarrow 0$. Using the perceptron's own rule $ŷ=1 ⟺ \mathbf{z}\geq 0$, "correctly classifies" translates into four inequalities on $\mathbf{z} = w₁x₁ + w₂x₂ + b$:


$$
(0,0) \rightarrow  0:   b < 0                       (must NOT fire)
(1,0) \rightarrow  1:   w₁ + b \geq  0                  (must fire)
(0,1) \rightarrow  1:   w₂ + b \geq  0                  (must fire)
(1,1) \rightarrow  0:   w₁ + w₂ + b < 0              (must NOT fire)
$$


**Step 2: combine the middle two.** Adding the second and third inequalities: $(w₁ + b) + (w₂ + b) \geq  0$, i.e. $w₁ + w₂ + 2b \geq  0$, i.e. $w₁ + w₂ \geq  -2b$.

**Step 3: substitute into the fourth.** The fourth inequality says $w₁ + w₂ < -b$. Combining with Step 2: $-2b \leq  w₁ + w₂ < -b$, which requires $-2b < -b$, i.e. $-b < 0$, i.e. $b > 0$.

**Step 4: contradiction.** But the first inequality demanded $b < 0$. No real number is both $> 0$ and $< 0$. **There is no `(w₁, w₂, b)` satisfying all four constraints simultaneously.** This is not a failure of optimization or a bad initialization — it is a proof that the *hypothesis class* of a single linear threshold unit does not contain any solution to XOR, no matter how it is trained.

**Step 5: the geometric picture.** Plot the four points. `(0,0)` and `(1,1)` are one class; `(1,0)` and `(0,1)` are the other. The positive points sit on one diagonal, the negative points on the other — this is exactly the pattern that no single straight line can separate, since any line either has both diagonal pairs on the same side, or splits one diagonal pair without splitting the other correctly. A dataset with this property is called **not linearly separable**, and XOR is the standard minimal example of one.

### The Multilayer Perceptron

**Step 1: the fix — a hidden layer.** Insert one or more layers of perceptron-like units *between* the input and the output. Each hidden unit computes its own weighted sum and its own activation from the raw inputs; the output unit then computes a weighted sum of the *hidden units' outputs*, not the raw inputs. This is what "multilayer" means, and each unit is now called a **neuron**.

**Step 2: swap the step function for something smooth.** The hard step function has zero derivative almost everywhere (it is flat except for an infinite jump at 0), which makes it useless for the gradient-based training in the next chapter. Replace it with the **sigmoid** function $\sigma (\mathbf{z}) = 1/(1+e^{-\mathbf{z}})$, which looks like a smoothed-out step: it saturates near 0 for very negative $\mathbf{z}$, near 1 for very positive $\mathbf{z}$, and transitions smoothly in between. (Chapter 3 covers sigmoid and its alternatives in full; for now, treat it as "step function with a smooth ramp.")

**Step 3: define a concrete 2-2-1 network.** Two inputs, one hidden layer of two neurons, one output neuron — the smallest architecture that can solve XOR. This exact network, with these exact weights, is used again in the next chapter to derive backpropagation, so the two chapters share one continuous worked example. The hidden layer:


$$
h₁ = \sigma (w₁₁ x₁ + w₂₁ x₂ + b₁)      with w₁₁ = 4,  w₂₁ = 4,  b₁ = -2
h₂ = \sigma (w₁₂ x₁ + w₂₂ x₂ + b₂)      with w₁₂ = -4, w₂₂ = -4, b₂ = 6
$$


and the output layer:


$$
o = \sigma (v₁ h₁ + v₂ h₂ + bₒ)          with v₁ = 4, v₂ = 4, bₒ = -6
$$


These weights were not trained — they were **hand-designed** to mimic simple logic gates: `h₁` behaves like a soft **OR** (it needs only one input to be "on" to push its pre-activation positive), `h₂` behaves like a soft **NAND** (it is "on" unless *both* inputs are on), and the output behaves like a soft **AND** of `h₁` and `h₂`. Since $XOR(x₁,x₂) = OR(x₁,x₂) AND NAND(x₁,x₂)$, this composition should solve XOR — the forward pass below checks that it actually does.

**Step 4: forward pass for $\mathbf{x} = (1, 0)$.**

`h₁`: pre-activation $z₁ = w₁₁\cdot 1 + w₂₁\cdot 0 + b₁ = 4\cdot 1 + 4\cdot 0 - 2 = 2$. Activation $h₁ = \sigma (2) = 1/(1+e^{-2}) = 0.880797$.

`h₂`: pre-activation $z₂ = w₁₂\cdot 1 + w₂₂\cdot 0 + b₂ = -4\cdot 1 - 4\cdot 0 + 6 = 2$. Activation $h₂ = \sigma (2) = 0.880797$.

Output: pre-activation $zₒ = v₁\cdot h₁ + v₂\cdot h₂ + bₒ = 4(0.880797) + 4(0.880797) - 6 = 3.523188 + 3.523188 - 6 = 1.046377$. Activation $o = \sigma (1.046377) = 1/(1+e^{-1.046377}) = 0.740078$.

Since $o = 0.7401 > 0.5$, the network predicts **class 1**, and $XOR(1,0) = 1$. Correct.

**Step 5: forward pass for the other three inputs.** Running the identical arithmetic (verified numerically below):

| `x₁` | `x₂` | `z₁` (hidden 1) | `h₁` | `z₂` (hidden 2) | `h₂` | `zₒ` | `o` | predicted | `XOR` target |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | −2 | 0.119203 | 6 | 0.997527 | −1.533079 | 0.177544 | 0 | 0 ✓ |
| 1 | 0 | 2 | 0.880797 | 2 | 0.880797 | 1.046377 | 0.740078 | 1 | 1 ✓ |
| 0 | 1 | 2 | 0.880797 | 2 | 0.880797 | 1.046377 | 0.740078 | 1 | 1 ✓ |
| 1 | 1 | 6 | 0.997527 | −2 | 0.119203 | −1.533079 | 0.177544 | 0 | 0 ✓ |

All four predictions land on the correct side of the $o = 0.5$ threshold — `0.1775` and `0.7401` are comfortably far from `0.5`, even though a sigmoid network can never output *exactly* 0 or 1. **This hand-specified MLP solves XOR**, something no single perceptron can do, by combining two linear boundaries (`h₁`'s and `h₂`'s) that individually fail but jointly succeed. Notice also that $\mathbf{x}=(1,0)$ and $\mathbf{x}=(0,1)$ produce *identical* hidden and output values — a consequence of the symmetric weights, and a sanity check on the arithmetic, since XOR itself is symmetric in its two inputs.

## Where This Is Used in Machine Learning

Every feedforward network in this book — the MLPs used as classification/regression heads, the fully-connected layers inside convolutional networks (Part 5), the feedforward sublayers inside transformer blocks (Part 6) — is this same pattern ($linear \rightarrow  nonlinearity \rightarrow  linear \rightarrow  nonlinearity \rightarrow  ...$) repeated and scaled up. Logistic regression, from [Part 3](../03-classical-ml/02-logistic-regression.md), is literally a single perceptron-like unit with a sigmoid activation and no hidden layer, trained with a smooth loss rather than the discrete perceptron rule — recognizing this connection is what makes the jump into "deep learning" feel like an extension of familiar ground rather than an entirely new subject. The specific insight of this chapter — that stacking units lets a network represent functions no single linear unit can — is the entire justification for using a "deep" network at all, and the **Universal Approximation Theorem** (a named result covered without proof; see Further Reading) formalizes just how far that idea can go: a single hidden layer, wide enough, can approximate any continuous function on a bounded domain to arbitrary precision. In practice, "wide enough" can be an astronomically large hidden layer, which is why real networks trade width for **depth** (Part 5) — this chapter's XOR network being the smallest possible illustration of why depth helps at all.

## Diagrams

```mermaid
flowchart LR
    x1((x1)) -->|w1| SUM
    x2((x2)) -->|w2| SUM
    b((bias b)) --> SUM
    SUM["z = w·x + b"] --> STEP{"step: z ≥ 0?"}
    STEP -->|yes| ONE["ŷ = 1"]
    STEP -->|no| ZERO["ŷ = 0"]
```

```mermaid
quadrantChart
    title XOR is not linearly separable
    x-axis "x1 = 0" --> "x1 = 1"
    y-axis "x2 = 0" --> "x2 = 1"
    quadrant-1 " "
    quadrant-2 " "
    quadrant-3 " "
    quadrant-4 " "
    "(0,0) -> 0": [0.1, 0.1]
    "(1,1) -> 0": [0.9, 0.9]
    "(1,0) -> 1": [0.9, 0.1]
    "(0,1) -> 1": [0.1, 0.9]
```

```mermaid
flowchart LR
    subgraph Input
        X1["x1 = 1"]
        X2["x2 = 0"]
    end
    subgraph Hidden["Hidden layer (sigmoid)"]
        H1["h1: z=2, σ(2)=0.8808"]
        H2["h2: z=2, σ(2)=0.8808"]
    end
    subgraph Output["Output (sigmoid)"]
        O["o: z=1.0464, σ=0.7401"]
    end
    X1 -->|w=4| H1
    X2 -->|w=4| H1
    X1 -->|w=-4| H2
    X2 -->|w=-4| H2
    H1 -->|v=4| O
    H2 -->|v=4| O
```

## From-Scratch Implementation

First the perceptron and its learning rule, trained on the AND gate; then the fixed-weight 2-2-1 MLP forward pass on all four XOR inputs.

```python
import numpy as np


class Perceptron:
    def __init__(self, n_inputs, lr=1.0):
        self.w = np.zeros(n_inputs)
        self.b = 0.0
        self.lr = lr

    def predict(self, x):
        z = self.w @ x + self.b
        return 1 if z >= 0 else 0

    def fit(self, X, y, max_epochs=20, verbose=False):
        for epoch in range(1, max_epochs + 1):
            updates = 0
            for xi, yi in zip(X, y):
                yhat = self.predict(xi)
                error = yi - yhat
                if error != 0:
                    self.w += self.lr * error * xi
                    self.b += self.lr * error
                    updates += 1
            if verbose:
                print(f"epoch {epoch}: w={self.w}, b={self.b:.1f}, updates={updates}")
            if updates == 0:
                print(f"converged at epoch {epoch}")
                break


X_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y_and = np.array([0, 0, 0, 1])

p = Perceptron(n_inputs=2)
p.fit(X_and, y_and, verbose=True)
print("final weights:", p.w, "bias:", p.b)
for xi, yi in zip(X_and, y_and):
    print(xi, "-> predicted", p.predict(xi), "true", yi)


# --- fixed-weight 2-2-1 MLP that solves XOR (hand-designed, not trained) ---
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


W1 = np.array([[4.0, -4.0],
               [4.0, -4.0]])       # rows: x1, x2 ; columns: h1, h2
b1 = np.array([-2.0, 6.0])
W2 = np.array([[4.0], [4.0]])      # rows: h1, h2 -> output
b2 = np.array([-6.0])

X_xor = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
y_xor = np.array([0, 1, 1, 0])

print("\nXOR forward pass:")
for x, y in zip(X_xor, y_xor):
    z1 = x @ W1 + b1
    h = sigmoid(z1)
    z2 = h @ W2 + b2
    o = sigmoid(z2)[0]
    pred = 1 if o >= 0.5 else 0
    print(f"x={x}  h={np.round(h, 4)}  o={o:.4f}  pred={pred}  target={y}")
```

Running this script produces:


$$
epoch 1: \mathbf{w}=[1. 1.], b=0.0, updates=2
epoch 2: \mathbf{w}=[2. 1.], b=-1.0, updates=3
epoch 3: \mathbf{w}=[2. 1.], b=-2.0, updates=3
epoch 4: \mathbf{w}=[2. 2.], b=-2.0, updates=2
epoch 5: \mathbf{w}=[2. 1.], b=-3.0, updates=1
epoch 6: \mathbf{w}=[2. 1.], b=-3.0, updates=0
converged at epoch 6
final weights: [2. 1.] bias: -3.0
[0. 0.] -> predicted 0 true 0
[0. 1.] -> predicted 0 true 0
[1. 0.] -> predicted 0 true 0
[1. 1.] -> predicted 1 true 1

XOR forward pass:
\mathbf{x}=[0. 0.]  h=[0.1192 0.9975]  o=0.1775  pred=0  target=0
\mathbf{x}=[1. 0.]  h=[0.8808 0.8808]  o=0.7401  pred=1  target=1
\mathbf{x}=[0. 1.]  h=[0.8808 0.8808]  o=0.7401  pred=1  target=1
\mathbf{x}=[1. 1.]  h=[0.9975 0.1192]  o=0.1775  pred=0  target=0
$$


Every number matches the hand computation above exactly. Note that the trace shows more than the 3 illustrative updates worked through by hand above — the perceptron keeps adjusting through epochs 2–5 before settling, which the hand trace only started to demonstrate.

## Library Implementation

The same fixed-weight 2-2-1 network, built with `torch.nn.Linear` layers and `torch.sigmoid`, forward pass only (training is the subject of the next chapter).

```python
import torch
import torch.nn as nn


class XORNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 2)
        self.output = nn.Linear(2, 1)

    def forward(self, x):
        h = torch.sigmoid(self.hidden(x))
        o = torch.sigmoid(self.output(h))
        return o, h


net = XORNet()
with torch.no_grad():
    # nn.Linear stores weight as (out_features, in_features)
    net.hidden.weight.copy_(torch.tensor([[4.0, 4.0], [-4.0, -4.0]]))
    net.hidden.bias.copy_(torch.tensor([-2.0, 6.0]))
    net.output.weight.copy_(torch.tensor([[4.0, 4.0]]))
    net.output.bias.copy_(torch.tensor([-6.0]))

X = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
o, h = net(X)
for x, hh, oo in zip(X, h, o):
    print(x.tolist(), "h=", [round(v, 4) for v in hh.tolist()], "o=", round(oo.item(), 4))
```

Output:


$$
[0.0, 0.0] h= [0.1192, 0.9975] o= 0.1775
[1.0, 0.0] h= [0.8808, 0.8808] o= 0.7401
[0.0, 1.0] h= [0.8808, 0.8808] o= 0.7401
[1.0, 1.0] h= [0.9975, 0.1192] o= 0.1775
$$


Identical to the NumPy version to 4 decimal places (PyTorch's `nn.Linear` computes exactly $\mathbf{x} @ weight.\mathbf{T} + bias$, the same affine map used by hand).

## Exercises

1. **Perceptron update by hand.** A perceptron has $\mathbf{w} = (1, -1)$, $b = 0.5$. It sees the point $\mathbf{x} = (2, 3)$ with true label $\mathbf{y} = 1$, and $\eta  = 1$. Compute the prediction, determine whether an update occurs, and if so, give the new $\mathbf{w}$ and $b$.
   **Answer:** $\mathbf{z} = 1(2) + (-1)(3) + 0.5 = 2 - 3 + 0.5 = -0.5 < 0$, so $ŷ = 0$. Since $\mathbf{y}=1, ŷ=0$, error $= 1$, an update occurs: $\mathbf{w} ← (1,-1) + 1(1)(2,3) = (3, 2)$, $b ← 0.5 + 1 = 1.5$. Check: the new $\mathbf{z} = 3(2)+2(3)+1.5 = 6+6+1.5=13.5 \geq  0$, now correctly predicting 1.

2. **Linear separability.** Is the dataset ${(1,3)\rightarrow 1, (2,4)\rightarrow 1, (3,1)\rightarrow 0, (4,2)\rightarrow 0}$ linearly separable? If so, give a `(w, b)` that separates it.
   **Answer:** Yes. Try $\mathbf{w} = (-1, 1)$, $b = 0$, i.e. $\mathbf{z} = x₂ - x₁$. For the class-1 points: $(1,3): \mathbf{z}=2$, $(2,4): \mathbf{z}=2$ — both $\geq  0$. For the class-0 points: $(3,1): \mathbf{z}=-2$, $(4,2): \mathbf{z}=-2$ — both $< 0$. All four points land on the correct side, so the dataset is linearly separable, with the boundary $x₂ = x₁$ (class 1 lies above the diagonal, class 0 below it).

3. **Forward pass by hand.** Using the shared 2-2-1 network from this chapter ($w₁₁=4, w₂₁=4, b₁=-2, w₁₂=-4, w₂₂=-4, b₂=6, v₁=4, v₂=4, bₒ=-6$), compute `h₁, h₂, o` for input $\mathbf{x} = (0, 1)$ and confirm the prediction matches $XOR(0,1)=1$.
   **Answer:** $z₁ = 4(0)+4(1)-2 = 2$, $h₁ = \sigma (2) = 0.880797$. $z₂ = -4(0)-4(1)+6 = 2$, $h₂ = \sigma (2) = 0.880797$. $zₒ = 4(0.880797)+4(0.880797)-6 = 1.046377$, $o = \sigma (1.046377) = 0.740078 > 0.5$, so the network predicts class 1, matching $XOR(0,1)=1$. This matches row 3 of the forward-pass table above exactly, as it must — `(0,1)` and `(1,0)` are symmetric under this network's weights.

4. **Coding exercise.** Adapt the `Perceptron` class from From-Scratch Implementation to learn the **OR** gate ($(0,0)\rightarrow 0, (0,1)\rightarrow 1, (1,0)\rightarrow 1, (1,1)\rightarrow 1$) by replacing $y_{and}$ with `y_or = np.array([0, 1, 1, 1])`. Run it and report the final weights, bias, and number of epochs to convergence.
   **Answer:** Running the adapted code gives, epoch by epoch: epoch 1 → $\mathbf{w}=[0,1], b=0.0$ (2 updates); epoch 2 → $\mathbf{w}=[1,1], b=0.0$ (2 updates); epoch 3 → $\mathbf{w}=[1,1], b=-1.0$ (1 update); epoch 4 → 0 updates, **converged**. Final weights $\mathbf{w} = (1, 1)$, $b = -1.0$. Check: $(0,0): \mathbf{z}=-1<0\rightarrow 0$; $(0,1): \mathbf{z}=0\geq 0\rightarrow 1$; $(1,0): \mathbf{z}=0\geq 0\rightarrow 1$; $(1,1): \mathbf{z}=1\geq 0\rightarrow 1$ — all four match the OR labels.

## Key Takeaways

- A perceptron is a single linear unit: weighted sum, plus bias, passed through a hard step function.
- The perceptron learning rule $\mathbf{w} ← \mathbf{w} + \eta (\mathbf{y}-ŷ)\mathbf{x}$ updates only on mistakes and provably converges when the data is linearly separable (Perceptron Convergence Theorem).
- A single perceptron cannot solve XOR — proved directly by deriving a contradiction from the four correctness inequalities. XOR is the standard example of a non-linearly-separable problem.
- Stacking perceptron-like units into a hidden layer (an MLP) and replacing the step function with a smooth activation (sigmoid) produces a network that *can* solve XOR — verified here with a fully hand-specified, hand-computed 2-2-1 network.
- This chapter's exact network (same weights, same architecture) is reused in the next chapter to derive backpropagation, so the forward-pass numbers computed here ($h₁=h₂=0.880797$, $o=0.740078$ for $\mathbf{x}=(1,0)$) reappear directly.

## Further Reading

- **Frank Rosenblatt, "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain" (*Psychological Review*, 1958)** — the original perceptron paper.
- **Minsky and Papert, *Perceptrons* (MIT Press, 1969)** — the book that proved the XOR-style limitations of single-layer perceptrons rigorously and, for a decade, chilled funding for neural network research. Historically important context for why MLPs took until the 1980s to catch on widely.
- **Novikoff, "On Convergence Proofs on Perceptrons" (1962)** — the tightened, standard proof of the Perceptron Convergence Theorem referenced above.
- **Cybenko (1989) and Hornik, Stinchcombe & White (1989)** — the original Universal Approximation Theorem papers, showing a single sufficiently-wide hidden layer with a sigmoidal activation can approximate any continuous function on a compact domain.
- **Goodfellow, Bengio, and Courville, *Deep Learning* (MIT Press, 2016), Chapter 6** — Example 6.1 works through an XOR-solving MLP using ReLU activations and integer weights; a useful complementary worked example to the sigmoid-based one in this chapter.
