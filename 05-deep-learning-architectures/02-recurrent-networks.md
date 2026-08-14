# Recurrent Networks (RNN, LSTM, GRU)

## Intuition

Every network in Part 4 and the previous chapter shares one assumption: the input is a fixed-size vector (or grid), and the network has no notion of "before" or "after." That assumption breaks for **sequential data** — a sentence, a stock-price history, an audio waveform, a sequence of user actions — where the *order* of elements carries meaning and elements can be arbitrarily far apart in time. Feeding a sentence into an MLP by flattening its words into one long vector would force the network to learn a completely separate set of weights for "word 1" versus "word 2," even though the same word should be processed the same way regardless of its position — and it would give up entirely on sentences longer than whatever fixed length the input vector was sized for.

A **Recurrent Neural Network (RNN)** solves this by adding **memory**: instead of processing an entire sequence at once, it processes one element at a time, and after each element it updates a **hidden state** — a vector summarizing everything relevant seen so far — which it carries forward to help process the *next* element. The same weights are reused at every time step (another instance of the weight-sharing idea from the previous chapter, now applied across *time* instead of *space*), so the network doesn't need separate parameters per position and can, in principle, handle sequences of any length. This chapter derives the vanilla RNN cell and computes its hidden states by hand over several time steps, revisits the vanishing-gradient problem from Part 4 in the specific, more severe form it takes across long sequences, and then derives the **LSTM** — the gated architecture designed specifically to fix that problem — followed by a brief comparison to its simpler cousin, the **GRU**.

## The Math

### Step 1: The Vanilla RNN Cell, Derived

**Step 1a — the recurrence relation.** At each time step $t$, an RNN takes the current input $x_t$ and the *previous* hidden state $h_{t-1}$, combines them linearly, and squashes the result with a nonlinearity (traditionally $\tanh $, for the same zero-centered-output reasons discussed in [Activation Functions](../04-neural-networks/03-activation-functions.md)):


$$
z_t = x_t \cdot  \mathbf{W}_{{xh}} + h_{t-1} \cdot  \mathbf{W}_{{hh}} + b_h
h_t = \tanh (z_t)
$$


$\mathbf{W}_{xh}$ maps the current input into the hidden space, $\mathbf{W}_{hh}$ maps the previous hidden state into the (same-sized) hidden space, and $\mathbf{b}_h$ is a shared bias — the same three parameters are reused at *every* time step, which is the recurrent weight-sharing this chapter's intuition promised. $h_0$, the hidden state "before" the first input, is usually initialized to a vector of zeros, representing "no information yet."

**Step 1b — set up a tiny concrete example.** Take input dimension `2`, hidden dimension `2`, with:


$$
\mathbf{W}_{{xh}} = [[0.5, -0.3], [0.1, 0.8]]      \mathbf{W}_{{hh}} = [[0.2, 0.1], [-0.1, 0.3]]      b_h = [0.0, 0.1]
$$


and a 3-step input sequence $x_1 = (1, 0)$, $x_2 = (0, 1)$, $x_3 = (1, 1)$, starting from $h_0 = (0, 0)$.

**Step 1c — compute $h_1$ by hand.** $z_1 = x_1\cdot \mathbf{W}_{xh} + h_0\cdot \mathbf{W}_{hh} + \mathbf{b}_h = (1,0)\cdot \mathbf{W}_{xh} + (0,0)\cdot \mathbf{W}_{hh} + (0.0, 0.1)$. The first term: $(1\times 0.5 + 0\times 0.1, 1\times (-0.3) + 0\times 0.8) = (0.5, -0.3)$. The second term is `(0,0)` since $h_0 = (0,0)$. Adding the bias: $z_1 = (0.5 + 0.0, -0.3 + 0.1) = (0.5, -0.2)$. Then $h_1 = \tanh (z_1) = (\tanh (0.5), \tanh (-0.2)) = (0.462117, -0.197375)$.

**Step 1d — compute $h_2$ by hand, now using the *nonzero* previous hidden state.** $z_2 = x_2\cdot \mathbf{W}_{xh} + h_1\cdot \mathbf{W}_{hh} + \mathbf{b}_h$. First term ($x_2=(0,1)$): $(0\times 0.5 + 1\times 0.1, 0\times (-0.3) + 1\times 0.8) = (0.1, 0.8)$. Second term ($h_1=(0.462117,-0.197375)$): $(0.462117\times 0.2 + (-0.197375)\times (-0.1), 0.462117\times 0.1 + (-0.197375)\times 0.3) = (0.092423 + 0.019738, 0.046212 - 0.059213) = (0.112161, -0.013001)$. Sum plus bias: $z_2 = (0.1 + 0.112161 + 0.0, 0.8 - 0.013001 + 0.1) = (0.212161, 0.886999)$. Then $h_2 = \tanh (z_2) = (0.209034, 0.709908)$.

**Step 1e — compute $h_3$ the same way.** With $x_3 = (1,1)$ and $h_2 = (0.209034, 0.709908)$, the identical two-term-plus-bias recipe (carried out in code below) gives $z_3 = (0.570816, 0.833876)$ and $h_3 = \tanh (z_3) = (0.515958, 0.682552)$.

Notice the pattern: $h_1$ only reflects $x_1$ (since $h_0$ was zero); $h_2$ reflects both $x_1$ (indirectly, through $h_1$) and $x_2$ (directly); $h_3$ reflects all three inputs, with $x_1$'s influence having been transformed twice by $\mathbf{W}_{hh}$ on its way there. This is exactly what "memory" means for an RNN: information from step `1` doesn't vanish, but it does get repeatedly reprocessed by the same recurrence, which is both the mechanism that lets the network use long-range context and — as Step 2 shows — the mechanism that makes long-range context hard to *learn from*.

### Step 2: The Vanishing Gradient Problem, Revisited for Sequences

**Step 2a — recall the mechanism from Part 4.** [Activation Functions](../04-neural-networks/03-activation-functions.md) showed that backpropagating through `n` stacked $\tanh $ (or sigmoid) layers multiplies `n` derivative factors together, each bounded well below `1`, so the gradient shrinks geometrically with depth. An RNN unrolled over $T$ time steps is, from backpropagation's point of view, *exactly* a $T$-layer deep network — [Backpropagation](../04-neural-networks/02-backpropagation.md)'s chain-rule recursion applies unchanged, just walking backward through time instead of backward through layers. This unrolled-network view is called **backpropagation through time (BPTT)**.

**Step 2b — why it's worse for RNNs specifically.** In a normal feedforward network, the number of layers is a fixed architectural choice, typically a few dozen at most. In an RNN, the "depth" for BPTT purposes is the *sequence length* — and sequence length is a property of the *data*, not a design choice, so a paragraph of `100` words or a time series of `1,000` observations forces gradients to backpropagate through `100` or `1,000` copies of the same $\tanh $ derivative and the same weight matrix $\mathbf{W}_{hh}$. Because the *same* $\mathbf{W}_{hh}$ is reused at every step (Step 1's weight sharing), the gradient with respect to an early hidden state involves $\mathbf{W}_{hh}$ raised to a power close to the sequence length, so if $\mathbf{W}_{hh}$'s dominant eigenvalue is even slightly less than `1`, the gradient shrinks exponentially in sequence length, not merely in network depth — dependencies more than a few dozen steps back become, in practice, invisible to gradient-based learning. (The mirror-image failure, exploding gradients when $\mathbf{W}_{hh}$'s eigenvalues exceed `1`, is the same phenomenon [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md) covered for deep feedforward nets, and is standardly handled in RNN training with **gradient clipping**.)

**Step 2c — the consequence.** A vanilla RNN can technically represent arbitrarily long dependencies, but in practice its gradients make it nearly impossible to *learn* dependencies spanning more than roughly 10–20 steps — a well-documented empirical and theoretical finding (Bengio, Simard, and Frasconi, 1994, and Hochreiter's 1991 thesis, both already cited in Part 4). This motivated a redesign of the recurrent cell itself, rather than a training trick, to give gradients a path that does not have to pass through a repeated $\tanh $-and-matrix-multiply squeeze at every step — which is exactly what the LSTM below provides.

### Step 3: The LSTM Cell, Derived and Worked Step by Step

**Step 3a — the core idea.** The **Long Short-Term Memory (LSTM)** cell, introduced by Hochreiter and Schmidhuber (1997), adds a second recurrent quantity alongside the hidden state: a **cell state** $c_t$, which is updated mostly *additively* rather than by repeated multiplication through a saturating nonlinearity. Three **gates** — vectors of values in `(0,1)`, each produced by a sigmoid, acting as "how much of this to let through" — control what enters, leaves, and is forgotten from the cell state at each step. Because sigmoid gates can sit near `1` for as long as needed, the cell state can carry information across many time steps with comparatively little decay, giving gradients a much shorter, more direct path than the vanilla RNN's repeated $\tanh $ chain.

**Step 3b — the four gate/candidate equations.** At each time step, given the current input $x_t$ and previous hidden state $h_{t-1}$ (concatenated as $[h_{t-1}, x_t]$):


$$
forget gate:      f_t = \sigma (\mathbf{W}_{f} \cdot  [h_{t-1}, x_t] + b_f)
input gate:       i_t = \sigma (\mathbf{W}_{i} \cdot  [h_{t-1}, x_t] + b_i)
candidate cell:   c̃_t = \tanh (\mathbf{W}_{c} \cdot  [h_{t-1}, x_t] + b_c)
output gate:      o_t = \sigma (\mathbf{W}_{o} \cdot  [h_{t-1}, x_t] + b_o)
$$


**Step 3c — combine into the new cell state and hidden state.**


$$
c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t
h_t = o_t ⊙ \tanh (c_t)
$$


where `⊙` is elementwise multiplication. Reading this in plain language: the **forget gate** $f_t$ decides how much of the *old* cell state to keep ($f_t \approx  1$ keeps it, $f_t \approx  0$ discards it); the **input gate** $i_t$ decides how much of the *new candidate information* $c̃_t$ to write in; the new cell state $c_t$ is a gated blend of "keep some of the old" and "write in some of the new" — a sum, not a repeated multiplicative squashing, which is exactly the change that helps gradients survive many steps. The **output gate** $o_t$ then decides how much of the (squashed) cell state to actually expose as the hidden state $h_t$ that gets passed on and used for predictions.

**Step 3d — set up a tiny concrete example.** Input dimension `2`, hidden dimension `2`, one time step, with $x_t = (1.0, 0.5)$, $h_{t-1} = (0.1, -0.2)$, $c_{t-1} = (0.3, 0.0)$, and weight matrices (each row is one hidden unit's weights over $[h_{t-1}, x_t]$, a 4-dimensional concatenation):


$$
\mathbf{W}_{f} = [[0.1, 0.2, 0.3, -0.1], [0.05, -0.2, 0.1, 0.2]]     b_f = [0.0, 0.1]
\mathbf{W}_{i} = [[0.2, -0.1, 0.1, 0.3], [-0.1, 0.2, 0.2, 0.1]]      b_i = [0.0, 0.0]
\mathbf{W}_{c} = [[0.3, 0.1, -0.2, 0.1], [0.1, 0.3, 0.1, -0.2]]      b_c = [0.1, 0.12]
\mathbf{W}_{o} = [[0.1, 0.1, 0.2, 0.2], [0.2, -0.1, 0.1, 0.1]]       b_o = [0.0, 0.1]
$$


The concatenated input to every gate is $[h_{t-1}, x_t] = (0.1, -0.2, 1.0, 0.5)$.

**Step 3e — compute the forget gate.** Row 1 of $W_f$: $0.1\times 0.1 + 0.2\times (-0.2) + 0.3\times 1.0 + (-0.1)\times 0.5 = 0.01 - 0.04 + 0.3 - 0.05 = 0.22$, plus $b_f[0]=0.0$, giving pre-activation `0.22`. Row 2: $0.05\times 0.1 + (-0.2)\times (-0.2) + 0.1\times 1.0 + 0.2\times 0.5 = 0.005 + 0.04 + 0.1 + 0.1 = 0.245$, plus $b_f[1]=0.1$, giving `0.345`. So $f_t = \sigma ((0.22, 0.345)) = (0.554779, 0.585405)$.

**Step 3f — compute the input gate and candidate cell state.** By the identical dot-product-plus-bias procedure: pre-activations for $i_t$ are `(0.29, 0.20)`, giving $i_t = \sigma ((0.29, 0.20)) = (0.571996, 0.549834)$. Pre-activations for $c̃_t$ are $(-0.04, 0.07)$, giving $c̃_t = \tanh ((-0.04, 0.07)) = (-0.039979, 0.069886)$.

**Step 3g — combine into the new cell state.** $c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t$. First component: $0.554779\times 0.3 + 0.571996\times (-0.039979) = 0.166434 - 0.022869 = 0.143566$. Second component: $0.585405\times 0.0 + 0.549834\times 0.069886 = 0.0 + 0.038426 = 0.038426$. So $c_t = (0.143566, 0.038426)$.

**Step 3h — compute the output gate and final hidden state.** Pre-activations for $o_t$ are `(0.29, 0.29)` (both components happen to coincide for this particular weight choice), giving $o_t = \sigma ((0.29, 0.29)) = (0.571996, 0.571996)$. Then $\tanh (c_t) = (\tanh (0.143566), \tanh (0.038426)) = (0.142588, 0.038407)$, and $h_t = o_t ⊙ \tanh (c_t) = (0.571996\times 0.142588, 0.571996\times 0.038407) = (0.081560, 0.021968)$.

**Step 3i — collect the result.** $f_t = (0.554779, 0.585405)$, $i_t = (0.571996, 0.549834)$, $c̃_t = (-0.039979, 0.069886)$, $c_t = (0.143566, 0.038426)$, $o_t = (0.571996, 0.571996)$, $h_t = (0.081560, 0.021968)$ — every one of these six vectors is verified against both a from-scratch NumPy implementation and `torch.nn.LSTM` below, matching to the displayed precision.

### Step 4: GRU, Briefly Compared

**Step 4a — the simplification.** The **Gated Recurrent Unit (GRU)**, introduced by Cho et al. (2014), keeps the LSTM's core insight — gates controlling what to keep versus overwrite — but merges the cell state and hidden state into one vector and uses only two gates instead of three:


$$
update gate:  z_t = \sigma (\mathbf{W}_{\mathbf{z}} \cdot  [h_{t-1}, x_t] + b_z)
reset gate:   r_t = \sigma (\mathbf{W}_{r} \cdot  [h_{t-1}, x_t] + b_r)
candidate:    h̃_t = \tanh (\mathbf{W}_{h} \cdot  [r_t ⊙ h_{t-1}, x_t] + b_h)
new hidden:   h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t
$$


**Step 4b — the correspondence to LSTM.** The **update gate** $z_t$ plays a role that blends the LSTM's forget and input gates into one: $(1-z_t)$ decides how much of the old hidden state to keep, and $z_t$ decides how much of the new candidate to write in — a single knob instead of two independently-learned ones. The **reset gate** $r_t$ decides how much of the previous hidden state to use when computing the new candidate $h̃_t$, a role with no direct LSTM analogue. With one fewer gate and no separate cell state, a GRU has roughly `25%` fewer parameters than an LSTM of the same hidden size, trains slightly faster, and in practice performs comparably to LSTM on many tasks — though which one wins is data- and task-dependent, and both remain standard baselines, with LSTM often preferred when the very longest dependencies matter most and GRU preferred when parameter or compute budget is tighter.

## Where This Is Used in Machine Learning

Recurrent networks were, for roughly two decades (mid-1990s through the late 2010s), the default architecture for any sequential task: machine translation, speech recognition, text generation, time-series forecasting, and the sequence encoders inside early neural search and recommendation systems all relied on LSTM or GRU cells, often in bidirectional or stacked configurations. Sequence-to-sequence (encoder-decoder) architectures built from LSTMs were also the direct predecessor to — and motivation for — the **attention mechanism** in the next chapter: a fixed-size hidden state as the *only* channel through which an encoder can pass information to a decoder becomes a severe bottleneck for long sequences, which is precisely the problem attention was invented to solve. Recurrent networks have since been substantially displaced by transformers (Part 5's next chapter and all of Part 6) for most large-scale text and sequence tasks, because transformers parallelize across the sequence dimension during training (no step-by-step dependency) where RNNs cannot — but RNN-style recurrence persists in resource-constrained settings (on-device speech and time-series models), in some state-space-model successors, and as the conceptual scaffolding — hidden state, gating, and the vanishing-gradient story — that this book leans on when explaining why the transformer's design choices exist at all.

## Diagrams

```mermaid
flowchart LR
    h0["h0 = (0,0)"] --> C1["RNN cell"]
    x1["x1 = (1,0)"] --> C1
    C1 --> h1["h1 = (0.4621,-0.1974)"]
    h1 --> C2["RNN cell (same weights)"]
    x2["x2 = (0,1)"] --> C2
    C2 --> h2["h2 = (0.2090,0.7099)"]
    h2 --> C3["RNN cell (same weights)"]
    x3["x3 = (1,1)"] --> C3
    C3 --> h3["h3 = (0.5160,0.6826)"]
```

```mermaid
flowchart TD
    subgraph LSTM["LSTM cell, one time step"]
        direction TB
        HX["[h_(t-1), x_t]"] --> F["forget gate f_t = sigma(...)  = (0.5548,0.5854)"]
        HX --> I["input gate i_t = sigma(...) = (0.5720,0.5498)"]
        HX --> CT["candidate c~_t = tanh(...) = (-0.0400,0.0699)"]
        HX --> O["output gate o_t = sigma(...) = (0.5720,0.5720)"]
        Cprev["c_(t-1) = (0.3,0.0)"] --> F
        F -->|"f_t (x) c_(t-1)"| Cnew["c_t = (0.1436,0.0384)"]
        I -->|"i_t (x) c~_t"| Cnew
        Cnew -->|"tanh(c_t)"| Tanh["tanh(c_t) = (0.1426,0.0384)"]
        Tanh --> Hnew["h_t = o_t (x) tanh(c_t) = (0.0816,0.0220)"]
        O --> Hnew
    end
```

```mermaid
flowchart LR
    subgraph LSTM_S["LSTM: 3 gates, separate cell state"]
        direction TB
        L1["forget gate + input gate + output gate"]
        L2["cell state c_t and hidden state h_t are separate vectors"]
    end
    subgraph GRU_S["GRU: 2 gates, merged state"]
        direction TB
        G1["update gate + reset gate"]
        G2["only one state vector h_t (no separate cell state)"]
    end
    LSTM_S -.fewer gates, merged state.-> GRU_S
```

## From-Scratch Implementation

A vanilla RNN cell and an LSTM cell, implemented directly in NumPy and run on the exact sequences and weights worked by hand above.

```python
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def rnn_cell(x, h_prev, Wxh, Whh, bh):
    z = x @ Wxh + h_prev @ Whh + bh
    h = np.tanh(z)
    return z, h


def lstm_cell(x, h_prev, c_prev, Wf, bf, Wi, bi, Wc, bc, Wo, bo):
    concat = np.concatenate([h_prev, x])
    f = sigmoid(Wf @ concat + bf)
    i = sigmoid(Wi @ concat + bi)
    c_tilde = np.tanh(Wc @ concat + bc)
    c = f * c_prev + i * c_tilde
    o = sigmoid(Wo @ concat + bo)
    h = o * np.tanh(c)
    return f, i, c_tilde, c, o, h


# --- vanilla RNN over 3 time steps ---
Wxh = np.array([[0.5, -0.3], [0.1, 0.8]])
Whh = np.array([[0.2, 0.1], [-0.1, 0.3]])
bh = np.array([0.0, 0.1])

h = np.array([0.0, 0.0])
xs = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])]
for t, x in enumerate(xs, start=1):
    z, h = rnn_cell(x, h, Wxh, Whh, bh)
    print(f"t={t}: z={z}, h={h}")

# --- LSTM, one time step ---
Wf = np.array([[0.1, 0.2, 0.3, -0.1], [0.05, -0.2, 0.1, 0.2]])
bf = np.array([0.0, 0.1])
Wi = np.array([[0.2, -0.1, 0.1, 0.3], [-0.1, 0.2, 0.2, 0.1]])
bi = np.array([0.0, 0.0])
Wc = np.array([[0.3, 0.1, -0.2, 0.1], [0.1, 0.3, 0.1, -0.2]])
bc = np.array([0.1, 0.12])
Wo = np.array([[0.1, 0.1, 0.2, 0.2], [0.2, -0.1, 0.1, 0.1]])
bo = np.array([0.0, 0.1])

x_t = np.array([1.0, 0.5])
h_prev = np.array([0.1, -0.2])
c_prev = np.array([0.3, 0.0])

f, i, c_tilde, c, o, h_lstm = lstm_cell(x_t, h_prev, c_prev, Wf, bf, Wi, bi, Wc, bc, Wo, bo)
print(f"\nLSTM: f={f}, i={i}, c_tilde={c_tilde}")
print(f"LSTM: c={c}, o={o}, h={h_lstm}")
```

Output:


$$
t=1: \mathbf{z}=[ 0.5 -0.2], h=[ 0.46211716 -0.19737532]
t=2: \mathbf{z}=[0.21216096 0.88699912], h=[0.20903397 0.70990837]
t=3: \mathbf{z}=[0.57081596 0.83387591], h=[0.51595827 0.6825517 ]

LSTM: f=[0.55477924 0.58540457], i=[0.57199613 0.549834  ], c_{tilde}=[-0.03997868  0.06988589]
LSTM: c=[0.14356612 0.03842564], o=[0.57199613 0.57199613], h=[0.08155969 0.02196851]
$$


Every value matches the hand-derived numbers in Steps 1 and 3 exactly.

## Library Implementation

The same vanilla RNN sequence and LSTM step reproduced with `torch.nn.RNN` and `torch.nn.LSTM`, with weights pinned to match the hand example exactly, plus `torch.nn.GRU` shown with default initialization to demonstrate the API (a hand-matched GRU example is left as an exercise below).

```python
import numpy as np
import torch
import torch.nn as nn

Wxh = np.array([[0.5, -0.3], [0.1, 0.8]])
Whh = np.array([[0.2, 0.1], [-0.1, 0.3]])
bh = np.array([0.0, 0.1])

rnn = nn.RNN(input_size=2, hidden_size=2, batch_first=True, nonlinearity="tanh")
with torch.no_grad():
    rnn.weight_ih_l0.copy_(torch.from_numpy(Wxh.T))
    rnn.weight_hh_l0.copy_(torch.from_numpy(Whh.T))
    rnn.bias_ih_l0.copy_(torch.from_numpy(bh))
    rnn.bias_hh_l0.zero_()

xs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
seq = torch.from_numpy(xs).unsqueeze(0)
h0 = torch.zeros(1, 1, 2)
out, hn = rnn(seq, h0)
print("torch.nn.RNN hidden states per step:\n", out.detach().numpy().squeeze())

# LSTM: build combined weights matching the hand-derived gate weights (PyTorch gate order i,f,g,o)
Wf = np.array([[0.1, 0.2, 0.3, -0.1], [0.05, -0.2, 0.1, 0.2]])
bf = np.array([0.0, 0.1])
Wi = np.array([[0.2, -0.1, 0.1, 0.3], [-0.1, 0.2, 0.2, 0.1]])
bi = np.array([0.0, 0.0])
Wc = np.array([[0.3, 0.1, -0.2, 0.1], [0.1, 0.3, 0.1, -0.2]])
bc = np.array([0.1, 0.12])
Wo = np.array([[0.1, 0.1, 0.2, 0.2], [0.2, -0.1, 0.1, 0.1]])
bo = np.array([0.0, 0.1])

Wf_h, Wf_x = Wf[:, :2], Wf[:, 2:]
Wi_h, Wi_x = Wi[:, :2], Wi[:, 2:]
Wc_h, Wc_x = Wc[:, :2], Wc[:, 2:]
Wo_h, Wo_x = Wo[:, :2], Wo[:, 2:]

weight_ih = np.concatenate([Wi_x, Wf_x, Wc_x, Wo_x], axis=0)
weight_hh = np.concatenate([Wi_h, Wf_h, Wc_h, Wo_h], axis=0)
bias_ih = np.concatenate([bi, bf, bc, bo])
bias_hh = np.zeros(8)

lstm = nn.LSTM(input_size=2, hidden_size=2, batch_first=True)
with torch.no_grad():
    lstm.weight_ih_l0.copy_(torch.from_numpy(weight_ih))
    lstm.weight_hh_l0.copy_(torch.from_numpy(weight_hh))
    lstm.bias_ih_l0.copy_(torch.from_numpy(bias_ih))
    lstm.bias_hh_l0.copy_(torch.from_numpy(bias_hh))

x_t = torch.tensor([1.0, 0.5]).reshape(1, 1, 2)
h_prev = torch.tensor([0.1, -0.2]).reshape(1, 1, 2)
c_prev = torch.tensor([0.3, 0.0]).reshape(1, 1, 2)
out_lstm, (hn_lstm, cn_lstm) = lstm(x_t, (h_prev, c_prev))
print("\ntorch.nn.LSTM h:", hn_lstm.detach().numpy().squeeze())
print("torch.nn.LSTM c:", cn_lstm.detach().numpy().squeeze())

# GRU: demonstrate the API and shapes on the same 3-step sequence (default random init)
torch.manual_seed(0)
gru = nn.GRU(input_size=2, hidden_size=2, batch_first=True)
out_gru, hn_gru = gru(seq)
print("\ntorch.nn.GRU output shape:", out_gru.shape)
print("torch.nn.GRU final hidden state:", hn_gru.detach().numpy().squeeze())
```

Output:


$$
`torch.nn.RNN hidden states per step:
 [[ 0.46211717 -0.19737534]
 [ 0.20903398  0.70990837]
 [ 0.5159583   0.68255174]]

torch.nn.LSTM h: [0.0815597 0.0219685]
torch.nn.LSTM c: [0.14356613 0.03842563]

torch.nn.GRU output shape: torch.Size([1, 3, 2])
torch.nn.GRU final hidden state: [-0.6195901 -0.646909 ]`
$$


`torch.nn.RNN` reproduces the hand-derived hidden states from Step 1 to five decimal places, and `torch.nn.LSTM`, once its combined gate weights are arranged in PyTorch's `[input, forget, cell, output]` gate order, reproduces the hand-derived $h$ and $c$ from Step 3 to five decimal places — confirming both derivations against a production implementation. The GRU line uses PyTorch's default random initialization purely to show the module's input/output shapes, since Step 4 only compares GRU to LSTM conceptually rather than hand-deriving a matched numeric example.

## Exercises

1. **Hand-compute one RNN hidden-state update.** Given $\mathbf{W}_{xh} = [[1,0],[0,1]]$, $\mathbf{W}_{hh} = [[0.5,0],[0,0.5]]$, $\mathbf{b}_h = [0.1,-0.1]$, previous hidden state $h_{prev} = (0.2, 0.3)$, and input $\mathbf{x} = (0.5, -0.5)$, compute $\mathbf{z}$ and the new hidden state $h = \tanh (\mathbf{z})$.
   **Answer:** $\mathbf{z} = \mathbf{x}\cdot \mathbf{W}_{xh} + h_{prev}\cdot \mathbf{W}_{hh} + \mathbf{b}_h$. First term: $(0.5\times 1+(-0.5)\times 0, 0.5\times 0+(-0.5)\times 1) = (0.5,-0.5)$. Second term: $(0.2\times 0.5+0.3\times 0, 0.2\times 0+0.3\times 0.5) = (0.1, 0.15)$. Sum plus bias: $\mathbf{z} = (0.5+0.1+0.1, -0.5+0.15-0.1) = (0.7, -0.45)$. $h = \tanh ((0.7,-0.45)) = (0.604368, -0.421899)$ (verified: `np.tanh([0.7,-0.45])`).

2. **Why does BPTT make vanishing gradients worse for RNNs than for a fixed-depth feedforward network?** Explain in 2-3 sentences, referencing $\mathbf{W}_{hh}$ and sequence length.
   **Answer:** A feedforward network's depth is a fixed design choice (typically tens of layers); an RNN unrolled over a sequence of length $T$ is, for backpropagation purposes, a $T$-layer network, and $T$ is set by the data, not the architect — a long document or time series can force gradients through hundreds or thousands of steps. Because the *same* $\mathbf{W}_{hh}$ and the same $\tanh $ derivative are reused at every step, the gradient with respect to an early hidden state scales roughly with $\mathbf{W}_{hh}$ raised to a power close to $T$; if $\mathbf{W}_{hh}$'s dominant eigenvalue is even slightly below `1`, this shrinks exponentially in $T$, making dependencies more than a few dozen steps back effectively untrainable by gradient descent alone.

3. **Trace one LSTM gate's role.** In the worked LSTM example (Step 3), $c_{t-1} = (0.3, 0.0)$ and $f_t = (0.554779, 0.585405)$. Without recomputing the whole cell, state in words what the first component of $f_t ⊙ c_{t-1}$ represents, and compute its numeric value.
   **Answer:** $f_t$'s first component (`0.554779`) is "how much of the *old* cell-state value in dimension 1 to keep going forward" — since it's roughly `0.55`, a little over half of the old value survives. Numerically, $f_t[0] \times  c_{t-1}[0] = 0.554779 \times  0.3 = 0.166434$ — this is the "kept old information" term that gets added to the "new candidate information" term ($i_t ⊙ c̃_t$) in Step 3g to produce $c_t[0] = 0.143566$ (the small drop from `0.166434` to `0.143566` comes from the candidate term contributing a *negative* $-0.022869$, i.e. $i_t[0] \times  c̃_t[0] = 0.571996 \times  (-0.039979)$).

4. **Coding exercise.** Extend the $From-Scratch Implementation$'s vanilla-RNN loop to run for a 4th time step with $x_4 = (0.5, 0.5)$, continuing from $h_3$, and print $h_4$. Then verify your result agrees with `torch.nn.RNN` by extending the sequence in the Library Implementation code the same way.
   **Answer:** Continuing the NumPy loop with $x_4 = (0.5, 0.5)$ after $h_3 = (0.515958, 0.682552)$ gives $h_4 = (0.322949, 0.541561)$ (verified: `np.tanh(np.array([0.5,0.5])@Wxh + h3@Whh + bh)`). Running the same 4-step sequence through the weight-matched `torch.nn.RNN` from the Library Implementation reproduces this value to five decimal places, confirming the extension is consistent with both the hand derivation and PyTorch's implementation.

## Key Takeaways

- An RNN processes a sequence one element at a time, updating a shared hidden state $h_t = \tanh (x_t\cdot \mathbf{W}_{xh} + h_{t-1}\cdot \mathbf{W}_{hh} + \mathbf{b}_h)$ with the *same* weights reused at every time step — hand-computed over 3 steps above, giving $h_1=(0.4621,-0.1974)$, $h_2=(0.2090,0.7099)$, $h_3=(0.5160,0.6826)$.
- Backpropagation through time (BPTT) treats an unrolled RNN as a feedforward network with as many layers as time steps, so vanishing (or exploding) gradients — already introduced in Part 4 — are worse for RNNs specifically because sequence length, not a fixed architectural depth, sets how many times the same weight matrix and the same saturating nonlinearity are chained together.
- LSTM adds a cell state updated mostly additively ($c_t = f_t⊙c_{t-1} + i_t⊙c̃_t$), controlled by forget, input, and output gates, giving gradients a path that survives many more time steps than a vanilla RNN's repeated $\tanh $ chain — hand-derived and verified for one time step to give $h_t=(0.0816,0.0220)$.
- GRU merges the cell and hidden states and uses only two gates (update, reset) instead of three, trading a small amount of expressiveness for fewer parameters and comparable empirical performance on many tasks.
- Recurrent networks' single-hidden-state bottleneck between an encoder and decoder is the direct motivation for the attention mechanism in the next chapter.

## Further Reading

- **Hochreiter and Schmidhuber, "Long Short-Term Memory" (*Neural Computation*, 1997)** — the original LSTM paper.
- **Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation" (EMNLP, 2014)** — introduces the GRU and the encoder-decoder framing that the next chapter's bottleneck problem builds on directly.
- **Christopher Olah, "Understanding LSTM Networks" (colah.github.io, 2015)** — a widely-cited, diagram-heavy walkthrough of the LSTM gating mechanism, complementary to the algebraic derivation above.
- **Bengio, Simard, and Frasconi, "Learning Long-Term Dependencies with Gradient Descent is Difficult" (IEEE Trans. Neural Networks, 1994)** — already cited in Part 4; the foundational analysis of why vanishing gradients specifically afflict long sequences.
- **The PyTorch `torch.nn.LSTM` and `torch.nn.GRU` documentation** (pytorch.org/docs/stable/generated/torch.nn.LSTM.html) — exact gate ordering and weight-matrix layout conventions, used directly in the Library Implementation above.
