# The Attention Mechanism

## Intuition

The previous chapter's sequence-to-sequence RNNs (an encoder LSTM reading an input sequence, a decoder LSTM generating an output sequence from it) had one specific weakness built into their design: the *entire* input sequence — a sentence of `3` words or `30` — had to be compressed into a single, fixed-size hidden state vector before the decoder could use any of it. This is the **bottleneck problem**: no matter how long or information-rich the input, the encoder must squeeze everything relevant through one vector of, say, `512` numbers, and the decoder can only ever see that one summary, never the original sequence directly. In practice, this made long sequences degrade badly — a translation model, asked to translate the *first* word of a long sentence, might already have lost track of it by the time the encoder finished reading to the end and produced its one summary vector.

**Attention**, introduced by Bahdanau et al. (2014) and refined into the form used everywhere today by Vaswani et al. (2017, "Attention Is All You Need"), removes the bottleneck entirely: instead of forcing the decoder to work from a single summary vector, attention lets the decoder look back at *every* position in the input sequence at every step, and lets it decide — dynamically, based on what it currently needs — how much weight to give each position. It does this using three learned roles for every element in a sequence: a **query** (what am I currently looking for?), a **key** (what do I contain, for matching purposes?), and a **value** (what do I actually contribute if selected?). This chapter derives the query/key/value formulation and the exact arithmetic of **scaled dot-product attention** by hand on a tiny 3-token example — the single most important derivation for everything that follows in this book, since Part 5's next chapter (Transformers) and all of Part 6 (LLMs) build directly on the mechanics worked out here without re-deriving them.

## The Math

### Step 1: The Bottleneck Problem, Made Concrete

**Step 1a — the encoder-decoder setup.** In the previous chapter's sequence-to-sequence framing, an encoder RNN processes an input sequence $x_1, \dots, x_T$ one token at a time, producing hidden states $h_1, \dots, h_T$, and passes only the *final* hidden state $h_T$ to the decoder as its entire summary of the input. The decoder then generates its output one token at a time, using $h_T$ (and its own evolving hidden state) as its only window into what the input said.

**Step 1b — why this fails for long sequences.** $h_T$ has a fixed size regardless of $T$ — whether the input is `5` tokens or `50`, the decoder gets the same number of floating-point values to work with. Information about early tokens must survive being repeatedly overwritten as the encoder processes tokens `2, 3, ..., T`, exactly the same repeated-transformation-through-many-steps problem the previous chapter's vanishing-gradient discussion identified — except here the damage happens even during a perfect forward pass, not only during backpropagation: there is only so much any fixed-size vector can represent, so early-token information is *structurally* squeezed out as more tokens are folded in, independent of any gradient issues.

**Step 1c — the fix, stated before it's derived.** Instead of collapsing all encoder hidden states into one vector and discarding the rest, keep *all* of them ($h_1, \dots, h_T$), and let the decoder, at each step, compute a weighted combination of all of them — with the weights computed dynamically based on what the decoder currently needs. This weighted combination *is* attention; Steps 2–3 derive exactly how those weights are computed.

### Step 2: Query, Key, Value — Derived

**Step 2a — the matching problem, in plain language.** At each point where attention is applied, there is one vector representing "what information is needed right now" (call it a **query**, $q$) and a set of vectors representing "candidate pieces of information available to attend to" (each with a **key** $k$, used only for matching, and a **value** $\mathbf{v}$, used only for the actual content contributed if selected). The core operation is: compare the query against every key to get a relevance score per candidate, turn those scores into weights that sum to `1`, and use those weights to combine the values.

**Step 2b — why separate keys and values at all.** It might seem simpler to compare the query directly against the values and skip keys entirely — but separating "what to match against" (key) from "what to actually retrieve" (value) lets the network learn different representations for each role: a token's key can encode "here's how to find me" while its value encodes "here's what I actually offer once found," and these can be entirely different vectors, each learned by its own weight matrix. In the transformer (next chapter), every token in a sequence produces its own query, key, and value via three learned linear projections $\mathbf{Q} = XW_Q$, $\mathbf{K} = XW_K$, $\mathbf{V} = XW_V$ — but the arithmetic of "how do Q, K, V combine into an output" is identical regardless of whether Q/K/V come from a linear projection or are given directly, so this chapter's worked example uses small, directly-specified Q/K/V matrices to make every number traceable by hand.

**Step 2c — the scaled dot-product attention formula.** Given a query matrix $\mathbf{Q}$ (one query per row), a key matrix $\mathbf{K}$, and a value matrix $\mathbf{V}$ (all with matching numbers of rows for the "candidates" they represent, keys and values sharing the same rows since each candidate has one key and one value):


$$
Attention(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax} (\mathbf{Q}\mathbf{K}^T / \\sqrt {d_k} ) \mathbf{V}
$$


where $d_k$ is the dimensionality of each query/key vector. Reading this left to right: `QKᵀ` computes every query's dot product with every key (an attention "compatibility score" per pair), dividing by $\\sqrt {d_k} $ rescales those scores (Step 3d explains why), $\text{softmax} $ turns each query's row of scores into a probability distribution over the candidates (weights that are non-negative and sum to `1`, exactly as in [Loss Functions](../04-neural-networks/04-loss-functions.md)'s softmax for classification), and multiplying by $\mathbf{V}$ produces, for each query, a weighted average of all the values, weighted by how relevant each was.

### Step 3: Scaled Dot-Product Attention, Worked by Hand

**Step 3a — set up a tiny concrete example.** Three tokens, $d_k = 4$ for queries and keys, $d_v = 2$ for values. Take $\mathbf{Q} = \mathbf{K}$ (a simplifying but not required choice — self-attention, where every token attends to every token including itself, does exactly this) and a separate, explicitly-chosen $\mathbf{V}$:


$$
\mathbf{Q} = \mathbf{K} =                         \mathbf{V} =
 1  0  1  0                      1  2
 0  1  0  1                      3  4
 1  1  0  0                      5  6
$$


Row `1` of $\mathbf{Q}$/$\mathbf{K}$ represents token `1`'s query and key vectors; row `1` of $\mathbf{V}$ is token `1`'s value vector, and so on.

**Step 3b — compute the raw scores `QKᵀ`.** Entry `(i,j)` of `QKᵀ` is the dot product of query `i` with key $j$. For `(1,1)`: $Q_1 \cdot  K_1 = (1)(1)+(0)(0)+(1)(1)+(0)(0) = 2$. For `(1,2)`: $Q_1 \cdot  K_2 = (1)(0)+(0)(1)+(1)(0)+(0)(1) = 0$. For `(1,3)`: $Q_1 \cdot  K_3 = (1)(1)+(0)(1)+(1)(0)+(0)(0) = 1$. Computing every entry the same way (verified in code below) gives the full $3\times 3$ score matrix:


$$
\mathbf{Q}\mathbf{K}^T =
2  0  1
0  2  1
1  1  2
$$


Each row `i` holds token `i`'s query's raw compatibility with every token's key, including its own (the diagonal `2, 2, 2` — every token matches itself most strongly here, since $\mathbf{Q}=\mathbf{K}$ and each row of $\mathbf{Q}$ has squared norm `2`).

**Step 3c — scale by $\\sqrt {d_k} $.** $d_k = 4$, so $\\sqrt {d_k}  = 2$. Dividing every entry of `QKᵀ` by `2`:


$$
\mathbf{Q}\mathbf{K}^T/\\sqrt {d_k}  =
1.0   0.0   0.5
0.0   1.0   0.5
0.5   0.5   1.0
$$


**Step 3d — why scale at all.** Dot products grow in magnitude with $d_k$, roughly proportional to $\\sqrt {d_k} $ for random unit-scale vectors — with larger $d_k$ (a real transformer uses $d_k = 64$ or more per head), unscaled scores can become large enough that softmax (Step 3e) saturates: its largest input dominates so completely that the resulting distribution becomes nearly one-hot, gradients through softmax become tiny (echoing the saturation behavior from [Activation Functions](../04-neural-networks/03-activation-functions.md)), and the model struggles to learn nuanced attention patterns. Dividing by $\\sqrt {d_k} $ keeps the scores' variance roughly constant regardless of dimensionality, keeping softmax in a well-behaved regime.

**Step 3e — apply softmax, row by row.** For row `1`, `[1.0, 0.0, 0.5]`: $\text{softmax} $ exponentiates each entry and normalizes by their sum. $e^1.0 = 2.718282$, $e^0.0 = 1.0$, $e^0.5 = 1.648721$; sum $= 5.367003$. Weights: $2.718282/5.367003 = 0.506480$, $1.0/5.367003 = 0.186324$, $1.648721/5.367003 = 0.307196$. These three numbers are token `1`'s **attention weights** over the three tokens — they are non-negative and sum to `1` ($0.506480 + 0.186324 + 0.307196 = 1.000000$). Applying the identical procedure to rows `2` and `3` (verified in code below) gives the full weight matrix:


$$
attention weights =
0.506480  0.186324  0.307196
0.186324  0.506480  0.307196
0.274069  0.274069  0.451863
$$


Row `1`'s largest weight (`0.506480`) is on token `1` itself, matching the diagonal-dominance already visible in the raw scores; row `3` is more evenly split (`0.274, 0.274, 0.452`) since token `3`'s query is equally compatible with tokens `1` and `2`.

**Step 3f — compute the weighted sum of values.** The output for token `1` is $weights_1 \cdot  \mathbf{V} = 0.506480\times (1,2) + 0.186324\times (3,4) + 0.307196\times (5,6)$. First coordinate: $0.506480\times 1 + 0.186324\times 3 + 0.307196\times 5 = 0.506480 + 0.558972 + 1.535980 = 2.601432$. Second coordinate: $0.506480\times 2 + 0.186324\times 4 + 0.307196\times 6 = 1.012960 + 0.745296 + 1.843176 = 3.601432$. So token `1`'s attention output is `(2.601432, 3.601432)`. Repeating for tokens `2` and `3` (verified below) gives the full $3\times 2$ output:


$$
Attention(\mathbf{Q},\mathbf{K},\mathbf{V}) =
2.601431  3.601431
3.241744  4.241744
3.355588  4.355588
$$


Every output row is a weighted blend of all three rows of $\mathbf{V}$, with the blend determined entirely by that token's row of attention weights from Step 3e — this is the entire mechanism: compare, scale, normalize, blend.

### Step 4: Multi-Head Attention, Explained and Sketched Numerically

**Step 4a — the idea.** A single attention computation forces all of a token's "relatedness" information through one $d_k$-dimensional query/key comparison — but a token might be relevant to another for several *different* reasons simultaneously (e.g., one aspect capturing syntactic agreement, another capturing topical similarity). **Multi-head attention** runs several independent scaled dot-product attention computations ("heads") in parallel, each on its own lower-dimensional slice of the query/key/value space, then concatenates their outputs back together. Because each head has its own (learned, in a real network) projection, different heads are free to specialize in detecting different kinds of relationships.

**Step 4b — the formula.** With $h$ heads and model dimension $d_{\text{model}}$, each head operates on dimension $d_k = d_{\text{model}} / h$:


$$
head_i = Attention(\mathbf{Q} \mathbf{W}_{\mathbf{Q}}^(i), \mathbf{K} \mathbf{W}_{\mathbf{K}}^(i), \mathbf{V} \mathbf{W}_{\mathbf{V}}^(i))
MultiHead(\mathbf{Q},\mathbf{K},\mathbf{V}) = Concat(head_1, \dots, head_h) \mathbf{W}_{O}
$$


$W_Q^(i), W_K^(i), W_V^(i)$ are per-head learned projection matrices (mapping $d_{\text{model}} \rightarrow  d_k$), and $W_O$ is a final learned projection (mapping the concatenated $h \times  d_k = d_{\text{model}}$ back to $d_{\text{model}}$) that lets the model recombine information across heads.

**Step 4c — a 2-head numeric sketch.** Reusing Step 3's $3\times 4$ matrix $\mathbf{X} = \mathbf{Q} = \mathbf{K}$ and, for this sketch, identity projections split by column (head `1` takes columns $1-2$, head `2` takes columns $3-4$ — a simplified stand-in for learned $W_Q^(i)$ etc., chosen so every number stays hand-traceable), with values also taken as $\mathbf{X}$'s own columns per head:


$$
head 1 uses columns 1-2 of \mathbf{X}:        head 2 uses columns 3-4 of \mathbf{X}:
 1  0                                  1  0
 0  1                                  0  1
 1  1                                  0  0
$$


Running Step 3's exact procedure independently on each $3\times 2$ slice ($d_k = 2$ now, so scale by $\\sqrt {2} $) gives, for head `1`, attention weights `[[0.401112, 0.197776, 0.401112], [0.197776, 0.401112, 0.401112], [0.248255, 0.248255, 0.503490]]` and output (since head 1's "values" are its own $3\times 2$ slice) `[[0.802224, 0.598888], [0.598888, 0.802224], [0.751745, 0.751745]]`; for head `2`, attention weights `[[0.503490, 0.248255, 0.248255], [0.248255, 0.503490, 0.248255], [0.333333, 0.333333, 0.333333]]` and output `[[0.503490, 0.248255], [0.248255, 0.503490], [0.333333, 0.333333]]`. Concatenating the two heads' $3\times 2$ outputs side by side gives the $3\times 4$ multi-head output:


$$
[[0.802224, 0.598888, 0.503490, 0.248255],
 [0.598888, 0.802224, 0.248255, 0.503490],
 [0.751745, 0.751745, 0.333333, 0.333333]]
$$


(with $W_O$ taken as identity here, so no further mixing is applied in this sketch — a real network's learned $W_O$ would blend information across the two heads' outputs rather than leaving them in separate column blocks.) Notice each head produces its *own* attention-weight matrix — token relationships genuinely differ between heads whenever the heads see different slices of $\mathbf{Q}$/$\mathbf{K}$, which is the entire point of running several heads rather than one.

## Where This Is Used in Machine Learning

Scaled dot-product and multi-head attention, derived here on a 3-token toy example, are the *exact* mechanisms — unchanged — inside every transformer block in the next chapter and every large language model in Part 6: GPT-style decoder-only models, BERT-style encoders, and every modern multimodal model all stack multi-head self-attention (queries, keys, and values all derived from the same sequence) as their core building block, with the only differences from this chapter being scale ($d_{\text{model}}$ in the thousands, dozens of heads, dozens of layers) and masking (a decoder restricts each position's attention to only earlier positions, covered in the next chapter). Beyond language, attention (often called "cross-attention" when queries come from one sequence and keys/values from another) is used to let an image caption decoder attend over image regions, to let a translation decoder attend over source-language tokens, and to let retrieval-augmented generation systems attend over retrieved documents — any setting with the bottleneck problem from Step 1 (one sequence needing selective, dynamic access to another) is a candidate for attention.

## Diagrams

```mermaid
flowchart LR
    subgraph Tokens["3 tokens, each produces Q, K, V"]
        T1["Token 1: q1, k1, v1"]
        T2["Token 2: q2, k2, v2"]
        T3["Token 3: q3, k3, v3"]
    end
    T1 -->|"q1 . k1, q1 . k2, q1 . k3"| S["compatibility scores"]
    T2 -->|"q2 . k1, q2 . k2, q2 . k3"| S
    T3 -->|"q3 . k1, q3 . k2, q3 . k3"| S
    S -->|"scale by 1/sqrt(d_k), softmax per row"| W["attention weights (rows sum to 1)"]
    W -->|"weighted sum of v1, v2, v3"| O["attention output per token"]
```

```mermaid
flowchart TD
    QK["QK^T =
    2 0 1
    0 2 1
    1 1 2"] -->|"/ sqrt(d_k=4) = /2"| SC["scaled =
    1.0 0.0 0.5
    0.0 1.0 0.5
    0.5 0.5 1.0"]
    SC -->|"softmax per row"| WT["weights =
    0.5065 0.1863 0.3072
    0.1863 0.5065 0.3072
    0.2741 0.2741 0.4519"]
    WT -->|"x V = [[1,2],[3,4],[5,6]]"| OUT["output =
    2.6014 3.6014
    3.2417 4.2417
    3.3556 4.3556"]
```

```mermaid
flowchart LR
    X["Input X (3 tokens x d_model)"] --> H1["Head 1: project to d_k, scaled dot-product attention"]
    X --> H2["Head 2: project to d_k, scaled dot-product attention"]
    H1 --> C["Concatenate head outputs"]
    H2 --> C
    C --> P["Linear projection W_O"]
    P --> Out["Multi-head attention output (3 tokens x d_model)"]
```

## From-Scratch Implementation

Scaled dot-product attention and multi-head attention implemented directly in NumPy, on the exact tokens, $\mathbf{Q}$/$\mathbf{K}$/$\mathbf{V}$, and 2-head split worked by hand above.

```python
import numpy as np


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V):
    d_k = Q.shape[-1]
    scores = Q @ K.T
    scaled = scores / np.sqrt(d_k)
    weights = softmax(scaled, axis=-1)
    output = weights @ V
    return scores, scaled, weights, output


def multi_head_attention(X, num_heads, Wq, Wk, Wv, Wo):
    d_model = X.shape[-1]
    head_dim = d_model // num_heads
    Qp, Kp, Vp = X @ Wq, X @ Wk, X @ Wv
    outs, wts = [], []
    for h in range(num_heads):
        sl = slice(h * head_dim, (h + 1) * head_dim)
        _, _, w, out = scaled_dot_product_attention(Qp[:, sl], Kp[:, sl], Vp[:, sl])
        outs.append(out)
        wts.append(w)
    return wts, np.concatenate(outs, axis=-1) @ Wo


Q = np.array([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0],
])
K = Q.copy()
V = np.array([
    [1.0, 2.0],
    [3.0, 4.0],
    [5.0, 6.0],
])

scores, scaled, weights, output = scaled_dot_product_attention(Q, K, V)
print("raw scores:\n", scores)
print("scaled scores:\n", scaled)
print("attention weights:\n", weights)
print("output:\n", output)

I = np.eye(4)
wts, mh_out = multi_head_attention(Q, num_heads=2, Wq=I, Wk=I, Wv=I, Wo=I)
print("\nhead1 weights:\n", wts[0])
print("head2 weights:\n", wts[1])
print("multi-head output:\n", mh_out)
```

Output:


$$
raw scores:
 [[2. 0. 1.]
 [0. 2. 1.]
 [1. 1. 2.]]
scaled scores:
 [[1.  0.  0.5]
 [0.  1.  0.5]
 [0.5 0.5 1. ]]
attention weights:
 [[0.50648039 0.18632372 0.30719589]
 [0.18632372 0.50648039 0.30719589]
 [0.27406862 0.27406862 0.45186276]]
output:
 [[2.60143099 3.60143099]
 [3.24174432 4.24174432]
 [3.35558829 4.35558829]]

head1 weights:
 [[0.40111209 0.19777581 0.40111209]
 [0.19777581 0.40111209 0.40111209]
 [0.24825508 0.24825508 0.50348984]]
head2 weights:
 [[0.50348984 0.24825508 0.24825508]
 [0.24825508 0.50348984 0.24825508]
 [0.33333333 0.33333333 0.33333333]]
multi-head output:
 [[0.80222419 0.59888791 0.50348984 0.24825508]
 [0.59888791 0.80222419 0.24825508 0.50348984]
 [0.75174492 0.75174492 0.33333333 0.33333333]]
$$


Every value matches the hand-derived numbers in Steps 3–4 exactly.

## Library Implementation

The same single-head computation reproduced with `torch.nn.functional.scaled_dot_product_attention`, and the same 2-head, identity-projection setup reproduced with `torch.nn.MultiheadAttention`.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

Q = np.array([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0],
], dtype=np.float32)
K = Q.copy()
V = np.array([
    [1.0, 2.0],
    [3.0, 4.0],
    [5.0, 6.0],
], dtype=np.float32)

q_t, k_t, v_t = torch.from_numpy(Q), torch.from_numpy(K), torch.from_numpy(V)

out = F.scaled_dot_product_attention(q_t, k_t, v_t)
print("torch scaled_dot_product_attention output:\n", out.numpy())

d_k = Q.shape[-1]
weights = torch.softmax((q_t @ k_t.T) / (d_k ** 0.5), dim=-1)
print("torch attention weights:\n", weights.numpy())

# Multi-head attention, d_model=4, num_heads=2, identity in/out projections (matches the hand sketch)
d_model, num_heads = 4, 2
mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, bias=False, batch_first=True)
with torch.no_grad():
    I = torch.eye(d_model)
    mha.in_proj_weight.copy_(torch.cat([I, I, I], dim=0))
    mha.out_proj.weight.copy_(torch.eye(d_model))

x = q_t.unsqueeze(0)
mh_out, mh_weights = mha(x, x, x, average_attn_weights=False)
print("\ntorch MultiheadAttention output:\n", mh_out.detach().numpy().squeeze())
print("torch MultiheadAttention per-head weights:\n", mh_weights.detach().numpy().squeeze())
```

Output:


$$
torch scaled_dot_product_attention output:
 [[2.6014311 3.6014311]
 [3.2417445 4.2417445]
 [3.3555884 4.355588 ]]
torch attention weights:
 [[0.5064804  0.18632373 0.3071959 ]
 [0.18632373 0.5064804  0.3071959 ]
 [0.27406862 0.27406862 0.45186275]]

torch MultiheadAttention output:
 [[0.80222416 0.5988879  0.50348985 0.24825509]
 [0.5988879  0.80222416 0.24825509 0.50348985]
 [0.7517449  0.7517449  0.33333334 0.33333334]]
torch MultiheadAttention per-head weights:
 [[[0.40111208 0.19777581 0.40111208]
  [0.19777581 0.40111208 0.40111208]
  [0.24825509 0.24825509 0.50348985]]

 [[0.50348985 0.24825509 0.24825509]
  [0.24825509 0.50348985 0.24825509]
  [0.33333334 0.33333334 0.33333334]]]
$$


Both PyTorch functions reproduce the from-scratch NumPy results to within float32-vs-float64 rounding (e.g. `2.6014311` vs. `2.60143099` — the same number at different precision), confirming both the single-head and multi-head derivations against production implementations.

## Exercises

1. **Hand-compute attention weights for a tiny query/key set.** Given a single query $q = (1, 1)$ and three keys $\mathbf{K} = [(1,0), (0,1), (1,1)]$ with $d_k = 2$, compute the raw dot-product scores, the scaled scores, and the final softmax attention weights.
   **Answer:** Raw scores: $q\cdot k_1 = (1)(1)+(1)(0) = 1$, $q\cdot k_2 = (1)(0)+(1)(1) = 1$, $q\cdot k_3 = (1)(1)+(1)(1) = 2$. Scaled by $\\sqrt {2}  \approx  1.414214$: `(0.707107, 0.707107, 1.414214)`. Softmax: $e^0.707107=2.028115$, $e^0.707107=2.028115$, $e^1.414214=4.113250$; sum $=8.169480$; weights $= (0.248255, 0.248255, 0.503490)$ (verified: matches head 2's third row in Step 4c, since that row used exactly this query/key relationship).

2. **Why scale by $\\sqrt {d_k} $ and not, say, $d_k$ or a constant?** Explain in 1-2 sentences what would go wrong with no scaling at all, for large $d_k$.
   **Answer:** For query and key vectors with roughly unit-scale, independent random entries, the variance of a dot product $q\cdot k = \sum  q_i k_i$ grows linearly with $d_k$ (a sum of $d_k$ roughly-independent terms), so its standard deviation grows with $\\sqrt {d_k} $; dividing by $\\sqrt {d_k} $ exactly counteracts this, keeping the scores' scale roughly constant regardless of dimensionality. Without any scaling, scores computed with a large $d_k$ (real transformers use `64` or more per head) would routinely be large enough to push softmax into its saturated regime (Step 3d), making attention weights nearly one-hot and starving the gradient the rest of the network needs to learn.

3. **Multi-head vs. single wide head.** A single attention head with $d_k=8$ and a multi-head setup with `4` heads of $d_k=2$ each use the same total query/key dimensionality. Explain one concrete way their computations differ, beyond just parameter count.
   **Answer:** A single $d_k=8$ head computes exactly one $3\times 3$ (or $\mathbf{N}\times \mathbf{N}$) attention-weight matrix — one shared notion of "how relevant is token $j$ to token `i`." Four $d_k=2$ heads compute four *independent* attention-weight matrices, each derived from a different `2`-dimensional slice of the query/key space, so different heads can attend to completely different tokens for completely different reasons (as seen numerically in Step 4c, where head 1's and head 2's weight matrices differ substantially) — multi-head attention trades one high-dimensional comparison for several independent lower-dimensional ones, which the single wide head cannot represent since it collapses everything into one softmax per query.

4. **Coding exercise.** Extend the $From-Scratch Implementation$'s $scaled_{dot}_product_{attention}$ call with a 4th token, query/key row `(0, 1, 1, 0)` and value row `(7, 8)`, appended to $\mathbf{Q}$, $\mathbf{K}$, and $\mathbf{V}$ respectively. Recompute the full $4\times 4$ attention weight matrix and the $4\times 2$ output, and report the new token's own output row.
   **Answer:** Appending the new row `(0,1,1,0)` to $\mathbf{Q}$/$\mathbf{K}$ and `(7,8)` to $\mathbf{V}$ and rerunning $scaled_{dot}_product_{attention}$ (verified) gives the new token's (row 4) raw scores against all 4 keys as `(1, 1, 1, 2)`, scaled by $\\sqrt {4} =2$ to `(0.5, 0.5, 0.5, 1.0)`, softmax weights `(0.215113, 0.215113, 0.215113, 0.354661)`, and output row `(4.418645, 5.418645)` — a blend weighted most heavily toward the new 4th token's own value `(7,8)` (weight `0.354661`, the largest of the four, since the new token's query is most compatible with its own key) but still meaningfully incorporating the original three tokens' values, exactly as scaled dot-product attention is designed to do for any number of tokens.

## Key Takeaways

- Sequence-to-sequence RNNs force an entire input sequence through one fixed-size hidden state, creating a bottleneck that discards early-token information as more tokens are processed; attention removes this bottleneck by letting a query dynamically weight *all* positions rather than relying on one summary vector.
- Every attention computation separates **query** (what's needed), **key** (what to match against), and **value** (what to actually retrieve), computed as $Attention(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax} (\mathbf{Q}\mathbf{K}^\mathbf{T}/\\sqrt {d_k} )\mathbf{V}$.
- Hand-worked on a 3-token example: raw scores $\mathbf{Q}\mathbf{K}^\mathbf{T} = [[2,0,1],[0,2,1],[1,1,2]]$, scaled by $\\sqrt {d_k} =2$ to `[[1,0,0.5],...]`, softmaxed to attention weights `[[0.5065,0.1863,0.3072],...]` (rows summing to 1), and blended with $\mathbf{V}=[[1,2],[3,4],[5,6]]$ to give output `[[2.6014,3.6014],[3.2417,4.2417],[3.3556,4.3556]]` — every step independently verified against NumPy and PyTorch.
- Scaling by $\\sqrt {d_k} $ prevents large-dimensional dot products from saturating softmax, which would otherwise produce near-one-hot weights and starve gradients — the same saturation phenomenon seen with sigmoid/tanh in Part 4.
- Multi-head attention runs several attention computations in parallel on different projected slices of $\mathbf{Q}$/$\mathbf{K}$/$\mathbf{V}$, letting different heads specialize in different relationships, then concatenates and linearly re-projects the results — a 2-head numeric sketch showed the two heads producing genuinely different attention-weight matrices from the same input.

## Further Reading

- **Bahdanau, Cho, and Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate" (ICLR, 2015)** — the paper that introduced attention to fix the seq2seq bottleneck described in Step 1.
- **Vaswani et al., "Attention Is All You Need" (NeurIPS, 2017)** — introduces scaled dot-product attention and multi-head attention in exactly the form derived in this chapter, and the transformer architecture built from them (the next chapter).
- **Jay Alammar, "The Illustrated Transformer" (jalammar.github.io, 2018)** — a widely-used visual walkthrough of query/key/value attention, complementary to the algebraic derivation above.
- **The Backpropagation chapter of this book, [04-neural-networks/02-backpropagation.md](../04-neural-networks/02-backpropagation.md)** — the softmax-saturation and gradient-flow reasoning behind Step 3d's scaling argument traces back to the same chain-rule mechanics derived there.
- **The PyTorch `torch.nn.MultiheadAttention` and `torch.nn.functional.scaled_dot_product_attention` documentation** (pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) — the exact API used in the Library Implementation above, including how it packs $\mathbf{Q}$/$\mathbf{K}$/$\mathbf{V}$ projections into a single $in_{proj}_weight$.
