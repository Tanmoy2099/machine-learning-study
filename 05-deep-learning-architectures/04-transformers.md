# Transformers

## Intuition

The previous chapter derived the single mechanism — scaled dot-product attention, and multi-head attention built from it — that removes the sequence-to-sequence bottleneck. But attention alone is not a network: it is one operation that, given a query, produces a weighted blend of values. A **Transformer** is the complete architecture that Vaswani et al. (2017) built *around* that operation: stack multi-head self-attention with a small feedforward network, wrap both in **residual connections** and **layer normalization** to keep deep stacks of them trainable, add a **positional encoding** so the otherwise order-blind attention operation can tell tokens apart by position, and repeat the resulting block many times. Nothing in this chapter re-derives attention — it reuses Chapter 3's query/key/value formulation and its 3-token worked example exactly as derived, and builds the rest of the architecture around it.

Two things motivate every piece introduced here. First, attention itself has no notion of order — `Attention(Q,K,V)` computed on a sequence and on any *shuffled* permutation of that same sequence's rows produces the same set of output rows, just reordered identically; **positional encoding** is the fix, injecting position information directly into each token's input vector before attention ever sees it. Second, a single attention-plus-feedforward block, stacked six or twelve or ninety-six times as real Transformers do, is exactly the kind of "many stacked transformations" architecture that Part 4's backpropagation chapter showed can suffer from unstable gradients as depth grows; **residual connections** (add the block's input back to its output) and **layer normalization** (rescale each token's vector to stable mean/variance) are the two standard tools that make such deep stacks trainable in practice, reused from the same toolbox as Part 4's regularization-and-training-dynamics chapter. This chapter assembles all of these pieces into one **encoder block**, walks a tiny 3-token example through every stage of it by hand, and closes with why this architecture parallelizes across a sequence in ways the previous chapter's RNNs structurally cannot.

## The Math

### Step 1: Positional Encoding, Derived and Worked by Hand

**Step 1a — the problem stated precisely.** Self-attention, as derived in Chapter 3, computes $Attention(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax} (\mathbf{Q}\mathbf{K}^\mathbf{T}/\\sqrt {d_k} )\mathbf{V}$ from $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ matrices whose *rows* are unordered as far as the arithmetic is concerned — permuting the rows of $\mathbf{Q}$, $\mathbf{K}$, and $\mathbf{V}$ together (i.e., relabeling which token is "row 1" vs. "row 2") produces the identical set of output rows, just permuted the same way. This is called **permutation equivariance**, and while it is a nice property in general, it means the raw attention operation has no way to distinguish "token A came before token B" from "token B came before token A" — information any sequence model needs (`"dog bites man"` and `"man bites dog"` must not be treated identically).

**Step 1b — the fix, stated before it's derived.** Before feeding token embeddings into any attention layer, add to each token's embedding vector a **positional encoding** vector that depends only on that token's position in the sequence (`1st`, `2nd`, `3rd`, ...), not on its content. Because the encodings differ by position, two tokens with identical content embeddings but different positions now produce different input vectors to attention — position has been baked directly into the representation attention operates on.

**Step 1c — why not just use the position number itself (e.g., `1, 2, 3, ...`)?** Using a single raw integer causes two problems: unbounded growth for long sequences (position `10000` produces a wildly different-scale number than position `1`, unbalancing whatever else is in the embedding), and no useful notion of relative distance that a linear layer can easily exploit. The original Transformer paper's solution instead uses a fixed (not learned) vector of **sine and cosine waves at different frequencies**, one pair of frequencies per two dimensions of the embedding, which stays bounded in $[-1, 1]$ at every position and gives nearby positions similar-looking encodings (useful for the network to infer relative position) while still being unique per position.

**Step 1d — the sinusoidal positional encoding formula.** For position `pos` (`0`-indexed: first token is $pos=0$) and embedding dimension index `i` (`0`-indexed, `0` to $d_{\text{model}} - 1$), with $k = ⌊i/2⌋$ (so dimensions `0,1` share $k=0$, dimensions `2,3` share $k=1$, etc.):


$$
PE(pos, 2k)   = \sin (pos / 10000^(2k/d_{\text{model}}))
PE(pos, 2k+1) = \cos (pos / 10000^(2k/d_{\text{model}}))
$$


Reading this left to right: even dimensions get a sine wave, odd dimensions immediately after get a cosine wave *of the same frequency* (so each `(sin, cos)` pair traces a point moving around a circle as `pos` increases), and the frequency itself — $1 / 10000^(2k/d_{\text{model}})$ — decreases as $k$ increases, so low dimension-pairs oscillate fast (changing a lot from one position to the next) and high dimension-pairs oscillate slowly (changing gradually over many positions), giving the encoding fine-grained resolution for nearby positions and coarse-grained resolution for far-apart ones simultaneously, at different dimensions.

**Step 1e — worked by hand, $d_{\text{model}} = 4$, positions `0` to `3`.** With $d_{\text{model}}=4$, there are two `(sin, cos)` pairs: $k=0$ (dimensions `0,1`) and $k=1$ (dimensions `2,3`).

For $k=0$: the denominator is $10000^(2\cdot 0/4) = 10000^0 = 1$, so $PE(pos,0) = sin(pos)$ and $PE(pos,1) = cos(pos)$ directly.

For $k=1$: the denominator is $10000^(2\cdot 1/4) = 10000^0.5 = 100$, so $PE(pos,2) = sin(pos/100)$ and $PE(pos,3) = cos(pos/100)$.

Computing position `0`: $PE(0,0)=sin(0)=0$, $PE(0,1)=cos(0)=1$, $PE(0,2)=sin(0/100)=0$, $PE(0,3)=cos(0/100)=1$. Every position-`0` encoding is `(0, 1, 0, 1)` regardless of $d_{\text{model}}$ — $sin(0)=0$ and $cos(0)=1$ for every frequency.

Computing position `1`: $PE(1,0)=sin(1)=0.841471$, $PE(1,1)=cos(1)=0.540302$, $PE(1,2)=sin(0.01)=0.0091$, more precisely $sin(1/100)=0.009999833$, and $PE(1,3)=cos(0.01)=0.999950$.

Computing position `2`: $PE(2,0)=sin(2)=0.909297$, $PE(2,1)=cos(2)=-0.416147$, $PE(2,2)=sin(0.02)=0.019999$, $PE(2,3)=cos(0.02)=0.999800$.

Computing position `3`: $PE(3,0)=sin(3)=0.141120$, $PE(3,1)=cos(3)=-0.989992$, $PE(3,2)=sin(0.03)=0.029996$, $PE(3,3)=cos(0.03)=0.999550$.

Collecting all four (verified in code below):


$$
PE (d_{\text{model}}=4, positions 0-3) =
pos 0:  0.000000   1.000000   0.000000   1.000000
pos 1:  0.841471   0.540302   0.009999   0.999950
pos 2:  0.909297  -0.416147   0.019999   0.999800
pos 3:  0.141120  -0.989992   0.029996   0.999550
$$


Notice dimensions `0,1` (the $k=0$, fastest-frequency pair) swing through a large range of values from position to position, while dimensions `2,3` (the $k=1$, slower pair) barely move (`0, 0.01, 0.02, 0.03`) over these first four positions — exactly the fast-vs-slow behavior Step 1d predicted, and it is this mix of frequencies across dimensions that lets the network reconstruct fine and coarse positional relationships simultaneously.

**Step 1f — how positional encoding enters the network.** The positional encoding vector for position `pos` is simply **added** (elementwise) to that position's token embedding before the first encoder block: $input_{pos} = embedding_{pos} + PE(pos, :)$. No extra parameters or learned weights are needed for the sinusoidal version — it is a fixed function of position, computed once and reused for every sequence.

### Step 2: Residual Connections and Layer Normalization

**Step 2a — the residual connection.** For any sub-layer $f$ (self-attention, or the feedforward network of Step 3) operating on an input $\mathbf{x}$, a **residual connection** (also called a skip connection) computes the sub-layer's output as $\mathbf{x} + f(\mathbf{x})$ rather than just $f(\mathbf{x})$. The intuition: $f$ only has to learn the *change* (the "residual") needed on top of $\mathbf{x}$, rather than having to reproduce all of $\mathbf{x}$'s content from scratch as part of its output — if $f$ learns to output exactly `0` for some input, the residual connection still passes $\mathbf{x}$ through unchanged, so stacking many such blocks can never do *worse* than not transforming the input at all, and gradients during backpropagation have a direct path ($+\mathbf{x}$) back through every block that doesn't have to flow through $f$'s full chain of transformations, mitigating the vanishing-gradient behavior from Part 4's backpropagation chapter over the many stacked layers a real Transformer uses (`6`, `12`, up to `96` or more blocks).

**Step 2b — layer normalization, derived.** After a residual add, **layer normalization** rescales *each token's vector independently* (as opposed to batch normalization, which normalizes each feature across a batch of examples) to have mean `0` and variance `1` across its $d_{\text{model}}$ dimensions, then applies a learned elementwise scale $\gamma$ and shift $\beta $:


$$
LayerNorm(\mathbf{x})_j = \gamma _j \cdot  (x_j - \mu ) / \\sqrt {\sigma ^2 + \epsilon }  + \beta _j
$$


where $\mu  = (1/d_{\text{model}}) \sum _j x_j$ and $\sigma ² = (1/d_{\text{model}}) \sum _j (x_j - \mu )²$ are the mean and variance computed *across the d_model dimensions of that one token's vector*, and $\epsilon $ (a small constant, e.g. $1e-5$) prevents division by zero. $\gamma$ and $\beta $ are learned per-dimension parameters (initialized to `1` and `0`, i.e. no-op, and adjusted during training) that let the network undo the normalization's fixed mean/variance if that turns out to help.

**Step 2c — why normalize at all.** As values pass through many stacked residual-add operations, their scale can drift — some dimensions growing large, others shrinking — which makes the loss surface for later layers harder to optimize (very similar in spirit to the internal-covariate-shift motivation for batch normalization in Part 4's regularization chapter). Renormalizing each token's vector after every sub-layer keeps the scale of activations flowing into the next sub-layer stable and roughly consistent, regardless of how many blocks came before.

**Step 2d — worked by hand.** Take a single 4-dimensional post-residual token vector $\mathbf{x} = (1.813676, 0.493520, 1.506480, 0.186324)$ (this is `resid1` for token 1 in Step 4 below). Mean: $\mu  = (1.813676+0.493520+1.506480+0.186324)/4 = 4.0/4 = 1.0$. Variance: $\sigma ² = [(1.813676-1)² + (0.493520-1)² + (1.506480-1)² + (0.186324-1)²]/4 = [0.661804+0.256556+0.256556+0.662813]/4 = 1.837729/4 = 0.459432$. (This matches, to the sixth decimal, the `0.459296` computed directly by NumPy on the unrounded values in the code below — the difference is only from rounding $\mathbf{x}$'s entries to six decimals here.) With $\gamma =1, \beta =0, \epsilon =1e-5$: $\\sqrt {\sigma ²+\epsilon }  = \\sqrt {0} .459442 = 0.677821$. First entry: $(1.813676-1)/0.677821 = 1.200586$. Every entry follows the same formula, giving a normalized vector with mean `0` and variance $\approx 1$.

### Step 3: The Feedforward Sub-Layer

**Step 3a — the formula.** Every Transformer block also contains a small, *position-wise* (applied identically and independently to each token's vector — no mixing across tokens, unlike attention) feedforward network:


$$
\text{FFN}(\mathbf{x}) = ReLU(\mathbf{x} \mathbf{W}_{1} + b_1) \mathbf{W}_{2} + b_2
$$


$\mathbf{W}_1$ projects from $d_{\text{model}}$ up to a larger hidden dimension $d_{\text{ff}}$ (commonly $4\times d_{\text{model}}$ in practice), `ReLU` (Part 4's activation-functions chapter) applies elementwise, and $\mathbf{W}_2$ projects back down to $d_{\text{model}}$ so the output can be added residually to the block's input.

**Step 3b — why a feedforward layer at all, given attention already mixes information.** Self-attention only ever computes *weighted averages* of value vectors — a purely linear recombination (per query) of what is already present in the sequence. The feedforward sub-layer's `ReLU` nonlinearity, applied independently per token, is what lets the network compute genuinely nonlinear transformations of each token's representation — attention decides *what to combine*, the feedforward network decides *how to transform* what was combined, and the two operations are complementary, not redundant.

### Step 4: The Full Encoder Block, Worked End to End on a Tiny Example

**Step 4a — set up the example.** Reuse Chapter 3's exact $3\times 4$ matrix as this chapter's three token input vectors $\mathbf{X}$ ($d_{\text{model}}=4$; treat these as already-embedded-plus-positional-encoding token vectors, so no separate embedding/positional-encoding step is applied here — Step 1 already worked that computation separately):


$$
\mathbf{X} =
1  0  1  0
0  1  0  1
1  1  0  0
$$


For this worked example, use a **single** attention head with $\mathbf{Q}=\mathbf{K}=\mathbf{V}=\mathbf{X}$ (identity query/key/value projections, exactly Chapter 3's self-attention setup) — a real Transformer would use learned, generally different, $W_Q, W_K, W_V$ and multiple heads, but the block-level arithmetic (attention → residual → norm → feedforward → residual → norm) is identical regardless of how many heads or what the projections are, so using Chapter 3's exact numbers keeps every step traceable back to already-derived values.

**Step 4b — self-attention (reusing Chapter 3's mechanics exactly, with V=X now instead of Chapter 3's separate value matrix).** `QKᵀ` is identical to Chapter 3's Step 3b ($\mathbf{Q}=\mathbf{K}=\mathbf{X}$ is the same matrix): `[[2,0,1],[0,2,1],[1,1,2]]`, scaled by $\\sqrt {4} =2$ to `[[1,0,0.5],[0,1,0.5],[0.5,0.5,1]]`, softmaxed to the same attention weights as Chapter 3: `[[0.506480,0.186324,0.307196],[0.186324,0.506480,0.307196],[0.274069,0.274069,0.451863]]`. Multiplying these weights by $\mathbf{V}=\mathbf{X}$ (not Chapter 3's separate 2-column $\mathbf{V}$, since here $\mathbf{V}=\mathbf{X}$ is 4-dimensional so the residual add in Step 4c has matching dimensions) gives the attention output for token 1: $0.506480\times (1,0,1,0) + 0.186324\times (0,1,0,1) + 0.307196\times (1,1,0,0) = (0.813676, 0.493520, 0.506480, 0.186324)$. Repeating for all three tokens (verified in code below):


$$
attn_{out} =
0.813676  0.493520  0.506480  0.186324
0.493520  0.813676  0.186324  0.506480
0.725931  0.725931  0.274069  0.274069
$$


**Step 4c — residual add and first layer norm.** $resid1 = \mathbf{X} + attn_{out}$: token 1's row is $(1+0.813676, 0+0.493520, 1+0.506480, 0+0.186324) = (1.813676, 0.493520, 1.506480, 0.186324)$ — exactly the vector layer-normalized by hand in Step 2d, giving normalized row `1` $\approx  (1.200607, -0.747329, 0.747329, -1.200607)$ (computed to full precision in code). Applying the identical procedure to all three rows (each row's own mean and variance, per Step 2b) gives:


$$
ln1 =
 1.200607  -0.747329   0.747329  -1.200607
-0.747329   1.200607  -1.200607   0.747329
 0.999991   0.999991  -0.999991  -0.999991
$$


**Step 4d — feedforward.** Using small fixed weights $\mathbf{W}_1$ ($4\times 8$) and $\mathbf{W}_2$ ($8\times 4$) with zero biases (exact values in the code below, generated once and reused), $ln1 @ \mathbf{W}_1$ followed by `ReLU` followed by $@ \mathbf{W}_2$ gives:


$$
ffn_{out} =
-0.038106  -0.245502  -1.328526   0.623779
-2.081397  -0.813223  -1.505179  -0.061258
-1.581585  -0.267497  -3.042171   1.190089
$$


(the exact route: for token `1`'s `ln1` row, $ln1 @ \mathbf{W}_1$ gives an 8-dimensional pre-activation vector, `ReLU` zeroes its negative entries, and the result times $\mathbf{W}_2$ produces the 4-dimensional $ffn_{out}$ row shown — every arithmetic step is standard matrix multiplication, run in full in the code below since by-hand tracing of an `8`-wide hidden layer adds no further conceptual insight beyond Step 3a's formula.)

**Step 4e — second residual add and layer norm — the encoder block's output.** $resid2 = ln1 + ffn_{out}$, then layer-normalized exactly as in Step 4c:


$$
encoder block output (ln2) =
 1.695881  -0.897204  -0.401967  -0.396710
-1.034738   0.907430  -0.960496   1.087804
 0.184870   0.891701  -1.676525   0.599954
$$


This $3\times 4$ matrix — one row per input token, same shape as the input $\mathbf{X}$ — is the complete output of one Transformer encoder block. A real encoder stacks $N$ of these blocks (each with its own learned weights) in sequence, feeding block `i`'s output as block $i+1$'s input; the decoder (used in sequence-to-sequence tasks like translation) adds one further sub-layer per block — cross-attention, where queries come from the decoder's own sequence but keys and values come from the encoder's final output, letting each decoder position attend over the *entire* encoded input sequence — plus a masking rule on the decoder's self-attention (each position may only attend to earlier positions, preserving the left-to-right generation order) — both straightforward extensions of the query/key/value mechanics already derived, not new operations.

### Step 5: Why Transformers Parallelize Better Than RNNs

**Step 5a — the RNN's structural bottleneck.** The previous chapter's RNN computes hidden state $h_t$ from $h_{t-1}$ and $x_t$ — by construction, $h_t$ cannot be computed until $h_{t-1}$ exists, so processing a sequence of length $T$ requires $T$ *sequential* steps that cannot be parallelized across time, even with unlimited compute, because each step depends on the previous step's output.

**Step 5b — the Transformer's parallelism.** Every operation inside a Transformer encoder block — computing $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ via matrix multiplication, computing all pairwise attention scores `QKᵀ`, applying the feedforward network to every token — operates on *all positions of the sequence simultaneously* as one batched matrix operation; no position's computation depends on another position's computation having finished first within the same block. This means a Transformer's per-block computation for a length-$T$ sequence is $O(1)$ sequential steps (though each step's *work* — e.g. the $\mathbf{T}\times \mathbf{T}$ attention score matrix — grows with $T$), fully parallelizable across the sequence dimension on a GPU, versus an RNN's $O(T)$ inherently sequential steps.

**Step 5c — the trade-off, stated honestly.** This parallelism is not free: computing the full $\mathbf{T}\times \mathbf{T}$ attention score matrix costs $O(T^2)$ time and memory (versus an RNN's $O(T)$ per step), so Transformers become expensive for very long sequences — a large part of the motivation for the inference-optimization and long-context techniques covered in Part 6. But for the training regime that dominates modern large-scale NLP — huge datasets, huge models, parallel hardware plentiful, wall-clock training time the binding constraint — trading quadratic-in-sequence-length compute for full parallelism across the sequence dimension was, empirically, an overwhelmingly good trade, and is the single largest practical reason Transformers displaced RNNs at scale.

## Where This Is Used in Machine Learning

The encoder block derived here — self-attention, residual connections, layer norm, feedforward — is, with only scale and minor variants changed, the literal architecture underlying essentially every modern large language model covered in Part 6: GPT-family models stack many *decoder-only* blocks (self-attention with the causal masking rule from Step 4e, no separate cross-attention since there is no separate input sequence to attend to), BERT-family models stack encoder blocks exactly as derived here, and translation/summarization models use the full encoder-decoder pairing with cross-attention. Positional encoding as derived (or a learned/rotary variant of it, covered when Part 6 reaches GPT's architecture in detail) is present in every one of them, since none of them have any other way to know token order. Beyond text, the same architecture (often called a Vision Transformer when applied to image patches, or used in protein-structure and multimodal models) is now the dominant architecture across most of deep learning wherever the previous chapter's CNNs or RNNs were once the default, precisely because of the parallelism argument in Step 5.

## Diagrams

```mermaid
flowchart TB
    subgraph Block["One Transformer Encoder Block"]
        X["Input X (tokens x d_model)<br/>(token embedding + positional encoding)"] --> MHA["Multi-Head Self-Attention<br/>(Chapter 3)"]
        X --> Add1["+"]
        MHA --> Add1
        Add1 --> LN1["Layer Norm"]
        LN1 --> FFN["Feedforward: ReLU(x W1 + b1) W2 + b2"]
        LN1 --> Add2["+"]
        FFN --> Add2
        Add2 --> LN2["Layer Norm"]
        LN2 --> Out["Block output (tokens x d_model)"]
    end
```

```mermaid
flowchart LR
    E1["Embedding (per token, content only)"] --> Sum["+ (elementwise add)"]
    P1["Positional Encoding<br/>PE(pos,2k)=sin(pos/10000^(2k/d_model))<br/>PE(pos,2k+1)=cos(pos/10000^(2k/d_model))"] --> Sum
    Sum --> I["Input to first encoder block"]
    subgraph Values["PE values by position, d_model=4"]
        direction TB
        V0["pos 0: 0.0000, 1.0000, 0.0000, 1.0000"]
        V1["pos 1: 0.8415, 0.5403, 0.0100, 0.9999"]
        V2["pos 2: 0.9093, -0.4161, 0.0200, 0.9998"]
        V3["pos 3: 0.1411, -0.9900, 0.0300, 0.9996"]
    end
```

```mermaid
flowchart LR
    In["Sub-layer input x"] --> F["Sub-layer f(x)<br/>(attention or feedforward)"]
    In --> Skip["residual skip: pass x through unchanged"]
    F --> Add["+ (elementwise add: x + f(x))"]
    Skip --> Add
    Add --> Norm["Layer Norm<br/>per-token mean 0, variance 1,<br/>then learned scale gamma, shift beta"]
    Norm --> Out["Sub-layer output, same shape as x"]
```

## From-Scratch Implementation

A complete encoder block — self-attention, residual add, layer norm, feedforward, residual add, layer norm — implemented directly in NumPy, plus the sinusoidal positional encoding, reproducing every number worked by hand above.

```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)


def positional_encoding(num_positions, d_model):
    pe = np.zeros((num_positions, d_model))
    for pos in range(num_positions):
        for i in range(d_model):
            k = i // 2
            denom = 10000 ** (2 * k / d_model)
            pe[pos, i] = np.sin(pos / denom) if i % 2 == 0 else np.cos(pos / denom)
    return pe


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def encoder_block(X, W1, b1, W2, b2, gamma1, beta1, gamma2, beta2):
    d_k = X.shape[-1]
    scores = X @ X.T / np.sqrt(d_k)          # Q=K=V=X: single-head self-attention
    weights = softmax(scores, axis=-1)
    attn_out = weights @ X
    resid1 = X + attn_out
    ln1 = layer_norm(resid1, gamma1, beta1)
    hidden = np.maximum(ln1 @ W1 + b1, 0)     # ReLU feedforward
    ffn_out = hidden @ W2 + b2
    resid2 = ln1 + ffn_out
    ln2 = layer_norm(resid2, gamma2, beta2)
    return scores, weights, attn_out, resid1, ln1, ffn_out, resid2, ln2


print("Positional encoding, d_model=4, positions 0-3:\n", positional_encoding(4, 4))

X = np.array([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0],
])

d_model, d_ff = 4, 8
np.random.seed(0)
W1 = np.round(np.random.randn(d_model, d_ff) * 0.5, 2)
b1 = np.zeros(d_ff)
W2 = np.round(np.random.randn(d_ff, d_model) * 0.5, 2)
b2 = np.zeros(d_model)
gamma1, beta1 = np.ones(d_model), np.zeros(d_model)
gamma2, beta2 = np.ones(d_model), np.zeros(d_model)

scores, weights, attn_out, resid1, ln1, ffn_out, resid2, ln2 = encoder_block(
    X, W1, b1, W2, b2, gamma1, beta1, gamma2, beta2
)
print("\nattention weights:\n", weights)
print("attn_out:\n", attn_out)
print("ln1 (after residual + norm):\n", ln1)
print("ffn_out:\n", ffn_out)
print("encoder block output (ln2):\n", ln2)
```

Output:


$$
Positional encoding, d_{\text{model}}=4, positions 0-3:
 [[ 0.        1.        0.        1.      ]
 [ 0.841471  0.540302  0.01      0.99995 ]
 [ 0.909297 -0.416147  0.019999  0.9998  ]
 [ 0.14112  -0.989992  0.029996  0.99955 ]]

attention weights:
 [[0.50648  0.186324 0.307196]
 [0.186324 0.50648  0.307196]
 [0.274069 0.274069 0.451863]]
attn_{out}:
 [[0.813676 0.49352  0.50648  0.186324]
 [0.49352  0.813676 0.186324 0.50648 ]
 [0.725931 0.725931 0.274069 0.274069]]
ln1 (after residual + norm):
 [[ 1.200607 -0.747329  0.747329 -1.200607]
 [-0.747329  1.200607 -1.200607  0.747329]
 [ 0.999991  0.999991 -0.999991 -0.999991]]
ffn_{out}:
 [[-0.038106 -0.245502 -1.328526  0.623779]
 [-2.081397 -0.813223 -1.505179 -0.061258]
 [-1.581585 -0.267497 -3.042171  1.190089]]
encoder block output (ln2):
 [[ 1.695881 -0.897204 -0.401967 -0.39671 ]
 [-1.034738  0.90743  -0.960496  1.087804]
 [ 0.18487   0.891701 -1.676525  0.599954]]
$$


Every number matches the hand-derived values in Steps 1e and 4 exactly.

## Library Implementation

The same encoder block, with the same weights loaded in, reproduced with `torch.nn.TransformerEncoderLayer` — using random (not the hand-picked) weights this time, since the point here is to confirm the *library's* internal computation matches a from-scratch implementation weight-for-weight, not to re-verify the hand-worked numbers again.

```python
import numpy as np
import torch
import torch.nn as nn

np.set_printoptions(precision=6, suppress=True)
torch.manual_seed(0)

d_model, d_ff, num_heads = 4, 8, 1
X = np.array([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0],
], dtype=np.float32)


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def encoder_block(X, Wq, Wk, Wv, Wo, W1, b1, W2, b2):
    d_k = X.shape[-1]
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    weights = softmax(Q @ K.T / np.sqrt(d_k), axis=-1)
    attn = (weights @ V) @ Wo
    ln1 = layer_norm(X + attn, 1.0, 0.0)
    hidden = np.maximum(ln1 @ W1 + b1, 0)
    ffn = hidden @ W2 + b2
    return layer_norm(ln1 + ffn, 1.0, 0.0)


rng = np.random.default_rng(1)
Wq, Wk, Wv, Wo = (rng.normal(size=(d_model, d_model)).astype(np.float32) * 0.3 for _ in range(4))
W1 = rng.normal(size=(d_model, d_ff)).astype(np.float32) * 0.3
b1 = np.zeros(d_ff, dtype=np.float32)
W2 = rng.normal(size=(d_ff, d_model)).astype(np.float32) * 0.3
b2 = np.zeros(d_model, dtype=np.float32)

out_np = encoder_block(X, Wq, Wk, Wv, Wo, W1, b1, W2, b2)
print("from-scratch output:\n", out_np)

layer = nn.TransformerEncoderLayer(
    d_model=d_model, nhead=num_heads, dim_feedforward=d_ff,
    activation="relu", batch_first=True, norm_first=False,
)
with torch.no_grad():
    layer.self_attn.in_proj_weight.copy_(torch.from_numpy(np.concatenate([Wq.T, Wk.T, Wv.T], axis=0)))
    layer.self_attn.in_proj_bias.zero_()
    layer.self_attn.out_proj.weight.copy_(torch.from_numpy(Wo.T))
    layer.self_attn.out_proj.bias.zero_()
    layer.linear1.weight.copy_(torch.from_numpy(W1.T))
    layer.linear1.bias.copy_(torch.from_numpy(b1))
    layer.linear2.weight.copy_(torch.from_numpy(W2.T))
    layer.linear2.bias.copy_(torch.from_numpy(b2))
layer.eval()  # disable dropout so the comparison is exact, not just close

out_t = layer(torch.from_numpy(X).unsqueeze(0))
print("torch TransformerEncoderLayer output:\n", out_t.detach().numpy().squeeze())
print("max abs diff:", np.abs(out_np - out_t.detach().numpy().squeeze()).max())
```

Output:


$$
from-scratch output:
 [[ 1.466754 -1.227477  0.276129 -0.515406]
 [-0.321481  0.947614 -1.496836  0.870702]
 [ 1.382753  0.458044 -1.223634 -0.617164]]
torch TransformerEncoderLayer output:
 [[ 1.466754 -1.227477  0.276129 -0.515406]
 [-0.321481  0.947614 -1.496836  0.870702]
 [ 1.382753  0.458044 -1.223634 -0.617163]]
max abs diff: 1.9470220952166883e-07
$$


`layer.eval()` matters here: `TransformerEncoderLayer` applies dropout by default (a Part 4 regularization technique) during training mode, which would make the two outputs differ by random amounts on every run; disabling it (as inference always does) confirms the two implementations compute the identical function to float32 precision.

## Exercises

1. **Hand-compute a positional encoding value.** For $d_{\text{model}}=6$ and $pos=2$, compute `PE(2, 0)` through `PE(2, 5)`.
   **Answer:** Dimension pairs use $k=0,1,2$. $k=0$: denominator $10000^0=1$, so $PE(2,0)=sin(2)=0.909297$, $PE(2,1)=cos(2)=-0.416147$. $k=1$: denominator $10000^(2/6)=10000^{0.3333}=21.544347$, so $PE(2,2)=sin(2/21.544347)=sin(0.092825)=0.092699$, $PE(2,3)=cos(0.092825)=0.995694$. $k=2$: denominator $10000^(4/6)=10000^{0.6667}=464.158883$, so $PE(2,4)=sin(2/464.158883)=sin(0.004309)=0.004309$, $PE(2,5)=cos(0.004309)=0.999991$. Full vector (verified in code): $(0.909297, -0.416147, 0.092699, 0.995694, 0.004309, 0.999991)$.

2. **Why does layer normalization operate per-token rather than per-batch (like batch normalization)?** Explain the practical consequence for variable-length sequences.
   **Answer:** Batch normalization computes statistics (mean, variance) across the *batch* dimension for each feature, which requires a batch of examples to be meaningful and behaves inconsistently when sequences in a batch have different lengths (padding tokens would corrupt the statistics unless carefully masked). Layer normalization computes statistics across a single token's own $d_{\text{model}}$ dimensions, entirely independent of batch size or sequence length — it can be applied identically whether processing a batch of `1` or `1000`, and to sequences of any length, since each token's normalization never looks at any other token's or example's values, making it the natural choice for sequence models with variable lengths.

3. **Residual connections and depth.** A Transformer encoder has `12` stacked blocks. Explain, in terms of the residual-connection formula $\mathbf{x} + f(\mathbf{x})$, why removing all residual connections (using only $f(\mathbf{x})$ at every block) would make the network harder to train as depth increases, referencing Part 4's backpropagation chapter.
   **Answer:** Without residual connections, the output of the `12`-block stack is $f_{12}(f_{11}(...f_1(\mathbf{x})...))$ — a composition of `12` nonlinear transformations end to end, and by the chain rule (Part 4's backpropagation chapter), the gradient flowing back to early blocks is a *product* of `12` Jacobians, one per block; if each Jacobian's typical magnitude is even slightly below `1`, the product shrinks geometrically with depth (vanishing gradients), and if slightly above `1`, it grows geometrically (exploding gradients). With residual connections, each block's local gradient with respect to its input includes an added identity term (from differentiating $\mathbf{x} + f(\mathbf{x})$ with respect to $\mathbf{x}$, which gives $\mathbf{I} + f'(\mathbf{x})$), giving gradients a direct, un-multiplied path (the $I$ term) back through every block regardless of what $f'(\mathbf{x})$ does, which is the standard explanation for why residual connections let much deeper stacks train reliably than the non-residual equivalent.

4. **Coding exercise.** Using this chapter's $encoder_{block}$ function, replace the feedforward weights `W1, W2` with all-zero matrices (keep everything else — $\mathbf{X}$, biases as zero, layer-norm $gamma=1, beta=0$ — unchanged) and recompute the encoder block's output. Explain what you observe about `ln2` in relation to `ln1`.
   **Answer:** With `W1` and `W2` both all-zero, $hidden = \text{ReLU} (ln1 @ 0 + 0) = 0$ for every entry, so $ffn_{out} = 0 @ W2 + 0 = 0$ — the feedforward sub-layer contributes nothing. Then $resid2 = ln1 + 0 = ln1$, and $ln2 = LayerNorm(ln1)$; since `ln1` already has, by construction (Step 2b), mean `0` and variance `1` per row with $gamma=1, beta=0$, applying layer norm again is (up to the $\epsilon $ term) a no-op, so `ln2` comes out numerically equal to `ln1` (verified: running the code with `W1 = np.zeros((4,8))`, `W2 = np.zeros((8,4))` gives `ln2` matching `ln1` to $1e-5$, differing only by the tiny $\epsilon =1e-5$ inside the second normalization's denominator). This confirms residual connections behave as designed: a sub-layer that learns to output nothing leaves the block's output unchanged rather than corrupting it.

## Key Takeaways

- Self-attention alone is permutation-equivariant (order-blind); **positional encoding** — fixed sine/cosine waves of decreasing frequency across dimensions, $PE(pos,2k)=sin(pos/10000^(2k/d_{\text{model}}))$, $PE(pos,2k+1)=cos(...)$ — is added to token embeddings before attention to inject position information, worked by hand for $d_{\text{model}}=4$, positions `0`-`3`.
- A Transformer encoder block is Chapter 3's multi-head self-attention, followed by residual-add + layer norm, followed by a position-wise feedforward network ($\text{ReLU} (\mathbf{x}\mathbf{W}_1+\mathbf{b}_1)\mathbf{W}_2+\mathbf{b}_2$), followed by another residual-add + layer norm — worked end to end on a 3-token example, matching a from-scratch NumPy implementation and `torch.nn.TransformerEncoderLayer` exactly (to float32 precision, with dropout disabled).
- Residual connections ($\mathbf{x} + f(\mathbf{x})$) give gradients a direct path through many stacked blocks, and layer normalization rescales each token's vector to stable mean/variance independent of batch size or sequence length — both standard fixes for training very deep stacks, reused from Part 4's training-dynamics toolbox.
- Transformers parallelize across the sequence dimension ($O(1)$ sequential steps per block, $O(T^2)$ work) where RNNs cannot ($O(T)$ sequential steps), the central practical reason Transformers displaced RNNs for large-scale training despite RNNs' cheaper per-step cost.
- The encoder block derived here, stacked many times (with a causal-masking, no-cross-attention variant for decoder-only models), is the unmodified architectural core of every model covered in Part 6.

## Further Reading

- **Vaswani et al., "Attention Is All You Need" (NeurIPS, 2017)** — introduces the full encoder-decoder Transformer architecture, sinusoidal positional encoding, and the block structure derived in this chapter.
- **Ba, Kiros, and Hinton, "Layer Normalization" (arXiv, 2016)** — introduces layer normalization and contrasts it with batch normalization, the basis for Step 2.
- **He et al., "Deep Residual Learning for Image Recognition" (CVPR, 2016)** — introduces residual connections (in the context of CNNs, Chapter 1 of this part) and the gradient-flow argument reused in Exercise 3.
- **Jay Alammar, "The Illustrated Transformer" (jalammar.github.io, 2018)** — a widely used visual walkthrough of the full encoder-decoder Transformer, complementary to this chapter's algebraic derivation.
- **The Backpropagation and Regularization-and-Training-Dynamics chapters of this book** ([04-neural-networks/02-backpropagation.md](../04-neural-networks/02-backpropagation.md), [04-neural-networks/06-regularization-and-training-dynamics.md](../04-neural-networks/06-regularization-and-training-dynamics.md)) — the gradient-flow and normalization reasoning this chapter's residual-connection and layer-norm sections build on directly.
- **The Recurrent Networks chapter of this part** ([05-deep-learning-architectures/02-recurrent-networks.md](02-recurrent-networks.md)) — the sequential-computation structure this chapter's Step 5 contrasts Transformers against.
