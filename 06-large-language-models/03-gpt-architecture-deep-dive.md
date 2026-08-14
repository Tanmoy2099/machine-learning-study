# GPT Architecture Deep Dive

## Intuition

Part 5's Transformer chapter derived the full encoder-decoder architecture: an encoder that builds a bidirectional representation of an input sequence, and a decoder that generates an output sequence, attending both to its own previous outputs (self-attention) and to the encoder's representation (cross-attention). That architecture is built for tasks with two distinct sequences — a source and a target, as in translation. GPT needs neither piece of that setup: there is only one sequence (the text being generated), and the previous chapter's causal language modeling objective needs only one thing — an architecture that can never look ahead. **GPT (Generative Pre-trained Transformer)** is what remains of the full Transformer once both are stripped away: no encoder at all, and no cross-attention in what remains, because there is no second sequence to cross-attend to. What's left is a stack of **decoder-only** blocks — self-attention (with a causal mask forcing position $t$ to only see positions `1..t`) plus a feedforward sub-layer, wrapped in the identical residual-connection-and-layer-norm scaffolding the previous Transformer chapter already derived.

This is a chapter about *assembly and constraint*, not new mechanics: every individual operation (multi-head self-attention, residual connections, layer normalization, the feedforward sub-layer) was already fully derived in Part 5's Transformer chapter, and this chapter reuses that notation and those formulas without re-deriving them. What is new here is (1) the **causal masking rule** that turns ordinary bidirectional self-attention into the left-to-right kind the previous chapter's causal language modeling objective requires, worked out matrix-entry by matrix-entry on a tiny example, (2) walking one full decoder block's forward pass end to end numerically, and (3) **parameter counting** — breaking down exactly where a GPT model's millions or billions of parameters physically live (embeddings vs. attention vs. feedforward vs. layer norm), which builds the intuition needed for later chapters on scaling laws, fine-tuning cost, and inference memory.

## The Math

### Step 1: What's Removed From the Full Transformer, and Why

**Step 1a — no encoder.** The full Transformer's encoder exists to build a representation of a *separate* input sequence (e.g., a source-language sentence) that the decoder can then attend to. GPT has no separate input sequence — the "input" and the "output" are the same sequence, just different portions of it (everything generated so far *is* the context for generating what comes next) — so there is nothing for a distinct encoder to encode. GPT is trained and used on a single sequence, end to end.

**Step 1b — no cross-attention.** The full Transformer decoder's cross-attention sub-layer (queries from the decoder, keys/values from the encoder's output) exists specifically to let the decoder consult the separate encoded input. With no encoder, there is nothing to cross-attend to, so this entire sub-layer is dropped. A GPT decoder block therefore has exactly two sub-layers — self-attention, then feedforward — rather than the full Transformer decoder's three (self-attention, cross-attention, feedforward).

**Step 1c — what remains, and what's added.** What's left is: token embedding + positional encoding (identical role to Part 5's chapter, though GPT uses a *learned* positional embedding table rather than the fixed sinusoidal formula — a lookup table $E_{pos} ∈ \mathbf{R}^{context_{length} \times  d_{\text{model}}}$, trained like any other weight, rather than a fixed function of position), a stack of $N$ decoder-only blocks (self-attention with a causal mask, plus feedforward, each wrapped in residual+layer-norm exactly as derived previously), a final layer norm, and a linear **output head** projecting the last block's output back to vocabulary-sized logits (often weight-tied with the input token embedding table, discussed in Step 4). The one genuinely new mechanism — the causal mask — is derived next.

### Step 2: Causal Masking, Derived and Worked by Hand

**Step 2a — the requirement, restated from the previous chapter.** Causal language modeling requires $\mathbf{P}(x_t | x_{<t})$ — position $t$'s prediction may depend only on positions $1..t-1$ (or, thinking of it as "what does position $t$ see as it computes its own representation," positions `1..t`, including itself, since the model at position $t$ is allowed to look at the token that's actually there before predicting what comes *after* it). Ordinary self-attention, as derived in Part 5, computes $\text{softmax} (\mathbf{Q}\mathbf{K}^\mathbf{T}/\\sqrt {d_k} )\mathbf{V}$ with **no** such restriction — every query position attends to every key position, including ones later in the sequence. Left as-is, this would let the model "cheat" during training by peeking at the very token it's being asked to predict.

**Step 2b — the fix.** Before applying softmax to the raw attention scores $\mathbf{Q}\mathbf{K}^\mathbf{T}/\\sqrt {d_k} $, set every entry `(i,j)` where $j > i$ (key position $j$ comes after query position `i`) to $-∞$. Since $\text{softmax} $ maps $-∞$ to `0` probability, this guarantees position `i`'s attention weights over positions $j > i$ are exactly zero after softmax — position `i` mathematically cannot attend to future positions, no matter what $\mathbf{Q}$ and $\mathbf{K}$ contain. Position `i`'s weights over positions `1..i` are computed by ordinary softmax exactly as before, just renormalized over a smaller set of positions.

**Step 2c — worked by hand: the mask itself, for a 4-token sequence.** For $T=4$ positions (`0`-indexed `0,1,2,3`), the mask is a $4\times 4$ upper-triangular pattern of "masked" (`True`, meaning $j>i$) entries:


$$
j=0    j=1    j=2    j=3
i=0:  False   True   True   True
i=1:  False  False   True   True
i=2:  False  False  False   True
i=3:  False  False  False  False
$$


Row $i=0$ (the very first position) has every later position masked — the first token can only ever attend to itself, since there is nothing before it. Row $i=3$ (the last position) has nothing masked — the last position may attend to all four positions, since none of them are in its future. In general, row `i` has exactly $i+1$ unmasked (visible) entries and $\mathbf{T}-i-1$ masked entries — this pattern (all `False` on and below the diagonal, all `True` strictly above it) is why the causal mask is simply "the upper-triangular part of the score matrix, excluding the diagonal."

**Step 2d — worked by hand: applying the mask to real scores.** Reusing the previous Transformer chapter's $d_{\text{model}}=4$ toy setup, now extended to 4 tokens ($\mathbf{X}$ below; $\mathbf{Q}=\mathbf{K}=\mathbf{V}=\mathbf{X}$, single head, exactly as before), the raw (unmasked) scaled scores $\mathbf{Q}\mathbf{K}^\mathbf{T}/\\sqrt {d_k} $ are:


$$
\mathbf{X} =                         raw scores (\mathbf{Q}\mathbf{K}^T / \sqrt (4)) =
1  0  1  0                  1.0  0.0  0.5  0.5
0  1  0  1                  0.0  1.0  0.5  0.5
1  1  0  0                  0.5  0.5  1.0  0.0
0  0  1  1                  0.5  0.5  0.0  1.0
$$


Applying the Step 2c mask (setting every $j>i$ entry to $-∞$):


$$
masked scores =
 1.0   -inf   -inf   -inf
 0.0    1.0   -inf   -inf
 0.5    0.5    1.0   -inf
 0.5    0.5    0.0    1.0
$$


Row `0` has only one finite entry, so softmax gives it probability `1.0` and everything else `0` — position `0` attends entirely to itself, having nothing else available. Row `1` softmaxes over its two finite entries `[0.0, 1.0]`: $e^0=1, e^1=2.718282$, sum `3.718282`, giving `[0.268941, 0.731059]` (verified in code below) — position `1` puts roughly `27%` weight on itself and `73%` on position `0`, and exactly `0` on positions `2` and `3`. Row `2` softmaxes over three finite entries `[0.5,0.5,1.0]` (identical arithmetic to the previous chapter's *unmasked* 3-token example, since position `2` in a 4-token causal setup can see exactly positions `0,1,2` — the same three positions as before): `[0.274069, 0.274069, 0.451863]`. Row `3` softmaxes over all four finite entries `[0.5,0.5,0.0,1.0]`: $e^0.5=1.648721$ (×2), $e^0=1$, $e^1=2.718282$, sum `7.015725`, giving `[0.235004, 0.235004, 0.142537, 0.387456]`.

The full causal attention-weight matrix (each row sums to `1`, verified in code):


$$
causal attention weights =
1.000000  0.000000  0.000000  0.000000
0.268941  0.731059  0.000000  0.000000
0.274069  0.274069  0.451863  0.000000
0.235004  0.235004  0.142537  0.387456
$$


Notice the shape: strictly lower-triangular-plus-diagonal, exactly mirroring the mask — this is the signature of causal attention, and it is why visualizing a causal attention-weight matrix always shows an upper-right triangle of exact zeros.

### Step 3: The Full Decoder Block Forward Pass, Worked End to End

**Step 3a — attention output.** Multiplying the causal weights above by $\mathbf{V}=\mathbf{X}$ gives the attention output for each of the 4 tokens (verified in code below):


$$
attn_{out} =
1.000000  0.000000  1.000000  0.000000
0.268941  0.731059  0.268941  0.731059
0.725931  0.725931  0.274069  0.274069
0.377541  0.377541  0.622459  0.622459
$$


Row `0`'s output is identical to its own input row `(1,0,1,0)` — expected, since row `0`'s attention weight is `100%` on itself. Every other row is a weighted blend of *only* the current and earlier rows of $\mathbf{X}$, never later ones — the causal constraint is now baked into the representation itself, not just the attention weights.

**Step 3b — residual add and first layer norm.** $resid1 = \mathbf{X} + attn_{out}$, then layer-normalized exactly per Part 5's Step 2 formula (each row independently rescaled to mean `0`, variance `1`):


$$
ln1 =
 0.999995  -0.999995   0.999995  -0.999995
-0.999991   0.999991  -0.999991   0.999991
 0.999991   0.999991  -0.999991  -0.999991
-0.999987  -0.999987   0.999987   0.999987
$$


**Step 3c — feedforward, residual, and second layer norm.** Using the same small fixed feedforward weights ($d_{\text{model}}=4 \rightarrow  d_{\text{ff}}=8 \rightarrow  d_{\text{model}}=4$, `ReLU` in between) as Part 5's worked example, `ln1 @ W1` → `ReLU` → `@ W2` gives $ffn_{out}$, and $resid2 = ln1 + ffn_{out}$ is layer-normalized to produce the block's final output:


$$
ffn_{out} =                              ln2 (block output) =
-0.142999  -0.489598  -0.913995   0.409498     1.320865  -1.394994   0.428541  -0.354412
-1.737384  -0.871292  -1.016590  -0.212098    -1.218585   0.745694  -0.724585   1.197476
-1.581585  -0.267497  -3.042171   1.190089     0.184870   0.891701  -1.676525   0.599954
-0.849389  -1.918575  -0.193398   0.396895    -0.672919  -1.268384   0.806275   1.135028
$$


This $4\times 4$ matrix is one GPT decoder block's complete output — one row per token, ready to be fed as the input to the next stacked block (a real GPT stacks `12`, `24`, or many more such blocks, each with its own learned weights), or, if this were the final block, passed through one final layer norm and the output head to produce next-token logits.

**Step 3d — how prediction and generation actually use this.** At inference time, the output head converts the *last* row of the final block's output (the representation of the most recent token, having attended causally to everything before and including itself) into vocabulary logits, softmaxed into $\mathbf{P}(next token | context)$ — exactly the distribution the causal-LM objective (previous chapter) trained the model to produce. Every earlier row's output is also a valid "next-token" prediction for the position right after it, which is exactly what makes it possible to train on *all* positions of a sequence in a single forward pass (Step 1e of the previous chapter) even though at generation time only the very last position's prediction is actually used to decide what to generate next.

### Step 4: Parameter Counting, Worked Step by Step

**Step 4a — the hypothetical config.** Consider a small hypothetical GPT with vocabulary size $\mathbf{V}=10,000$, embedding dimension $d_{\text{model}}=128$, $n_{layers}=4$ decoder blocks, $n_{heads}=4$ (the per-block parameter count below does not actually depend on how the `128` dimensions are split into heads, only on $d_{\text{model}}$ itself — Part 5's multi-head attention reshapes the same $\mathbf{Q}/\mathbf{K}/\mathbf{V}$ projections, it does not add separate weight matrices per head), feedforward hidden dimension $d_{\text{ff}} = 4\times d_{\text{model}} = 512$ (the standard $4\times $ ratio), and a maximum context length of `256` tokens (for the learned positional embedding table).

**Step 4b — embedding parameters.** Token embedding table: $\mathbf{V} \times  d_{\text{model}} = 10,000 \times  128 = 1,280,000$. Learned positional embedding table: $context_{length} \times  d_{\text{model}} = 256 \times  128 = 32,768$.

**Step 4c — per-block attention parameters.** Self-attention needs three projections $W_Q, W_K, W_V$, each $d_{\text{model}} \times  d_{\text{model}}$ plus a $d_{\text{model}}$-length bias, and one output projection $W_O$ of the same shape: $3 \times  (d_{\text{model}}² + d_{\text{model}}) + (d_{\text{model}}² + d_{\text{model}}) = 4 \times  (d_{\text{model}}² + d_{\text{model}}) = 4 \times  (128² + 128) = 4 \times  (16,384 + 128) = 4 \times  16,512 = 66,048$ parameters per block for attention alone.

**Step 4d — per-block feedforward parameters.** $\mathbf{W}_1: d_{\text{model}} \times  d_{\text{ff}}$ plus bias $d_{\text{ff}}$, and $\mathbf{W}_2: d_{\text{ff}} \times  d_{\text{model}}$ plus bias $d_{\text{model}}$: $(128\times 512 + 512) + (512\times 128 + 128) = (65,536+512) + (65,536+128) = 66,048 + 65,664 = 131,712$ parameters per block.

**Step 4e — per-block layer-norm parameters.** Two layer norms per block (one after attention, one after feedforward), each with a learned scale $\gamma$ and shift $\beta $, each of length $d_{\text{model}}$: $2 \times  (2 \times  128) = 512$ parameters per block — tiny compared to attention and feedforward, but never exactly zero.

**Step 4f — total per block, and all blocks.** $66,048 (attention) + 131,712 (feedforward) + 512 (layer norms) = 198,272$ parameters per block. Across `4` blocks: $198,272 \times  4 = 793,088$.

**Step 4g — final layer norm and output head.** One final layer norm: $2 \times  128 = 256$ parameters. The output head, if **weight-tied** to the token embedding table (a common design choice, used by GPT-2 and reused here, that reuses the same $\mathbf{V}\times d_{\text{model}}$ matrix for both "look up a token's embedding" and "project a representation back to vocabulary logits," reasoning that both operations are, informally, "translate between a token identity and a $d_{\text{model}}$-dimensional space," so sharing the matrix saves parameters with little to no loss in quality) — adds `0` additional parameters. If left untied, it would add another full $\mathbf{V} \times  d_{\text{model}} = 1,280,000$.

**Step 4h — grand total.** Weight-tied: $1,280,000 (tok emb) + 32,768 (pos emb) + 793,088 (all blocks) + 256 (final ln) = 2,106,112$ parameters. Untied: add the extra `1,280,000`-parameter output head for `3,386,112` total. Notice how much of the *tied* total — over `60%` — sits in the single token-embedding table, purely a function of vocabulary size; this is the concrete numeric intuition (worked at hypothetical-model scale here, and confirmed at real-model scale in the Library Implementation section below) behind why vocabulary-size choices (Chapter 1) and weight tying matter disproportionately for smaller models.

## Where This Is Used in Machine Learning

The architecture derived here — learned token + positional embeddings, a stack of causally-masked decoder-only blocks, a final layer norm, and a (typically weight-tied) output head — is, essentially unchanged beyond scale and minor engineering variants (rotary or ALiBi positional schemes instead of learned embeddings, RMSNorm instead of LayerNorm, grouped-query attention instead of vanilla multi-head), the architecture behind every GPT-family model, LLaMA, Mistral, and effectively every production text-generating LLM covered in the rest of this book. The parameter-counting method of Step 4 is exactly what later chapters build on: the scaling-laws chapter treats total parameter count $N$ as the key independent variable predicting loss; the fine-tuning-and-PEFT chapter's LoRA method targets specifically the large $d_{\text{model}} \times  d_{\text{model}}$ attention and $d_{\text{model}} \times  d_{\text{ff}}$ feedforward matrices identified here as the parameter-heavy components (dwarfing the layer-norm parameters that LoRA typically leaves untouched); and the inference-optimization chapter's KV-cache technique caches exactly the per-position $\mathbf{K}$ and $\mathbf{V}$ vectors this chapter's causal-attention computation produces, to avoid recomputing them at every generation step.

## Diagrams

```mermaid
flowchart TB
    Tok["Token IDs"] --> TE["Token Embedding (V x d_model)"]
    Pos["Position indices 0..T-1"] --> PE["Learned Positional Embedding<br/>(context_length x d_model)"]
    TE --> Add["+ (elementwise)"]
    PE --> Add
    Add --> B1["Decoder Block 1:<br/>Causal Self-Attn -> Add&Norm -> FFN -> Add&Norm"]
    B1 --> B2["Decoder Block 2"]
    B2 --> Bdots["... (N blocks total)"]
    Bdots --> BN["Decoder Block N"]
    BN --> LNf["Final Layer Norm"]
    LNf --> Head["Output Head (d_model -> V logits)<br/>(often weight-tied with Token Embedding)"]
    Head --> Probs["softmax -> P(next token | context)"]
```

```mermaid
flowchart LR
    subgraph Mask["Causal mask, T=4 (True = masked to -inf)"]
        direction TB
        R0["i=0: F T T T"]
        R1["i=1: F F T T"]
        R2["i=2: F F F T"]
        R3["i=3: F F F F"]
    end
    Mask --> Softmax["softmax per row<br/>(only unmasked entries get nonzero weight)"]
    Softmax --> W["Causal attention weights:<br/>row i sums to 1 over columns 0..i only"]
```

```mermaid
flowchart TB
    Total["Total parameters (hypothetical config: V=10000, d_model=128, 4 layers)"]
    Total --> TE2["Token embedding: 1,280,000 (61%)"]
    Total --> PE2["Positional embedding: 32,768 (2%)"]
    Total --> Blocks["4 decoder blocks: 793,088 (38%)"]
    Blocks --> Attn["  per block attention: 66,048"]
    Blocks --> FFN["  per block feedforward: 131,712"]
    Blocks --> LN["  per block layer norms: 512"]
    Total --> Final["Final layer norm: 256 (~0%)"]
```

## From-Scratch Implementation

A minimal decoder-only Transformer block — causal masking, self-attention, residual+norm, feedforward, residual+norm — implemented directly with raw PyTorch tensor operations (no `nn.TransformerDecoderLayer` or `nn.MultiheadAttention`), reproducing every number in Steps 2–3 exactly.

```python
import torch

torch.set_printoptions(precision=6, sci_mode=False)


def layer_norm(x, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    return (x - mean) / torch.sqrt(var + eps)


def causal_mask(seq_len):
    # True where key position j > query position i (must be masked to -inf)
    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)


def gpt_decoder_block(X, W1, b1, W2, b2):
    """X: (T, d_model). Single-head self-attention with Q=K=V=X for traceability
    (a real block uses learned, distinct W_Q/W_K/W_V/W_O projections and multiple
    heads; the causal-masking and residual/norm mechanics are identical either way)."""
    d_k = X.shape[-1]
    scores = X @ X.T / (d_k ** 0.5)
    mask = causal_mask(X.shape[0])
    scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    attn_out = weights @ X

    resid1 = X + attn_out
    ln1 = layer_norm(resid1)

    hidden = torch.relu(ln1 @ W1 + b1)
    ffn_out = hidden @ W2 + b2
    resid2 = ln1 + ffn_out
    ln2 = layer_norm(resid2)
    return weights, attn_out, ln1, ffn_out, ln2


X = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0],
], dtype=torch.float64)

d_model, d_ff = 4, 8
# Same small fixed feedforward weights as Part 5's Transformer-chapter worked
# example (np.random.seed(0), rounded to 2 decimals), so the block-level output
# can be checked against Steps 2-3's hand-worked numbers.
import numpy as np
np.random.seed(0)
W1 = torch.tensor(np.round(np.random.randn(d_model, d_ff) * 0.5, 2), dtype=torch.float64)
b1 = torch.zeros(d_ff, dtype=torch.float64)
W2 = torch.tensor(np.round(np.random.randn(d_ff, d_model) * 0.5, 2), dtype=torch.float64)
b2 = torch.zeros(d_model, dtype=torch.float64)

weights, attn_out, ln1, ffn_out, ln2 = gpt_decoder_block(X, W1, b1, W2, b2)
print("causal attention weights:\n", weights)
print("attn_out:\n", attn_out)
print("ln1:\n", ln1)
print("ffn_out:\n", ffn_out)
print("ln2 (block output):\n", ln2)
```

Output:


$$
`causal attention weights:
 tensor([[1.000000, 0.000000, 0.000000, 0.000000],
        [0.268941, 0.731059, 0.000000, 0.000000],
        [0.274069, 0.274069, 0.451863, 0.000000],
        [0.235004, 0.235004, 0.142537, 0.387456]], dtype=torch.float64)
attn_out:
 tensor([[1.000000, 0.000000, 1.000000, 0.000000],
        [0.268941, 0.731059, 0.268941, 0.731059],
        [0.725931, 0.725931, 0.274069, 0.274069],
        [0.377541, 0.377541, 0.622459, 0.622459]], dtype=torch.float64)
ln1:
 tensor([[ 0.999995, -0.999995,  0.999995, -0.999995],
        [-0.999991,  0.999991, -0.999991,  0.999991],
        [ 0.999991,  0.999991, -0.999991, -0.999991],
        [-0.999987, -0.999987,  0.999987,  0.999987]], dtype=torch.float64)
ffn_out:
 tensor([[-0.142999, -0.489598, -0.913995,  0.409498],
        [-1.737384, -0.871292, -1.016590, -0.212098],
        [-1.581585, -0.267497, -3.042171,  1.190089],
        [-0.849389, -1.918575, -0.193398,  0.396895]], dtype=torch.float64)
ln2 (block output):
 tensor([[ 1.320865, -1.394994,  0.428541, -0.354412],
        [-1.218585,  0.745694, -0.724585,  1.197476],
        [ 0.184870,  0.891701, -1.676525,  0.599954],
        [-0.672919, -1.268384,  0.806275,  1.135028]], dtype=torch.float64)`
$$


Every number matches Steps 2d and 3a–3c exactly.

## Library Implementation

Loading the smallest pretrained GPT-2 checkpoint (`gpt2`, ~124M parameters) via `transformers` and inspecting its architecture, then comparing its total parameter count — computed automatically by the library — against the hand-worked formula from Step 4, applied this time to GPT-2's *real* configuration:

```python
from transformers import GPT2LMHeadModel

model = GPT2LMHeadModel.from_pretrained("gpt2")
config = model.config
print(f"n_embd (d_model): {config.n_embd}")
print(f"n_layer: {config.n_layer}")
print(f"n_head: {config.n_head}")
print(f"n_positions (context length): {config.n_positions}")
print(f"vocab_size: {config.vocab_size}")
print(f"tie_word_embeddings: {config.tie_word_embeddings}")

total_params = sum(p.numel() for p in model.parameters())
print(f"\ntotal parameters (library count): {total_params:,}")

wte = model.transformer.wte.weight.numel()
wpe = model.transformer.wpe.weight.numel()
block_params = sum(p.numel() for p in model.transformer.h[0].parameters())
n_blocks = len(model.transformer.h)
ln_f = sum(p.numel() for p in model.transformer.ln_f.parameters())

print(f"\ntoken embedding (wte):    {wte:,}")
print(f"positional embedding (wpe): {wpe:,}")
print(f"params per block:          {block_params:,}")
print(f"all {n_blocks} blocks:              {block_params * n_blocks:,}")
print(f"final layer norm:          {ln_f:,}")

manual_total = wte + wpe + block_params * n_blocks + ln_f
print(f"\nmanual total (weight-tied, matching Step 4's formula): {manual_total:,}")
print(f"matches library total exactly: {manual_total == total_params}")

# Apply this chapter's hand-derived per-block formula (Step 4c-4e) to GPT-2's own
# d_model=768, d_ff=3072 and confirm it reproduces the library's per-block count.
d_model, d_ff = config.n_embd, 4 * config.n_embd
attn = 4 * (d_model ** 2 + d_model)
ffn = (d_model * d_ff + d_ff) + (d_ff * d_model + d_model)
ln = 2 * (2 * d_model)
formula_block = attn + ffn + ln
print(f"\nStep 4 formula applied to GPT-2's config: {formula_block:,} (library: {block_params:,})")
```

Output:


$$
n_{embd} (d_{\text{model}}): 768
n_{layer}: 12
n_{head}: 12
n_{positions} (context length): 1024
vocab_{size}: 50257
tie_word_embeddings: True

total parameters (library count): 124,439,808

token embedding (wte):    38,597,376
positional embedding (wpe): 786,432
params per block:          7,087,872
all 12 blocks:              85,054,464
final layer norm:          1,536

manual total (weight-tied, matching Step 4's formula): 124,439,808
matches library total exactly: True

Step 4 formula applied to GPT-2's config: 7,087,872 (library: 7,087,872)
$$


GPT-2's well-known "~124M parameters" figure is reproduced exactly by the same embedding-plus-blocks-plus-final-norm formula worked by hand in Step 4 on the hypothetical small config — confirming the formula, not just the toy numbers, is correct. Note also that `token embedding (38,597,376)` alone accounts for roughly `31%` of the model's total parameters, the real-scale version of the "most parameters live in the embedding table" observation from Step 4h.

## Exercises

1. **Hand-compute a causal mask.** For a sequence length $T=5$ (`0`-indexed positions `0..4`), write out the $5\times 5$ causal mask (`True` = masked to $-inf$) and state how many unmasked entries row $i=2$ has.
   **Answer:** The mask has `True` at every `(i,j)` with $j>i$, `False` elsewhere (on and below the diagonal):
   
$$
j=0   j=1   j=2   j=3   j=4
   i=0: F     T     T     T     T
   i=1: F     F     T     T     T
   i=2: F     F     F     T     T
   i=3: F     F     F     F     T
   i=4: F     F     F     F     F
$$

   Row $i=2$ has unmasked entries at $j=0,1,2$ — exactly `3` ($= i+1$) unmasked entries, matching the general rule from Step 2c.

2. **Parameter counting, applied.** For a GPT config with $d_{\text{model}}=256$, $d_{\text{ff}}=1024$ (the standard $4\times $ ratio), compute the number of parameters in one decoder block's attention sub-layer ($W_Q, W_K, W_V, W_O$, each with bias) using Step 4c's formula.
   **Answer:** $4 \times  (d_{\text{model}}² + d_{\text{model}}) = 4 \times  (256² + 256) = 4 \times  (65,536 + 256) = 4 \times  65,792 = 263,168$ parameters.

3. **Weight tying's practical effect.** Explain, using Step 4g–4h's numbers, why weight tying matters proportionally more for a small hypothetical model (Step 4's $\mathbf{V}=10,000, d_{\text{model}}=128$ example) than it would for a much larger model with the same vocabulary size but $d_{\text{model}}=4096$.
   **Answer:** Weight tying saves exactly one $\mathbf{V} \times  d_{\text{model}}$ matrix ($10,000 \times  128 = 1,280,000$ params in Step 4's example). For the small model, this saved amount (`1,280,000`) is a large fraction of the *total* tied parameter count (`2,106,112`) — over `60%` — so tying versus not tying changes the total parameter count by more than `50%`. For a model with $d_{\text{model}}=4096$ instead, the saved embedding matrix is $10,000 \times  4096 = 40,960,000$ — larger in absolute terms, but the per-block attention and feedforward parameter counts grow with $d_{\text{model}}²$ (Step 4c/4d), so the *blocks'* total parameter count grows far faster than the embedding table's $\mathbf{O}(d_{\text{model}})$ growth; the tied-vs-untied embedding savings shrink to a much smaller fraction of an overall much larger model. Weight tying is a fixed absolute saving that matters most, proportionally, for smaller models or models with unusually large vocabularies relative to $d_{\text{model}}$.

4. **Coding exercise.** Using this chapter's $gpt_{decoder}_block$ function, run it on the same $\mathbf{X}$ but with the causal mask *removed* (i.e., ordinary bidirectional self-attention, as in Part 5's Transformer chapter) and compare the resulting `ln2` output to the causal version's `ln2`. Which rows differ, and why?
   **Answer:** Running $gpt_{decoder}_block$ with $causal_{mask}$ replaced by an all-`False` mask (no masking) reproduces exactly Part 5's Transformer-chapter-style bidirectional computation. Only row `3` (the last position) is unaffected at *every* stage: under the causal mask, the last position could already attend to all four positions (nothing is in its future), so removing the mask changes nothing about which positions row `3` can see — its attention weights, $attn_{out}$, `ln1`, $ffn_{out}$, and `ln2` are all numerically identical in both versions (verified by running both and diffing row `3`: exactly `0` difference). Rows `0`, `1`, and `2` do gain visibility into positions that were previously masked (row `0` goes from attending only to itself, weights `[1,0,0,0]`, to attending over all four positions), and this measurably changes their *pre-normalization* values — row `0`'s $attn_{out}$ differs by up to `0.378` and its `ln1` by about $8\times 10⁻⁶$. However, for this chapter's specific toy $\mathbf{X}$ (each row is a permutation of two `1`s and two `0`s), the *final* `ln2` output for rows `0`–`2` turns out to be numerically identical between the two versions as well (max diff $\approx 1.5\times 10⁻¹⁰$, i.e. floating-point noise) — layer normalization's mean/variance rescaling happens to erase the pre-norm differences for this particular symmetric input. This is a coincidence of the chosen toy $\mathbf{X}$, not a general property of layer normalization or of causal-vs-bidirectional attention: with an asymmetric $\mathbf{X}$, `ln2` would differ for rows `0`–`2` just as $attn_{out}$ and `ln1` do. The one claim that generalizes beyond this toy example is about row `3`: because a sequence's last position already sees every other position under a causal mask, removing the mask can never change that row's output, at any stage of the block, for any input.

## Key Takeaways

- GPT is a **decoder-only** Transformer: no encoder (there is only one sequence), and no cross-attention (nothing separate to attend to) — each block keeps only self-attention and feedforward, wrapped in the same residual-connection-and-layer-norm scaffolding derived in Part 5.
- **Causal masking** sets every attention score `(i,j)` with $j>i$ to $-∞$ before softmax, forcing position `i`'s attention weights over future positions to exactly `0`; worked by hand for a 4-token sequence, producing a strictly lower-triangular-plus-diagonal attention-weight matrix.
- A full decoder block's forward pass — causal self-attention → residual+norm → feedforward → residual+norm — was walked through end to end on a 4-token example, matching a from-scratch PyTorch tensor implementation exactly.
- **Parameter counting** breaks a GPT model's total size into token embedding ($\mathbf{V}\times d_{\text{model}}$), positional embedding, $N$ decoder blocks (each attention: $4\times (d_{\text{model}}²+d_{\text{model}})$, feedforward: $2\times (d_{\text{model}}\times d_{\text{ff}}+d_{\text{ff}})$-ish, layer norms: small), and a final layer norm — worked by hand for a hypothetical small config (`2,106,112` total, weight-tied) and confirmed to reproduce GPT-2's actual `124,439,808` parameters exactly when applied to GPT-2's real configuration ($d_{\text{model}}=768, n_{layer}=12, vocab=50,257$).
- Weight tying (sharing the token-embedding and output-head matrices) removes one full $\mathbf{V}\times d_{\text{model}}$ matrix's worth of parameters, mattering proportionally most for smaller models or unusually large vocabularies.

## Further Reading

- **Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2 paper, 2019)** — the exact architecture and configuration ($d_{\text{model}}=768$ for the smallest variant) inspected in this chapter's Library Implementation.
- **Radford et al., "Improving Language Understanding by Generative Pre-Training" (GPT-1 paper, 2018)** — the original decoder-only-Transformer-plus-causal-LM design this chapter derives.
- **Press and Wolf, "Using the Output Embedding to Improve Language Models" (EACL, 2017)** — motivates the weight-tying design choice discussed in Step 4g.
- **The Transformers chapter of this book** ([05-deep-learning-architectures/04-transformers.md](../05-deep-learning-architectures/04-transformers.md)) — derives every sub-mechanism (self-attention, residual connections, layer normalization, the feedforward sub-layer, sinusoidal positional encoding) this chapter reuses without re-deriving.
- **The Pretraining Objectives chapter of this part** ([06-large-language-models/02-pretraining-objectives.md](02-pretraining-objectives.md)) — derives the causal language modeling loss that motivates the causal-masking mechanism in Step 2.
- **The Scaling Laws chapter of this part** ([06-large-language-models/04-scaling-laws.md](04-scaling-laws.md)) — builds directly on this chapter's parameter-counting method, treating total parameter count $N$ as the key variable predicting model loss.
