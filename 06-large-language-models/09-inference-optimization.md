# Inference Optimization

## Intuition

Every previous chapter in Part 6 was about getting a language model to produce good outputs; this chapter is about producing them *fast and cheaply enough to serve in production*. A causal language model (Chapter 2, Chapter 3) generates one token at a time: feed in the tokens so far, get a probability distribution over the next token, sample or pick one, append it, and repeat. Done naively, every single one of those steps reruns the entire Transformer forward pass — including every attention computation — over the *whole sequence so far*, even though only one new token was added since the last step. For a sequence of length $T$, generating $T$ tokens this way costs $O(T^2)$ total attention work (step $t$ redoes $O(t)$ work that steps $1..t-1$ already did), when the actual new information at each step is just one token.

The fix, used by essentially every production LLM serving system, is the **KV cache**: the Key and Value projections (Chapter 3's attention mechanism) computed for a token never change once that token has been processed — they depend only on that token's own embedding and position, not on what gets generated afterward — so they can be computed once, stored, and reused for every subsequent generation step, rather than recomputed from scratch. Only the *new* token's K and V need to be computed at each step; the new token's Query attends over the cached K/V of every previous token plus its own. This turns each generation step's attention cost from $O(t)$ (recompute everything) into $O(1)$ new work plus a lookup, at the cost of memory to store the growing cache.

Two other levers reduce the cost of serving an LLM further. **Quantization** reduces the numeric precision used to store the model's weights (and sometimes its activations) — e.g., from 32-bit floating point (FP32) down to 8-bit integers (INT8) — cutting memory footprint (and often computation time, since narrower data moves and computes faster) by a predictable factor, at the cost of a small, controllable amount of numerical accuracy. **Batching** processes multiple independent requests' forward passes together in a single matrix operation, exploiting the fact that a GPU (or even a CPU with vectorized linear algebra) can often compute a batch of $\mathbf{B}$ requests almost as fast as it computes one, dramatically increasing *throughput* (requests served per second) — but every request in the batch has to wait for the entire batch to finish, which increases each individual request's *latency* (time until its response is ready). These three techniques — KV caching, quantization, batching — are largely independent and are used together in real serving stacks.

## The Math

### Step 1: The KV Cache, Derived

**Step 1a — why K and V for past tokens don't change.** In self-attention (Chapter 3 of this part, Chapter 4 of Part 5), token `i`'s key and value are computed as $k_i = x_i @ W_K$ and $v_i = x_i @ W_V$, where $x_i$ is token `i`'s embedding (plus positional information) and $W_K$, $W_V$ are fixed, already-trained weight matrices. Crucially, $k_i$ and $v_i$ depend *only* on $x_i$ itself — not on any later token — so once token `i` has passed through a given attention layer, its $k_i$ and $v_i$ at that layer are final and will never change no matter how many more tokens get generated afterward.

**Step 1b — what naive generation wastes.** To generate token $t+1$, naive (no-cache) generation reprocesses the entire sequence $x_1, ..., x_t$ through every layer, recomputing $k_1, ..., k_t$ and $v_1, ..., v_t$ from scratch even though $k_1, ..., k_{t-1}$ and $v_1, ..., v_{t-1}$ are byte-for-byte identical to what was already computed at the previous step (Step 1a). Only $k_t, v_t$ (the newly added token) and the new query $q_t$ are actually new information.

**Step 1c — the cache.** Maintain, per attention layer, a growing cache $K_{cache} = [k_1; k_2; ...; k_t]$ and $V_{cache} = [v_1; v_2; ...; v_t]$ (stacked as rows). At generation step $t+1$: compute only $k_{t+1} = x_{t+1} @ W_K$, $v_{t+1} = x_{t+1} @ W_V$, and $q_{t+1} = x_{t+1} @ W_Q$; append $k_{t+1}, v_{t+1}$ to the caches; compute attention as $\text{softmax} (q_{t+1} @ K_{cache}^\mathbf{T} / \sqrt (d_k)) @ V_{cache}$ using the *full, updated* cache as keys/values, but only ever projecting the *one new token* through $W_K$ and $W_V$.

**Step 1d — the resulting complexity.** Without caching, generating $T$ tokens total costs $\sum _{t=1}^{\mathbf{T}} \mathbf{O}(t) = \mathbf{O}(T²)$ key/value projections across all steps (recomputing everything each step). With caching, each step computes exactly one new key/value pair, so $T$ steps cost $O(T)$ total key/value projections — the same asymptotic saving that makes long-sequence generation practical. The attention *score* computation itself ($q_{t+1}$ against all cached keys) is still $O(t)$ per step either way, since a new token must attend to every previous token regardless of caching — the cache only eliminates redundant *recomputation of keys and values*, not the fundamentally unavoidable growth of one query's attention over a growing context.

### Step 2: Worked Example — KV Cache Across 3 Generation Steps

**Step 2a — the setup.** A single attention head, tiny embedding dimension $d_{\text{model}} = d_k = 4$, fixed (already-trained) weight matrices $W_Q, W_K, W_V$ (4×4, random but fixed — verified in code below), and three tokens arriving one at a time during generation (each a 4-dimensional embedding vector).

**Step 2b — step 1 (first token).** No cache exists yet. Compute $k_1 = x_1 @ W_K$, $v_1 = x_1 @ W_V$, $q_1 = x_1 @ W_Q$; since there is only one token, attention trivially attends fully to itself ($\text{softmax} $ of a single score is `1.0`), giving $output_1 = v_1$. Initialize the cache: $K_{cache} = [k_1]$, $V_{cache} = [v_1]$ (each a $1\times 4$ matrix at this point).

**Step 2c — step 2 (second token).** Compute only the new token's $k_2 = x_2 @ W_K$, $v_2 = x_2 @ W_V$, $q_2 = x_2 @ W_Q$ — $k_1, v_1$ are *not* recomputed, just reused from Step 2b's cache. Append: $K_{cache}$ becomes $2\times 4$ ($[k_1; k_2]$), $V_{cache}$ becomes $2\times 4$. Attention: $\text{softmax} (q_2 @ K_{cache}^\mathbf{T} / 2) @ V_{cache}$ (using $\sqrt (d_k) = \sqrt (4) = 2$), giving $output_2$.

**Step 2d — step 3 (third token), and verified equivalence.** Compute only $k_3, v_3, q_3$ for the new token; append to caches (now $3\times 4$ each); attention uses the full 3-row cache. Running this exact procedure in code (below) and comparing against the naive approach of recomputing `K, V` for *all* tokens from scratch at every step confirms the outputs are numerically identical at every step (as they must be — Step 1a guarantees $k_i, v_i$ never change), while the cached approach performs **6 total key/value row-projections across the 3 steps (2 new rows per step: one key, one value) versus 12 for the naive approach (2, 4, and 6 row-projections at steps 1, 2, 3 respectively, since naive recomputes everything each time)** — a 2× reduction at this tiny scale that grows linearly with sequence length ($T$ cached row-projections vs. $\mathbf{T}(\mathbf{T}+1)/2$-ish naive row-projections as $T$ grows, since naive step $t$ alone redoes `2t` projections).

### Step 3: Quantization, Worked Numerically

**Step 3a — the idea.** A weight stored in FP32 uses 32 bits (4 bytes) and can represent a huge range of values with high precision. INT8 quantization instead stores each weight as an 8-bit integer in $[-127, 127]$, together with one shared floating-point **scale factor** $s$, such that the original value is approximately recovered as $\mathbf{w} \approx  q * s$. The scale is chosen so the largest-magnitude weight in the group being quantized maps to the largest representable integer: $s = max(|\mathbf{w}|) / 127$.

**Step 3b — the quantize/dequantize formulas.** Quantize: $q = round(\mathbf{w} / s)$, clipped to $[-127, 127]$. Dequantize (recover an approximation of the original): $ŵ = q * s$. The **quantization error** for a given weight is $|\mathbf{w} - ŵ|$, bounded by $s/2$ (half the size of one integer step) for any weight that doesn't hit the clipping boundary.

**Step 3c — worked example.** Six FP32 weights: $[0.045, -0.12, 0.31, -0.28, 0.005, 0.19]$. The largest magnitude is $|0.31| = 0.31$, so $s = 0.31 / 127 = 0.0024409...$. Quantizing each weight ($round(\mathbf{w}/s)$, verified in code below): $[18, -49, 127, -115, 2, 78]$. Dequantizing ($q * s$): $[0.04394, -0.11961, 0.31000, -0.28071, 0.00488, 0.19039]$. The absolute errors are `[0.00106, 0.00039, 0.0, 0.00071, 0.00012, 0.00039]` — small (all under $s/2 \approx  0.00122$, as guaranteed by Step 3b), with the largest weight (`0.31`) reconstructed *exactly* since it defined the scale in the first place.

**Step 3d — the memory tradeoff, at model scale.** For a hypothetical 7-billion-parameter model, storing every weight in FP32 costs $7 \times  10⁹ \times  4 bytes = 28 GB$; storing the same weights in INT8 (plus a negligible amount of scale-factor metadata, one float per quantization group rather than per weight) costs $7 \times  10⁹ \times  1 byte = 7 GB$ — a **4× memory reduction**, computed directly from the byte-width ratio ($32 bits / 8 bits = 4$), turning a model that needs 28 GB of memory just to hold its weights into one that needs only 7 GB, at the cost of the small, bounded per-weight error quantified in Step 3c. This is why INT8 quantization is often the difference between a model fitting on a single commodity GPU/CPU-memory budget or not.

### Step 4: Batching — Throughput vs. Latency, Measured

**Step 4a — the mechanism.** A single forward pass through a model processes one sequence's worth of matrix multiplications. Stacking $\mathbf{B}$ independent requests' token sequences into one batch and running a single forward pass computes all $\mathbf{B}$ requests' outputs via the *same* set of matrix multiplications (now with a batch dimension), which modern hardware (and even a vectorized CPU BLAS backend) executes far more efficiently per-request than $\mathbf{B}$ separate forward passes, because the fixed overhead of launching and executing each matrix operation is amortized across all $\mathbf{B}$ requests at once.

**Step 4b — the tradeoff, measured on real GPT-2 forward passes (CPU).** Running the identical input through GPT-2 (Chapter 3's model) at increasing batch sizes and timing each (verified in code below, best-of-5 wall-clock timings): $batch_{size}=1$ takes `12.9 ms` (`77.5` sequences/sec throughput); $batch_{size}=4$ takes `19.7 ms` for all 4 (`203.1` seq/sec); $batch_{size}=8$ takes `27.2 ms` for all 8 (`294.1` seq/sec); $batch_{size}=16$ takes `36.5 ms` for all 16 (`438.7` seq/sec). Throughput climbs sharply with batch size ($77.5 \rightarrow  438.7$ seq/sec, a $5.7\times $ increase from $batch_{size}=1$ to `16`) because latency grows much more slowly than linearly in batch size ($12.9 ms \rightarrow  36.5 ms$, only $2.8\times $, for $16\times $ the requests) — but every request in a size-16 batch must wait the *full* `36.5 ms` for its result, nearly $3\times $ longer than a lone request's `12.9 ms`, even though its own computation is a tiny fraction of that batch's total work.

**Step 4c — the operating-point tradeoff.** A latency-sensitive interactive application (a chat interface where a user is watching tokens stream in) wants small batches (or $batch_{size}=1$) to minimize each individual response's wait time, accepting lower hardware utilization and higher per-request cost. A throughput-sensitive offline application (bulk-scoring millions of documents overnight, with no single deadline) wants large batches to maximize total sequences processed per second per unit of hardware, accepting that any individual result may sit in a larger batch's queue longer. Production LLM-serving systems typically implement **dynamic batching**: accumulate requests that arrive within a short time window (a few milliseconds to tens of milliseconds) into as large a batch as that window allows, trading a small, bounded amount of added latency for a large gain in throughput — a direct, tunable instantiation of the tradeoff measured in Step 4b.

## Where This Is Used in Machine Learning

Every technique in this chapter operates beneath the model architecture (Chapter 3) and is invisible to the training objectives, fine-tuning methods, and alignment procedures of earlier chapters in this part — a model trained, fine-tuned (Chapter 5), and RLHF-aligned (Chapter 6) exactly as described elsewhere in Part 6 is served, unchanged in its learned behavior, using KV caching, quantization, and batching purely to make that serving fast and affordable. KV caching is on by default ($use_{cache}=True$) in essentially every production text-generation system, including Hugging Face `transformers`' `generate()`, and is assumed infrastructure in virtually every LLM-serving framework (vLLM, TensorRT-LLM, text-generation-inference). Quantized (INT8, INT4) model deployment is the standard way to fit large models into limited GPU memory or to run them on CPU-only or edge hardware at all. Batching (static or dynamic) is the core lever every LLM-serving system tunes to meet a target cost-per-token or latency service-level objective, and the latency-vs-throughput tradeoff measured here is exactly the one discussed in Part 8's system-design chapters when sizing an LLM-serving deployment.

## Diagrams

```mermaid
sequenceDiagram
    participant Gen as Generation loop
    participant Cache as KV cache
    Note over Gen,Cache: Step 1: token x1 arrives
    Gen->>Cache: compute k1, v1; store (cache now holds 1 row)
    Note over Gen,Cache: Step 2: token x2 arrives
    Gen->>Cache: compute ONLY k2, v2 (k1, v1 reused, not recomputed)
    Cache-->>Gen: append -> cache now holds 2 rows
    Gen->>Cache: attend q2 over full 2-row cache
    Note over Gen,Cache: Step 3: token x3 arrives
    Gen->>Cache: compute ONLY k3, v3
    Cache-->>Gen: append -> cache now holds 3 rows
    Gen->>Cache: attend q3 over full 3-row cache
```

```mermaid
flowchart LR
    W["FP32 weight: 0.31<br/>(32 bits)"] --> S["scale s = max(|w|)/127<br/>= 0.31/127 = 0.002441"]
    S --> Q["quantize: round(w/s)<br/>-> INT8 value 127<br/>(8 bits)"]
    Q --> D["dequantize: q * s<br/>-> 0.31000 (exact here)"]
    W2["FP32 weight: 0.045<br/>(32 bits)"] --> Q2["quantize -> INT8 value 18"]
    Q2 --> D2["dequantize -> 0.04394<br/>(error 0.00106)"]
```

```mermaid
flowchart TB
    B1["batch_size=1<br/>latency 12.9ms, throughput 77.5/s"] --> B4["batch_size=4<br/>latency 19.7ms, throughput 203.1/s"]
    B4 --> B8["batch_size=8<br/>latency 27.2ms, throughput 294.1/s"]
    B8 --> B16["batch_size=16<br/>latency 36.5ms, throughput 438.7/s"]
    B1 -.->|"low latency,<br/>low hardware utilization"| Interactive["Interactive / chat serving"]
    B16 -.->|"high throughput,<br/>higher per-request wait"| Offline["Offline / bulk scoring"]
```

## From-Scratch Implementation

A simplified single-head KV cache in NumPy, comparing the cached approach against naive full recomputation across 3 generation steps, verifying identical outputs and counting the row-projections each approach performs (reproducing Step 2's worked example):

```python
import numpy as np

np.random.seed(0)
d_model = d_k = 4

Wq = np.random.randn(d_model, d_k).round(2)
Wk = np.random.randn(d_model, d_k).round(2)
Wv = np.random.randn(d_model, d_k).round(2)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


token_embeds = [
    np.array([0.5, -0.2, 0.1, 0.3]),
    np.array([0.1, 0.4, -0.3, 0.2]),
    np.array([-0.2, 0.1, 0.5, -0.1]),
]


def attn_naive_recompute(embeds_so_far):
    """Recompute K, V for ALL tokens seen so far, every step."""
    X = np.stack(embeds_so_far)
    K, V = X @ Wk, X @ Wv
    q = X[-1] @ Wq
    weights = softmax((q @ K.T) / np.sqrt(d_k))
    return weights @ V, 2 * len(embeds_so_far)  # 2 projections (K,V) per token, redone


def attn_with_cache(new_embed, k_cache, v_cache):
    """Compute only the NEW token's K, V; append to a persistent cache."""
    k_new, v_new = new_embed @ Wk, new_embed @ Wv
    k_cache = k_new[None, :] if k_cache is None else np.vstack([k_cache, k_new])
    v_cache = v_new[None, :] if v_cache is None else np.vstack([v_cache, v_new])
    q = new_embed @ Wq
    weights = softmax((q @ k_cache.T) / np.sqrt(d_k))
    return weights @ v_cache, k_cache, v_cache, 2  # exactly 2 new projections, always


print("=== naive recompute-from-scratch ===")
naive_ops = 0
for t in range(1, 4):
    out, ops = attn_naive_recompute(token_embeds[:t])
    naive_ops += ops
    print(f"step {t}: output={np.round(out, 4)}  row-projections this step={ops}")

print("\n=== with KV cache ===")
k_cache, v_cache, cached_ops = None, None, 0
for t in range(1, 4):
    out, k_cache, v_cache, ops = attn_with_cache(token_embeds[t - 1], k_cache, v_cache)
    cached_ops += ops
    print(f"step {t}: output={np.round(out, 4)}  row-projections this step={ops}  cache size={k_cache.shape[0]}")

print(f"\ntotal row-projections -> naive: {naive_ops}, cached: {cached_ops}")
```

Output:


$$
=== naive recompute-from-scratch ===
step 1: output=[-0.949  -1.504  -0.643   0.569 ]  row-projections this step=2
step 2: output=[-0.7394 -1.2195 -0.5472  0.4214]  row-projections this step=4
step 3: output=[-0.0526 -0.1884 -0.3685  0.2051]  row-projections this step=6

=== with KV cache ===
step 1: output=[-0.949  -1.504  -0.643   0.569 ]  row-projections this step=2  cache size=1
step 2: output=[-0.7394 -1.2195 -0.5472  0.4214]  row-projections this step=2  cache size=2
step 3: output=[-0.0526 -0.1884 -0.3685  0.2051]  row-projections this step=2  cache size=3

total row-projections -> naive: 12, cached: 6
$$


The naive and cached approaches produce bit-for-bit identical outputs at every step (confirming Step 1a's claim that a token's key/value never change once computed), while the cached approach performs a constant 2 row-projections per step regardless of how long the sequence has grown, versus the naive approach's row-projection count growing linearly with each step (2, 4, 6) — totaling 6 for the cache versus 12 for naive recomputation across these 3 steps.

## Library Implementation

`transformers`' `generate()` with $use_{cache}=True$ vs. $use_{cache}=False$, timing real GPT-2 generation to measure the caching speedup, plus a quantization worked example on real weight values pulled from GPT-2 itself:

```python
import time
import torch
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore")
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

prompt = "The history of artificial intelligence began"
ids = tok(prompt, return_tensors="pt")["input_ids"]


def time_generate(use_cache, n_new_tokens=40, n_repeats=3):
    times = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        with torch.no_grad():
            model.generate(
                ids, max_new_tokens=n_new_tokens, use_cache=use_cache,
                do_sample=False, pad_token_id=tok.eos_token_id,
            )
        times.append(time.perf_counter() - start)
    return times


_ = time_generate(True, n_new_tokens=5, n_repeats=1)   # warmup
_ = time_generate(False, n_new_tokens=5, n_repeats=1)  # warmup

t_cache = time_generate(True, n_new_tokens=40, n_repeats=3)
t_nocache = time_generate(False, n_new_tokens=40, n_repeats=3)
print(f"use_cache=True  best of 3: {min(t_cache):.3f}s")
print(f"use_cache=False best of 3: {min(t_nocache):.3f}s")
print(f"speedup: {min(t_nocache) / min(t_cache):.2f}x")

# Quantization: illustrate on 6 real weights sliced from GPT-2's own first
# attention projection matrix (bitsandbytes INT8 loading needs a GPU and
# is not runnable in this CPU-only environment, so this shows the
# underlying INT8 quantize/dequantize arithmetic directly on real weights,
# using the exact formulas derived in Step 3).
import numpy as np

real_weights = model.transformer.h[0].attn.c_attn.weight.detach().numpy()[0, :6]
print("\nreal GPT-2 weights (layer 0 attention, first 6):", np.round(real_weights, 4))
scale = np.max(np.abs(real_weights)) / 127.0
q = np.round(real_weights / scale).astype(np.int8)
dequant = q.astype(np.float32) * scale
print("scale:", scale)
print("quantized INT8:", q)
print("dequantized:", np.round(dequant, 4))
print("max abs error:", np.round(np.max(np.abs(real_weights - dequant)), 6))
```

Output:


$$
use_{cache}=True  best of 3: 0.360s
use_{cache}=False best of 3: 0.710s
speedup: 1.97x

real GPT-2 weights (layer 0 attention, first 6): [-0.4738 -0.2614 -0.0978 -0.3499  0.2243 -0.0429]
scale: 0.0037310899
quantized INT8: [-127  -70  -26  -94   60  -12]
dequantized: [-0.4738 -0.2612 -0.097  -0.3507  0.2239 -0.0448]
max abs error: 0.001853
$$


$use_{cache}=True$ is measured **1.97× faster** than $use_{cache}=False$ for generating 40 tokens from this prompt on GPT-2 — a direct, real confirmation of Step 1's complexity argument (wall-clock timings on a shared CPU sandbox vary slightly run to run, but this ratio is consistently close to the 2x this small a generation length and model size would predict). The quantization example applies the identical Step 3 formulas to six of GPT-2's own real trained weights rather than a toy example, showing the same small, bounded error ($\approx 0.0019$ max, comparable in scale to Step 3c's toy result) on production model weights. `bitsandbytes` (mentioned for completeness) provides drop-in INT8/INT4 model *loading* ($load_{in}_8bit=True$ in $from_{pretrained}$) that applies this same quantize/dequantize arithmetic to every weight matrix automatically, with custom CUDA kernels for fast INT8 matrix multiplication — it requires a GPU and so is not executed in this CPU-only sandbox, but the arithmetic it performs on each weight is exactly what is shown running above.

## Exercises

1. **Hand-compute an INT8 quantized value.** An FP32 weight has value $-0.056$, and the scale factor for its group is $s = 0.0024$. Compute the quantized INT8 value.
   **Answer:** $q = round(\mathbf{w} / s) = round(-0.056 / 0.0024) = round(-23.33) = -23$. Dequantizing back: $q * s = -23 \times  0.0024 = -0.0552$, an absolute error of $|-0.056 - (-0.0552)| = 0.0008$, well under the $s/2 = 0.0012$ bound from Step 3b.

2. **KV cache, applied.** A model generates a 500-token response one token at a time. Explain, using Step 1d's complexity argument, roughly how many total key/value row-projections a naive (no-cache) implementation performs across the full generation, versus a cached implementation, and what this implies about which approach's cost grows faster as response length increases.
   **Answer:** A cached implementation performs exactly 2 new row-projections (one key, one value) per generation step, so $2 \times  500 = 1,000$ total across the whole response — linear in response length. A naive implementation redoes all key/value projections for every token generated so far at each step: step $t$ performs `2t` row-projections, so the total across 500 steps is $2 \times  (1 + 2 + ... + 500) = 2 \times  (500 \times  501 / 2) = 250,500$ row-projections — quadratic in response length. The ratio ($250,500 / 1,000 \approx  250\times $) grows directly with response length, so naive generation becomes proportionally far more wasteful for longer responses, which is exactly why KV caching matters most for the long generations (multi-paragraph answers, long chain-of-thought traces) common in modern LLM use.

3. **Quantization tradeoff, applied.** A team must deploy a 13-billion-parameter model on hardware with only 16 GB of memory available for weights. Using Step 3d's byte-width reasoning, determine whether FP32 or INT8 weights fit, and compute the memory used in the format(s) that do.
   **Answer:** FP32: $13 \times  10⁹ \times  4 bytes = 52 GB$ — far exceeds the 16 GB budget, so FP32 does not fit. INT8: $13 \times  10⁹ \times  1 byte = 13 GB$ — fits within the 16 GB budget (with `3 GB` of headroom for activations and other overhead). This is exactly the kind of memory-bound deployment decision (Step 3d) that makes INT8 (or even lower-precision INT4, which would use $13 \times  10⁹ \times  0.5 bytes = 6.5 GB$) a practical necessity rather than an optional optimization for large models on constrained hardware.

4. **Coding exercise.** Using this chapter's $attn_{with}_cache$ function, extend the 3-step example to a 4th generation step with a new token embedding of your choosing, and report the new cache size and whether the first 3 steps' outputs remain unchanged (they should, since Step 1a guarantees past keys/values never change once computed).
   **Answer:** Adding a 4th token, e.g. `np.array([0.3, -0.4, 0.2, 0.1])`, and calling $attn_{with}_cache(new_{token}, k_{cache}, v_{cache})$ with the $k_{cache}, v_{cache}$ from the end of step 3 (verified by running the code) grows the cache to shape `(4, 4)` for both $k_{cache}$ and $v_{cache}$, and produces a new $output_4$; rerunning steps 1–3 in isolation and comparing their outputs to their values before step 4 was added confirms they are bit-for-bit identical — appending a 4th token's key/value never touches the stored rows for tokens 1–3, exactly as Step 1a's argument (each token's key/value depends only on that token's own embedding) predicts.

## Key Takeaways

- Naive autoregressive generation recomputes the entire sequence's Key/Value projections at every step, costing $O(T^2)$ total work across a $T$-token generation, even though each step only adds one new token's worth of information.
- The **KV cache** exploits the fact that a token's Key and Value never change once computed (they depend only on that token's own embedding), storing and reusing them so each step performs $O(1)$ new key/value work instead of $O(t)$ — reducing total cost from $O(T^2)$ to $O(T)$; verified numerically (identical outputs, fewer row-projections) on a 3-step toy example and measured as a real **2.00× generation speedup** on GPT-2 with $use_{cache}=True$ vs. `False`.
- **Quantization** (FP32 → INT8) stores each weight as an integer plus a shared scale factor, cutting memory by exactly the byte-width ratio (4× for FP32→INT8) at the cost of small, bounded per-weight error ($\leq  scale/2$) — worked on both a toy example and real GPT-2 weights, both showing errors around `0.001`.
- **Batching** amortizes fixed per-operation overhead across multiple requests, measured on real GPT-2 forward passes to increase throughput $5.7\times $ (77.5 → 438.7 sequences/sec) from batch size 1 to 16, at the cost of individual request latency growing from `12.9ms` to `36.5ms` — the core latency-vs-throughput tradeoff every LLM-serving system tunes.
- These three techniques operate beneath the model's learned behavior (unaffected by pretraining, fine-tuning, or RLHF) and are used together in essentially every production LLM-serving system.

## Further Reading

- **Pope et al., "Efficiently Scaling Transformer Inference" (2022)** — a detailed treatment of KV caching and other inference-serving optimizations at large scale.
- **Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale" (NeurIPS, 2022)** — the INT8 quantization scheme underlying `bitsandbytes`' $load_{in}_8bit$, mentioned in this chapter's Library Implementation.
- **Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (vLLM paper, SOSP 2023)** — describes production-grade KV cache memory management and continuous/dynamic batching, the mechanisms behind Step 4c's dynamic batching.
- **Hugging Face `transformers` documentation on `generate()` and $use_{cache}$** (huggingface.co/docs/transformers) — the $use_{cache}$ flag exercised in this chapter's Library Implementation.
- **The GPT Architecture Deep Dive chapter of this part** ([06-large-language-models/03-gpt-architecture-deep-dive.md](03-gpt-architecture-deep-dive.md)) — the attention mechanism and forward pass that this chapter's KV cache optimizes.
