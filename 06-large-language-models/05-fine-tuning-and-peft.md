# Fine-Tuning and PEFT (LoRA)

## Intuition

A pretrained LLM, as the previous two chapters described it, has learned general-purpose language statistics from a huge, generic corpus — it is good at predicting *some* plausible next token, not necessarily the next token a specific application needs (a customer-support tone, a legal-document format, a company's internal jargon). **Fine-tuning** is the process of continuing training on a smaller, task-specific dataset so the model's weights shift toward that specific behavior. The most direct way to do this — **full fine-tuning** — simply resumes ordinary gradient descent (same loss, same optimizer, same backward pass this book has used throughout) on every one of the model's weights. The problem is not the *method*, which is nothing new; the problem is *cost*: modern LLMs have billions of parameters, and full fine-tuning requires storing a gradient and (for Adam) two optimizer moment estimates *for every single parameter*, on top of the weights themselves — meaning fine-tuning a 1.5B-parameter model can require more GPU memory than an entry-level GPU has, and fine-tuning a 70B model requires a small cluster.

**Parameter-Efficient Fine-Tuning (PEFT)** methods sidestep this by freezing the pretrained weights entirely and training only a small number of *new* parameters injected into the model — often under 1% of the original count. This chapter derives the most widely used PEFT method, **LoRA (Low-Rank Adaptation)**, step by step: the key insight is that the *update* a fine-tuning run would apply to a weight matrix can be well-approximated by a much smaller, low-rank matrix, so instead of learning a full-size update, LoRA learns two small matrices whose product approximates it. The chapter closes by comparing LoRA to other PEFT variants (adapters, prefix tuning) and to the even-cheaper alternative of not touching the model's weights at all — prompting, covered in the next part's prompting chapter — to build a decision procedure for choosing among them.

## The Math

### Step 1: Full Fine-Tuning's Memory Cost, Worked Numerically

**Step 1a — what full fine-tuning has to store.** Training with the Adam optimizer (used throughout this book's deep learning chapters) requires, for **every** trainable parameter: the parameter itself (weights), its gradient (computed each backward pass), and two running-average optimizer states ($m$, the first moment, and $\mathbf{v}$, the second moment) that Adam maintains per parameter. In 32-bit floating point (4 bytes per number), that is `4` separate `4`-byte quantities per parameter: `1` weight + `1` gradient + `2` optimizer states = $4 \times  4 = 16$ bytes per parameter, before counting activation memory (which scales with batch size and sequence length, not just parameter count, and is not the focus here).

**Step 1b — worked example.** For a $\mathbf{N} = 1.5\times 10^9$ (1.5B)-parameter model:

- Weights: $1.5\times 10^9 \times  4 bytes = 6\times 10^9 bytes = 6.0 GB$.
- Gradients: same size as weights, `6.0 GB`.
- Adam optimizer states ($m$ and $\mathbf{v}$, each the size of the weights): $2 \times  6.0 GB = 12.0 GB$.
- **Total: $6.0 + 6.0 + 12.0 = 24.0 GB$**, before any activation memory — already more than a common 24GB consumer GPU can hold once activations are added, for a model that is small by modern standards (GPT-2 XL is 1.5B; contemporary frontier models are 100-1000× larger).

**Step 1c — the PEFT alternative, previewed.** If only $k$ new parameters are trained instead of all $N$, the same `16` bytes/parameter applies only to those $k$ parameters — the original $N$ weights are stored once (no gradient, no optimizer state needed for frozen weights, since they never update) in whatever precision they were loaded at. When $k << N$, this collapses the trainable-parameter memory cost from being proportional to the whole model down to being proportional to a tiny injected addition. LoRA is the mechanism that makes $k$ small while keeping fine-tuning quality close to full fine-tuning's.

### Step 2: LoRA, Derived Step by Step

**Step 2a — the hypothesis behind LoRA.** Fine-tuning updates a pretrained weight matrix $\mathbf{W} ∈ \mathbf{R}^{d_{out} \times  d_{in}}$ to $\mathbf{W} + ΔW$. Hu et al. (2021) hypothesized — and verified empirically — that the update $\Delta \mathbf{W}$ needed for a downstream task has a low **intrinsic rank**: even though $\Delta \mathbf{W}$ is technically a full $d_{out} \times  d_{in}$ matrix, most of the useful information in it can be captured by a much lower-rank approximation. This is the same idea as low-rank matrix approximation used elsewhere in ML (e.g., truncated SVD for dimensionality reduction) applied specifically to a fine-tuning weight update.

**Step 2b — the low-rank factorization.** Instead of learning $\Delta \mathbf{W}$ directly (a $d_{out} \times  d_{in}$-parameter object), LoRA factors it as the product of two much smaller matrices:


$$
\Delta \mathbf{W} = \mathbf{B} @ \mathbf{A},   where \mathbf{B} ∈ R^{d_{out} \times  r},  \mathbf{A} ∈ R^{r \times  d_{in}},  r << min(d_{in}, d_{out})
$$


$r$ (the **rank**) is a small hyperparameter, typically `4`-`64`. $\mathbf{A}$ is initialized to small random values and $\mathbf{B}$ is initialized to all zeros, so that at the very start of fine-tuning $ΔW = \mathbf{B}@\mathbf{A} = 0$ exactly — the adapted model behaves identically to the frozen pretrained model before any training happens, guaranteeing training starts from the known-good pretrained behavior rather than a random perturbation of it.

**Step 2c — the forward pass with LoRA.** The modified linear layer's forward pass becomes:


$$
h = \mathbf{x} @ \mathbf{W}^T + (alpha/r) * (\mathbf{x} @ \mathbf{A}^T @ \mathbf{B}^T)
$$


where $\mathbf{W}$ is **frozen** (no gradient computed, no optimizer state stored for it) and only $\mathbf{A}$ and $\mathbf{B}$ are trainable. `alpha` is a scaling hyperparameter (often set equal to $r$, giving a scaling factor of `1`) that controls how strongly the low-rank update contributes relative to the frozen path; it plays a role analogous to a learning-rate multiplier specifically for the adapter path.

**Step 2d — parameter count, worked numerically.** Take a weight matrix matching GPT-2-small's attention projections, `d_in = d_out = 768` (the $d_{\text{model}}$ from the GPT architecture chapter), with LoRA rank $r = 8$.

Full update $\Delta \mathbf{W}$ would need: `d_out × d_in = 768 × 768 = 589,824` parameters.

LoRA's $\mathbf{A}$ needs: `r × d_in = 8 × 768 = 6,144` parameters. LoRA's $\mathbf{B}$ needs: $d_{out} \times  r = 768 \times  8 = 6,144$ parameters.

**Step 1:** total LoRA parameters $= 6,144 + 6,144 = 12,288$.
**Step 2:** reduction factor $= 589,824 / 12,288 = 48.0$ — LoRA trains **48× fewer** parameters than a full update to this one matrix would require, while `B@A` still has the same $768\times 768$ *shape* once multiplied out (it is low-rank, not low-dimensional — it still updates every entry of the original matrix, just through a rank-`8` bottleneck).
**Step 3:** as a percentage, $12,288 / 589,824 \approx  2.08%$ of the full update's parameter count.

This 48× reduction applies per adapted matrix; applying LoRA to only the attention projections (not the feedforward layers) of a full multi-layer model compounds the savings further, which is exactly what the Library Implementation section below measures on an actual (tiny) pretrained model.

## Where This Is Used in Machine Learning

LoRA (and PEFT methods generally) is the default way most practitioners customize an LLM today: it is how a single base model can be adapted into dozens of task-specific variants cheaply (each variant is just a few megabytes of $\mathbf{A}$/$\mathbf{B}$ matrices, swappable at inference time without reloading the multi-gigabyte base model), how fine-tuning became feasible on a single consumer GPU for models that would otherwise require a multi-GPU cluster, and how organizations serving many customers can maintain many customized "adapters" against one shared frozen base deployment. It directly follows from the previous chapter's scaling-law argument: since training a bigger base model from scratch is enormously expensive, the economically dominant strategy is to train one excellent base model once, then adapt it cheaply and repeatedly — which is precisely PEFT's role in the LLM lifecycle (pretraining → this chapter's adaptation stage → alignment, covered next).

## Diagrams

```mermaid
flowchart TB
    subgraph Full["Full Fine-Tuning"]
        direction TB
        W1["Pretrained weight matrix W<br/>(d_out x d_in)"] --> U1["Every entry of W<br/>updated by gradient descent"]
        U1 --> Cost1["Memory: gradient + 2 Adam states<br/>PER PARAMETER of W"]
    end
    subgraph LoRAFig["LoRA Fine-Tuning"]
        direction TB
        W2["Pretrained weight matrix W<br/>(frozen, no gradient stored)"] --> Add["h = xW^T + (alpha/r) x A^T B^T"]
        A["Trainable A (r x d_in)"] --> Add
        B["Trainable B (d_out x r), init to zero"] --> Add
        Add --> Cost2["Memory: gradient + 2 Adam states<br/>ONLY for A and B (tiny)"]
    end
```

```mermaid
flowchart LR
    X["Input x"] --> Wpath["x @ W^T<br/>(frozen pretrained path)"]
    X --> Apath["x @ A^T<br/>(d_in -> r, the 'down-projection')"]
    Apath --> Bpath["(x@A^T) @ B^T<br/>(r -> d_out, the 'up-projection')"]
    Wpath --> Sum["+"]
    Bpath -->|"scaled by alpha/r"| Sum
    Sum --> H["Output h"]
```

```mermaid
flowchart TD
    Start["Need to adapt a pretrained LLM<br/>to a new task or domain"] --> Q1{"Is the task expressible<br/>as instructions/examples<br/>in the prompt?"}
    Q1 -->|"Yes, and few labeled examples"| Prompt["Use prompting / in-context learning<br/>(no training, cheapest, most flexible,<br/>see the Prompting chapter)"]
    Q1 -->|"No, need behavior baked in,<br/>or too many examples to fit in context"| Q2{"Is compute/GPU memory<br/>severely constrained?"}
    Q2 -->|"Yes"| LoRA["Use LoRA / PEFT<br/>(train <1% of params,<br/>near full-fine-tuning quality)"]
    Q2 -->|"No, and maximum quality<br/>on a large, high-value dataset needed"| Full["Use full fine-tuning<br/>(most expressive, most expensive)"]
```

## From-Scratch Implementation

```python
import torch

torch.manual_seed(0)


class LoRALinear(torch.nn.Module):
    """A frozen pretrained linear layer with a trainable low-rank LoRA update.

    h = x @ W^T + (alpha / r) * (x @ A^T @ B^T)
    W is frozen; only A and B receive gradients.
    """

    def __init__(self, d_in, d_out, r, alpha=None):
        super().__init__()
        # "Pretrained" frozen weight (in practice loaded from a checkpoint).
        self.weight = torch.nn.Parameter(torch.randn(d_out, d_in) * 0.01, requires_grad=False)
        # LoRA down-projection A: small random init.
        self.A = torch.nn.Parameter(torch.randn(r, d_in) * 0.01)
        # LoRA up-projection B: zero init, so ΔW = B@A = 0 at the start of training.
        self.B = torch.nn.Parameter(torch.zeros(d_out, r))
        self.r = r
        self.alpha = alpha if alpha is not None else r

    def forward(self, x):
        base = x @ self.weight.T
        lora_update = (x @ self.A.T) @ self.B.T
        return base + (self.alpha / self.r) * lora_update


layer = LoRALinear(d_in=4, d_out=4, r=2)
x = torch.tensor([[1.0, 0.0, 1.0, 0.0]])

out_before = layer(x)
base_only = x @ layer.weight.T
print("output before any training (B is zero-init, so equals base-only output):")
print(out_before)
print("base-only output x @ W^T:", base_only)
print("output before any training equals base-only output:", torch.allclose(out_before, base_only))

trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in layer.parameters() if not p.requires_grad)
print(f"\ntrainable params (A + B): {trainable}")
print(f"frozen params (W):        {frozen}")

# Confirm the 768x768, rank-8 worked example from Step 2d directly in code.
d_in, d_out, r = 768, 768, 8
full_update_params = d_in * d_out
lora_params = r * d_in + d_out * r
print(f"\nStep 2d check: full update params = {full_update_params:,}, "
      f"LoRA params = {lora_params:,}, reduction = {full_update_params / lora_params:.1f}x")
```

Output:


$$
output before any training (\mathbf{B} is zero-init, so equals base-only output):
tensor([[-0.0138,  0.0053,  0.0067,  0.0124]], grad_{fn}=<AddBackward0>)
base-only output \mathbf{x} @ \mathbf{W}^T: tensor([[-0.0138,  0.0053,  0.0067,  0.0124]])
output before any training equals base-only output: True

trainable params (\mathbf{A} + \mathbf{B}): 16
frozen params (\mathbf{W}):        16

Step 2d check: full update params = 589,824, LoRA params = 12,288, reduction = 48.0x
$$


## Library Implementation

Hugging Face's `peft` library applies LoRA (and other PEFT methods) to an existing pretrained model in a few lines, injecting $\mathbf{A}$/$\mathbf{B}$ matrices into the specified target modules and freezing everything else automatically. This is run below on $sshleifer/tiny-gpt2$ (a real, tiny GPT-2-architecture checkpoint), targeting its fused query/key/value projection ($c_{attn}$) — the module GPT-2 uses in place of separate $W_Q, W_K, W_V$ matrices.

```python
from transformers import GPT2LMHeadModel
from peft import LoraConfig, get_peft_model

model = GPT2LMHeadModel.from_pretrained("sshleifer/tiny-gpt2")
total_before = sum(p.numel() for p in model.parameters())
print("base model total params:", total_before)
print("n_embd (d_model):", model.config.n_embd, " n_layer:", model.config.n_layer)

config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["c_attn"],  # GPT-2's fused QKV projection
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
)
peft_model = get_peft_model(model, config)
peft_model.print_trainable_parameters()

trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
total = sum(p.numel() for p in peft_model.parameters())
print(f"trainable: {trainable}  total: {total}  pct: {100 * trainable / total:.4f}%")

# Hand-verify: tiny-gpt2 has n_embd=2, n_layer=2. c_attn projects n_embd -> 3*n_embd (fused QKV),
# so its weight shape is (in=2, out=6). Per layer: A is (r x in) = 8x2 = 16, B is (out x r) = 6x8 = 48.
# Per-layer LoRA params = 16 + 48 = 64; across 2 layers = 128.
in_features, out_features, r = model.config.n_embd, 3 * model.config.n_embd, 8
per_layer = r * in_features + out_features * r
print(f"\nhand-check: per-layer LoRA params = {per_layer}, "
      f"x {model.config.n_layer} layers = {per_layer * model.config.n_layer}")
```

Output:


$$
base model total params: 102714
n_{embd} (d_{\text{model}}): 2  n_{layer}: 2
trainable params: 128 || all params: 102,842 || trainable%: 0.1245
trainable: 128  total: 102842  pct: 0.1245%

hand-check: per-layer LoRA params = 64, \mathbf{x} 2 layers = 128
$$


The library's reported `128` trainable parameters matches the hand-computed formula ($r\times in_{features} + out_{features}\times r$, summed across layers) exactly, confirming the from-scratch understanding of LoRA's parameter count against the actual library implementation — even on a real (if tiny) pretrained GPT-2 checkpoint rather than a hypothetical layer.

### Other PEFT Methods, Briefly

- **Adapters** (Houlsby et al., 2019) insert small bottleneck feedforward blocks (down-project, nonlinearity, up-project) *between* existing Transformer sub-layers, rather than reparameterizing an existing weight matrix's update. They add a small amount of inference latency (an extra forward pass through the adapter block) that LoRA avoids, since LoRA's `B@A` can be mathematically merged into $\mathbf{W}$ after training ($\mathbf{W}' = \mathbf{W} + (alpha/r)\mathbf{B}@\mathbf{A}$), leaving zero extra inference cost.
- **Prefix tuning** (Li and Liang, 2021) prepends a small number of trainable "virtual token" vectors to the keys and values at every attention layer, steering the model's behavior without touching any weight matrix at all. It trains even fewer parameters than LoRA in many configurations, but can be harder to optimize and typically uses some of the model's effective context length.
- All three (LoRA, adapters, prefix tuning) share PEFT's core idea — freeze the pretrained weights, train a small number of new parameters — differing only in *where* the new parameters are injected and how they interact with the frozen computation.

### Choosing a Strategy

As summarized in the third diagram above: reach for **prompting** first (cheapest, no training, most flexible — covered in the forthcoming prompting chapter of this part) when the task can be expressed as instructions or a handful of examples fitting in the context window; reach for **LoRA/PEFT** when the behavior needs to be reliably baked into the model's weights (not re-explained on every call) but compute or memory is limited, or many task-specific variants of one base model are needed cheaply; reach for **full fine-tuning** only when maximum achievable quality on a large, high-value dataset is worth the substantially higher compute and memory cost quantified in Step 1.

## Exercises

1. **Full fine-tuning memory, hand-computed.** Using Step 1a's `16` bytes/parameter (FP32 weights + gradients + 2 Adam states), compute the total memory (excluding activations) required to fully fine-tune a $\mathbf{N} = 350\times 10^6$ (350M)-parameter model.
   **Answer:** $350\times 10^6 \times  16 bytes = 5.6\times 10^9 bytes = 5.6 GB$. Broken down: weights `1.4 GB`, gradients `1.4 GB`, Adam states `2.8 GB`, total `5.6 GB`.

2. **LoRA parameter count, hand-computed.** For a weight matrix with `d_in = 1024, d_out = 4096` (a feedforward up-projection, a common LoRA target) and rank $r = 16$, compute the number of LoRA parameters and the reduction factor versus a full update.
   **Answer:** Full update: `d_in × d_out = 1024 × 4096 = 4,194,304`. LoRA: $\mathbf{A}$ has `r × d_in = 16 × 1024 = 16,384`; $\mathbf{B}$ has $d_{out} \times  r = 4096 \times  16 = 65,536$. Total LoRA params $= 16,384 + 65,536 = 81,920$. Reduction factor $= 4,194,304 / 81,920 = 51.2\times $.

3. **Why zero-initialize B?** Step 2b initializes $\mathbf{B}$ to all zeros and $\mathbf{A}$ to small random values (not the reverse). Explain what would go wrong if both $\mathbf{A}$ and $\mathbf{B}$ were randomly initialized instead.
   **Answer:** If both $\mathbf{A}$ and $\mathbf{B}$ were random, $ΔW = \mathbf{B}@\mathbf{A}$ would be a random nonzero matrix at the very start of training, so the "adapted" model would immediately diverge from the pretrained model's behavior before any training signal had been seen — effectively injecting random noise into a model that started out well-calibrated. Zero-initializing $\mathbf{B}$ (while $\mathbf{A}$ stays random) guarantees $\mathbf{B}@\mathbf{A} = 0$ regardless of what $\mathbf{A}$ contains, so training starts exactly at the frozen pretrained model's behavior and the loss can only improve on top of a known-good starting point, exactly as verified in the From-Scratch Implementation's $output before any training equals base-only output: True$ check.

4. **Coding exercise.** Extend this chapter's `LoRALinear` class with a `merge()` method that computes $W_{merged} = \mathbf{W} + (alpha/r) * \mathbf{B} @ \mathbf{A}$ and returns a plain (non-LoRA) linear layer using $W_{merged}$, then verify that its output on the same input $\mathbf{x}$ matches `LoRALinear.forward(x)` after training has changed $\mathbf{A}$ and $\mathbf{B}$ away from their initial values.
   **Answer:**
   ```python
   def merge(self):
       W_merged = self.weight + (self.alpha / self.r) * (self.B @ self.A)
       merged_layer = torch.nn.Linear(self.weight.shape[1], self.weight.shape[0], bias=False)
       merged_layer.weight = torch.nn.Parameter(W_merged)
       return merged_layer
   ```
   After 5 SGD steps ($lr=0.1$) pushing `layer(x)` toward a target of `[1,1,1,1]`, $\mathbf{A}$ and $\mathbf{B}$ move away from their initial values, and `layer(x)` becomes $tensor([[-0.0095, 0.0095, 0.0109, 0.0165]])$. Calling `layer.merge()` and evaluating $merged_{layer}(\mathbf{x})$ gives $tensor([[-0.0095, 0.0095, 0.0109, 0.0165]])$ — identical (`torch.allclose` returns `True`) — because $\mathbf{x} @ W_{merged}^\mathbf{T} = \mathbf{x} @ \mathbf{W}^\mathbf{T} + (alpha/r) \mathbf{x} @ (\mathbf{B}@\mathbf{A})^\mathbf{T} = \mathbf{x} @ \mathbf{W}^\mathbf{T} + (alpha/r)(\mathbf{x}@\mathbf{A}^\mathbf{T})@\mathbf{B}^\mathbf{T}$, which is algebraically the same expression `LoRALinear.forward` computes. Merging is exact, not an approximation, which is exactly why LoRA adds zero inference-time cost once merged.

## Key Takeaways

- **Full fine-tuning** updates every weight and requires storing a gradient plus two Adam optimizer states per parameter (`16` bytes/parameter in FP32) — `24 GB` for a 1.5B-parameter model, before activations, which is why it becomes impractical at scale.
- **LoRA** freezes the pretrained weight $\mathbf{W}$ and learns a low-rank update $ΔW = \mathbf{B}@\mathbf{A}$ ($\mathbf{B}$ zero-initialized so training starts at the frozen model's exact behavior), reducing trainable parameters by the ratio `(d_in × d_out) / (r × (d_in + d_out))` — a **48× reduction** was verified for a $768\times 768$ matrix at rank `8` (and a $51.2\times $ reduction for a $1024\times 4096$ matrix at rank `16`, Exercise 2).
- The `peft` library's reported trainable-parameter count on a real (tiny) pretrained GPT-2 checkpoint matched the from-scratch hand-computed formula exactly, confirming the derivation against a working implementation.
- **Adapters** add small feedforward blocks between sub-layers (some inference-time cost); **prefix tuning** prepends trainable virtual tokens to attention keys/values (no weight-matrix changes at all); LoRA's `B@A` can be merged into $\mathbf{W}$ after training for zero added inference latency, which neither alternative achieves as directly.
- Choose **prompting** when the task fits in context and needs no permanent weight change (cheapest, most flexible), **LoRA/PEFT** when behavior must be baked in under compute/memory constraints or many cheap task variants are needed, and **full fine-tuning** only when maximum quality on a large, high-value dataset justifies the substantially higher cost.

## Further Reading

- **Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)** — the paper deriving the low-rank update factorization this chapter works through step by step.
- **Houlsby et al., "Parameter-Efficient Transfer Learning for NLP" (2019)** — the original adapter-modules PEFT method.
- **Li and Liang, "Prefix-Tuning: Optimizing Continuous Prompts for Generation" (2021)** — the prefix-tuning PEFT method briefly compared above.
- **Hugging Face `peft` library documentation** — the library used in this chapter's Library Implementation, covering LoRA and additional PEFT methods (IA3, AdaLoRA, and others) beyond this chapter's scope.
- **The Scaling Laws chapter of this part** ([06-large-language-models/04-scaling-laws.md](04-scaling-laws.md)) — establishes why training a bigger base model from scratch is expensive enough that adapting an existing one (this chapter) is usually the economically dominant strategy.
- **The Prompting and In-Context Learning chapter of this part** ([06-large-language-models/07-prompting-and-in-context-learning.md](07-prompting-and-in-context-learning.md)) — the no-training alternative referenced in this chapter's decision procedure, for tasks expressible directly in the prompt.
