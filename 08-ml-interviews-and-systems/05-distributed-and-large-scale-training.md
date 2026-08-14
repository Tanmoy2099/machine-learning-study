# Distributed and Large-Scale Training

## Intuition

A single GPU trains a small model in minutes and a modest model in hours — and then, somewhere past a few hundred million parameters or a few million training examples, it simply cannot anymore. Not "slowly" — cannot: the model's parameters, gradients, and optimizer state no longer fit in the GPU's memory at once, or the wall-clock time to sweep the full dataset stretches from hours into weeks, past the point where anyone can afford to wait for a result. [Scaling Laws](../06-large-language-models/04-scaling-laws.md) established that bigger models trained on more data reliably perform better; this chapter is about the engineering response to that fact — how training gets spread across many GPUs (or many machines) so that "bigger" stays feasible at all.

There are two orthogonal problems that "distribute the training" can mean, and interviews reward keeping them distinct. The first is **too much data**: one GPU can hold the whole model but would take too long to see all the training examples — solved by **data parallelism**, copying the whole model onto every GPU and splitting the data across them. The second is **too much model**: the model itself, or its optimizer state, does not fit on one GPU no matter how little data is used — solved by **model parallelism** (splitting the model's layers or tensors across GPUs) or **pipeline parallelism** (splitting the model into stages and streaming batches through them like an assembly line). Most large-scale training in practice combines both problems and both solutions at once, but each is worth understanding on its own first. A third, complementary technique — **mixed-precision training** — attacks both problems simultaneously by using narrower numeric formats to shrink memory and speed up arithmetic, independent of how the work is split across devices.

## The Math

### Why Single-GPU Training Stops Scaling: A Memory Budget, Worked Numerically

Training a neural network with a gradient-based optimizer requires more memory than just the model's weights. For each parameter, a typical FP32 training setup with the Adam optimizer ([Optimizers](../04-neural-networks/05-optimizers.md)) must simultaneously hold:

- the parameter itself (4 bytes in FP32),
- its gradient (4 bytes),
- Adam's first moment estimate $m$ (4 bytes),
- Adam's second moment estimate $\mathbf{v}$ (4 bytes),

for a total of **16 bytes per parameter** before a single activation is stored — the parameter itself is only a quarter of that total.

**Step 1: Compute the static (parameter-and-optimizer) memory for a hypothetical 100-million-parameter model.**


$$
params:      100,000,000 \times  4 bytes = 0.4 GB
gradients:   100,000,000 \times  4 bytes = 0.4 GB
Adam m, \mathbf{v}:   100,000,000 \times  4 bytes \times  2 = 0.8 GB
--------------------------------------------
static total:                       1.6 GB
$$


**Step 2: Add activation memory.** Activations (the intermediate outputs of every layer, kept around for the backward pass) scale with batch size and network width/depth, not just parameter count. For a hypothetical 24-layer network with hidden width 1024 and batch size 32, a simple per-layer estimate is $batch_{size} \times  hidden_{width}$ activation values stored per layer:


$$
activations per layer: 32 \times  1024 = 32,768 elements
across 24 layers:       32,768 \times  24 = 786,432 elements
in FP32 bytes:          786,432 \times  4 = 3,145,728 bytes \approx  0.0031 GB
$$


**Step 3: Total and read the result.** $1.6 GB + 0.0031 GB \approx  1.60 GB$ for this specific toy shape — for this particular width/depth/batch combination, the static optimizer state dominates and activation memory is nearly negligible; but activation memory scales with batch size and sequence length (for a transformer, quadratically with sequence length inside attention), so a larger batch or longer context can flip that balance and make activations the dominant term instead. Either way, the qualitative conclusion holds: **optimizer state alone is 4× the raw parameter memory**, which is why the widely quoted rule of thumb "a model needs roughly 4× its parameter count in bytes just to train, before activations" undersells Adam-style optimizers specifically — 16 bytes/parameter (4 bytes params + 4 gradients + 8 Adam state) is the more precise version. Scale this same arithmetic to a billion-parameter model and the static memory alone is 16 GB — already at or past the limit of a single consumer GPU, before a single activation or a batch of data is loaded. This is the concrete, numeric version of "single-GPU training stops scaling."

### Data Parallelism: Gradient Averaging Across Workers

**Step 1: The idea.** Every worker (GPU) holds an identical, synchronized copy of the full model. The training data is split into disjoint shards, one per worker. Each worker computes a forward and backward pass on its own shard, producing its own local gradient. Because the loss is a mean over examples, the gradient of the full-batch loss is exactly the mean of the per-shard gradients — so workers exchange only their gradients (not their data or their full local loss), average them, and every worker applies the identical averaged gradient to its identical model copy, keeping all copies in sync.

**Step 2: Why simple averaging is exact, not an approximation.** For a loss $\mathbf{L}(\theta ) = (1/\mathbf{N}) \sum ᵢ ℓ(\theta , xᵢ)$ over N examples split evenly across K workers (each with N/K examples), the full gradient is:


$$
\nabla L(\theta ) = (1/N) \sum ᵢ \nabla ℓ(\theta , xᵢ) = (1/\mathbf{K}) \sum ₖ [ (1/(N/\mathbf{K})) \sum _{i in shard k} \nabla ℓ(\theta , xᵢ) ] = (1/\mathbf{K}) \sum ₖ \nabla L_k(\theta )
$$


which is exactly the mean of the K workers' local-shard gradients $\nabla L_k(\theta )$ (each itself a mean over that shard) — data parallelism recovers the identical full-batch gradient when shards are equal size, not an approximation to it. This is the mathematical justification for why the technique is correct, not just convenient.

**Step 3: Worked numeric example — 4 workers on a toy linear regression.** Fit $\mathbf{y} = \mathbf{w}\cdot \mathbf{x} + b$ on 16 points generated from $\mathbf{y} = 3x + 2 + noise$, split evenly into 4 shards of 4 points each, starting from $\mathbf{w} = 0.5, b = 0.0$. Each worker computes $grad_w = 2\cdot mean(error\cdot \mathbf{x})$, $grad_b = 2\cdot mean(error)$ on its own shard only:


$$
worker 0: grad_w=-0.006783  grad_b=-0.134596
worker 1: grad_w= 0.618142  grad_b=-2.708892
worker 2: grad_w=-1.553381  grad_b=-5.380976
worker 3: grad_w=-6.542716  grad_b=-8.041506
$$


**Step 4: Average the four workers' gradients** and compare against the gradient computed directly on the full 16-point dataset in one shot:


$$
averaged grad_w: -1.871184     full-batch grad_w: -1.871184
averaged grad_b: -4.066492     full-batch grad_b: -4.066492
$$


The two match to the precision shown (the tiny residual difference is only floating-point rounding, on the order of $1e-15$), which is the numeric confirmation of Step 2's algebra: **4 workers computing gradients on 4 disjoint shards and averaging them is mathematically identical to one worker computing the gradient on all 16 points at once** — the entire payoff of data parallelism is that this identical result is obtained roughly 4× faster in wall-clock time, since the 4 forward/backward passes happen concurrently rather than sequentially.

**Step 5: Apply the averaged gradient.** With learning rate $\eta  = 0.1$: $\mathbf{w} ← 0.5 - 0.1\times (-1.871184) = 0.687118$, $b ← 0.0 - 0.1\times (-4.066492) = 0.406649$ — every worker applies this exact update to its own copy, so all four copies remain bit-for-bit identical going into the next step. In a real system (PyTorch's `DistributedDataParallel`), this averaging happens via an efficient collective communication operation called **all-reduce**, which every worker calls simultaneously; no central "parameter server" is required for pure data parallelism, though larger deployments sometimes still use one for other reasons (fault tolerance, heterogeneous hardware).

### Model Parallelism and Pipeline Parallelism, as a Contrast

Data parallelism assumes the whole model fits on one device — it solves the "too much data" problem, not the "too much model" problem. When a model's parameters and optimizer state do not fit on a single GPU even with a batch size of one, two other strategies split the *model* itself:

**Model (tensor) parallelism** splits individual layers across devices — for example, a single large matrix multiplication's weight matrix is split column-wise across 4 GPUs, each computing a slice of the output, which are then concatenated or summed via communication between GPUs. This directly reduces per-GPU memory for that layer's weights, but requires a communication step (an all-reduce or all-gather) *within every forward and backward pass*, which is expensive unless the GPUs are connected by very high-bandwidth links (e.g., NVLink within one server) — this is why tensor parallelism is typically used only *within* a single machine's GPUs, not across machines connected by slower networking.

**Pipeline parallelism** instead splits the model *depth-wise* into sequential stages (e.g., layers 1–6 on GPU 1, layers 7–12 on GPU 2, and so on), and streams **micro-batches** through the stages like an assembly line: while GPU 2 processes micro-batch 1's forward pass, GPU 1 is already starting micro-batch 2's forward pass, keeping both GPUs busy rather than having GPU 2 sit idle waiting for GPU 1 to finish the whole batch. The cost is a **pipeline bubble** — GPU 1 is idle at the very start (before any micro-batch has reached it) and GPU 2 is idle at the very end (after the last micro-batch has left it) — which shrinks as a fraction of total time as more micro-batches are used, at the cost of more communication overhead and code complexity.

The interview-relevant summary: data parallelism is the default first choice (simple, no changes to the model's forward pass, near-linear speedup) and is used whenever the model fits on one device; model and pipeline parallelism are reached for only when the model itself does not fit, and real large-model training (e.g., large language models) typically **combines all three** — pipeline parallelism across groups of machines, tensor parallelism within each machine's GPUs, and data parallelism replicating that whole pipeline-and-tensor-parallel group multiple times over the full dataset.

### Mixed-Precision Training: An FP16 vs. FP32 Memory Comparison

**Step 1: The idea.** Standard training represents every number (weights, activations, gradients) as 32-bit floating point (FP32), giving high numeric precision but using 4 bytes per value. **Mixed-precision training** keeps a small set of numerically sensitive operations (notably the master copy of the weights and certain reductions) in FP32, but performs the bulk of the forward and backward pass — matrix multiplications especially — in 16-bit floating point (FP16 or, on newer hardware, BF16), which uses half the memory per value and runs substantially faster on GPUs with dedicated hardware (tensor cores) for 16-bit arithmetic.

**Step 2: Worked numeric example.** For a single weight tensor of shape `(1024, 1024)` — `1,048,576` elements:


$$
FP32: 1,048,576 \times  4 bytes = 4,194,304 bytes = 4.194304 MB
FP16: 1,048,576 \times  2 bytes = 2,097,152 bytes = 2.097152 MB
ratio: exactly 2.0\times
$$


**Step 3: Read the result and its limits.** Storing this one tensor in FP16 instead of FP32 exactly halves its memory footprint — the ratio is precisely `2.0`, not an approximation, since each FP16 value is defined to take exactly half the bytes of an FP32 value. Applied across an entire model's weights, gradients, and activations, this is why mixed precision typically cuts total training memory by roughly (not exactly) half — "roughly" because the optimizer's master weight copy and its moment estimates are usually still kept in FP32 for numeric stability, so the savings apply to activations, gradients, and the forward/backward-pass weight copies rather than every single stored value in the system. The numeric-stability cost is **reduced dynamic range**: FP16 cannot represent very small gradient values without underflowing to zero, which is why real mixed-precision implementations pair it with **loss scaling** (multiplying the loss by a large constant before the backward pass, then dividing the resulting gradients by the same constant before the optimizer step, which shifts small gradient values into FP16's representable range without changing the final update).

## Where This Is Used in Machine Learning

**Every large language model trained past a few hundred million parameters uses some combination of these techniques** — [Scaling Laws](../06-large-language-models/04-scaling-laws.md) makes the case for training ever-larger models, and this chapter's techniques are the only reason those models are trainable at all within a human-scale amount of wall-clock time and available hardware.

**Data parallelism is the default for nearly all training jobs that fit on one device**, from a modest computer-vision model trained on 8 GPUs to a research team's daily experiment iteration — it requires no change to the model architecture, only an averaging step, which is why frameworks like `DistributedDataParallel` make it close to a one-line change to an existing single-GPU training script.

**Mixed-precision training is close to a free win and is used almost universally on modern GPU hardware** for any model of meaningful size, since tensor cores make FP16/BF16 matrix multiplication substantially faster than FP32 in addition to using less memory — declining to use it, absent a specific numeric-stability reason, is generally leaving performance on the table.

**Interviewers ask about this topic to test whether a candidate has actually trained something at a scale beyond a laptop** — the "why doesn't this fit on one GPU" memory-accounting exercise (Step 1 above) is a common interview question precisely because it is easy to state and separates candidates who have internalized the actual memory cost of Adam-style optimizers from those who have only ever run small models where it never mattered.

## Diagrams

**Data-parallelism gradient averaging, matching the worked 4-worker example.**

```mermaid
flowchart TD
    subgraph WORKERS["Forward + backward pass, per worker"]
        W0["Worker 0<br/>shard 0 (4 points)<br/>grad_w=-0.0068"]
        W1["Worker 1<br/>shard 1 (4 points)<br/>grad_w=0.6181"]
        W2["Worker 2<br/>shard 2 (4 points)<br/>grad_w=-1.5534"]
        W3["Worker 3<br/>shard 3 (4 points)<br/>grad_w=-6.5427"]
    end

    W0 --> AR["All-reduce:<br/>average gradients<br/>avg grad_w = -1.8712"]
    W1 --> AR
    W2 --> AR
    W3 --> AR

    AR --> U0["Worker 0 applies<br/>identical update"]
    AR --> U1["Worker 1 applies<br/>identical update"]
    AR --> U2["Worker 2 applies<br/>identical update"]
    AR --> U3["Worker 3 applies<br/>identical update"]

    style AR fill:#dae8fc
```

**Model parallelism vs. pipeline parallelism: two different ways to split a model that does not fit on one device.**

```mermaid
flowchart TD
    subgraph MP["Model (Tensor) Parallelism"]
        direction LR
        MPIN["Input"] --> MPA["GPU A:<br/>weight columns 1-512"]
        MPIN --> MPB["GPU B:<br/>weight columns 513-1024"]
        MPA --> MPC["Communicate + combine<br/>(every layer)"]
        MPB --> MPC
    end

    subgraph PP["Pipeline Parallelism"]
        direction LR
        PP1["GPU 1: layers 1-6<br/>micro-batch stream"] --> PP2["GPU 2: layers 7-12"]
        PP2 --> PP3["GPU 3: layers 13-18"]
        PP3 --> PP4["GPU 4: layers 19-24"]
    end

    style MPC fill:#fff2cc
```

**Mixed-precision training: memory and speed tradeoff.**

```mermaid
flowchart LR
    A["FP32 master weights<br/>(kept for stability)"] --> B["Cast to FP16<br/>for forward pass"]
    B --> C["FP16 matmuls<br/>2x less memory,<br/>faster on tensor cores"]
    C --> D["FP16 gradients<br/>risk: underflow on<br/>small values"]
    D --> E["Loss scaling:<br/>multiply loss up,<br/>divide gradients down"]
    E --> F["Update FP32<br/>master weights"]
    F --> A

    style C fill:#d5e8d4
    style D fill:#f8cecc
    style E fill:#dae8fc
```

## From-Scratch Implementation

A toy simulation of data-parallel gradient averaging: 4 "workers," each holding a disjoint shard of a 16-point toy linear-regression dataset, each computing its own gradient independently, then averaged exactly as a real all-reduce would — and checked against the gradient computed directly on the full dataset to confirm the averaging is exact.

```python
import numpy as np

np.random.seed(0)
true_w, true_b = 3.0, 2.0
X = np.linspace(-1, 1, 16)
Y = true_w * X + true_b + np.random.normal(0, 0.05, size=16)

w, b = 0.5, 0.0  # current (shared) model parameters, identical on every worker

num_workers = 4
shards_X = np.split(X, num_workers)
shards_Y = np.split(Y, num_workers)

def compute_grad(w, b, xs, ys):
    preds = w * xs + b
    errs = preds - ys
    grad_w = 2 * np.mean(errs * xs)
    grad_b = 2 * np.mean(errs)
    return grad_w, grad_b

# Each worker computes a gradient using ONLY its own shard -- no worker
# ever sees another worker's data.
worker_grads = [compute_grad(w, b, shards_X[i], shards_Y[i]) for i in range(num_workers)]
for i, g in enumerate(worker_grads):
    print(f"worker {i} grad_w={g[0]:.6f} grad_b={g[1]:.6f}")

# Simulated all-reduce: average the per-worker gradients.
avg_grad_w = np.mean([g[0] for g in worker_grads])
avg_grad_b = np.mean([g[1] for g in worker_grads])
print("averaged grad_w:", avg_grad_w)
print("averaged grad_b:", avg_grad_b)

# Sanity check: this must equal the gradient computed on the full dataset directly.
full_grad_w, full_grad_b = compute_grad(w, b, X, Y)
print("full-batch grad_w:", full_grad_w)
print("full-batch grad_b:", full_grad_b)

lr = 0.1
new_w = w - lr * avg_grad_w
new_b = b - lr * avg_grad_b
print("updated w:", new_w, "updated b:", new_b)
```

Output:


$$
worker 0 grad_w=-0.006783 grad_b=-0.134596
worker 1 grad_w=0.618142 grad_b=-2.708892
worker 2 grad_w=-1.553381 grad_b=-5.380976
worker 3 grad_w=-6.542716 grad_b=-8.041506
averaged grad_w: -1.8711844724765567
averaged grad_b: -4.066492494294823
full-batch grad_w: -1.871184472476557
full-batch grad_b: -4.066492494294823
updated \mathbf{w}: 0.6871184472476557 updated b: 0.40664924942948233
$$


The averaged and full-batch gradients agree to 12+ significant figures (the residual difference is floating-point rounding noise, not a modeling approximation) — the printed evidence for Step 2's algebra above. Note also how differently sized the four workers' individual gradients are ($grad_w$ ranges from $-0.0068$ to $-6.54$, more than 900× apart) purely because each shard happens to contain different points along the noisy line; a single worker training on only its own shard forever, without ever averaging with the others, would converge toward a systematically different — and wrong — solution, which is precisely why the synchronization step is not optional.

## Library Implementation

Two real building blocks: `torch.nn.parallel.DistributedDataParallel` (DDP) for data parallelism, and `torch.cuda.amp` for mixed-precision training. Both are shown as realistic code structure — DDP specifically requires multiple GPUs and a process-group launcher (`torchrun`) to actually execute, so per this book's scope this is presented for its structure and API rather than run against real hardware; `torch.cuda.amp`'s API is shown the same way since this environment has no CUDA device available.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

# --- Data parallelism with DistributedDataParallel (conceptual structure) ---
# In a real multi-GPU job, this script is launched once per GPU via
# `torchrun --nproc_per_node=4 train.py`, and torchrun sets the environment
# variables (RANK, WORLD_SIZE, LOCAL_RANK) that init_process_group reads.

def setup_and_train(local_rank: int):
    dist.init_process_group(backend="nccl")          # one process per GPU
    torch.cuda.set_device(local_rank)

    model = nn.Linear(1024, 1024).cuda(local_rank)
    model = DDP(model, device_ids=[local_rank])       # wraps the model;
    # DDP registers backward hooks that automatically all-reduce gradients
    # across every process the instant they are computed -- the same
    # averaging operation the from-scratch section simulated by hand.

    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for batch in range(100):
        x = torch.randn(32, 1024, device=local_rank)
        y = torch.randn(32, 1024, device=local_rank)
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()          # gradients are averaged across all GPUs here
        optimizer.step()         # every GPU applies the identical update

# --- Mixed-precision training with torch.cuda.amp (conceptual structure) ---
def train_step_amp(model, optimizer, scaler, x, y):
    optimizer.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        # matmuls inside this block run in FP16; loss computation and the
        # optimizer's master weights stay in FP32 for numeric stability.
        pred = model(x)
        loss = nn.functional.mse_loss(pred, y)

    scaler.scale(loss).backward()   # loss scaling: the Step 3 fix for FP16 underflow
    scaler.step(optimizer)
    scaler.update()
    return loss.item()

# Typical setup:
# model = nn.Linear(1024, 1024).cuda()
# optimizer = optim.Adam(model.parameters(), lr=1e-3)
# scaler = torch.cuda.amp.GradScaler()
# for x, y in dataloader:
#     train_step_amp(model, optimizer, scaler, x.cuda(), y.cuda())
print("DDP and AMP code structure defined (requires CUDA + torchrun to execute).")
```

Output:


$$
DDP and AMP code structure defined (requires CUDA + torchrun to execute).
$$


The two library tools map directly onto the chapter's two worked examples: `DDP`'s automatic gradient all-reduce is exactly the averaging step verified by hand and in NumPy above, and `GradScaler`'s `scale`/`step`/`update` sequence is exactly the loss-scaling fix motivated by the FP16 underflow risk in the mixed-precision worked example. In production, nobody hand-writes the all-reduce or the loss-scaling arithmetic — the value of having derived them by hand first is being able to reason about *why* a distributed training job is slow (communication-bound? bubble-bound?) or numerically unstable (did loss scaling saturate?) rather than treating these calls as opaque.

## Exercises

1. **Hand-compute an averaged gradient.** Four workers in a data-parallel setup report gradients for a single scalar weight: $grad_w = [2.0, 4.0, 1.0, 5.0]$. If the current weight is $\mathbf{w} = 1.0$ and the learning rate is $\eta  = 0.05$, what is the updated weight after one synchronized data-parallel step?

   **Answer.** Average the four gradients: $(2.0 + 4.0 + 1.0 + 5.0) / 4 = 12.0 / 4 = 3.0$. Apply the update: $\mathbf{w} ← 1.0 - 0.05 \times  3.0 = 1.0 - 0.15 = 0.85$. (Verified: $.venv-check/bin/python3$ gives $avg grad_w: 3.0$, $new_w: 0.85$.)

2. **Data vs. model parallelism, conceptually.** A team has a model with 500 million parameters (comfortably fits on one GPU with room to spare) but a dataset of 2 billion training examples that would take 3 months to sweep once on a single GPU. Which parallelism strategy is the right first choice, and why would reaching for model or pipeline parallelism instead be a mismatched answer here?

   **Answer.** Data parallelism is the right first choice: the bottleneck here is *data volume relative to time budget*, not a model that fails to fit in GPU memory, and data parallelism directly attacks "too much data" by splitting the dataset across many GPUs that each hold a full model copy, giving a roughly linear speedup in wall-clock time with the number of GPUs. Model or pipeline parallelism would be a mismatched answer because both exist specifically to solve "the model itself doesn't fit on one device" — introducing them here adds the real cost of extra inter-GPU communication for every forward/backward pass without addressing the actual bottleneck, and a 500M-parameter model has no memory problem to solve in the first place (per Step 1's arithmetic, its static training memory is roughly 8 GB, which fits on nearly any modern training GPU).

3. **Mixed precision and numeric stability.** Explain, in your own words, why switching an entire training run to FP16 without loss scaling can silently produce a worse-trained model rather than an outright crash, and how loss scaling fixes it without changing the final gradient direction.

   **Answer.** FP16 has a much smaller representable range than FP32; gradient values that are already small (common late in training, or for parameters far from the loss, per vanishing-gradient dynamics) can underflow to exactly zero when rounded to FP16, silently discarding real gradient signal for those parameters — no error is raised, training just proceeds updating those parameters less than it should, degrading the final model without any visible crash. Loss scaling fixes this by multiplying the loss by a large constant $S$ before backpropagation, which multiplies every computed gradient by that same constant $S$ (by the chain rule, scaling the loss scales every downstream gradient identically), shifting small gradients up into FP16's representable range before they are rounded; the optimizer then divides the received gradients by $S$ before applying them, so the final update is mathematically the same update as an unscaled FP32 computation would have produced, just computed via an intermediate FP16 representation that avoided underflow.

4. **Coding exercise.** Extend this chapter's from-scratch data-parallel simulation to 8 workers instead of 4 (still splitting the same 16-point dataset evenly), and verify that the 8-worker averaged gradient still matches the full-batch gradient. Show your code and output.

   **Answer.**

   ```python
   import numpy as np

   np.random.seed(0)
   true_w, true_b = 3.0, 2.0
   X = np.linspace(-1, 1, 16)
   Y = true_w * X + true_b + np.random.normal(0, 0.05, size=16)
   w, b = 0.5, 0.0

   def compute_grad(w, b, xs, ys):
       preds = w * xs + b
       errs = preds - ys
       return 2 * np.mean(errs * xs), 2 * np.mean(errs)

   num_workers = 8
   shards_X = np.split(X, num_workers)   # 8 shards of 2 points each
   shards_Y = np.split(Y, num_workers)
   worker_grads = [compute_grad(w, b, shards_X[i], shards_Y[i]) for i in range(num_workers)]

   avg_grad_w = np.mean([g[0] for g in worker_grads])
   avg_grad_b = np.mean([g[1] for g in worker_grads])
   full_grad_w, full_grad_b = compute_grad(w, b, X, Y)

   print("8-worker averaged grad_w:", avg_grad_w, "vs full-batch:", full_grad_w)
   print("8-worker averaged grad_b:", avg_grad_b, "vs full-batch:", full_grad_b)
   ```

   Output:

   
$$
8-worker averaged grad_w: -1.871184472476557 vs full-batch: -1.871184472476557
   8-worker averaged grad_b: -4.066492494294823 vs full-batch: -4.066492494294823
$$


   The result matches the 4-worker case exactly (both agree with the full-batch gradient to floating-point precision — for the 8-worker split they are identical to every printed digit), confirming that averaging is exact regardless of how many equal-sized shards the data is split into — doubling the worker count changes only how the work is parallelized, not the mathematical result.

## Key Takeaways

- Single-GPU training stops scaling for two distinct reasons: **too much data** (slow, but fits in memory) and **too much model** (does not fit in memory regardless of speed) — and the fix for each is different.
- **Data parallelism** replicates the full model on every worker, splits the data, and averages per-worker gradients — this averaging is mathematically *exact*, equal to the full-batch gradient when shards are equal size, verified numerically in this chapter.
- Adam-style optimizers require **16 bytes per parameter** (4 for the parameter, 4 for the gradient, 8 for the two moment estimates) before any activation memory is counted — for a 100M-parameter model this is 1.6 GB of static memory alone.
- **Model (tensor) parallelism** splits individual layers across devices and needs communication on every forward/backward pass (best within one high-bandwidth machine); **pipeline parallelism** splits the model into sequential stages and streams micro-batches through them like an assembly line, trading a startup/shutdown "bubble" for keeping every device busy.
- **Mixed-precision training** halves the memory of FP16-stored tensors exactly (verified: $4.194304 MB \rightarrow  2.097152 MB$, a $2.0\times $ ratio) and speeds up matrix multiplication on modern hardware, at the cost of reduced numeric range that requires **loss scaling** to avoid silently losing small gradients to underflow.
- In practice, large model training combines all three parallelism strategies at once — pipeline across groups of machines, tensor within a machine, data across replicated groups — plus mixed precision layered on top of all of them.

## Further Reading

- **[Scaling Laws](../06-large-language-models/04-scaling-laws.md)** — the empirical case for training ever-larger models that motivates needing these distributed-training techniques at all.
- **[Optimizers](../04-neural-networks/05-optimizers.md)** — Adam's moment estimates, whose memory cost drives this chapter's Step 1 memory-budget arithmetic.
- **PyTorch Distributed documentation, `DistributedDataParallel`** — the reference implementation of the gradient all-reduce this chapter derives and simulates by hand.
- **Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"** — a detailed treatment of combining tensor, pipeline, and data parallelism in one real system.
- **Micikevicius et al., "Mixed Precision Training"** — the paper introducing loss scaling and the FP16 training recipe this chapter's mixed-precision section summarizes.
