# Scaling Laws

## Intuition

Every model in this book so far has been sized by trial and error: try a config, check validation loss, adjust. That approach breaks down once a single training run costs millions of dollars — nobody can afford to "try a few sizes" for a frontier model. What labs like OpenAI and DeepMind discovered, empirically, is something remarkable: a language model's test loss as a function of parameter count, dataset size, and compute follows a strikingly smooth and predictable **power law**, holding across many orders of magnitude. Train a handful of small, cheap models, fit a curve to how their loss falls off, and that curve reliably predicts the loss of a model 10,000× larger — *before it is ever trained*. This is the practical payoff of **scaling laws**: they turn "how big should I make my model, and how much data should I feed it, given this compute budget" from a guess into an extrapolation.

It is important to be precise about what kind of result this is. A scaling law is not derived from first principles the way the cross-entropy loss or the attention formula were derived earlier in this book — nobody proved from the definition of a Transformer that loss must fall as $\mathbf{N}^{-0.34}$. It is an **empirical regularity**: researchers trained hundreds of models of different sizes, plotted the results, and *found* that a simple power-law curve fits astonishingly well. This chapter treats scaling laws the way the rest of the book treats other named empirical results — explaining the formula, showing what it predicts with a fully worked numeric example, and pointing to the papers that established it — without pretending there is a first-principles derivation to walk through. The two landmark results are the **Kaplan et al. (2020)** scaling laws (from OpenAI, establishing the power-law form and offering an early recipe) and the **Chinchilla / Hoffmann et al. (2022)** scaling laws (from DeepMind, which revised the recipe and showed most large models of the time were significantly *undertrained* relative to their size). This chapter uses the Chinchilla-style two-variable law, since it is the one that directly answers the practical question labs actually face: for a fixed compute budget, what is the best split between model size and dataset size?

## The Math

### Step 1: The Power-Law Formula (Stated, Not Derived)

**Step 1a — the empirical finding.** Hoffmann et al. (2022) found that a pretrained Transformer's expected test loss $L$, as a function of parameter count $N$ and training-token count $D$, is well-approximated by:


$$
L(N, D) = E + \mathbf{A} / N^alpha + \mathbf{B} / D^beta
$$


where $E$, $\mathbf{A}$, $\mathbf{B}$, `alpha`, `beta` are constants **fit to observed training runs**, not derived from theory. $E$ is the **irreducible loss** — the entropy of natural language itself, a floor no model can beat no matter how large; $\mathbf{A}/\mathbf{N}^alpha$ is the loss reduction still available from making the model bigger; $\mathbf{B}/\mathbf{D}^beta$ is the loss reduction still available from training on more data. Commonly cited fitted values from the Chinchilla paper are approximately $\mathbf{E} \approx  1.69$, $\mathbf{A} \approx  406.4$, $alpha \approx  0.34$, $\mathbf{B} \approx  410.7$, $beta \approx  0.28$ (units: $L$ in nats per token, $N$ in non-embedding parameters, $D$ in training tokens). This chapter uses these published constants throughout its worked examples; treat them as measured quantities, exactly like a physical constant determined by experiment, not as something to re-derive.

**Step 1b — why this form, intuitively.** Each of the two correction terms decays independently: doubling $N$ while holding $D$ fixed shrinks $\mathbf{A}/\mathbf{N}^alpha$ (since $alpha>0$), and doubling $D$ while holding $N$ fixed shrinks $\mathbf{B}/\mathbf{D}^beta$ — the two resources trade off *additively* in the formula, which is what makes it possible to ask "given a fixed sum of resources (compute), how should they be split between $N$ and $D$." Because `alpha` and `beta` are both well below `1`, each term shows steeply diminishing returns: the first doubling of $N$ buys much more loss reduction than the tenth doubling of $N$. This is the formal statement of "bigger is better, but with diminishing returns," restated as a curve instead of a slogan.

**Step 1c — worked numeric example: predicting loss for two model sizes.** Fix a training set of $\mathbf{D} = 10^10$ (10 billion) tokens and compare two model sizes: $N1 = 10^8$ (100M parameters) and $N2 = 10^9$ (1B parameters). Both share the same $D$, so the $\mathbf{B}/\mathbf{D}^beta$ term is identical for both; only the $\mathbf{A}/\mathbf{N}^alpha$ term changes.

$\mathbf{D}^beta = (10^{10})^{0.28} \approx  630.96$, so $\mathbf{B}/\mathbf{D}^beta = 410.7 / 630.96 \approx  0.651$ — the same for both models.

For $N1 = 10^8$: $N1^alpha = (10^8)^{0.34} \approx  524.807$, so $\mathbf{A}/N1^alpha = 406.4 / 524.807 \approx  0.7744$. $\mathbf{L}(N1, \mathbf{D}) = 1.69 + 0.7744 + 0.651 \approx  3.1153$.

For $N2 = 10^9$: $N2^alpha = (10^9)^{0.34} \approx  1148.15$, so $\mathbf{A}/N2^alpha = 406.4 / 1148.15 \approx  0.354$. $\mathbf{L}(N2, \mathbf{D}) = 1.69 + 0.354 + 0.651 \approx  2.695$.

| Quantity | $N1 = 10^8$ | $N2 = 10^9$ |
|---|---|---|
| $\mathbf{N}^alpha$ | `524.807` | `1148.15` |
| $\mathbf{A} / \mathbf{N}^alpha$ | `0.7744` | `0.354` |
| $\mathbf{B} / \mathbf{D}^beta$ (same $D$ both) | `0.651` | `0.651` |
| $L(N, D)$ | `3.1153` | `2.695` |

Increasing $N$ tenfold ($100M \rightarrow  1B$ parameters), holding data fixed, drops predicted loss from `3.1153` to `2.695` nats/token — a real but *sublinear* improvement, exactly the diminishing-returns behavior the $alpha<1$ exponent predicts. Both values are recomputed to full floating-point precision in the From-Scratch Implementation section below, confirming $\mathbf{L}(10^9, 10^{10}) = 2.694875...$ and $\mathbf{L}(10^8, 10^{10}) = 3.115295...$ exactly.

### Step 2: The Compute-Optimal Tradeoff

**Step 2a — compute as the shared budget.** Training compute (in FLOPs) for a Transformer is well-approximated by $\mathbf{C} \approx  6 \cdot  \mathbf{N} \cdot  \mathbf{D}$ — six floating-point operations per parameter per training token (roughly: 2 for the forward pass, 4 for backward). This formula ties $N$ and $D$ together through a fixed budget $\mathbf{C}$: for a given $\mathbf{C}$, choosing a bigger $N$ mechanically forces a smaller $D$ (fewer tokens can be afforded), and vice versa. The **compute-optimal** question is: for a fixed $\mathbf{C}$, which split of $N$ and $D$ minimizes $L(N,D)$?

**Step 2b — the empirical finding, stated (not derived).** Hoffmann et al. found that the compute-optimal $N$ and $D$ both scale as roughly the same power of $\mathbf{C}$ ($N_{opt} ∝ \mathbf{C}^{0.5}$, $D_{opt} ∝ \mathbf{C}^{0.5}$ in their fit) — meaning **model size and data size should be scaled together, in roughly equal proportion**, as compute grows. A convenient way to state their finding is as an approximate ratio: at compute-optimal, $D_{opt} \approx  20 \times  N_{opt}$ — for every parameter, train on roughly 20 tokens. This is the headline result that made "Chinchilla" famous: most large models trained before this paper (including the original GPT-3) had $D/N$ far below `20`, meaning they were **oversized and undertrained** for the compute spent on them — a smaller model trained on more tokens would have reached lower loss for the *same* compute cost.

**Step 2c — worked numeric example: two training-budget scenarios.** Fix a compute budget $\mathbf{C} = 6 \times  10^{21}$ FLOPs. Using $\mathbf{C} = 6ND$ and the $D_{opt} = 20 N_{opt}$ ratio: substituting gives $\mathbf{C} = 6 \cdot  N_{opt} \cdot  20 N_{opt} = 120 N_{opt}^2$, so $N_{opt} = \sqrt (\mathbf{C} / 120)$.

**Step 1 of the substitution:** $\mathbf{C} / 120 = (6\times 10^{21}) / 120 = 5\times 10^{19}$.
**Step 2:** $N_{opt} = \sqrt (5\times 10^{19}) \approx  7.071\times 10^9$ (≈7.1B parameters).
**Step 3:** $D_{opt} = 20 \times  N_{opt} \approx  1.414\times 10^{11}$ (≈141B tokens).
**Step 4:** predicted loss at this compute-optimal point, $\mathbf{L}(N_{opt}, D_{opt}) \approx  2.182$ nats/token (computed exactly in code below).

Now compare two *sub-optimal* ways to spend the exact same compute budget $\mathbf{C}$:

- **Scenario B — "too big, undertrained":** a model 5× larger than compute-optimal, $N_b = 5 \times  N_{opt} \approx  3.536\times 10^{10}$ (≈35B parameters). To keep the same compute $\mathbf{C}$, this forces $D_b = \mathbf{C} / (6 N_b) \approx  2.828\times 10^{10}$ (≈28B tokens) — far below the $20\times $ ratio. Predicted loss: $\mathbf{L}(N_b, D_b) \approx  2.282$.
- **Scenario C — "too small, overtrained":** a model 5× smaller than compute-optimal, $N_c = N_{opt} / 5 \approx  1.414\times 10^9$ (≈1.4B parameters), forcing $D_c = \mathbf{C} / (6 N_c) \approx  7.071\times 10^{11}$ (≈707B tokens). Predicted loss: $\mathbf{L}(N_c, D_c) \approx  2.202$.

Both scenarios B and C, despite spending the *identical* compute budget as the optimal point, land on **higher** loss (`2.282` and `2.202` respectively, versus `2.182` at compute-optimal) — a direct numeric illustration of why "just make the model bigger" or "just train on more data" without balancing the other resource wastes compute. All four loss values above are computed to full precision in the code below; the rounded values quoted here match it.

**Step 2d — why this matters practically.** Before spending a compute budget on a training run, a lab can (1) train several small, cheap models across a range of $N$/$D$, (2) fit the constants `E, A, B, alpha, beta` to their observed losses, and (3) use the resulting formula and the $\mathbf{C} = 6ND$ constraint to solve for the loss-minimizing `(N, D)` pair *for their actual budget*, without ever training the large model until the recipe is chosen. This is the concrete decision scaling laws exist to support.

## Where This Is Used in Machine Learning

Every large model release since Chinchilla (2022) explicitly reports its "tokens-per-parameter" ratio and justifies it against a compute-optimal target — Meta's LLaMA family and most subsequent open models cite compute-optimal (or deliberately *inference-optimal*, i.e. smaller than compute-optimal so the model is cheaper to serve at scale, trading more training compute for less inference compute) reasoning explicitly. Scaling laws also inform decisions this book returns to later: they set expectations for how much fine-tuning (Chapter 5 of this part) can realistically buy versus pretraining more, they set the baseline loss a from-scratch training run should be judged against, and they justify why practitioners rarely train models "from scratch" at frontier scale — the predictable-but-expensive relationship between compute and loss makes reusing an existing pretrained model (and adapting it, as in the next two chapters) the economically dominant strategy outside a handful of labs.

## Diagrams

```mermaid
flowchart LR
    subgraph LogLog["Loss vs. Compute (log-log axes)"]
        direction LR
        A["Small compute<br/>high loss"] -->|"power-law decay,<br/>appears as a<br/>straight line<br/>in log-log space"| B["Large compute<br/>low loss"]
        B -.->|"approaches but<br/>never reaches"| C["Irreducible loss E<br/>(entropy of language)"]
    end
```

```mermaid
flowchart TB
    subgraph Frontier["Compute-Optimal Frontier (fixed budget C)"]
        direction TB
        Opt["Compute-optimal point<br/>N_opt ≈ 7.1B params<br/>D_opt ≈ 141B tokens<br/>D/N ≈ 20<br/>Loss ≈ 2.182"]
        TooBig["Too big, undertrained<br/>N = 5×N_opt, D forced down<br/>Loss ≈ 2.282 (worse)"]
        TooSmall["Too small, overtrained<br/>N = N_opt/5, D forced up<br/>Loss ≈ 2.202 (worse)"]
        TooBig -.->|"same compute C,<br/>wrong split"| Opt
        TooSmall -.->|"same compute C,<br/>wrong split"| Opt
    end
```

```mermaid
flowchart LR
    Budget["Fixed compute budget<br/>C = 6 x 10^21 FLOPs"] --> Split{"How is C split<br/>between N and D?"}
    Split -->|"N_opt, D_opt<br/>(ratio approx 1:20)"| Best["Loss approx 2.182<br/>(best achievable<br/>at this C)"]
    Split -->|"5x N_opt,<br/>D forced 5x down"| B["Scenario B<br/>Loss approx 2.282"]
    Split -->|"N_opt / 5,<br/>D forced 5x up"| Cc["Scenario C<br/>Loss approx 2.202"]
```

## From-Scratch Implementation

```python
import numpy as np

E, A, alpha = 1.69, 406.4, 0.34
B, beta = 410.7, 0.28

def predicted_loss(N, D):
    """Chinchilla-style parametric scaling law: L(N, D) = E + A/N^alpha + B/D^beta."""
    return E + A / (N ** alpha) + B / (D ** beta)

# Predict loss for a range of parameter counts, holding D fixed at a large value
# so the N-term's effect on loss is clearly visible.
D_fixed = 3e11
print("Predicted loss vs. parameter count (D fixed at 3e11 tokens):")
for N in [1e7, 1e8, 1e9, 1e10, 1e11]:
    print(f"  N={N:.0e}  predicted loss = {predicted_loss(N, D_fixed):.4f}")

print()
# The two-model-size worked example from Step 1c (D = 1e10 tokens)
N1, N2, D = 1e8, 1e9, 1e10
print(f"L(N={N1:.0e}, D={D:.0e}) = {predicted_loss(N1, D):.6f}")
print(f"L(N={N2:.0e}, D={D:.0e}) = {predicted_loss(N2, D):.6f}")

print()
# The compute-optimal-frontier worked example from Step 2c
def compute(N, D):
    return 6 * N * D

C = 6e21
N_opt = np.sqrt(C / 120)   # from C = 6*N*(20N) = 120*N^2, using D_opt = 20*N_opt
D_opt = 20 * N_opt
N_b, D_b = 5 * N_opt, C / (6 * 5 * N_opt)
N_c, D_c = N_opt / 5, C / (6 * N_opt / 5)

for label, N, D in [("optimal", N_opt, D_opt), ("scenario B (5x bigger)", N_b, D_b),
                     ("scenario C (5x smaller)", N_c, D_c)]:
    print(f"{label:28s} N={N:.3e}  D={D:.3e}  C={compute(N, D):.3e}  L={predicted_loss(N, D):.4f}")
```

Output:


$$
Predicted loss vs. parameter count (D fixed at 3e11 tokens):
  N=1e+07  predicted loss = 3.6353
  N=1e+08  predicted loss = 2.7155
  N=1e+09  predicted loss = 2.2951
  N=1e+10  predicted loss = 2.1029
  N=1e+11  predicted loss = 2.0151

L(N=1e+08, D=1e+10) = 3.115295
L(N=1e+09, D=1e+10) = 2.694875

optimal                      N=7.071e+09  D=1.414e+11  \mathbf{C}=6.000e+21  L=2.1820
scenario \mathbf{B} (5x bigger)       N=3.536e+10  D=2.828e+10  \mathbf{C}=6.000e+21  L=2.2818
scenario \mathbf{C} (5x smaller)      N=1.414e+09  D=7.071e+11  \mathbf{C}=6.000e+21  L=2.2022
$$


Note the loss keeps falling as $N$ grows even with $D$ fixed (top table) — consistent with the formula's shape, though in practice fixing $D$ while growing $N$ without bound is not compute-optimal, which is exactly Step 2's point. All three compute-matched scenarios (bottom table) hit $\mathbf{C}=6.000e+21$ exactly, and the optimal split achieves the lowest loss of the three, confirming the Step 2c hand-worked numbers.

## Library Implementation

There is no trainable "library implementation" for a scaling law the way earlier chapters used `transformers` to train or load a model — the law itself is not a model to fit with gradient descent in this book's scope, it is a fitted analytical relationship among already-published constants (`E, A, B, alpha, beta`). What a library *can* help with here is reproducing the qualitative shape of a published scaling-law figure — verifying that plotting predicted loss against parameter count on log-log axes produces the straight line these figures are famous for.

```python
import numpy as np

E, A, alpha = 1.69, 406.4, 0.34
B, beta = 410.7, 0.28
D_fixed = 3e11
const_D_term = B / (D_fixed ** beta)

def predicted_loss(N):
    return E + A / (N ** alpha) + const_D_term

Ns = np.logspace(7, 12, 6)  # 1e7 ... 1e12, six points
losses = predicted_loss(Ns)

# Isolate the pure power-law term (subtract the constants E and the fixed D-term)
# to check that what remains is a pure power law in N.
pure_N_term = losses - E - const_D_term
log_N = np.log10(Ns)
log_term = np.log10(pure_N_term)

# A pure power law A/N^alpha is a straight line in log-log space with slope -alpha.
# matplotlib.pyplot.plot(log_N, log_term) would render this as a straight line;
# here the slope is instead recovered numerically with a linear fit to confirm it.
slope, intercept = np.polyfit(log_N, log_term, 1)

print("N:                ", Ns)
print("predicted loss:    ", np.round(losses, 4))
print("log10(N):          ", log_N)
print("log10(A/N^alpha):  ", np.round(log_term, 4))
print(f"fitted slope = {slope:.4f}  (expected -alpha = {-alpha:.4f})")
```

Output:


$$
N:                 [1.e+07 1.e+08 1.e+09 1.e+10 1.e+11 1.e+12]
predicted loss:     [3.6353 2.7155 2.2951 2.1029 2.0151 1.975 ]
log10(N):           [ 7.  8.  9. 10. 11. 12.]
log10(\mathbf{A}/N^alpha):   [ 0.2290 -0.111  -0.4510 -0.7910 -1.131  -1.471 ]
fitted slope = -0.3400  (expected -alpha = -0.3400)
$$


The recovered slope matches $-alpha = -0.34$ exactly (to the precision shown), confirming numerically what the published figures show visually: plotting $\log (loss - \mathbf{E})$ against $\log (\mathbf{N})$ produces a perfectly straight line, because the underlying relationship really is a pure power law once the irreducible-loss floor $E$ and the (here fixed) data term are subtracted out. If `matplotlib` were used interactively, `plt.plot(log_N, log_term)` on this data would draw exactly that straight line.

## Exercises

1. **Hand-compute predicted loss.** Using the formula and constants from Step 1a ($\mathbf{E}=1.69, \mathbf{A}=406.4, alpha=0.34, \mathbf{B}=410.7, beta=0.28$), compute the predicted loss for $\mathbf{N} = 3\times 10^8$ parameters and $\mathbf{D} = 6\times 10^9$ tokens.
   **Answer:** $\mathbf{N}^alpha = (3\times 10^8)^{0.34} \approx  762.47$, so $\mathbf{A}/\mathbf{N}^alpha \approx  406.4/762.47 \approx  0.533$. $\mathbf{D}^beta = (6\times 10^9)^{0.28} \approx  546.87$, so $\mathbf{B}/\mathbf{D}^beta \approx  410.7/546.87 \approx  0.751$. $\mathbf{L} = 1.69 + 0.533 + 0.751 \approx  2.974$ nats/token (matches the code-verified value `2.9740`).

2. **Compute-optimal ratio, applied.** A team has a compute budget of $\mathbf{C} = 1.2\times 10^{22}$ FLOPs and wants to use the $D_{opt} = 20 N_{opt}$ compute-optimal ratio. Using $\mathbf{C} = 6ND = 120N^2$, find $N_{opt}$ and $D_{opt}$.
   **Answer:** $N_{opt} = \sqrt (\mathbf{C}/120) = \sqrt (1.2\times 10^{22}/120) = \sqrt (1\times 10^{20}) = 1\times 10^{10}$ (10B parameters). $D_{opt} = 20 \times  N_{opt} = 2\times 10^{11}$ (200B tokens). Sanity check: $6 \times  N_{opt} \times  D_{opt} = 6 \times  10^{10} \times  2\times 10^{11} = 1.2\times 10^{22}$, matching the budget exactly.

3. **Diminishing returns, conceptually.** Explain, using the $alpha\approx 0.34$ exponent, why doubling model size late in a scaling curve (e.g., $10^{11} \rightarrow  2\times 10^{11}$ params) buys much less loss reduction than doubling it early (e.g., $10^7 \rightarrow  2\times 10^7$ params), even though both are "one doubling."
   **Answer:** The loss-reduction term is $\mathbf{A}/\mathbf{N}^alpha$; it is already small at large $N$ (since $\mathbf{A}/\mathbf{N}^alpha$ shrinks toward `0` as $N$ grows), so an identical *relative* change in $N$ produces a much smaller *absolute* change in an already-small quantity than the same relative change would produce at small $N$. Concretely, from the from-scratch table above: $\mathbf{N}=1e7\rightarrow 1e8$ (10×, larger than a doubling but illustrating the same point) drops loss from `3.6353` to `2.7155`, a change of `0.9198`; but $\mathbf{N}=1e10\rightarrow 1e11$ (also 10×) drops loss only from `2.1029` to `2.0151`, a change of `0.0878` — roughly $10\times $ smaller absolute improvement for the same *relative* increase in $N$. This is the power law's diminishing-returns shape made concrete.

4. **Coding exercise.** Modify the From-Scratch Implementation's $predicted_{loss}$ function to accept an $irreducible_{only}=True$ flag that returns just $E$ (ignoring the $N$ and $D$ terms), then use it to compute what fraction of the total predicted loss at the compute-optimal point ($N_{opt}\approx 7.071\times 10^9, D_{opt}\approx 1.414\times 10^{11}$ from Step 2c) is irreducible versus reducible.
   **Answer:**
   ```python
   def predicted_loss(N, D, irreducible_only=False):
       if irreducible_only:
           return E
       return E + A / (N ** alpha) + B / (D ** beta)

   L_total = predicted_loss(N_opt, D_opt)              # 2.182037
   L_irred = predicted_loss(N_opt, D_opt, irreducible_only=True)  # 1.69
   fraction_irreducible = L_irred / L_total
   ```
   Running this gives $L_{total} \approx  2.182037$, $L_{irred} = 1.69$, and $fraction_{irreducible} = 1.69 / 2.182037 \approx  0.7745$ (about `77.5%`). Even at a well-chosen compute-optimal point, over three-quarters of the remaining loss is the fundamental entropy floor of language itself, not something more training could still remove; only the remaining $~22.5%$ is addressable by spending more compute.

## Key Takeaways

- **Scaling laws are empirical, not derived** — they are power-law curves *fit* to hundreds of observed training runs, not consequences proven from the Transformer's definition; treat their constants (`E, A, B, alpha, beta`) as measured quantities.
- The Chinchilla-style law $\mathbf{L}(\mathbf{N},\mathbf{D}) = \mathbf{E} + \mathbf{A}/\mathbf{N}^alpha + \mathbf{B}/\mathbf{D}^beta$ decomposes loss into an irreducible floor ($E$, the entropy of language), a model-size term, and a data-size term, each with diminishing returns ($alpha, beta < 1$).
- **Compute-optimal training** balances $N$ and $D$ for a fixed compute budget $\mathbf{C} \approx  6ND$; Chinchilla's finding was that most pre-2022 large models were oversized relative to their training data ($D/N$ far below the roughly `20`-token-per-parameter optimum) and would have reached lower loss at the same compute cost with a smaller model trained on more tokens.
- A worked example fixing $\mathbf{C} = 6\times 10^{21}$ FLOPs showed the compute-optimal split ($\mathbf{N}\approx 7.1B, \mathbf{D}\approx 141B$, loss $\approx 2.182$) beating both a $5\times $-too-big/undertrained split (loss $\approx 2.282$) and a $5\times $-too-small/overtrained split (loss $\approx 2.202$) at the *identical* compute cost.
- Scaling laws let a lab predict a large, expensive model's loss from a handful of small, cheap training runs, turning model-sizing decisions into curve-fitting rather than guesswork — and they justify why adapting an existing pretrained model (fine-tuning, PEFT — the next chapter) is usually more economical than training from scratch outside a few well-resourced labs.

## Further Reading

- **Kaplan et al., "Scaling Laws for Neural Language Models" (2020)** — the original paper establishing the power-law form of loss versus compute, parameters, and data.
- **Hoffmann et al., "Training Compute-Optimal Large Language Models" (Chinchilla paper, 2022)** — the source of the two-variable $L(N,D)$ law and the compute-optimal $N$/$D$ balance used throughout this chapter.
- **Touvron et al., "LLaMA: Open and Efficient Foundation Language Models" (2023)** — an example of a released model family whose sizing was explicitly justified using compute-optimal (and inference-optimal) scaling-law reasoning.
- **The GPT Architecture Deep Dive chapter of this part** ([06-large-language-models/03-gpt-architecture-deep-dive.md](03-gpt-architecture-deep-dive.md)) — derives the parameter-counting method whose output ($N$) is the key input variable to this chapter's scaling laws.
- **The Fine-Tuning and PEFT chapter of this part** ([06-large-language-models/05-fine-tuning-and-peft.md](05-fine-tuning-and-peft.md)) — the practical alternative to training a bigger model from scratch that this chapter's compute-cost reasoning motivates.
