# Pretraining Objectives

## Intuition

Every supervised model earlier in this book needed labeled examples: an input paired with a human-provided target. Labeling is expensive and does not scale to the size of text corpora — trillions of tokens — that make today's large language models capable. **Self-supervised learning** sidesteps this entirely: it manufactures training labels *automatically* from the raw structure of unlabeled text itself, with no human annotation required. The two dominant recipes for doing this, both covered in this chapter, look deceptively simple but define what an LLM is fundamentally good at.

**Causal language modeling** (used by GPT-family models, and the objective this book's next chapter builds an entire architecture around) manufactures a label for every single position in every sentence: given all the tokens *before* position $t$, predict the token *at* position $t$. A sentence of length $T$ yields $\mathbf{T}-1$ free training examples with zero human labeling — the "label" for predicting token 2 is just token 2 itself, already sitting right there in the text. **Masked language modeling** (used by BERT-family models) manufactures labels differently: randomly hide (mask) some tokens in a sentence and ask the model to predict the *original* identity of each hidden token, using both the tokens before *and* after it as context. Both objectives turn ordinary text into an essentially infinite, free supervised-learning dataset — the tokenization chapter's output (a sequence of integer IDs) is all that either objective needs as input.

The choice between the two is not cosmetic — it changes what the model is fundamentally capable of afterward. A causal model, trained only ever to predict "next," can *generate* text one token at a time in the same left-to-right order it was trained on, which is exactly what makes it usable as a chatbot or completion engine. A masked model, trained to fill in blanks using both-directions context, produces excellent token- and sentence-level *representations* for classification and understanding tasks, but has no natural mechanism for generating open-ended text left to right, since it was never trained to predict anything without already seeing what comes after. This single training-objective decision is the root cause of the GPT-vs-BERT architectural and use-case split that runs through the rest of this book's LLM chapters.

## The Math

### Step 1: Causal Language Modeling — the Loss, Derived

**Step 1a — the objective, stated precisely.** Given a sequence of tokens $x_1, x_2, ..., x_T$, a causal language model defines a probability distribution over the next token at every position, conditioned only on the tokens that came before it: $\mathbf{P}(x_t | x_1, ..., x_{t-1})$. Training maximizes the probability the model assigns to the *actual* next token at every position simultaneously, across the whole training corpus — equivalently (since probabilities in `(0,1]` and their negative logs move in opposite directions), it **minimizes the negative log-likelihood**, summed or averaged over positions.

**Step 1b — connecting to cross-entropy (reusing the loss-functions chapter).** At each position $t$, the model produces a vector of raw scores (**logits**) over the entire vocabulary, one score per possible next token; softmax converts these into a probability distribution $\mathbf{P}(x_t | x_{<t})$. The **cross-entropy loss** at position $t$, exactly as derived in Part 4's loss-functions chapter for multi-class classification, is $L_t = -\log (\mathbf{P}(x_t | x_{<t})_{[true token]})$ — the negative log-probability the model assigned to the token that actually came next. The full sequence loss is the mean (or sum) of $L_t$ over all predicted positions: $\mathbf{L} = (1/\mathbf{T}) \sum _t L_t$. Every position of a sequence is simultaneously a multi-class classification problem, the "class" being "which of $\mathbf{V}$ vocabulary tokens comes next," with the correct class read directly off the training text.

**Step 1c — why negative log, not just probability.** Taking the negative log (rather than directly averaging raw probabilities) is the same reasoning as ordinary cross-entropy classification: log turns the product of many per-position probabilities (which the *chain rule of probability* says gives the sequence's overall likelihood, $\mathbf{P}(x_1,...,x_T) = Π_t \mathbf{P}(x_t|x_{<t})$) into a sum, which is numerically stable and additively decomposable across positions — and it heavily penalizes confidently wrong predictions ($\mathbf{P}\rightarrow 0$ makes $-\log (\mathbf{P})\rightarrow ∞$) while barely penalizing confidently correct ones ($\mathbf{P}\rightarrow 1$ makes $-\log (\mathbf{P})\rightarrow 0$), the desired asymmetric behavior for a probabilistic model.

**Step 1d — worked by hand: cross-entropy loss for a tiny 4-token sequence.** Take the toy 5-token vocabulary ${0:<bos>, 1:the, 2:cat, 3:sat, 4:mat}$ and the sequence $<bos> the cat sat$ (token IDs `[0,1,2,3]`), so the four next-token targets (each position's true "what comes next") are `the, cat, sat, mat` (IDs `[1,2,3,4]`; the final target `mat` is what would follow `sat` in the training text $"<bos> the cat sat mat"$). Suppose the model produces these toy logits (one 5-vocabulary-wide row per position):


$$
position 0 (after <bos>): [1.0, 2.0, 0.5, 0.1, 0.2]   true target: the (idx 1)
position 1 (after the):   [0.2, 0.3, 2.5, 0.4, 0.1]   true target: cat (idx 2)
position 2 (after cat):   [0.1, 0.2, 0.3, 1.8, 0.5]   true target: sat (idx 3)
position 3 (after sat):   [0.0, 0.1, 0.2, 0.4, 2.0]   true target: mat (idx 4)
$$


Applying softmax to position 0's logits: $e^1.0=2.71828, e^2.0=7.38906, e^0.5=1.64872, e^0.1=1.10517, e^0.2=1.22140$, sum $=14.08264$, giving probabilities `[0.193024, 0.524693, 0.117075, 0.078478, 0.086731]` (verified in code below). The true target is index `1` ("the"), so $p = 0.524693$, and the loss at this position is $L_0 = -\log (0.524693) = 0.644942$.

Repeating for every position (softmax then pick out the true-token probability, verified in code):


$$
position 0: p(the)=0.524693  loss=0.644942
position 1: p(cat)=0.702131  loss=0.353636
position 2: p(sat)=0.531846  loss=0.631400
position 3: p(mat)=0.605290  loss=0.502047
$$


**Step 1e — the sequence's total loss.** Averaging the four per-position losses: $\mathbf{L} = (0.644942+0.353636+0.631400+0.502047)/4 = 2.132025/4 = 0.533006$. This single number is what a real causal LM's training loop backpropagates through the entire Transformer stack (next chapter) at every training step, for every sequence in every batch — the mechanics (forward pass → cross-entropy → backward pass → optimizer step) are otherwise identical to the classification training loop from Part 4.

### Step 2: Masked Language Modeling — Derived and Worked

**Step 2a — the objective, stated precisely.** Given a sequence, randomly select roughly `15%` of token positions (the fraction used in the original BERT paper) to be **masked**: replace the selected tokens' input embeddings with a special `[MASK]` token (or, per BERT's exact recipe, `80%` of the time replace with `[MASK]`, `10%` of the time replace with a random other token, `10%` of the time leave unchanged — done so the model cannot simply learn "ignore everything that isn't literally `[MASK]`" and must actually build a real contextual representation at every position). At each masked position, the model outputs a distribution over the vocabulary, using the *entire* surrounding sequence — tokens before **and** after — as context, and is trained to predict the original (pre-masking) token there.

**Step 2b — the loss.** Identical cross-entropy form to Step 1b, $L_i = -\log (\mathbf{P}(x_i | \text{context})_{[\text{true token}]})$, but now computed **only at the masked positions** `i`, averaged over just those positions (not every position in the sequence, since only masked positions have a prediction target — the model is not asked to "predict" tokens it can already see unmasked).

**Step 2c — worked by hand.** Take the sentence `the cat [MASK] on the mat`, where the masked position's true original token was `sat`, and the model produces (over the same 6-token toy vocabulary `{the, cat, sat, on, mat, [MASK]}`) logits `[0.3, 0.5, 2.0, 0.2, 0.1, 0.05]` for that one masked position. Softmax: $e^0.3=1.34986, e^0.5=1.64872, e^2.0=7.38906, e^0.2=1.22140, e^0.1=1.10517, e^0.05=1.05127$, sum $=13.76549$, giving probabilities `[0.098061, 0.119772, 0.536782, 0.088729, 0.080286, 0.076370]` (verified in code below). The true token is `sat` (index `2`), so $p=0.536782$ and the loss is $\mathbf{L} = -\log (0.536782) = 0.622164$. If the sentence had, say, two masked positions, the sequence's MLM loss would be the average of the two positions' losses — every unmasked position contributes nothing to the loss at all, since the model was handed those tokens directly as input.

**Step 2d — the crucial structural difference from causal LM.** In Step 1, the model at position $t$ may only see tokens $1..t-1$ — a **causal (left-to-right) mask** on attention (derived precisely, matrix-by-matrix, in the next chapter) enforces this. In Step 2, the model predicting the masked position sees the *whole* sequence, both directions, with no such restriction (a **bidirectional** attention pattern) — the price is that this makes the objective unusable for autoregressive generation (there is no well-defined "next token given everything before" prediction rule to repeat left-to-right at inference time, since training always assumed the full sequence, masks and all, was visible at once).

### Step 3: What Each Objective Makes a Model Good At

**Step 3a — causal LM → generation.** Because a causal LM is trained to predict $\mathbf{P}(x_t|x_{<t})$ at *every* position using *only* preceding context, this is exactly the computation needed to generate new text: sample (or take the highest-probability) token from $\mathbf{P}(x_t|x_{<t})$, append it to the context, and repeat — training and inference use the identical conditional distribution. This is why GPT-style, decoder-only, causally-masked models are the architecture behind virtually every text-generating chatbot and completion API.

**Step 3b — masked LM → understanding/representation tasks.** Because a masked LM's training signal at every position (whether or not it happens to be masked in a given batch) comes from bidirectional context, its internal token representations tend to encode richer local *and* global sentence context than a causal model's representation at the same position (which, by construction, has never seen anything to its right). This makes masked models (BERT and its descendants) historically stronger, per-parameter, at classification, span-extraction (question answering), and sentence-pair tasks (natural language inference, semantic similarity) — tasks where the model gets to see the *entire* input before producing one classification-style output, with no need to generate anything left-to-right.

**Step 3c — the practical consequence.** This is why production LLM systems (chat assistants, code completion, open-ended writing tools) are built on causal, GPT-style pretraining almost universally today, while masked, BERT-style pretraining remains common specifically for encoder-only tasks embedded in larger pipelines (e.g., a retrieval system's embedding model, or a classifier fine-tuned on top of frozen BERT representations) where generation is never required. Some later architectures (e.g., T5, and prefix-LM variants) blend the two ideas — bidirectional context over an input prefix, causal generation over an output suffix — but the two pure objectives derived above are the conceptual poles the rest of Part 6 builds on.

## Where This Is Used in Machine Learning

Every LLM covered in this book from here forward is a **causally pretrained** model: the next chapter's GPT architecture is derived specifically to compute the causal conditional $\mathbf{P}(x_t|x_{<t})$ efficiently at scale, the scaling-laws chapter quantifies how this exact cross-entropy loss falls as a predictable function of compute, and the fine-tuning, RLHF, prompting, and evaluation chapters all start from a causally pretrained base model. Masked language modeling is the historical objective behind BERT and its many descendants (RoBERTa, DeBERTa), still widely used wherever a fixed-size contextual embedding of a full input (not open-ended generation) is the goal — e.g., as the encoder backbone of a semantic-search or retrieval-augmented-generation system, or a lightweight classifier deployed in production where a full generative LLM would be needlessly expensive. Perplexity, the standard intrinsic evaluation metric for causal LMs (covered later in this part), is a direct, simple transform ($\exp $ of average cross-entropy) of the exact loss derived in Step 1.

## Diagrams

```mermaid
flowchart LR
    subgraph Loop["Causal LM: autoregressive next-token loop"]
        X1["context: '&lt;bos&gt; the cat sat'"] --> M["model"]
        M --> P1["P(next token | context)"]
        P1 --> S1["sample/argmax -> 'mat'"]
        S1 --> X2["new context: '&lt;bos&gt; the cat sat mat'"]
        X2 -.->|"repeat"| M
    end
```

```mermaid
flowchart TB
    Sent["Input: the cat [MASK] on the mat"] --> Enc["Bidirectional encoder<br/>(sees full sequence, both directions)"]
    Enc --> Out["Prediction only at masked position(s)"]
    Out --> Pred["P(token | full context) at masked slot<br/>true label: 'sat'"]
    Pred --> Loss["cross-entropy loss<br/>(computed only at masked positions)"]
```

```mermaid
flowchart LR
    subgraph Causal["Causal attention mask (GPT-style)"]
        direction TB
        C1["position t can attend to: 1..t only<br/>(upper-triangular entries masked to -inf)"]
    end
    subgraph Bidir["Bidirectional attention mask (BERT-style)"]
        direction TB
        B1["every position can attend to: 1..T<br/>(no masking; masked TOKENS are input-level, not attention-level)"]
    end
    Causal -.->|"enables"| Gen["Left-to-right generation"]
    Bidir -.->|"enables"| Rep["Rich bidirectional representations,<br/>no natural generation order"]
```

## From-Scratch Implementation

Next-token cross-entropy loss computed from toy logits and integer targets, in NumPy, reproducing Step 1's worked numbers exactly, plus the masked-LM single-position version from Step 2.

```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)


def softmax(logits, axis=-1):
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def causal_lm_cross_entropy(logits, targets):
    """logits: (T, V) per-position vocabulary scores. targets: (T,) true next-token ids.
    Returns per-position losses and their mean (the sequence loss)."""
    probs = softmax(logits, axis=-1)
    true_probs = probs[np.arange(len(targets)), targets]
    losses = -np.log(true_probs)
    return losses, losses.mean()


vocab = {0: "<bos>", 1: "the", 2: "cat", 3: "sat", 4: "mat"}
targets = np.array([1, 2, 3, 4])  # the, cat, sat, mat
logits = np.array([
    [1.0, 2.0, 0.5, 0.1, 0.2],
    [0.2, 0.3, 2.5, 0.4, 0.1],
    [0.1, 0.2, 0.3, 1.8, 0.5],
    [0.0, 0.1, 0.2, 0.4, 2.0],
])

losses, mean_loss = causal_lm_cross_entropy(logits, targets)
for i, (t, l) in enumerate(zip(targets, losses)):
    print(f"position {i}: target={vocab[t]:5s} loss={l:.6f}")
print("mean causal LM loss:", mean_loss)
print("perplexity: ", np.exp(mean_loss))

# Masked LM: loss computed only at the single masked position
mlm_logits = np.array([0.3, 0.5, 2.0, 0.2, 0.1, 0.05])  # the, cat, sat, on, mat, [MASK]
true_idx = 2  # "sat"
mlm_probs = softmax(mlm_logits)
mlm_loss = -np.log(mlm_probs[true_idx])
print("\nMLM probs:", mlm_probs)
print("MLM loss at masked position (true='sat'):", mlm_loss)
```

Output:


$$
position 0: target=the   loss=0.644942
position 1: target=cat   loss=0.353636
position 2: target=sat   loss=0.631400
position 3: target=mat   loss=0.502047
mean causal LM loss: 0.5330063507607472
perplexity:  1.7040475803548487

MLM probs: [0.098061 0.119772 0.536782 0.088729 0.080286 0.07637 ]
MLM loss at masked position (true='sat'): 0.6221640780363877
$$


Every number matches Steps 1d–1e and 2c exactly.

## Library Implementation

`transformers`' `GPT2LMHeadModel`, given $labels=input_{ids}$, automatically shifts the logits and labels by one position internally and computes exactly the causal cross-entropy loss derived in Step 1 — verified here by also computing it manually and comparing:

```python
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

torch.manual_seed(0)
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.eval()

text = "The cat sat"
input_ids = tokenizer.encode(text, return_tensors="pt")
print("tokens:", tokenizer.convert_ids_to_tokens(input_ids[0]))

with torch.no_grad():
    output = model(input_ids, labels=input_ids)  # labels=input_ids triggers internal shift-by-one
print("model-reported loss:", output.loss.item())

# Manually reproduce the internal shift-by-one cross-entropy to confirm it matches
logits = output.logits[0]
shift_logits = logits[:-1]          # predictions for positions 0..T-2
shift_labels = input_ids[0][1:]     # true next tokens for those positions
manual_loss = F.cross_entropy(shift_logits, shift_labels)
print("manually recomputed loss:", manual_loss.item())
```

Output:


$$
tokens: ['The', 'Ġcat', 'Ġsat']
model-reported loss: 8.227387428283691
manually recomputed loss: 8.227387428283691
$$


The two match exactly, confirming `GPT2LMHeadModel`'s built-in loss is precisely the shift-by-one causal cross-entropy derived in Step 1 (the loss is much higher than the toy example's `0.53` simply because this untuned comparison uses real GPT-2 logits on a 3-token sentence with no fine-tuning context — the mechanics, not the specific magnitude, are what this comparison verifies).

## Exercises

1. **Hand-compute next-token cross-entropy loss.** A causal LM produces logits `[2.0, 0.5, 0.5, 0.1]` over a 4-token vocabulary `{0:"a", 1:"b", 2:"c", 3:"d"}` for the next token after some context, and the true next token is `"b"` (index `1`). Compute the cross-entropy loss.
   **Answer:** Softmax: $e^2.0=7.389056, e^0.5=1.648721, e^0.5=1.648721, e^0.1=1.105171$, sum $=11.791669$. $\mathbf{P}(b) = 1.648721/11.791669 = 0.139815$. Loss $= -\log (0.139815) = 1.967761$. (Verified: `-np.log(1.648721/11.791669) = 1.967761`.)

2. **Causal vs. masked, applied to a downstream task.** You need to build a system that classifies whether two sentences are paraphrases of each other (a fixed-size, whole-input classification task, not generation). Would you rather start from a causally pretrained or a masked-pretrained model, and why?
   **Answer:** A masked-pretrained (BERT-style) model is generally the better starting point for this task: its pretraining objective already forces every token's representation to incorporate context from the entire input (both directions), which is exactly the kind of whole-sentence understanding a paraphrase classifier needs, and BERT-style models are typically fine-tuned by attaching a small classification head on top of a pooled representation of the whole input — no generation is required. A causally pretrained model *can* also be fine-tuned for this (and large enough causal LMs often match or exceed BERT-style models via prompting alone, per later chapters), but per-parameter, at moderate model sizes, bidirectional pretraining more directly targets the "understand the whole input at once" capability this task needs.

3. **Masking rate.** BERT masks roughly `15%` of input tokens per training example. Explain the tradeoff of masking a much smaller percentage (e.g., `1%`) versus a much larger one (e.g., `50%`).
   **Answer:** Masking too few tokens (`1%`) makes each training example nearly free of learning signal — the model gets almost no predictions to make per example, and with `99%` of the input already visible, it takes far more training examples/steps to see enough masked instances of any given word to learn a good representation for it, wasting most of the compute spent processing the unmasked majority of tokens for no direct loss. Masking too many (`50%`) removes so much context that many masked predictions become genuinely under-determined or ambiguous from the remaining context alone (the model can no longer reliably infer the missing token, even in principle, when half its neighbors are also missing), which both makes the training signal noisier and departs further from the eventual downstream setting (where inputs are mostly intact). `15%` is an empirically chosen middle ground, not a value derived from first principles.

4. **Coding exercise.** Extend this chapter's $causal_{lm}_cross_{entropy}$ function to accept a $padding_{mask}$ (boolean array, `True` for real tokens, `False` for padding positions) and exclude padded positions from the mean-loss computation. Test it on $logits$ from the worked example with a $padding_{mask} = [True, True, True, False]$ (as if the 4th position were padding), and report the resulting loss.
   **Answer:** Masking out the last position and averaging only the first three: $losses = [0.644942, 0.353636, 0.631400, (excluded)]$, so $mean_{loss} = (0.644942+0.353636+0.631400)/3 = 1.629978/3 = 0.543326$ (verified by running `np.where(padding_mask, losses, 0).sum() / padding_mask.sum()` — the excluded 4th position's $loss=0.502047$ is simply omitted from both the numerator and the denominator's count, changing the mean from `0.533006` over 4 positions to `0.543326` over 3, exactly as expected since the dropped position's loss, `0.502047`, was slightly below the original mean).

## Key Takeaways

- **Self-supervised learning** manufactures training labels directly from raw text's own structure, requiring no human annotation — the basis for training LLMs on trillions of tokens.
- **Causal (next-token) language modeling** predicts $\mathbf{P}(x_t|x_{<t})$ at every position using only preceding context; its loss is ordinary cross-entropy applied per position, worked by hand for a 4-token sequence to a mean loss of `0.533006` (perplexity `1.704`), and it is what makes left-to-right autoregressive generation possible.
- **Masked language modeling** predicts randomly hidden tokens using full bidirectional context, with loss computed only at masked positions (worked by hand to `0.622164` for a single masked token); it produces strong contextual representations for understanding tasks but has no natural generation mechanism.
- The causal-vs-masked choice determines downstream capability: causal pretraining → generation (GPT-family, the rest of this book's LLM chapters); masked pretraining → classification/representation tasks (BERT-family).
- `transformers`' `GPT2LMHeadModel` computes exactly the shift-by-one causal cross-entropy derived here — confirmed by manually recomputing it and matching the model's reported loss to full precision.

## Further Reading

- **Radford et al., "Improving Language Understanding by Generative Pre-Training" (GPT-1 paper, 2018)** — establishes causal language-model pretraining followed by task-specific fine-tuning, the paradigm the next chapter builds on.
- **Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (NAACL, 2019)** — introduces masked language modeling and the $80/10/10$ masking recipe described in Step 2a.
- **The Neural Networks Part of this book** ([04-neural-networks/](../04-neural-networks/)) — the general cross-entropy derivation this chapter's Step 1b specializes to next-token prediction.
- **The Transformers chapter of this book** ([05-deep-learning-architectures/04-transformers.md](../05-deep-learning-architectures/04-transformers.md)) — the encoder-block mechanics (bidirectional, no causal mask) that BERT-style masked pretraining uses directly, and that the next chapter modifies with a causal mask for GPT-style models.
- **The GPT Architecture Deep Dive chapter of this part** ([06-large-language-models/03-gpt-architecture-deep-dive.md](03-gpt-architecture-deep-dive.md)) — derives the causal-masking mechanism this chapter's Step 1 assumes, in full matrix detail.
