# Evaluating LLMs

## Intuition

Every model in earlier parts of this book has a clean way to check whether a prediction is "right": a classifier's predicted label either matches the true label or it doesn't (accuracy, Part 2), a regressor's prediction has a well-defined numeric error. Open-ended text generation breaks this completely. If a model is asked to summarize an article or answer a question in prose, there is rarely a single "correct" string — many different word choices, sentence orders, and levels of detail can all be equally good answers, and a metric that only checks for exact string equality would call almost every good response "wrong." Evaluating LLMs therefore requires a different toolkit: metrics that operate on the model's own predicted probabilities (perplexity), metrics that measure overlap with one or more acceptable reference texts without requiring an exact match (BLEU, ROUGE), curated benchmark suites that probe specific capabilities with tasks that *do* have checkable answers (MMLU's multiple-choice questions, HumanEval's executable code), and, increasingly, using another LLM as an approximate judge of open-ended quality.

**Perplexity** answers a narrower but well-defined question: how well does a language model predict a given piece of held-out text? It is derived directly from the cross-entropy loss this book has used since the pretraining chapter (Chapter 2) — no new loss function, just a reparameterization of the same number into a more interpretable scale (a "perplexity of 20" means the model is, on average, as uncertain about the next token as if it were guessing uniformly among 20 equally likely options). Perplexity says nothing about whether generated *text* is good, useful, or correct — it only measures how unsurprised the model was by a given reference sequence, which is why it is used for comparing base language models on held-out corpora, not for scoring instruction-following or chat quality.

**BLEU** and **ROUGE** move a step closer to comparing actual generated text: both measure n-gram overlap between a candidate (the model's output) and one or more references (acceptable human-written texts), but from opposite directions — BLEU emphasizes *precision* (what fraction of the candidate's n-grams appear in the reference; it was designed for machine translation, where saying too little relative to the reference is heavily penalized via a brevity penalty) while ROUGE emphasizes *recall* (what fraction of the reference's n-grams appear in the candidate; it was designed for summarization, where capturing the reference's content matters more than matching its exact phrasing). Both are automatic, fast, and cheap, but both are blind to meaning — a candidate that is a perfect paraphrase with zero shared n-grams scores badly, and a candidate that shares many n-grams but reverses the reference's meaning (via a single "not") can score deceptively well.

**Benchmark suites** like MMLU (Massive Multitask Language Understanding — thousands of multiple-choice questions spanning 57 subjects, from elementary math to professional law) and HumanEval (164 hand-written Python programming problems, each with unit tests) sidestep the overlap-metric problem by using tasks with an objectively checkable answer (the correct multiple-choice letter; code that passes its tests), at the cost of only measuring the specific narrow capabilities those tasks happen to probe. **LLM-as-judge** evaluation asks a separate (often larger or more capable) LLM to score or compare open-ended outputs directly — flexible enough to evaluate almost anything, including qualities like helpfulness or tone that no n-gram metric can capture, but it inherits whatever biases the judge model has (e.g., systematically preferring longer or more confidently-worded answers) and costs real inference compute and latency per evaluation, unlike a near-free n-gram count.

## The Math

### Step 1: Perplexity, Derived from Cross-Entropy Loss

**Step 1a — the cross-entropy loss, recalled.** For a sequence of $T$ tokens, a causal language model's per-token cross-entropy loss (Chapter 2) at position `i` is $L_i = -\log  \mathbf{P}(token_i | token_1, ..., token_{i-1})$ — the negative log-probability the model assigned to the actual next token. The average loss over the sequence is $\mathbf{L} = (1/\mathbf{T}) * \sum  L_i$.

**Step 1b — the reparameterization.** Perplexity is defined as $PPL = \exp (\mathbf{L})$ (using natural log/exp to match the natural-log cross-entropy convention; some texts use $2^\mathbf{L}$ with log base 2 — both conventions measure the same underlying quantity, just on a different logarithm base, and this chapter uses $\exp $/natural log throughout to match the loss convention already established in Chapter 2). Because $L$ is an average of negative log-probabilities, and $\exp $ undoes the $\log $, `PPL` can be read as a geometric mean of $1/\mathbf{P}(token_i | ...)$ across the sequence — the "effective number of equally likely choices" the model was choosing among, on average, at each position.

**Step 1c — why exponentiate at all, rather than just report the loss.** A loss of `2.3` nats and a loss of `4.6` nats do not intuitively convey "twice as bad" to most readers; perplexities of $\exp (2.3) \approx  10.0$ and $\exp (4.6) \approx  99.5$ are more interpretable as "effectively choosing among 10 options" vs. "effectively choosing among 99.5 options" per token — the exponentiation turns an abstract log-probability into a number with a concrete combinatorial interpretation (equivalent to a uniform distribution's perplexity, $PPL = \mathbf{V}$ for a uniform distribution over $\mathbf{V}$ outcomes, since $\mathbf{L} = \log (\mathbf{V})$ and $\exp (\log  \mathbf{V}) = \mathbf{V}$).

**Step 1d — worked example, hand-computed.** Take a toy 4-token target sequence and a model that outputs 5-way logits at each position (vocabulary size 5). The logits, softmax probabilities, and per-token loss ($-\log  p_{target}$) at each position:

| Position | Logits (5 classes) | Target ID | $\text{softmax} $-probability of target | Loss ($-\log  p$) |
|---|---|---|---|---|
| 0 | $[2.0, 1.0, 0.1, 0.0, -1.0]$ | 0 | 0.5873 | 0.5321 |
| 1 | `[0.5, 2.5, 0.2, 0.1, 0.0]` | 1 | 0.7100 | 0.3425 |
| 2 | $[1.0, 0.2, 3.0, 0.1, -0.5]$ | 2 | 0.7804 | 0.2479 |
| 3 | `[0.3, 0.4, 0.2, 2.8, 0.1]` | 3 | 0.7609 | 0.2733 |

(All four values verified by running softmax + negative-log-likelihood in code below.) The average loss is $\mathbf{L} = (0.5321 + 0.3425 + 0.2479 + 0.2733) / 4 = 0.3490$ nats. The perplexity is $PPL = \exp (0.3490) = 1.4176$ — close to `1` (the best possible perplexity, meaning perfect certainty) because the model assigned the target token high probability (`0.58`–`0.78`) at every position; a model that was uniformly uncertain across all 5 classes at every position would instead have $\mathbf{L} = \log (5) = 1.609$ and $PPL = 5$.

### Step 2: BLEU, Derived and Worked by Hand

**Step 2a — modified n-gram precision.** For a given `n`, count every `n`-gram in the candidate sentence, and count how many times each of those exact `n`-grams also appears in the reference, **clipped** so that a candidate `n`-gram occurring more times than it does in the reference does not get extra credit beyond the reference's count. Modified precision $p_n = (sum of clipped counts) / (total candidate n-grams)$.

**Step 2b — combining precisions and the brevity penalty.** BLEU combines $p_1, ..., p_N$ (typically $N=4$) via their geometric mean, then multiplies by a **brevity penalty** `BP` that penalizes candidates shorter than the reference (since precision alone would let a one-word correct candidate score $p_n=1$ trivially): $BP = 1$ if candidate length $c \geq $ reference length $r$, else $BP = \exp (1 - r/c)$. The final score is $BLEU = BP * \exp ((1/\mathbf{N}) * \sum  \log (p_n))$ (equivalently the geometric mean of the $p_n$, scaled by `BP`).

**Step 2c — worked example.** Candidate: `"the cat sat on the mat"` (6 tokens). Reference: `"the cat is on the mat"` (6 tokens). Unigrams ($n=1$): candidate has 6 unigrams (`the, cat, sat, on, the, mat`); every one of these appears in the reference except `sat`, and `the` appears twice in both candidate and reference so gets full clipped credit for both occurrences — clipped count $= 5$, total $= 6$, so $p_1 = 5/6 = 0.8333$. Bigrams ($n=2$): candidate bigrams are `(the,cat), (cat,sat), (sat,on), (on,the), (the,mat)` (5 bigrams); reference bigrams are `(the,cat), (cat,is), (is,on), (on,the), (the,mat)`; of the candidate's 5 bigrams, `(the,cat)`, `(on,the)`, `(the,mat)` appear in the reference — clipped count $= 3$, total $= 5$, so $p_2 = 3/5 = 0.6$. Since candidate length (6) equals reference length (6), $BP = 1$. Using $N=2$ (matching this chapter's from-scratch/library implementation, which computes BLEU-1 and BLEU-2): $BLEU = 1 * \sqrt (0.8333 * 0.6) = \sqrt (0.5) = 0.7071$ (verified in code below, and matching Hugging Face `evaluate`'s `bleu` metric exactly).

### Step 3: ROUGE, Explained and Worked by Hand

**Step 3a — the recall-oriented counterpart.** ROUGE-N mirrors BLEU's n-gram overlap computation but normalizes by the *reference's* n-gram count instead of the candidate's: $recall = (clipped overlap) / (total reference n-grams)$. ROUGE implementations (including the one used below) also report a precision (identical in form to BLEU's $p_n$, normalizing by the candidate's count) and an F1 combining both, $F1 = 2 * precision * recall / (precision + recall)$.

**Step 3b — worked example, ROUGE-1, same sentence pair as Step 2c.** Using the same clipped unigram overlap computed in Step 2c ($overlap = 5$): precision $= 5/6 = 0.8333$ (candidate has 6 unigrams — identical to BLEU's $p_1$ here, since ROUGE precision and BLEU's modified precision are the same computation), recall $= 5/6 = 0.8333$ (reference also has 6 unigrams), so $F1 = 2 * 0.8333 * 0.8333 / (0.8333 + 0.8333) = 0.8333$. (Precision and recall happen to coincide here only because the candidate and reference have the same length; in general — e.g., a much shorter candidate that still contains all of the reference's words — recall would exceed precision.) Verified against Hugging Face `evaluate`'s `rouge` metric in code below, which reports $rouge1 = 0.8333$ for this exact pair.

### Step 4: Benchmark Suites and LLM-as-Judge, Explained

**Step 4a — MMLU.** A fixed set of ~14,000 multiple-choice questions across 57 subjects (STEM, humanities, social sciences, professional exams); scoring is simply accuracy (fraction of questions answered with the correct letter), inheriting all the clean checkability of classical multiple-choice evaluation (Part 2) while probing broad factual and reasoning knowledge acquired during pretraining. Its main limitation: multiple-choice format only checks whether the model can *recognize* a correct answer among distractors, not whether it can *produce* correct free-form text.

**Step 4b — HumanEval.** 164 hand-written Python function-signature-plus-docstring problems, each shipped with hidden unit tests; a model's generated function body is scored by literally executing it against the tests (`pass@k`: the fraction of problems for which at least one of $k$ sampled generations passes all tests). This sidesteps the overlap-metric problem entirely for code — correctness is checked by running the code, not by comparing it textually to a reference solution — but only measures self-contained function-level coding ability, not larger-system design or long-horizon coding tasks.

**Step 4c — LLM-as-judge.** A capable LLM is prompted to score or compare open-ended outputs (e.g., "which of these two responses better answers the user's question?"), producing a scalar score or a pairwise preference — structurally identical to the reward-model pairwise-preference setup of Chapter 6, but using a prompted LLM in place of a trained reward model. Tradeoffs: it scales to open-ended qualities (helpfulness, tone, correctness of free-form reasoning) that no n-gram metric or fixed-answer benchmark can capture, and is far cheaper and faster than paying human annotators for every comparison — but it inherits systematic judge biases (documented preferences for longer responses, for responses similar in style to the judge's own outputs, and for whichever response is presented first in some prompt formats), and it costs real inference compute and added latency compared to a near-instant n-gram count, which matters when evaluation needs to run over large test sets or in a tight development loop.

## Where This Is Used in Machine Learning

Perplexity is the standard metric for comparing base (pretrained) language models on held-out text — it is exactly the loss from Chapter 2's pretraining objective, reparameterized for interpretability, and it is reported alongside benchmark scores whenever a new pretrained model is released. BLEU remains the default metric for machine translation and is still reported (alongside more modern learned metrics) for many generation tasks; ROUGE is the default for summarization. MMLU and HumanEval (and dozens of similar suites) are the standard way model providers report "capability" numbers in model cards and leaderboards, and are what Part 8's system-design and evaluation chapters assume familiarity with when discussing how a production LLM system's quality is tracked over time. LLM-as-judge has become the dominant approach for evaluating chat-assistant quality and RLHF/DPO-tuned models (Chapter 6) at scale, since human evaluation of every model checkpoint is prohibitively slow and expensive — many published alignment papers report LLM-judge "win rates" of a new model against a baseline as their primary metric.

## Diagrams

```mermaid
flowchart LR
    T["4-token target sequence"] --> M["Model logits at each position"]
    M --> S["softmax -> P(target token)"]
    S --> CE["Per-token cross-entropy loss:<br/>-log P(target)"]
    CE --> AVG["Average loss L<br/>(0.5321+0.3425+0.2479+0.2733)/4 = 0.3490"]
    AVG --> PPL["Perplexity = exp(L) = 1.4176"]
```

```mermaid
flowchart TB
    C["Candidate: 'the cat sat on the mat'"]
    R["Reference: 'the cat is on the mat'"]
    C --> U1["Candidate unigrams (6)"]
    R --> U2["Reference unigrams (6)"]
    U1 --> OV["Clipped overlap = 5<br/>(all except 'sat')"]
    U2 --> OV
    OV --> P1["p1 = 5/6 = 0.8333"]
    C --> B1["Candidate bigrams (5)"]
    R --> B2["Reference bigrams (5)"]
    B1 --> OV2["Clipped overlap = 3"]
    B2 --> OV2
    OV2 --> P2["p2 = 3/5 = 0.6"]
    P1 --> BLEU["BLEU-2 = BP * sqrt(p1*p2) = 0.7071<br/>(BP=1, equal lengths)"]
    P2 --> BLEU
```

```mermaid
flowchart TB
    subgraph Automatic["Automatic metrics (perplexity, BLEU, ROUGE)"]
        A1["Cheapest, fastest, fully reproducible"]
        A2["Blind to meaning; needs a reference text"]
    end
    subgraph Benchmark["Benchmark suites (MMLU, HumanEval)"]
        B1["Objectively checkable (multiple-choice / unit tests)"]
        B2["Only measures the specific probed capability"]
    end
    subgraph Judge["Human / LLM-as-judge"]
        J1["Most flexible; handles open-ended quality"]
        J2["Most expensive/slowest (human) or biased (LLM judge)"]
    end
    Automatic -->|"increasing cost, increasing flexibility"--> Benchmark
    Benchmark --> Judge
```

## From-Scratch Implementation

Pure-Python/NumPy perplexity (from the toy 4-token sequence of Step 1d) and BLEU-1/BLEU-2 (from the candidate/reference pair of Step 2c):

```python
import numpy as np
from collections import Counter


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def perplexity_from_logits(logits, targets):
    """logits: (T, V) array of per-position class logits.
    targets: (T,) array of true next-token ids."""
    losses = []
    for i in range(len(targets)):
        p = softmax(logits[i])
        losses.append(-np.log(p[targets[i]]))
    avg_loss = float(np.mean(losses))
    return avg_loss, float(np.exp(avg_loss))


logits = np.array([
    [2.0, 1.0, 0.1, 0.0, -1.0],
    [0.5, 2.5, 0.2, 0.1, 0.0],
    [1.0, 0.2, 3.0, 0.1, -0.5],
    [0.3, 0.4, 0.2, 2.8, 0.1],
])
targets = np.array([0, 1, 2, 3])
avg_loss, ppl = perplexity_from_logits(logits, targets)
print(f"average cross-entropy loss: {avg_loss:.4f}")
print(f"perplexity: {ppl:.4f}")


def ngram_counts(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def modified_precision(candidate, reference, n):
    cand_ngrams = ngram_counts(candidate, n)
    ref_ngrams = ngram_counts(reference, n)
    clipped = sum(min(c, ref_ngrams.get(ng, 0)) for ng, c in cand_ngrams.items())
    total = sum(cand_ngrams.values())
    return clipped, total


def bleu_n(candidate, reference, max_n=2):
    candidate, reference = candidate.split(), reference.split()
    precisions = []
    for n in range(1, max_n + 1):
        clipped, total = modified_precision(candidate, reference, n)
        precisions.append(clipped / total)
    c_len, r_len = len(candidate), len(reference)
    bp = 1.0 if c_len >= r_len else np.exp(1 - r_len / c_len)
    score = bp * np.exp(np.mean(np.log(precisions)))
    return precisions, bp, float(score)


candidate = "the cat sat on the mat"
reference = "the cat is on the mat"
precisions, bp, bleu2 = bleu_n(candidate, reference, max_n=2)
print(f"\nprecisions (p1, p2): {[round(p, 4) for p in precisions]}")
print(f"brevity penalty: {bp}")
print(f"BLEU-2: {bleu2:.4f}")
```

Output:


$$
average cross-entropy loss: 0.3490
perplexity: 1.4176

precisions (p1, p2): [0.8333, 0.6]
brevity penalty: 1.0
BLEU-2: 0.7071
$$


Every number matches Steps 1d and 2c's hand derivation exactly.

## Library Implementation

Hugging Face's `evaluate` library's `bleu` and `rouge` metrics on the same candidate/reference pair, plus a real perplexity computation on GPT-2 (Chapter 3's model) for an actual sentence, using `AutoModelForCausalLM`'s own loss the same way Chapter 2's library section did.

**A real library incompatibility, and how this chapter works around it:** `evaluate`'s packaged `"perplexity"` metric was tried first, in this environment, and it failed with a version-incompatibility error — it internally calls a tokenizer attribute that was removed in the `transformers` version installed here. Rather than paper over this, the code below routes around it: it computes perplexity directly from `AutoModelForCausalLM`'s own cross-entropy loss (exponentiated), which is exactly the computation the packaged metric wraps internally, so the result is identical in substance even though the packaged metric call itself is skipped. This is a genuine, verified library bug hit while writing this chapter, not a hypothetical caveat.

```python
import evaluate
import math
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore")

candidate = "the cat sat on the mat"
reference = "the cat is on the mat"

bleu = evaluate.load("bleu")
bleu_result = bleu.compute(predictions=[candidate], references=[[reference]], max_order=2)
print("evaluate BLEU-2:", bleu_result)

rouge = evaluate.load("rouge")
rouge_result = rouge.compute(predictions=[candidate], references=[reference])
print("evaluate ROUGE:", rouge_result)

# Perplexity: evaluate's "perplexity" metric wraps exactly this computation
# (AutoModelForCausalLM's own cross-entropy loss, exponentiated); computed
# directly here since the packaged metric has a tokenizer-API incompatibility
# with this environment's transformers version (it calls a now-removed
# tokenizer attribute internally) — the underlying computation is identical.
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

text = "The cat sat on the mat."
ids = tok(text, return_tensors="pt")["input_ids"]
with torch.no_grad():
    loss = model(ids, labels=ids).loss.item()
print(f"\nGPT-2 cross-entropy loss on {ids.shape[1]}-token sentence: {loss:.4f}")
print(f"GPT-2 perplexity on this sentence: {math.exp(loss):.4f}")
```

Output:


$$
evaluate BLEU-2: {'bleu': 0.7071067811865476, 'precisions': [0.8333333333333334, 0.6], 'brevity_{penalty}': 1.0, 'length_{ratio}': 1.0, 'translation_{length}': 6, 'reference_{length}': 6}
evaluate ROUGE: {'rouge1': 0.8333333333333334, 'rouge2': 0.6, 'rougeL': 0.8333333333333334, 'rougeLsum': 0.8333333333333334}
GPT-2 cross-entropy loss on 7-token sentence: 4.5025
GPT-2 perplexity on this sentence: 90.2421
$$


`evaluate`'s BLEU-2 (`0.7071067865...`) and ROUGE-1 (`0.8333...`) match the from-scratch implementation exactly. GPT-2's perplexity on this specific short sentence (`90.24`) is far higher than the toy example's `1.4176` from Step 1d — expected, since the toy example used hand-picked logits engineered to assign the target token high probability, while GPT-2's real perplexity reflects genuine uncertainty about a sentence it was never specifically trained to predict, giving a realistic sense of scale for what "perplexity in the tens to hundreds" looks like for a small, general-purpose model on ordinary text.

## Exercises

1. **Hand-compute perplexity from a cross-entropy loss value.** A language model reports an average cross-entropy loss of `1.0986` nats on a held-out test set. Compute its perplexity.
   **Answer:** $PPL = \exp (1.0986) = 3.0000$ (verified: $\exp (1.0986) \approx  2.99996 \approx  3.0$, since $1.0986 \approx  ln(3)$) — the model is, on average, as uncertain as if it were choosing uniformly among 3 equally likely next tokens at each position.

2. **BLEU vs. ROUGE, applied.** A summarization system produces a very short candidate summary that contains only correct, verbatim phrases lifted from a much longer reference summary (i.e., the candidate is a strict subset of the reference's content, worded identically). Explain, using the definitions in Steps 2 and 3, why this candidate would score highly on ROUGE recall-based measures but could score poorly on BLEU's precision-and-brevity-penalty combination, or vice versa if the situation were reversed (a candidate padded with extra, irrelevant but reference-overlapping words).
   **Answer:** Because the candidate's n-grams are a strict subset of the reference's (verbatim, correct phrases), its modified precision $p_n$ is high (nearly every candidate n-gram is found in the reference) — good for BLEU's precision component — but because the candidate is much shorter than the reference, BLEU's brevity penalty $BP = \exp (1 - r/c)$ with `c ≪ r` becomes a strong penalty, driving the overall BLEU score down even though what little the candidate does say is accurate. ROUGE recall, by contrast, normalizes by the *reference's* n-gram count, so a short candidate that omits most of the reference's content directly produces a low recall — the two metrics are actually aligned in penalizing under-coverage, just via different mechanisms (precision-and-brevity-penalty for BLEU, direct recall for ROUGE). In the reversed case — a candidate padded with extra irrelevant-but-overlapping words to inflate length — ROUGE recall could stay high (all reference n-grams are still present) while BLEU's precision $p_n$ would drop (many candidate n-grams are now the irrelevant padding, not present in — or at least not usefully clipped against — the reference), illustrating why the two metrics were designed for different tasks: BLEU (translation) penalizes saying too little or too much irrelevant content; ROUGE (summarization) rewards covering the reference's content regardless of extra padding.

3. **Benchmark suites, applied.** A new 7-billion-parameter LLM scores 78% on MMLU (comparable to a human expert average) but passes only 25% of HumanEval's problems on the first try (`pass@1`). Explain why these two numbers can reasonably both be true of the same model, rather than being contradictory.
   **Answer:** MMLU is a multiple-choice recognition task — the model only needs to identify which of 4 provided options is correct, a much easier bar than generating a fully correct answer from scratch, and its 57 subjects are dominated by factual/conceptual knowledge that a model can absorb heavily from pretraining text. HumanEval requires generating a complete, syntactically and logically correct function body from scratch that must pass hidden unit tests on the first attempt — a strictly harder generative (not recognition) task, in a domain (precise, executable code) where small logical errors that would not affect a multiple-choice guess cause an outright test failure. The two benchmarks measure different capabilities (broad factual recognition vs. precise code generation), so a model being strong on one and weak on the other is expected, not contradictory — this is exactly why model evaluation uses a *suite* of benchmarks rather than a single number.

4. **Coding exercise.** Using this chapter's $bleu_n$ function, compute BLEU-1 only ($max_n=1$) for the candidate `"the dog sat on the rug"` against the reference `"the cat sat on the mat"`, and explain why BLEU-1 alone is a weaker signal of translation/generation quality than BLEU with $max_n=4$ (as used in most published BLEU scores).
   **Answer:** Running $bleu_n("the dog sat on the rug", "the cat sat on the mat", max_n=1)$ (verified by running the code): unigram overlap is `{the, sat, on}` shared (candidate unigrams `the, dog, sat, on, the, rug`; matching clipped count $= 4$ — `the` twice, `sat` once, `on` once; total candidate unigrams $= 6$), giving $p_1 = 4/6 = 0.6667$; both sentences have length 6 so $BP = 1$; $BLEU-1 = 1 * 0.6667 = 0.6667$. This is a fairly high score despite "dog"/"rug" replacing "cat"/"mat" — unigram overlap alone rewards using the right *words* regardless of the right *word order or local phrasing*, so a candidate that scrambles a reference's words into nonsense could still score well on BLEU-1. Including higher-order n-grams (`n` up to 4, as in standard BLEU) requires increasingly long exact-match spans to score well, which much more strongly penalizes wrong word order or substituted content words, since a wrong word at position `i` breaks every n-gram of length $\geq 2$ that touches position `i` — this is why standard BLEU averages $p_1$ through $p_4$ rather than reporting $p_1$ alone.

## Key Takeaways

- Open-ended text generation has no single "correct" output, so classical exact-match accuracy does not apply; LLM evaluation uses a spectrum of methods trading off cost, reliability, and flexibility: automatic n-gram/probability metrics, fixed-answer benchmark suites, and human/LLM judgment.
- **Perplexity** $= \exp (average cross-entropy loss)$ is a reparameterization of the same loss used in pretraining (Chapter 2) into an "effective number of equally likely next-token choices" — worked by hand on a toy 4-token sequence (`avg loss 0.3490` → `PPL 1.4176`) and shown realistically much higher (`90.24`) for real GPT-2 on an ordinary sentence.
- **BLEU** (precision-oriented, with a brevity penalty, designed for translation) and **ROUGE** (recall-oriented, designed for summarization) both measure n-gram overlap with reference text but from opposite directions — worked by hand to $BLEU-2 = 0.7071$ and $ROUGE-1 F1 = 0.8333$ on the same candidate/reference pair, both confirmed against Hugging Face's `evaluate` library exactly.
- **MMLU** (multiple-choice knowledge/reasoning) and **HumanEval** (executable-code correctness) are standard capability benchmarks that trade broad applicability for narrow, objectively checkable tasks; a model can legitimately score very differently on each, since they probe different capabilities.
- **LLM-as-judge** trades the speed and cheapness of automatic metrics for flexibility on open-ended quality, at the cost of inheriting judge-model biases and real per-evaluation inference cost — the dominant way modern chat-assistant and RLHF-tuned model quality (Chapter 6) is tracked at scale.

## Further Reading

- **Papineni et al., "BLEU: a Method for Automatic Evaluation of Machine Translation" (ACL, 2002)** — the original BLEU paper; this chapter's brevity-penalty formula and modified-precision definition follow this paper.
- **Lin, "ROUGE: A Package for Automatic Evaluation of Summaries" (ACL Workshop, 2004)** — the original ROUGE paper.
- **Hendrycks et al., "Measuring Massive Multitask Language Understanding" (ICLR, 2021)** — introduces the MMLU benchmark discussed in Step 4a.
- **Chen et al., "Evaluating Large Language Models Trained on Code" (2021)** — introduces HumanEval and the `pass@k` metric discussed in Step 4b.
- **Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (NeurIPS, 2023)** — studies LLM-as-judge reliability and documented biases (length, position, self-preference), the source for Step 4c's caveats.
- **The Pretraining Objectives chapter of this part** ([06-large-language-models/02-pretraining-objectives.md](02-pretraining-objectives.md)) — the cross-entropy loss this chapter's perplexity is directly derived from.
- **The RLHF and Alignment chapter of this part** ([06-large-language-models/06-rlhf-and-alignment.md](06-rlhf-and-alignment.md)) — the pairwise-preference structure that LLM-as-judge pairwise comparisons (Step 4c) mirror.
