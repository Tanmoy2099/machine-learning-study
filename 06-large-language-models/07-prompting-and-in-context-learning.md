# Prompting and In-Context Learning

## Intuition

Every technique so far in Part 6 — pretraining (Chapter 2), the GPT architecture (Chapter 3), fine-tuning and PEFT (Chapter 5), RLHF (Chapter 6) — changes what a model *is*: its weights get updated, permanently, by gradient descent. This chapter is about a completely different lever: changing what a model *does* on a single call, without touching a single weight, purely by changing the text you put in front of it. That text is the **prompt**, and the fact that a large pretrained language model can perform a new task — one it was never explicitly trained to do — just by being shown instructions or a few examples in its input is called **in-context learning**.

The simplest case is **zero-shot prompting**: describe the task in natural language and ask for the answer directly, e.g. `"Classify the sentiment of this review: 'I loved every minute of this film.'"` No examples are given; the model must infer what's wanted purely from the instruction and whatever it absorbed about the task during pretraining. **Few-shot prompting** adds a handful of worked examples before the actual query — $"Review: \dots Sentiment: Positive\n\nReview: \dots Sentiment: Negative\n\nReview: <new review>\nSentiment:"$ — and the model, having just been shown the input/output pattern twice, extends the pattern to the new input. Nothing about the model's weights changed between the zero-shot and few-shot call; only the tokens fed into its context window changed, yet the few-shot version is often dramatically more reliable at picking the correct output format and label.

Why does this work at all? A causal language model (Chapter 2) is trained to do exactly one thing: predict the next token given everything before it. During pretraining on a huge, diverse text corpus, "everything before it" sometimes looks like a worked example, a Q&A pair, a step-by-step solution, or an instruction followed by a response — the model has seen millions of such patterns and has learned, in its weights, a general capability to continue whatever structure appears in its context. Few-shot examples in a prompt do not teach the model anything new about the world; they narrow down, among all the things the model learned to do during pretraining, which specific pattern-continuation behavior to invoke right now. This is an intuitive account of *why* in-context learning works, not a formal learning-theory proof — the precise mechanism by which large-scale next-token pretraining gives rise to this capability is an active research question, and this chapter treats it as an empirically observed phenomenon rather than something derived from first principles, consistent with this book's applied-rigor scope.

**Chain-of-thought (CoT) prompting** pushes this further: instead of asking a model to jump straight to a final answer, the prompt asks it to produce intermediate reasoning steps first (`"Let's think step by step..."`), and the final answer follows the reasoning. Because the model is autoregressive — each token is conditioned on every token generated so far, including the reasoning it just wrote — forcing it to write out intermediate steps means the final answer is conditioned on that intermediate computation being present in the context, rather than the model having to produce a correct multi-step answer in a single next-token guess.

## The Math

### Step 1: Zero-Shot vs. Few-Shot, Formalized

**Step 1a — the shared object: a completion distribution.** A causal language model defines a probability distribution over the next token given a context: $\mathbf{P}(token_t | token_1, ..., token_{t-1})$ (Chapter 2). Everything prompting does is choose what goes into that context before generation starts; the model itself, and the distribution it computes, is unchanged.

**Step 1b — zero-shot.** The context is $c_0 = instruction + query$. The model generates from $\mathbf{P}(response | c_0)$. There is no demonstration of the desired input/output mapping in the context — the model must rely entirely on whatever association between the instruction's wording and the task it acquired during pretraining.

**Step 1c — few-shot (k-shot).** The context is $c_k = (x_1, y_1), (x_2, y_2), ..., (x_k, y_k), x_{query}$, where each $(x_i, y_i)$ is a worked input/output example in a fixed format, and $x_{query}$ is the new input in that same format with the output left blank. The model generates from $\mathbf{P}(response | c_k)$. Because $c_k$ contains $k$ literal instances of the exact input format followed immediately by the exact output format, the model's next-token prediction after $x_{query}$ is conditioned on having just seen that pattern repeated $k$ times — it strongly favors continuing the pattern (producing something in the same format as $y_1, ..., y_k$) over any other continuation, even before considering whether the label itself is correct.

**Step 1d — what changes between zero-shot and few-shot, precisely.** Only the conditioning context $c$; the model's parameters, and therefore the function $\mathbf{P}(\cdot  | \cdot )$ itself, are identical in both cases. This is the defining property of in-context learning: task adaptation happens entirely inside the forward pass, via the context, with zero gradient updates and zero change to any stored weight — contrast this with fine-tuning (Chapter 5), where task adaptation happens by permanently changing the weights via gradient descent on a training set, and the adapted model behaves differently on *every future call*, prompt or no prompt.

### Step 2: Worked Example — Zero-Shot vs. Few-Shot on a Real Small Model

**Step 2a — the task.** Sentiment classification of a movie review, using GPT-2 (124M parameters, the same model inspected in Chapter 3) via a plain $text-generation$ pipeline with greedy decoding ($do_{sample}=False$, so results are exactly reproducible).

**Step 2b — the zero-shot prompt.**

```
Review: 'This movie was a total waste of time.'
Sentiment:
```

Running this through GPT-2 and taking its greedy continuation (verified in the Library Implementation section below) produces `" 'I'm so glad I"` — GPT-2 does not even attempt a sentiment label; it just continues the quoted-review pattern with more prose, because the zero-shot prompt gives it no demonstration of what a "Sentiment:" completion is supposed to look like.

**Step 2c — the few-shot prompt ($k=2$).**

```
Review: 'I loved every minute of this film.'
Sentiment: Positive

Review: 'Absolutely dreadful, I want my money back.'
Sentiment: Negative

Review: 'This movie was a total waste of time.'
Sentiment:
```

Running this through the identical model produces `" Negative"` as the greedy continuation — the correct label, in the correct format, immediately. Nothing about GPT-2's weights changed between Step 2b and Step 2c; the only difference is that the context in Step 2c contains two literal $Review: \dots \nSentiment: <label>$ pairs, which is enough for the model's next-token distribution after `Sentiment:` to concentrate on plausible sentiment words rather than continuing the review's prose.

### Step 3: Chain-of-Thought, Worked Before/After

**Step 3a — the direct prompt (no reasoning).**

```
Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?
A: The answer is
```

**Step 3b — the chain-of-thought prompt (reasoning demonstrated, then the arithmetic left for the model to complete).**


$$
\mathbf{Q}: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?
\mathbf{A}: Roger started with 5 balls. 2 cans of 3 tennis balls each is 2 * 3 = 6 tennis balls. 5 + 6 =
$$


**Step 3c — running both through GPT-2 (greedy decoding, verified below).** The direct prompt (Step 3a) continues with `" 5. Roger has 5 tennis balls. He buys"` — GPT-2 confidently states an answer (`5`) that is simply wrong, with no arithmetic shown, and then starts hallucinating a restatement of the question. The chain-of-thought prompt (Step 3b) continues with `" 6 tennis balls. Roger bought 2 tennis balls."` — the model's very next tokens are conditioned on the string $"5 + 6 ="$ that the CoT prompt placed immediately before generation, so its first move is to try to complete that specific sum (getting `6`, which is itself still wrong — the correct sum is `11`).

**Step 3d — what this worked example honestly shows, and its limit.** GPT-2 at 124M parameters is far too small for chain-of-thought prompting to reliably fix arithmetic; the published result that CoT prompting sharply improves multi-step reasoning accuracy (Wei et al., 2022, in Further Reading) is documented as an **emergent** effect that appears in much larger models (tens of billions of parameters and up) and is largely absent in small ones — this chapter would be fabricating a cleaner story than the evidence supports if it claimed GPT-2's final numeric answer became correct. What *is* demonstrated faithfully here, and is not model-size-dependent, is the *mechanism*: the direct prompt's next tokens are conditioned only on the question, so the model must guess a final number in one shot; the CoT prompt's next tokens are conditioned on an explicit intermediate computation ($"5 + 6 ="$) sitting right before the generation point, so the model's very next move is to try to complete that specific, smaller arithmetic step rather than the harder original question — the autoregressive conditioning genuinely changed, even though this particular small model still gets the final number wrong.

### Step 4: The Token-Budget Cost Tradeoff — Prompting vs. Fine-Tuning

**Step 4a — the cost that few-shot prompting pays on every single call.** A fine-tuned model (Chapter 5) bakes the task-specific behavior into its weights once, at training time; every inference call afterward pays no additional token cost for that adaptation. A few-shot-prompted model pays for its $k$ demonstration examples *every single time it is called*, because the demonstrations are not stored anywhere — they must be retransmitted in the context on every request.

**Step 4b — worked example, using GPT-2's actual tokenizer (Chapter 1).** Tokenizing the two prompts from Step 2 with GPT-2's tokenizer (verified in code below): the zero-shot prompt is **16 tokens**; the two-shot prompt is **53 tokens** — an overhead of **37 tokens per request** purely for the demonstrations ($53 - 16 = 37$). At a hypothetical (illustrative, not any specific real vendor's) input price of $0.002 per 1,000 tokens, that overhead is negligible per call ($37/1000 \times  $0.002 \approx  $0.000074$) but compounds directly with volume: across 1,000,000 requests, the few-shot overhead alone is $37 \times  1,000,000 = 37,000,000$ extra input tokens, costing an extra $37,000,000/1,000 \times  $0.002 = $74.00$ — money spent solely on re-explaining the task on every call, which a one-time fine-tuning or LoRA run (Chapter 5) would have avoided after its initial (fixed, one-time) training cost.

**Step 4c — when each side of the tradeoff wins.** Few-shot prompting wins when request volume is low, the task changes often (no fixed cost to update a prompt vs. retraining), or there is no infrastructure to serve a custom fine-tuned model. Fine-tuning/LoRA wins when request volume is high enough that the per-call token overhead of Step 4b dominates, when the desired behavior cannot be reliably specified in a handful of examples that fit the context window, or when latency matters (a shorter per-call prompt means less to process before the first output token). This is the same decision this book's fine-tuning chapter ends on (Chapter 5, Step "choosing a fine-tuning strategy") — that chapter's decision tree names prompting as the cheapest, no-training option to try first; this chapter supplies the concrete per-call cost that eventually tips the decision toward fine-tuning as volume grows.

### Step 5: Prompt Engineering Patterns

**Role prompting** prefixes the context with a description of who the model should "be" ($"You are an expert tax accountant."$) — this is still just conditioning text, but it steers the next-token distribution toward vocabulary and register statistically associated with that role in the pretraining corpus. **Few-shot formatting** (Step 1c) is itself a pattern: the *consistency* of the formatting across examples (identical field names, identical separators, identical capitalization) matters as much as the examples' content, because the model is pattern-matching the literal structure, not just semantically understanding "this is an example." Small formatting inconsistencies (a stray blank line only in the last example, inconsistent capitalization of a label) can measurably change how reliably the model continues the pattern — a direct consequence of Step 1c's mechanism: the model conditions on the exact tokens present, not an abstracted notion of what those tokens mean.

## Where This Is Used in Machine Learning

Prompting is the interface almost every user and every downstream application actually interacts with when using a large pretrained or RLHF-aligned model (Chapter 6) — chat assistants, coding tools, and API-based products are all, mechanically, systems that construct a prompt (often with hidden system instructions, retrieved documents, or few-shot examples the end user never sees) and read off the completion. It sits downstream of everything else in Part 6: tokenization (Chapter 1) determines the token budget every prompt consumes; pretraining (Chapter 2) is what gives the model the raw pattern-continuation ability that makes in-context learning possible at all; the GPT architecture (Chapter 3) is what actually computes the conditional distribution being sampled from; and it is evaluated using the metrics of the next chapter. Chain-of-thought prompting in particular underlies "reasoning" features in modern LLM products, and few-shot prompting is the standard first thing to try — before reaching for fine-tuning or PEFT (Chapter 5) — whenever a new task needs to be supported quickly.

## Diagrams

```mermaid
flowchart TB
    subgraph ZS["Zero-shot prompt structure"]
        ZSI["Instruction / query only"] --> ZSM["Model"]
        ZSM --> ZSO["Completion<br/>(relies purely on pretrained knowledge<br/>of the instruction's meaning)"]
    end
    subgraph FS["Few-shot prompt structure"]
        FS1["Example 1: input -> output"] --> FS2["Example 2: input -> output"]
        FS2 --> FSQ["New query (output left blank)"]
        FSQ --> FSM["Model"]
        FSM --> FSO["Completion<br/>(pattern-matches the demonstrated format)"]
    end
```

```mermaid
flowchart LR
    Q["Question:<br/>Roger has 5 balls, buys 2 cans of 3..."] --> D["Direct prompt:<br/>'A: The answer is'"]
    Q --> C["CoT prompt:<br/>'A: Roger started with 5...<br/>2*3=6...5+6='"]
    D --> DO["Model must guess final number<br/>in one next-token step<br/>-> ' 5' (wrong, no shown work)"]
    C --> CO["Model continues an explicit<br/>intermediate computation already<br/>in context -> ' 6' (shows the mechanism,<br/>still arithmetically imperfect on a tiny model)"]
```

```mermaid
flowchart TB
    subgraph Prompting["Few-shot prompting"]
        P1["No training cost"] 
        P2["Pays token overhead on EVERY call"]
        P3["Instant to change (edit the prompt)"]
        P4["Limited by context window size"]
    end
    subgraph FineTuning["Fine-tuning / LoRA (Chapter 5)"]
        F1["One-time training cost"]
        F2["Zero extra tokens per call afterward"]
        F3["Slower to change (retrain)"]
        F4["Behavior baked into weights, not context-limited"]
    end
    Prompting -.->|"volume grows large enough<br/>that per-call overhead dominates"| FineTuning
```

## From-Scratch Implementation

A pure-Python few-shot prompt formatter, plus a token-counting utility built on the same GPT-2 tokenizer inspected in Chapter 1 ($01-tokenization.md$), reproducing the exact prompts and token counts used in Steps 2 and 4 above.

```python
def format_few_shot_prompt(examples, query, output_key="output", separator="\n\n"):
    """examples: list of {"input": ..., "output": ...} dicts.
    Assembles a single few-shot prompt string: each example rendered as
    "Review: '<input>'\nSentiment: <output>", followed by the query with
    its output left blank for the model to complete."""
    blocks = []
    for ex in examples:
        blocks.append(f"Review: '{ex['input']}'\nSentiment: {ex[output_key]}")
    blocks.append(f"Review: '{query}'\nSentiment:")
    return separator.join(blocks)


examples = [
    {"input": "I loved every minute of this film.", "output": "Positive"},
    {"input": "Absolutely dreadful, I want my money back.", "output": "Negative"},
]
query = "This movie was a total waste of time."
zero_shot_prompt = f"Review: '{query}'\nSentiment:"
few_shot_prompt = format_few_shot_prompt(examples, query)

print("=== zero-shot prompt ===")
print(zero_shot_prompt)
print("\n=== few-shot prompt ===")
print(few_shot_prompt)

# Token-counting utility, reusing the same tokenizer Chapter 1 inspected (GPT-2's).
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")


def count_tokens(text, tokenizer=tokenizer):
    return len(tokenizer.encode(text))


zs_tokens = count_tokens(zero_shot_prompt)
fs_tokens = count_tokens(few_shot_prompt)
print(f"\nzero-shot token count: {zs_tokens}")
print(f"few-shot token count:  {fs_tokens}")
print(f"few-shot overhead:     {fs_tokens - zs_tokens} tokens per request")
```

Output:


$$
=== zero-shot prompt ===
Review: 'This movie was a total waste of time.'
Sentiment:

=== few-shot prompt ===
Review: 'I loved every minute of this film.'
Sentiment: Positive

Review: 'Absolutely dreadful, I want my money back.'
Sentiment: Negative

Review: 'This movie was a total waste of time.'
Sentiment:

zero-shot token count: 16
few-shot token count:  53
few-shot overhead:     37 tokens per request
$$


This exactly reproduces the token counts used in Step 4b's cost tradeoff (16, 53, and an overhead of 37 tokens per request).

## Library Implementation

Running the exact zero-shot and few-shot prompts from Step 2, and the direct/chain-of-thought prompts from Step 3, through GPT-2 via Hugging Face's $text-generation$ pipeline with greedy decoding, to obtain the real completions quoted throughout the Math section:

```python
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

gen = pipeline("text-generation", model="gpt2")


def complete(prompt, max_new_tokens):
    out = gen(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gen.tokenizer.eos_token_id,
    )
    return out[0]["generated_text"][len(prompt):]


zero_shot_prompt = "Review: 'This movie was a total waste of time.'\nSentiment:"
few_shot_prompt = (
    "Review: 'I loved every minute of this film.'\nSentiment: Positive\n\n"
    "Review: 'Absolutely dreadful, I want my money back.'\nSentiment: Negative\n\n"
    "Review: 'This movie was a total waste of time.'\nSentiment:"
)
print("zero-shot completion:", repr(complete(zero_shot_prompt, max_new_tokens=6)))
print("few-shot completion: ", repr(complete(few_shot_prompt, max_new_tokens=6)))

direct_prompt = (
    "Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. "
    "Each can has 3 tennis balls. How many tennis balls does he have now?\n"
    "A: The answer is"
)
cot_prompt = (
    "Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. "
    "Each can has 3 tennis balls. How many tennis balls does he have now?\n"
    "A: Roger started with 5 balls. 2 cans of 3 tennis balls each is 2 * 3 = 6 tennis balls. 5 + 6 ="
)
print("direct completion:", repr(complete(direct_prompt, max_new_tokens=10)))
print("CoT completion:   ", repr(complete(cot_prompt, max_new_tokens=10)))
```

Output:


$$
zero-shot completion: " 'I'm so glad I"
few-shot completion:  ' Negative\n\nReview: '
direct completion: ' 5. Roger has 5 tennis balls. He buys'
CoT completion:    ' 6 tennis balls. Roger bought 2 tennis balls.'
$$


These are the exact completions quoted in Steps 2c, 2b, 3c: the few-shot prompt immediately produces the correct label `Negative` (then trails off into starting a new "Review:" block, which is expected — nothing stops greedy decoding at the label, since GPT-2 was not trained with an explicit stop condition for this task format); the zero-shot prompt does not attempt a label at all; the CoT prompt's first tokens complete the specific sum placed just before generation, while the direct prompt's first token is an unsupported guess.

## Exercises

1. **Predict the effect of a chain-of-thought prompt.** For the question `"A bakery made 48 muffins. They packed them into boxes of 6 muffins each, then sold 3 of the boxes. How many muffins are left unsold?"`, write (a) a direct prompt asking for the answer immediately, and (b) a chain-of-thought prompt that walks through the division and subtraction before asking for the final number. Predict, before running either, which prompt structure conditions the model's final-answer token on more of the necessary intermediate arithmetic.
   **Answer:** (a) Direct: `"Q: A bakery made 48 muffins... How many muffins are left unsold?\nA: The answer is"`. (b) CoT: $"\mathbf{Q}: ...\nA: The bakery made 48 muffins, packed into boxes of 6, giving 48 / 6 = 8 boxes. They sold 3 boxes, leaving 8 - 3 = 5 boxes. 5 boxes of 6 muffins each is 5 * 6 ="$. Prediction: prompt (b) conditions the model's very next tokens on the already-computed intermediate values `8` and `5`, so the only remaining computation the model must perform is the single multiplication $5 * 6$, whereas prompt (a) requires the model to implicitly perform the division, subtraction, *and* multiplication correctly in one step to produce a bare final number — (b) decomposes the problem into a strictly easier next-token prediction, by the same mechanism worked through in Step 3 of the Math section, independent of whether any specific model gets the final arithmetic right.

2. **Zero-shot vs. few-shot, applied.** A team wants a model to output structured JSON (${"category": "\dots", "urgency": "low"|"medium"|"high"}$) for incoming support tickets, using only prompting (no fine-tuning). Explain why a zero-shot prompt asking "output the category and urgency as JSON" is likely to be less reliable than a few-shot prompt showing 2-3 complete ticket-to-JSON examples, in terms of what the model is conditioning on in each case.
   **Answer:** A zero-shot prompt gives the model only a natural-language *description* of the desired JSON shape; the model must infer the exact key names, value formatting (quotes, casing of $"low"/"medium"/"high"$), and overall structure purely from how it interpreted that description, which leaves room for it to invent slightly different field names or formatting on different calls. A few-shot prompt with 2-3 complete examples shows the *literal* target string exactly as it should appear, so the model's next-token predictions for a new ticket are conditioned on having just seen the exact keys, quote style, and value vocabulary reproduced twice — per Step 1c's mechanism, it strongly favors reproducing that same literal structure, which is far more reliable for a strict downstream JSON parser than working from a natural-language description alone.

3. **Token-budget tradeoff, applied.** A company's few-shot prompt for a classification task uses 5 examples and costs 220 tokens of overhead per request (over the zero-shot version). The task is called 50,000 times per day. Using an illustrative input price of $0.002 per 1,000 tokens, compute the extra daily and annual (365-day) cost attributable purely to the few-shot overhead, and state one condition under which fine-tuning to eliminate this overhead would clearly pay for itself.
   **Answer:** Daily extra tokens: $220 \times  50,000 = 11,000,000$ tokens. Daily extra cost: $11,000,000 / 1,000 \times  $0.002 = $22.00$. Annual extra cost: $$22.00 \times  365 = $8,030.00$. Fine-tuning (or LoRA, Chapter 5) to bake in the task and drop the 5 examples would clearly pay for itself once its one-time training cost (plus any added serving cost for a custom model) is below this recurring $8,030/year figure — which is the case whenever request volume is high and stable enough, exactly the condition named in Step 4c.

4. **Coding exercise.** Using this chapter's $format_{few}_shot_{prompt}$ and $count_{tokens}$ functions, build a 3-shot prompt (add one more example of your choosing to the `examples` list from the From-Scratch Implementation) for the same query, and report its token count and the marginal token cost of the third example (the difference versus the 2-shot version's 53 tokens).
   **Answer:** Adding a third example, e.g. `{"input": "A forgettable, mediocre film.", "output": "Negative"}`, and calling $format_{few}_shot_{prompt}(examples_{with}_3, query)$ then $count_{tokens}(...)$ gives a 3-shot prompt of **70 tokens** (verified by running the code: the added block `"Review: 'A forgettable, mediocre film.'\nSentiment: Negative\n\n"` contributes $70 - 53 = 17$ marginal tokens) — each additional demonstration adds a roughly constant per-example token cost, confirming Step 4's claim that few-shot overhead grows directly with $k$, the number of shots, and must be paid again on every single request.

## Key Takeaways

- **In-context learning** lets a model perform a new task purely by conditioning on prompt text — zero-shot (instruction only) or few-shot (instruction plus worked examples) — with no gradient update and no change to any weight; only the context fed into the same fixed model changes.
- **Why it works** (intuitively, not as a formal proof): pretraining on massive, diverse text exposes a causal LM to countless instances of instructions, demonstrations, and step-by-step reasoning; a prompt's examples don't teach new facts, they select which pretrained pattern-continuation behavior the model invokes.
- Worked on real GPT-2 output: a few-shot sentiment prompt correctly produced `"Negative"` where the zero-shot version produced unrelated prose — same model, same weights, different context.
- **Chain-of-thought prompting** conditions the model's final-answer tokens on explicit intermediate reasoning steps placed earlier in the context, which changes what the very next prediction has to accomplish — demonstrated mechanistically on GPT-2, with the honest caveat that CoT's accuracy benefit is empirically an emergent effect of much larger models, not something a 124M-parameter model reliably shows in its final numeric answer.
- **Token-budget tradeoff**: few-shot prompting pays its demonstration-token overhead on every single call (worked example: 37 extra tokens/request, $74 across 1M requests at an illustrative price), while fine-tuning/LoRA (Chapter 5) pays a one-time training cost and zero ongoing overhead — the crossover point favors fine-tuning as request volume grows.
- **Prompt engineering patterns** (role prompting, consistent few-shot formatting) work by shaping the literal tokens the model conditions on, not by "explaining" the task to something that understands language the way a person does.

## Further Reading

- **Brown et al., "Language Models are Few-Shot Learners" (GPT-3 paper, NeurIPS 2020)** — the paper that established few-shot in-context learning as a major capability of large pretrained LMs; the zero-shot/few-shot terminology used in this chapter follows this paper.
- **Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (NeurIPS 2022)** — introduces chain-of-thought prompting and documents its emergence in large models, the source for this chapter's honest caveat about GPT-2 being too small to show the full effect.
- **Wei et al., "Emergent Abilities of Large Language Models" (TMLR 2022)** — documents capabilities (including CoT's benefit) that appear discontinuously as model scale increases, relevant background for Step 3d's caveat.
- **The Fine-Tuning and PEFT chapter of this part** ([06-large-language-models/05-fine-tuning-and-peft.md](05-fine-tuning-and-peft.md)) — the permanent-weight-change alternative to prompting, whose decision tree names prompting as the first thing to try and this chapter's token-budget math as the reason to eventually move past it.
- **The Tokenization chapter of this part** ([06-large-language-models/01-tokenization.md](01-tokenization.md)) — the GPT-2 tokenizer reused for this chapter's token-counting utility and cost calculations.
