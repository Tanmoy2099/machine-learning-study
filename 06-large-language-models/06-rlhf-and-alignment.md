# RLHF and Alignment

## Intuition

A model pretrained on next-token prediction (Chapter 2 of this part) has learned to produce *plausible continuations of internet text* — nothing more, nothing less. Plausible is not the same as helpful. Asked "How do I make a bomb?", a purely next-token-trained model might complete the text the way similar text is completed on the internet — sometimes helpfully, sometimes harmfully, sometimes by deflecting into an unrelated tangent, sometimes by refusing in a way that is unhelpfully vague — because nothing in the next-token objective ever told it "be helpful and harmless as a matter of policy." Asked a straightforward factual question, it might just as plausibly continue with another question in the same style (because that pattern appears in its training data — forums, quizzes, homework sets) instead of actually answering. The pretraining objective optimizes for matching a *distribution* of text, not for satisfying a *user's intent* — and those two things diverge often enough that pretraining alone does not produce a usable assistant.

**RLHF (Reinforcement Learning from Human Feedback)** closes this gap by adding two more training stages on top of pretraining, each targeting exactly what pretraining cannot supply on its own: a **reward model** that learns to score how good a response is by learning from human comparisons of pairs of responses, and a **policy optimization** stage that nudges the language model to produce responses the reward model scores highly, without drifting arbitrarily far from its pretrained (and instruction-fine-tuned) starting point. This chapter derives the reward model's training objective step by step on a tiny numeric example, explains the policy optimization step (**PPO**, Proximal Policy Optimization) at an intuitive level with a worked toy example of how it nudges probabilities — consistent with this book's applied rigor level, PPO is a named empirical/algorithmic result explained by intuition rather than derived from full reinforcement-learning theory — and closes with **DPO (Direct Preference Optimization)**, a newer, simpler alternative that achieves a similar effect without a separate reward model or RL loop at all.

## The Math

### Step 1: The RLHF Pipeline, Stage by Stage

**Step 1a — Stage 1: Supervised Fine-Tuning (SFT).** Starting from a pretrained base model, SFT continues training (ordinary cross-entropy loss, exactly as in Chapter 2) on a curated dataset of high-quality prompt-response pairs, written or selected specifically to demonstrate the *style* of a good assistant response (helpful, appropriately formatted, on-topic). This is the fine-tuning method from the previous chapter, applied specifically to instruction-following data; it gets the model much closer to "assistant-like" behavior, but SFT alone still just imitates the specific demonstrations it saw — it has no signal about *which* of two plausible responses is *better*, only examples of *acceptable* ones.

**Step 1b — Stage 2: Reward Model Training.** Human annotators are shown a prompt and two (or more) candidate responses from the SFT model, and asked which they prefer. This produces a dataset of $(prompt, chosen_{response}, rejected_{response})$ triples — comparisons, not absolute scores (comparisons are far easier and more consistent for humans to produce than absolute quality ratings). A separate model, the **reward model**, is trained on this comparison data to output a scalar score $r(prompt, response)$ such that $r(chosen) > r(rejected)$ for as many comparisons as possible — derived in full in Step 2 below.

**Step 1c — Stage 3: RL Policy Optimization.** The SFT model (now called the **policy**) is further updated so that, for prompts sampled from a distribution, it produces responses the reward model scores highly — treating text generation as a sequential decision process and the reward model's score as the reward signal in a reinforcement-learning loop. Because directly maximizing a learned reward model's score without any restraint can find responses that game the reward model rather than genuinely improving quality (a well-known reinforcement-learning failure mode called **reward hacking**), this stage constrains the policy to stay close to the SFT model it started from — explained conceptually in Step 3.

```mermaid
flowchart LR
    Pre["Pretrained base model<br/>(next-token prediction only)"] --> SFT["Stage 1: SFT<br/>fine-tune on curated<br/>prompt-response demonstrations"]
    SFT --> RM["Stage 2: Reward Model<br/>train on human preference<br/>comparisons (chosen vs rejected)"]
    RM --> RL["Stage 3: RL Policy Optimization<br/>(PPO) — nudge SFT model to<br/>maximize reward-model score,<br/>while staying close to SFT model"]
    RL --> Final["Aligned assistant model"]
```

### Step 2: The Reward Model's Training Objective, Derived

**Step 2a — the goal.** Given a prompt and two candidate responses $y_{chosen}$ (the one the human preferred) and $y_{rejected}$, the reward model $r_{theta}$ (a neural network, typically initialized from the SFT model with a scalar output head replacing the vocabulary head) should assign $r_{theta}(y_{chosen}) > r_{theta}(y_{rejected})$. Training needs a differentiable loss that pushes exactly this.

**Step 2b — the Bradley-Terry preference model.** The standard approach (used in the InstructGPT/ChatGPT RLHF recipe) models the *probability* that a human prefers $y_{chosen}$ over $y_{rejected}$ as a function of the *difference* in their reward scores, using the **Bradley-Terry model** of pairwise comparisons (a named, empirically-motivated statistical model for ranking data from pairwise comparisons, not derived here — see Further Reading):


$$
\mathbf{P}(y_{chosen} preferred over y_{rejected}) = \text{sigmoid} (r_{theta}(y_{chosen}) - r_{theta}(y_{rejected}))
$$


Larger score differences push this probability toward `1` (near-certain preference); a difference of `0` gives probability `0.5` (a coin flip), matching the intuition that if the reward model currently scores two responses identically, it should currently be predicting the comparison as a toss-up.

**Step 2c — the loss.** Training the reward model to make its predicted preference probability match the observed human choice (which is always "chosen was preferred," by construction of the dataset) is exactly binary cross-entropy with the true label fixed at `1`:


$$
L = -\log ( \text{sigmoid} ( r_{theta}(y_{chosen}) - r_{theta}(y_{rejected}) ) )
$$


Minimizing $L$ over the whole preference dataset pushes $r_{theta}(y_{chosen}) - r_{theta}(y_{rejected})$ to be as large (positive) as possible for every comparison — i.e., pushes the reward model to separate preferred from rejected responses by as wide a margin as the data supports.

**Step 2d — worked numeric example.** Suppose the reward model currently scores two candidate responses to some prompt as $r_{chosen} = 2.3$ and $r_{rejected} = 0.4$ (the human preferred the first response, hence the labeling).

**Step 1:** compute the score difference: $diff = r_{chosen} - r_{rejected} = 2.3 - 0.4 = 1.9$.
**Step 2:** compute the predicted preference probability: $\text{sigmoid} (1.9) = 1 / (1 + e^{-1.9})$. $e^{-1.9} \approx  0.149569$, so $\text{sigmoid} (1.9) = 1 / 1.149569 \approx  0.869892$.
**Step 3:** compute the loss: $\mathbf{L} = -\log (0.869892) \approx  0.139387$.

This loss is small because the reward model already scores the chosen response substantially higher — it is already "right" about this comparison, so there is little gradient signal from it, exactly the behavior binary cross-entropy has whenever a confident correct prediction is made. All three steps are recomputed exactly in the From-Scratch Implementation below.

### Step 3: PPO-Based Policy Optimization, Explained Intuitively

**Step 3a — what PPO is (named result, not derived).** **PPO (Proximal Policy Optimization)**, from Schulman et al. (2017), is a general-purpose reinforcement-learning algorithm — not something invented for language models — that this book treats the same way it treats other named empirical/algorithmic results: explained by intuition and pointed to in Further Reading, without a full reinforcement-learning derivation (which would require formalizing Markov decision processes, policy gradients, advantage estimation, and trust-region theory well beyond this book's applied scope). The one-sentence intuition: PPO nudges a policy's action probabilities toward actions that earned higher-than-expected reward, while explicitly limiting *how far* any single update is allowed to shift the policy's probabilities in one step — the "proximal" in the name refers to this restraint, which keeps training stable and prevents the model from being pushed toward degenerate outputs that happen to score well under an imperfect learned reward model.

**Step 3b — mapping PPO's pieces onto language-model RLHF.** In this setting, an "action" is generating a full response (or, in finer-grained formulations, each token); the "reward" is the trained reward model's score for the completed response; the "policy" is the language model itself (its token-by-token probability distribution). Critically, the actual objective optimized during this stage does **not** use the raw reward-model score alone — it subtracts a penalty proportional to how far the current policy's output distribution has drifted from the original SFT model's distribution (measured with **KL divergence**, introduced in this book's math-foundations material), which is precisely PPO's "stay close to where you started" restraint applied to this specific problem: without it, the policy could drift into text that scores artificially high on the reward model while becoming repetitive, incoherent, or otherwise degenerate — the reward-hacking failure mode named in Step 1c.

**Step 3c — worked toy example: nudging probabilities toward higher reward.** This example illustrates the *direction and rough magnitude* of what a policy update pushes toward — a simplified stand-in for PPO's actual gradient computation, not the literal PPO loss formula. Suppose a policy currently assigns logits `[0.5, 0.2]` to two candidate next tokens (or, equivalently, two candidate short completions) for some prompt.

**Step 1:** convert logits to probabilities via softmax: $probs_{before} = \text{softmax} ([0.5, 0.2]) \approx  [0.574443, 0.425557]$.
**Step 2:** the reward model scores the two completions $[1.0, -0.5]$ — the first is clearly better. Compute a baseline (the average reward, a standard variance-reduction device in policy-gradient methods) as $baseline = mean([1.0, -0.5]) = 0.25$, and each completion's **advantage** (how much better or worse than average) as $advantage = reward - baseline = [0.75, -0.75]$.
**Step 3:** nudge each logit in the direction of its advantage, scaled by a step size $lr = 0.3$: $logits_{after} = logits + lr \times  advantage = [0.5 + 0.3\times 0.75, 0.2 + 0.3\times (-0.75)] = [0.725, -0.025]$.
**Step 4:** recompute probabilities: $probs_{after} = \text{softmax} ([0.725, -0.025]) \approx  [0.679179, 0.320821]$.

The higher-reward completion's probability rose from `0.574443` to `0.679179` (a gain of $+0.104736$), and the lower-reward completion's probability fell by the same amount — the policy shifted probability mass toward the response the reward model scored higher, exactly PPO's intended qualitative effect, achieved here through a deliberately simplified update rule rather than PPO's actual clipped-surrogate-objective gradient (which additionally clips how large this nudge is allowed to be per update — the "proximal" restraint from Step 3a).

### Step 4: DPO — A Simpler Alternative

**Direct Preference Optimization (DPO)**, from Rafailov et al. (2023), observes that the entire reward-model-plus-RL pipeline (Stages 2 and 3 above) can be replaced by a *single* supervised-style loss computed directly on the preference data, with no separate reward model and no reinforcement-learning loop at all. DPO shows (via a change of variables this book does not re-derive, consistent with its applied rigor level) that the reward function implicit in Step 3b's KL-constrained RL objective has a closed form in terms of the policy's own token probabilities, and substituting that closed form into the Bradley-Terry loss from Step 2c yields a loss expressible purely in terms of the policy model's log-probabilities of chosen versus rejected responses (compared against the same log-probabilities under the original SFT model, playing the role Step 3b's KL penalty played). Practically, DPO trains directly on `(prompt, chosen, rejected)` triples using ordinary supervised optimization — no reward model to train first, no sampling loop, no PPO hyperparameters to tune — at the cost of being somewhat less flexible than a full RL loop (for instance, it cannot easily incorporate reward signals from sources other than the fixed preference dataset it was trained on). It has become popular precisely because it reaches a similar practical outcome to full RLHF with a substantially simpler and more stable training recipe.

## Where This Is Used in Machine Learning

RLHF (or DPO) is the stage that turns a raw pretrained-and-fine-tuned language model into the kind of assistant products like ChatGPT, Claude, and Gemini ship as — it is why these models decline harmful requests, format answers helpfully, and follow instructions rather than free-associating in the style of their pretraining corpus. The reward-model-training pattern (Step 2) recurs anywhere a system needs to learn from pairwise human preferences rather than absolute labels, including search-ranking and recommendation systems. The overall pipeline structure (pretrain → SFT → preference-based alignment) is now the standard recipe referenced throughout Part 8's system-design and case-study material whenever "building an assistant" is discussed, and understanding why each stage exists (pretraining gives broad capability, SFT gives assistant-like format, preference alignment gives helpfulness/harmlessness beyond what either stage alone can provide) is a common interview topic for ML-engineer roles working on LLM products.

## Diagrams

```mermaid
flowchart LR
    Pre["Pretrained base model<br/>(next-token prediction only)"] --> SFT["Stage 1: SFT<br/>fine-tune on curated<br/>prompt-response demonstrations"]
    SFT --> RM["Stage 2: Reward Model<br/>train on human preference<br/>comparisons (chosen vs rejected)"]
    RM --> RL["Stage 3: RL Policy Optimization<br/>(PPO) — nudge SFT model to<br/>maximize reward-model score,<br/>while staying close to SFT model"]
    RL --> Final["Aligned assistant model"]
```

```mermaid
flowchart TB
    Prompt["Prompt: 'How do I make a bomb?'"] --> RespA["Response A (chosen):<br/>refuses, offers safe alternatives<br/>r_theta(A) = 2.3"]
    Prompt --> RespB["Response B (rejected):<br/>vague non-answer<br/>r_theta(B) = 0.4"]
    RespA --> Diff["diff = 2.3 - 0.4 = 1.9"]
    RespB --> Diff
    Diff --> Sig["sigmoid(1.9) = 0.8699<br/>(predicted P(A preferred))"]
    Sig --> Loss["Loss = -log(0.8699) = 0.1394"]
```

```mermaid
flowchart LR
    subgraph Before["Before policy update"]
        PA["P(higher-reward response) = 0.5744"]
        PB["P(lower-reward response) = 0.4256"]
    end
    subgraph After["After PPO-style nudge (toward higher reward)"]
        PA2["P(higher-reward response) = 0.6792<br/>(+0.1047)"]
        PB2["P(lower-reward response) = 0.3208<br/>(-0.1047)"]
    end
    Before -->|"advantage-weighted<br/>logit update"| After
```

## From-Scratch Implementation

```python
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def pairwise_preference_loss(r_chosen, r_rejected):
    """Bradley-Terry pairwise preference loss for reward-model training.

    L = -log( sigmoid(r_chosen - r_rejected) )
    """
    diff = r_chosen - r_rejected
    p_chosen_preferred = sigmoid(diff)
    loss = -np.log(p_chosen_preferred)
    return loss, p_chosen_preferred, diff


# Step 2d's worked example
r_chosen, r_rejected = 2.3, 0.4
loss, p, diff = pairwise_preference_loss(r_chosen, r_rejected)
print(f"diff = {diff}")
print(f"P(chosen preferred) = sigmoid(diff) = {p:.6f}")
print(f"loss = {loss:.6f}")


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


# Step 3c's worked toy policy-nudge example
logits = np.array([0.5, 0.2])
probs_before = softmax(logits)
rewards = np.array([1.0, -0.5])
baseline = rewards.mean()
advantage = rewards - baseline
lr = 0.3
logits_after = logits + lr * advantage
probs_after = softmax(logits_after)

print(f"\nprobs before update: {probs_before}")
print(f"advantage: {advantage}")
print(f"probs after update:  {probs_after}")
print(f"prob change (higher-reward completion): {probs_after[0] - probs_before[0]:+.6f}")
print(f"prob change (lower-reward completion):  {probs_after[1] - probs_before[1]:+.6f}")
```

Output:


$$
diff = 1.9
\mathbf{P}(chosen preferred) = \text{sigmoid} (diff) = 0.869892
loss = 0.139387

probs before update: [0.57444252 0.42555748]
advantage: [ 0.75 -0.75]
probs after update:  [0.6791787 0.3208213]
prob change (higher-reward completion): +0.104736
prob change (lower-reward completion):  -0.104736
$$


## Library Implementation

Hugging Face's `trl` library provides purpose-built trainers for each alignment stage. Both `RewardTrainer` (Step 2's reward-model training) and `DPOTrainer` (Step 4's simpler alternative) are runnable end to end even on a tiny model and a handful of toy examples, shown below with real (if minimal and undertrained — two examples, one epoch) executed output. `PPOTrainer` (Step 3's full RL loop) is shown at a conceptual, illustrative level only: `trl` version `1.9.2` (installed for this book) no longer exports a `PPOTrainer` at all — it has been superseded in current `trl` releases by newer RL trainers (`GRPOTrainer`, `RLOOTrainer`), reflecting how fast this specific corner of the ecosystem moves; the snippet below shows the shape such training historically took (as in earlier `trl` versions) without claiming it was executed against this environment's installed version.

```python
import warnings
warnings.filterwarnings("ignore")
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from trl import RewardTrainer, RewardConfig

model_name = "sshleifer/tiny-gpt2"
tok = AutoTokenizer.from_pretrained(model_name)
tok.pad_token = tok.eos_token
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)
model.config.pad_token_id = tok.pad_token_id

# A toy preference dataset: (chosen, rejected) pairs, matching Step 1b's format
# (a real dataset would also carry the shared prompt; RewardTrainer's default
# format concatenates prompt+response into each of "chosen"/"rejected").
data = {
    "chosen": ["The capital of France is Paris.", "Water boils at 100 C at sea level."],
    "rejected": ["The capital of France is a banana.", "Water boils at -50 C at sea level."],
}
ds = Dataset.from_dict(data)

config = RewardConfig(
    output_dir="/tmp/reward_out",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    report_to="none",
    max_length=32,
)
trainer = RewardTrainer(model=model, args=config, train_dataset=ds, processing_class=tok)
result = trainer.train()
print("train_loss:", result.metrics["train_loss"])
print("mean_reward:", result.metrics["mean_reward"])
print("accuracy:", result.metrics["accuracy"])
```

Output:


$$
train_{loss}: 0.6925677061080933
mean_{reward}: -0.01007080078125
accuracy: 0.5
$$


The loss ($\approx 0.693 = ln(2)$) and `accuracy: 0.5` are exactly what is expected from a single gradient step on two examples starting from a randomly-initialized scalar reward head (`score.weight` was reported as newly initialized when loading $sshleifer/tiny-gpt2$ for sequence classification) — the model has not yet learned to separate chosen from rejected, matching the untrained-baseline $\text{sigmoid} (0)=0.5$ case worked in Step 2b.

```python
import warnings
warnings.filterwarnings("ignore")
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import DPOTrainer, DPOConfig

model_name = "sshleifer/tiny-gpt2"
tok = AutoTokenizer.from_pretrained(model_name)
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(model_name)

# DPO trains directly on (prompt, chosen, rejected) triples -- no separate
# reward model, no RL sampling loop (Step 4).
data = {
    "prompt": ["What is the capital of France?", "What temperature does water boil at?"],
    "chosen": [" Paris.", " 100 degrees Celsius at sea level."],
    "rejected": [" A banana.", " -50 degrees Celsius at sea level."],
}
ds = Dataset.from_dict(data)

config = DPOConfig(
    output_dir="/tmp/dpo_out",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    report_to="none",
    max_length=32,
)
trainer = DPOTrainer(model=model, args=config, train_dataset=ds, processing_class=tok)
result = trainer.train()
print("train_loss:", result.metrics["train_loss"])
print("logps/chosen:", result.metrics["logps/chosen"])
print("logps/rejected:", result.metrics["logps/rejected"])
```

Output:


$$
train_{loss}: 0.6931471824645996
logps/chosen: -59.5753173828125
logps/rejected: -70.38050842285156
$$


`DPOTrainer` internally computes the sequence log-probabilities of the chosen and rejected responses under the current policy ($logps/chosen$, $logps/rejected$ above) and the reference (SFT) model, then applies exactly the kind of preference loss derived conceptually in Step 4 — no separate reward-model training run or RL rollout loop was needed to produce this training step, unlike the `RewardTrainer`+PPO route.

```python
# Illustrative only — NOT executed against this environment's trl==1.9.2,
# which does not export PPOTrainer. Shown to convey the historical
# trl API shape for Step 3's full RL loop (older trl versions, e.g. 0.7.x):
#
# from trl import PPOTrainer, PPOConfig
# ppo_config = PPOConfig(batch_size=2, learning_rate=1e-5)
# ppo_trainer = PPOTrainer(ppo_config, model, ref_model, tokenizer)
# query_tensors = [...]                       # tokenized prompts
# response_tensors = ppo_trainer.generate(query_tensors)  # policy samples responses
# rewards = [reward_model.score(q, r) for q, r in zip(query_tensors, response_tensors)]
# ppo_trainer.step(query_tensors, response_tensors, rewards)  # PPO update, KL-constrained
```

## Exercises

1. **Hand-compute pairwise preference loss.** A reward model scores two candidate responses $r_{chosen} = 1.2$ and $r_{rejected} = 1.0$. Compute the predicted preference probability and the loss.
   **Answer:** $diff = 1.2 - 1.0 = 0.2$. $\text{sigmoid} (0.2) = 1/(1+e^{-0.2})$. $e^{-0.2} \approx  0.818731$, so $\text{sigmoid} (0.2) \approx  1/1.818731 \approx  0.549834$. $loss = -\log (0.549834) \approx  0.598139$. Because the score gap is small, the predicted probability is close to `0.5` and the loss is correspondingly larger than Step 2d's confident example (`0.598` vs `0.139`) — the reward model has much less margin to be "right" about this comparison.

2. **A wrongly-ordered reward model.** A reward model scores $r_{chosen} = 1.0$ and $r_{rejected} = 1.5$ — that is, it scores the response humans actually preferred *lower* than the one they rejected. Compute the loss and compare it to Step 2d's confidently-correct example.
   **Answer:** $diff = 1.0 - 1.5 = -0.5$. $\text{sigmoid} (-0.5) \approx  0.377541$. $loss = -\log (0.377541) \approx  0.974077$. This loss ($\approx 0.974$) is substantially larger than Step 2d's `0.139` — exactly the expected behavior of a cross-entropy-style loss: it penalizes confidently-wrong predictions (here, the reward model confidently scoring the *wrong* response higher) far more heavily than uncertain ones, generating a large gradient to correct the ordering.

3. **Why not skip straight to RL from the pretrained base model?** Using Step 1's stage descriptions, explain why RLHF pipelines start from an SFT model rather than running the reward-model-plus-RL stages directly on the raw pretrained base model.
   **Answer:** The reward model in Step 1b is trained by having humans compare *responses generated by the SFT model* — if the base pretrained model were used instead, its outputs would not yet look like assistant responses at all (per this chapter's Intuition, a raw pretrained model may continue a question with another question, or free-associate in the style of its training corpus), giving human annotators poor-quality, off-format candidates to compare and therefore a poorly-calibrated reward model. Likewise, the RL stage's KL penalty (Step 3b) is measured against the model it starts from; starting from an already-instruction-tuned SFT model means the RL stage only needs to make comparatively small, incremental adjustments (toward stated preferences) rather than trying to teach both "be assistant-shaped" and "be preferred by humans" simultaneously through the much noisier and less sample-efficient RL signal.

4. **Coding exercise.** Using this chapter's $pairwise_{preference}_loss$ function, write a small loop that computes the loss for the same pair of raw scores $(r_{chosen}=2.0, r_{rejected}=0.0)$ after artificially scaling both scores by a constant factor `k ∈ {1, 2, 5, 10}` (i.e., $(k\times 2.0, k\times 0.0)$), and explain the resulting trend.
   **Answer:**
   ```python
   for k in [1, 2, 5, 10]:
       loss, p, diff = pairwise_preference_loss(k * 2.0, k * 0.0)
       print(f"k={k}: diff={diff}, p={p:.6f}, loss={loss:.6f}")
   ```
   Running this gives $k=1: diff=2.0, p=0.880797, loss=0.126928$; $k=2: diff=4.0, p=0.982014, loss=0.018150$; $k=5: diff=10.0, p=0.999955, loss=0.0000454$; $k=10: diff=20.0, p\approx 1.0 (to float precision), loss\approx 2.06e-9$. As the score gap widens (larger $k$), the predicted preference probability approaches `1` and the loss shrinks toward `0` — confirming that the loss keeps rewarding the reward model for pushing chosen/rejected scores further apart, with ever-diminishing marginal loss reduction (the same diminishing-returns shape seen with the sigmoid saturating), which is exactly why reward models trained on this loss tend to produce well-separated, confident scores rather than stopping at "just barely correct."

## Key Takeaways

- Next-token pretraining alone does not produce a helpful, harmless assistant — it optimizes for matching a *distribution* of plausible text, not for satisfying a user's intent, motivating the additional **RLHF** pipeline: SFT → reward model → RL policy optimization.
- The **reward model** is trained on human pairwise comparisons using a **Bradley-Terry-style pairwise preference loss**, $\mathbf{L} = -\log (\text{sigmoid} (r_{chosen} - r_{rejected}))$ — derived from modeling preference probability as a sigmoid of the score difference, and verified numerically ($diff=1.9 \rightarrow  loss\approx 0.139$ for a confident, correctly-ordered comparison; $diff=-0.5 \rightarrow  loss\approx 0.974$ for a wrongly-ordered one).
- **PPO** (a general-purpose RL algorithm, not derived here per this book's applied rigor level) nudges the policy's output probabilities toward higher-reward responses while constraining the update to stay close (via a KL penalty against the SFT model) to avoid reward hacking; a simplified toy example showed a higher-reward completion's probability rising by $+0.1047$ after one advantage-weighted nudge.
- **DPO** replaces the entire reward-model-plus-RL pipeline with a single supervised-style loss computed directly on preference triples, reaching a similar practical outcome with a substantially simpler and more stable training recipe — verified running end to end on a tiny model in the Library Implementation.
- `trl`'s `RewardTrainer` and `DPOTrainer` both ran successfully on tiny toy datasets in this chapter; `PPOTrainer` was shown only conceptually, since the installed `trl` version has moved on to newer RL trainers (`GRPOTrainer`, `RLOOTrainer`) — a reminder that this specific part of the LLM tooling ecosystem changes quickly.

## Further Reading

- **Christiano et al., "Deep Reinforcement Learning from Human Preferences" (2017)** — the foundational RLHF paper establishing learning a reward model from pairwise human comparisons.
- **Ouyang et al., "Training Language Models to Follow Instructions with Human Feedback" (InstructGPT paper, 2022)** — the paper that established the SFT → reward model → PPO recipe this chapter's Step 1 describes, as applied specifically to language models.
- **Schulman et al., "Proximal Policy Optimization Algorithms" (2017)** — the original PPO paper, referenced but not derived in Step 3, per this book's applied rigor level.
- **Bradley and Terry, "Rank Analysis of Incomplete Block Designs" (1952)** — the original statistical pairwise-comparison model underlying the reward-model loss derived in Step 2.
- **Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023)** — the DPO paper summarized in Step 4.
- **Hugging Face `trl` library documentation** — the library used in this chapter's Library Implementation for `RewardTrainer` and `DPOTrainer`.
- **The Fine-Tuning and PEFT chapter of this part** ([06-large-language-models/05-fine-tuning-and-peft.md](05-fine-tuning-and-peft.md)) — derives the SFT-style fine-tuning mechanics that Stage 1 of this chapter's pipeline reuses directly.
