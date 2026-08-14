# ML System Design Fundamentals

## Intuition

Every ML system design interview starts with the same trap: a one-sentence prompt — "design a system that recommends videos," "design a fraud detection system," "design a spam filter" — that sounds like it names a model, but is actually a request to design an entire pipeline: what data exists, what problem is really being solved, which model fits the constraints, how the model's success is measured, and how it survives contact with production traffic. Candidates who jump straight to "I'd use a neural network" have skipped every decision that determines whether that neural network is even the right idea.

This chapter builds the template this book's system-design chapters use from here on. It has five steps, always in this order, and every later worked system-design example in Part 8 — recommendation systems, ranking systems, and the case studies in the final chapter — explicitly walks through these same five named steps rather than inventing a new structure each time:

1. **Clarify requirements** — turn an ambiguous prompt into a concrete problem statement: who are the users, what decision does the system make, what does success look like from the business's point of view, and what constraints (latency, scale, fairness, cost) bound the solution space.
2. **Data and features** — what raw data exists or must be collected, what the label is and how it is obtained, and what features can be engineered from the data (linking to [Part 7](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md)'s feature-pipeline machinery).
3. **Model choice** — which model family fits the data volume, latency budget, and interpretability needs, with a justification, not just a name (drawing on [Part 3](../03-classical-ml/01-linear-regression.md) through [Part 6](../06-large-language-models/01-tokenization.md)).
4. **Evaluation metrics** — offline metrics that correlate with the business goal from Step 1, plus how they will be validated online (linking to [Part 2](../02-ml-foundations/04-evaluating-models.md)'s metric machinery).
5. **Serving and monitoring** — how predictions reach users under the latency budget from Step 1, and how the team finds out when the model silently degrades (linking to [Part 7](../07-practical-ml-engineering/03-deployment-basics.md)).

Call this the **five-step ML system design template**, or just **the template** for short within this book. The order matters as much as the content: requirements bound every later choice, so skipping straight to model choice (Step 3) without Step 1 and Step 2 is the single most common interview failure mode, discussed at the end of this chapter.

## The Math

This chapter is process, not formula — there is no equation to derive. "The Math" here means working the template itself, step by step, on two examples: first a short exercise in turning one ambiguous prompt into clarifying questions, then a full walk through all five steps on a concrete system (spam detection).

### Scoping an Ambiguous Prompt: "Design a system that recommends videos"

**Step 1 (of scoping, not yet the five-step template): identify what is actually unknown.** The prompt hides at least five decisions that change the entire design. Reading it as a checklist of things that must be asked before any technical discussion begins:

- **What platform and context?** A video app's homepage feed, "up next" after a video ends, and a search results page are three different recommendation problems with different signals available (long-term taste vs. immediate continuation vs. explicit query intent).
- **What is the business objective?** Watch time, click-through rate, and long-term retention are all plausible "success" definitions and can conflict — optimizing purely for clicks tends to reward clickbait thumbnails that hurt long-term retention.
- **What data exists already?** Is this a cold-start product with no interaction history, or an established platform with years of watch logs? This changes whether collaborative filtering ([Chapter 2](02-recommendation-systems.md)) is even viable on day one.
- **What is the latency budget?** A homepage feed refreshed once when the app opens can afford a heavier ranking pass than an "up next" recommendation that must appear the instant a video ends.
- **What is the scale?** Ten thousand videos and ten million users is a different retrieval problem than ten billion videos and ten thousand users — this determines whether an approximate nearest-neighbor retrieval stage ([Chapter 3](03-ranking-and-search-systems.md)) is required at all.

**Step 2: convert each unknown into a specific clarifying question**, phrased so a reasonable interviewer can give a one-sentence answer that meaningfully narrows the design space:

1. "Is this for the main homepage feed, or a specific surface like 'up next' or search?"
2. "What's the primary business metric — total watch time, session count, or something else?"
3. "Roughly how many users and videos are we talking about, and is this a new product or an established one with historical interaction data?"
4. "What's the latency budget for generating a batch of recommendations?"
5. "Are there content-policy or diversity constraints — for example, must the feed avoid over-recommending from a single creator or category?"

**Step 3: proceed only after answers are assumed.** For the rest of this chapter's worked example, a *different* concrete prompt is walked all the way through so the template is demonstrated in full rather than only in the questioning phase — but the same discipline (ask, then design) applies to any prompt, video recommendation included.

### Worked Example: A Spam-Detection System, Walked Through the Five-Step Template

The prompt: **"Design a system that detects spam messages in a messaging app."**

**Step 1: Clarify requirements.**

- *Users and decision:* every incoming message is classified as spam or not-spam before the recipient sees it; spam messages are either blocked outright or routed to a separate folder.
- *Business goal:* protect users from unwanted or harmful content without blocking legitimate messages — an explicit **precision/recall tradeoff** ([Part 2](../02-ml-foundations/04-evaluating-models.md)): blocking a real message (a false positive) directly harms a real user's experience, while missing spam (a false negative) is bad but usually more tolerable in small quantities.
- *Constraints:* classification must happen inline, before delivery, so the latency budget is tight — assume under 100ms per message; volume is large (assume millions of messages per day); the system must be updatable quickly as spammers adapt their wording (an adversarial, non-stationary label distribution, unlike a static image classification problem).
- *Explicit non-goals:* this system does not need to explain *why* a message was flagged to the end user (though an internal audit trail is useful), and it does not need to handle images or attachments in this scope — text only.

**Step 2: Data and features.**

- *Labels:* historical messages labeled spam/not-spam, typically from a combination of user reports ("mark as spam"), moderator review, and known spam patterns purchased or shared across the industry. Labels are noisy — a user might mis-report an annoying-but-legitimate message as spam — which matters for Step 4's metric choice.
- *Features* (linking back to [Part 7](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md)'s feature-engineering toolkit and [Part 6](../06-large-language-models/01-tokenization.md)'s text representations): the message text itself (bag-of-words or TF-IDF for a lightweight model, or an embedding from a pretrained encoder for a heavier one), simple rule-derived signals (fraction of words that are known spam keywords, presence of URLs, all-caps ratio), and sender-level features (account age, prior spam reports against this sender, message-sending rate in the last hour — a streaming feature, per [Chapter 4](04-feature-stores-and-data-at-scale.md)'s batch/online distinction).
- *A concrete training/serving-skew risk specific to this system:* if "sender's message rate in the last hour" is computed one way in an offline batch job for training data and a different way (different window boundary, different time zone) in the online serving path, the model will see a subtly different distribution of that feature at inference time than it was trained on — the exact failure mode [Chapter 4](04-feature-stores-and-data-at-scale.md) covers in depth.

**Step 3: Model choice.**

- A **linear model over TF-IDF features (logistic regression)** is often the right starting point, not a weakness of imagination: it is fast enough for a sub-100ms budget, trivially retrainable as spammers adapt, and interpretable enough that a specific flagged term can be inspected ([Part 3](../03-classical-ml/02-logistic-regression.md)).
- A **gradient-boosted tree** ([Part 3](../03-classical-ml/05-ensemble-methods.md)) over the same features plus the sender-level tabular signals typically improves on plain logistic regression when there are meaningful non-linear interactions (e.g., "new account" interacting with "high send rate" is much worse than either alone) while remaining fast to serve.
- A **fine-tuned or pretrained text encoder** ([Part 6](../06-large-language-models/05-fine-tuning-and-peft.md)) can outperform both on subtle, low-keyword-density spam (a scam framed as a normal-sounding message), at the cost of higher latency and infrastructure complexity — often deployed as a second-stage filter that only runs on messages the fast first-stage model finds ambiguous, an interview-worthy answer to the latency constraint from Step 1.
- **The justification matters more than the name.** An interviewer is listening for "logistic regression because it's fast, retrainable, and inspectable, and the latency budget is tight" — not just "logistic regression."

**Step 4: Evaluation metrics.**

- *Offline:* precision and recall on a held-out labeled set, and precision-recall curves rather than a single accuracy number, because spam is a heavily imbalanced class (most messages are not spam) where accuracy is misleading ([Part 2](../02-ml-foundations/04-evaluating-models.md)). The operating threshold is chosen to hit a target precision (e.g., "at most 1 in 1000 blocked messages is actually legitimate") given the false-positive cost identified in Step 1.
- *Online:* an A/B test measuring the actual rate of user-reported false positives (legitimate messages blocked) and the residual spam-reach rate (spam that got through), since offline labels are themselves noisy proxies for what users actually experience.
- *A common pitfall named explicitly:* choosing "maximize accuracy" as the metric before doing Step 1's precision/recall tradeoff discussion. On an imbalanced dataset where 99% of messages are legitimate, a model that predicts "not spam" for everything scores 99% accuracy and is useless — a classic interview red flag that signals the candidate defined a metric before understanding the cost of each error type.

**Step 5: Serving and monitoring.**

- *Serving:* the model sits inline in the message-delivery path; given the tight latency budget, it likely runs as a lightweight service co-located with the messaging backend, with the model artifact (fitted TF-IDF vectorizer plus classifier weights) versioned and loaded at service startup rather than recomputed per request ([Part 7](../07-practical-ml-engineering/03-deployment-basics.md)).
- *Monitoring:* track the model's output distribution (fraction of messages flagged spam) over time — a sudden spike suggests either a new spam campaign (good catch) or a feature pipeline bug (bad); track feature drift on the input distribution ([Part 7](../07-practical-ml-engineering/02-experiment-tracking-and-debugging.md)); and maintain a retraining cadence, since spam content is adversarial and non-stationary — a model frozen for six months will degrade as spammers adapt their wording specifically to evade it.

### Common Pitfalls

**Jumping to a model before defining metrics.** A candidate who says "I'd use a transformer" thirty seconds into the interview, before establishing what business metric that transformer is supposed to improve or what the latency budget allows, has answered a question nobody asked. Interviewers are typically evaluating the *reasoning chain* (requirements → data → model → metric → serving) far more than the specific model named.

**Ignoring latency constraints.** A large, high-accuracy model that cannot fit inside the serving budget from Step 1 is not a valid answer, no matter how good its offline metric is — this is why Step 1's constraints must be established before Step 3's model choice, not treated as an afterthought once a "best" model has already been picked.

**Treating "the model" as the whole system.** In a real system, the model is one component; data pipelines, feature computation, serving infrastructure, and monitoring are the majority of the engineering effort and the majority of what breaks in production. The five-step template deliberately spends three of its five steps (data/features, evaluation, serving/monitoring) on everything around the model.

## Where This Is Used in Machine Learning

**The five-step template is the backbone of the ML system design interview**, used at every company that hires ML engineers at a senior level, precisely because it mirrors the actual job: most of an ML engineer's time is spent on Steps 1, 2, and 5 (understanding the problem, building the data pipeline, and keeping the system healthy in production), not on Step 3's model-fitting code, which is often a few lines given a mature library.

**Every remaining chapter in this part reuses this exact template.** [Chapter 2](02-recommendation-systems.md) applies it to an e-commerce recommendation system, [Chapter 3](03-ranking-and-search-systems.md) applies it explicitly in its own "Worked System Design" section to an e-commerce product search ranking system, and [Chapter 7](07-applied-ml-case-studies.md)'s three full case studies (news feed ranking, search autocomplete, content moderation) each walk through all five steps by name.

**The precision/recall framing from Step 4 recurs across every classification-adjacent system design problem** — fraud detection, content moderation, medical screening — because nearly every real deployment has asymmetric costs for false positives versus false negatives, and naming that asymmetry explicitly is the single highest-signal thing a candidate can do in Step 1.

## Diagrams

**The ML system design interview flow: five steps, always in this order.**

```mermaid
flowchart TD
    A["1. Clarify Requirements<br/>users, business goal,<br/>constraints (latency, scale, cost)"] --> B["2. Data and Features<br/>what data exists, what is the label,<br/>what features can be engineered"]
    B --> C["3. Model Choice<br/>pick a family that fits the data volume,<br/>latency budget, interpretability need"]
    C --> D["4. Evaluation Metrics<br/>offline metrics tied to the business goal,<br/>plus an online validation plan"]
    D --> E["5. Serving and Monitoring<br/>how predictions reach users,<br/>how degradation is detected"]

    E -.->|"production feedback loop:<br/>monitoring reveals drift or new failure modes"| A

    style A fill:#dae8fc
    style B fill:#d5e8d4
    style C fill:#fff2cc
    style D fill:#ffe6cc
    style E fill:#f8cecc
```

**The worked spam-detection system's architecture, mapped onto the five steps.**

```mermaid
flowchart LR
    subgraph INPUT["Incoming message"]
        MSG["Raw message text<br/>+ sender metadata"]
    end

    subgraph FEATURES["Step 2: Data / Features"]
        TFIDF["TF-IDF / keyword features<br/>(offline batch fit)"]
        SENDER["Sender features<br/>account age, send rate<br/>(online streaming store)"]
    end

    subgraph MODEL["Step 3: Model"]
        LR["Fast first-stage model<br/>logistic regression / GBT"]
        NLP["Slower second-stage model<br/>fine-tuned text encoder<br/>(only for ambiguous cases)"]
    end

    subgraph DECIDE["Step 4/5: Decision + Monitoring"]
        THRESH["Threshold tuned to target precision"]
        LOG["Prediction + feature logging<br/>for drift monitoring"]
    end

    MSG --> TFIDF
    MSG --> SENDER
    TFIDF --> LR
    SENDER --> LR
    LR -->|"confident"| THRESH
    LR -->|"ambiguous score"| NLP
    NLP --> THRESH
    THRESH --> OUT["Deliver / Block / Folder"]
    THRESH --> LOG

    style LR fill:#d5e8d4
    style NLP fill:#fff2cc
    style THRESH fill:#dae8fc
```

**Requirements-clarification decision diagram: what to ask before touching a model.**

```mermaid
flowchart TD
    START["Ambiguous prompt received"] --> Q1{"Who are the users<br/>and what decision<br/>does the system make?"}
    Q1 --> Q2{"What is the business<br/>metric / success definition?"}
    Q2 --> Q3{"What data already<br/>exists (cold start or not)?"}
    Q3 --> Q4{"What is the latency<br/>and scale budget?"}
    Q4 --> Q5{"Are there asymmetric costs<br/>(false positive vs. false negative)<br/>or fairness/policy constraints?"}
    Q5 --> PROCEED["Proceed to Step 2:<br/>Data and Features"]

    style START fill:#f8cecc
    style PROCEED fill:#d5e8d4
```

## From-Scratch Implementation

This chapter's core content is a process, not a formula, so instead of implementing an equation from scratch, this section builds the worked spam-detection example concretely: a **rule-based-plus-ML hybrid filter**, a common production pattern where a cheap, high-precision rule catches the most obvious cases immediately (saving inference cost and latency), and a small ML model handles everything the rules don't confidently resolve.

```python
import re
import numpy as np

# ----------------------------------------------------------------------
# Toy labeled dataset: 12 training messages (6 spam, 6 legitimate) and
# 4 held-out test messages, small enough to trace by hand.
# ----------------------------------------------------------------------
train_msgs = [
    "win a free prize now click here",
    "congratulations you have won a free lottery",
    "free money click this link now",
    "urgent claim your free cash prize today",
    "act now limited offer click to win",
    "you have been selected for a free gift",
    "hey are we still on for lunch tomorrow",
    "can you send me the report by friday",
    "let's catch up over coffee this week",
    "meeting moved to 3pm please confirm",
    "thanks for the update see you soon",
    "here are the notes from today's meeting",
]
train_labels = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=float)

test_msgs = [
    "free prize waiting click now",
    "are you free for a call tomorrow",
    "urgent please review the attached report",
    "win free cash today act now",
]
test_labels = np.array([1, 0, 0, 1], dtype=float)

# ----------------------------------------------------------------------
# Stage 1: cheap rule-based fast path. A hand-curated keyword list and
# a threshold on the fraction of spammy words in the message.
# ----------------------------------------------------------------------
SPAM_KEYWORDS = {
    "free", "win", "won", "prize", "click", "urgent",
    "cash", "act", "now", "lottery", "gift", "offer",
}
RULE_THRESHOLD = 0.6  # only fire for very high-confidence cases

def tokenize(msg):
    return re.findall(r"[a-z']+", msg.lower())

def rule_score(msg):
    tokens = tokenize(msg)
    hits = sum(1 for t in tokens if t in SPAM_KEYWORDS)
    return hits / max(len(tokens), 1)

# ----------------------------------------------------------------------
# Stage 2: a small from-scratch logistic regression over bag-of-words
# features (plus the rule score as one extra feature), for messages the
# rule stage doesn't confidently resolve.
# ----------------------------------------------------------------------
vocab = sorted(set(tok for m in train_msgs for tok in tokenize(m)))
word_to_idx = {w: i for i, w in enumerate(vocab)}

def featurize(msg):
    tokens = tokenize(msg)
    bow = np.zeros(len(vocab))
    for t in tokens:
        if t in word_to_idx:
            bow[word_to_idx[t]] = 1.0
    return np.concatenate([bow, [rule_score(msg)]])

X_train = np.array([featurize(m) for m in train_msgs])
X_test = np.array([featurize(m) for m in test_msgs])

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def train_logreg(X, y, lr=0.5, epochs=2000, l2=0.01):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        grad_w = X.T @ (p - y) / n + l2 * w
        grad_b = np.mean(p - y)
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b

def predict_proba(X, w, b):
    return sigmoid(X @ w + b)

w, b = train_logreg(X_train, train_labels)

# ----------------------------------------------------------------------
# The hybrid decision: rule fast path first, model for everything else.
# ----------------------------------------------------------------------
def hybrid_predict(msg, w, b):
    rscore = rule_score(msg)
    if rscore >= RULE_THRESHOLD:
        return 1, "rule", rscore
    x = featurize(msg).reshape(1, -1)
    p = predict_proba(x, w, b)[0]
    return int(p >= 0.5), "model", p

print("Plain model-only test probabilities:", np.round(predict_proba(X_test, w, b), 4))
print("Plain model-only accuracy:", np.mean((predict_proba(X_test, w, b) >= 0.5) == test_labels))

print("\nHybrid predictions:")
for m, y in zip(test_msgs, test_labels):
    pred, source, score = hybrid_predict(m, w, b)
    print(f"pred={pred} true={int(y)} source={source:5s} score={score:.4f}  msg={m!r}")
```

Output:


$$
Plain model-only test probabilities: [0.9646 0.6087 0.1269 0.9743]
Plain model-only accuracy: 0.75

Hybrid predictions:
pred=1 true=1 source=rule  score=0.8000  msg='free prize waiting click now'
pred=1 true=0 source=model score=0.6087  msg='are you free\quad \text{for} \quad a call tomorrow'
pred=0 true=0 source=model score=0.1269  msg='urgent please review the attached report'
pred=1 true=1 source=rule  score=0.8333  msg='win free cash today act now'
$$


Two things are worth reading carefully in this output. First, the rule fast path fires correctly on both genuinely spammy test messages ($rule_{score}$ 0.80 and 0.83, both above the 0.6 threshold) — in production, these never reach the ML model at all, saving inference cost and latency exactly as Step 5's serving discussion anticipated. Second, and more instructively, the model **gets one test example wrong**: "are you free for a call tomorrow" is a legitimate message that contains the word "free" in a completely benign sense, and the small bag-of-words model, trained on only twelve examples, assigns it 60.9% spam probability — a **false positive**, the exact error type Step 1 flagged as the costlier mistake for this system. This is not a contrived failure; it is a realistic illustration of why a single keyword's presence is a weak, context-blind signal, and it sets up a direct, verified contrast with the library version below.

## Library Implementation

The same spam filter, re-implemented with `sklearn`'s `TfidfVectorizer` and `LogisticRegression` on the identical training and test messages, to compare tradeoffs against the from-scratch version.

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score

train_msgs = [
    "win a free prize now click here",
    "congratulations you have won a free lottery",
    "free money click this link now",
    "urgent claim your free cash prize today",
    "act now limited offer click to win",
    "you have been selected for a free gift",
    "hey are we still on for lunch tomorrow",
    "can you send me the report by friday",
    "let's catch up over coffee this week",
    "meeting moved to 3pm please confirm",
    "thanks for the update see you soon",
    "here are the notes from today's meeting",
]
train_labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

test_msgs = [
    "free prize waiting click now",
    "are you free for a call tomorrow",
    "urgent please review the attached report",
    "win free cash today act now",
]
test_labels = [1, 0, 0, 1]

vec = TfidfVectorizer()
X_train = vec.fit_transform(train_msgs)
X_test = vec.transform(test_msgs)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, train_labels)

test_probs = clf.predict_proba(X_test)[:, 1]
test_preds = clf.predict(X_test)

print("test probs:", np.round(test_probs, 4))
print("test preds:", test_preds)
print("test labels:", test_labels)
print("accuracy:", accuracy_score(test_labels, test_preds))
print("precision:", precision_score(test_labels, test_preds))
print("recall:", recall_score(test_labels, test_preds))
```

Output:


$$
test probs: [0.6666 0.4679 0.4241 0.6189]
test preds: [1 0 0 1]
test labels: [1, 0, 0, 1]
accuracy: 1.0
precision: 1.0
recall: 1.0
$$


**Reading the tradeoff.** The `sklearn` version gets all four test messages right, including the tricky "are you free for a call tomorrow" (probability `0.4679`, correctly below the 0.5 decision threshold), where the from-scratch bag-of-words model got it wrong. Two real mechanical differences explain the gap, not luck: **TF-IDF weighting** downweights words that appear in many documents (the word "free" appears in more than half the training messages, so its TF-IDF weight is heavily discounted relative to rarer, more spam-specific terms), whereas the from-scratch version used plain binary presence/absence with equal weight per word; and `sklearn`'s `LogisticRegression` applies L2 regularization with a well-tuned default strength via a proper convex solver, while the from-scratch version used a fixed learning rate and a fixed number of gradient-descent epochs that may not have fully converged. In an interview, the honest answer is not "the library version is definitionally correct" — it is that TF-IDF plus a well-regularized solver is a *better default choice* than naive binary bag-of-words on this data, and this is exactly the kind of concrete tradeoff worth naming (Step 3's "model choice" is bigger than picking an algorithm name; it includes feature representation and regularization strategy). In production, the rule-based fast path from the from-scratch section is typically kept regardless of which classifier backs the ML stage, since it is cheaper than any ML inference and remains a useful high-precision safety net.

## Exercises

1. **New prompt, clarifying questions.** Given the ambiguous prompt "design a system that detects fraudulent transactions," write at least five clarifying questions you would ask before proposing any model, following the same pattern as this chapter's video-recommendation scoping exercise.

   **Answer.**
   1. "Is this for card-present (in-store) transactions, card-not-present (online) transactions, or both — the available signals differ substantially between them?"
   2. "What is the acceptable false-positive rate? Blocking a legitimate transaction (declining a real customer's card) has a direct cost to customer trust and revenue, so I need to know how that cost compares to letting fraud through."
   3. "What is the latency budget? If this must approve or decline a transaction in real time at checkout, that rules out any model or feature that can't be computed in tens of milliseconds."
   4. "What labeled data exists — confirmed fraud cases from chargebacks, or only user-reported disputes — and how long does it typically take for a transaction to be confirmed as fraudulent (label latency matters for how fresh the training data can be)?"
   5. "What is the transaction volume and how skewed is the class balance (fraud is typically well under 1% of transactions), since that will drive both the metric choice and the model architecture?"
   6. "Are there regulatory or explainability requirements — does a declined transaction need a human-readable reason, which would push toward a more interpretable model?"

2. **Spot the pitfall.** A candidate answering "design a system that recommends videos" opens with: "I'd fine-tune a large transformer on user watch history to predict the next video." What two elements of the five-step template did they skip, and what specific question should the interviewer ask in response?

   **Answer.** They skipped **Step 1 (clarify requirements)** entirely — no discussion of the business metric (watch time? retention? diversity?), the latency budget, or the available data volume — and jumped straight to **Step 3 (model choice)** while implicitly assuming Step 2's data situation (rich watch history, i.e., not a cold-start product) without confirming it. The interviewer should ask: "Before we pick a model — what's the latency budget for serving these recommendations, and does this product already have historical watch data, or are we designing for a cold start?" Either answer could invalidate a large transformer as the first-pass choice (a tight latency budget rules it out for the final ranking stage; a cold-start product has no watch history to fine-tune on at all).

3. **Metric before model.** For the spam-detection system worked through in this chapter, explain in your own words why "maximize accuracy" is a worse metric choice than "maximize precision subject to a recall floor" (or vice versa), given the false-positive/false-negative cost asymmetry from Step 1.

   **Answer.** Spam is a highly imbalanced class — most messages are legitimate — so a trivial "always predict not-spam" classifier scores close to 99% accuracy while catching zero spam, making accuracy nearly useless as a signal of whether the system does its job. Because Step 1 established that blocking a legitimate message (false positive) is costlier than letting a spam message through occasionally (false negative), the right framing is precision-first: fix a minimum acceptable recall (e.g., "catch at least 90% of spam") and then maximize precision subject to that floor, or equivalently pick the decision threshold on the precision-recall curve that keeps the false-positive rate below a hard cap. This directly operationalizes the cost asymmetry identified in Step 1, whereas "maximize accuracy" ignores it completely.

4. **Coding exercise.** Using this chapter's $rule_{score}$ and `featurize`/$train_{logreg}$ functions (or your own reimplementation), add one new rule keyword, `"guaranteed"`, to $SPAM_{KEYWORDS}$, retrain the from-scratch logistic regression, and report whether the new message `"guaranteed free entry act now"` is caught by the rule stage, the model stage, or neither. Show your code and printed output.

   **Answer.**

   ```python
   import re
   import numpy as np

   SPAM_KEYWORDS = {
       "free", "win", "won", "prize", "click", "urgent",
       "cash", "act", "now", "lottery", "gift", "offer", "guaranteed",
   }
   RULE_THRESHOLD = 0.6

   def tokenize(msg):
       return re.findall(r"[a-z']+", msg.lower())

   def rule_score(msg):
       tokens = tokenize(msg)
       hits = sum(1 for t in tokens if t in SPAM_KEYWORDS)
       return hits / max(len(tokens), 1)

   new_msg = "guaranteed free entry act now"
   score = rule_score(new_msg)
   print(f"rule_score({new_msg!r}) = {score:.4f}")
   print("caught by rule stage:", score >= RULE_THRESHOLD)
   ```

   Output:

   
$$
rule_{score}('guaranteed free entry act now') = 0.8000
   caught by rule stage: True
$$


   Tokenizing "guaranteed free entry act now" gives 5 tokens, of which 4 (`guaranteed`, `free`, `act`, `now`) are in the updated $SPAM_{KEYWORDS}$ set, giving $rule_{score} = 4/5 = 0.8$, which is above the `0.6` threshold. The message is caught entirely by the cheap rule stage and never needs to reach the retrained logistic regression model — the intended behavior of a hybrid system: expanding the keyword list is a fast, cheap way to catch new spam patterns without waiting for a model retrain cycle.

## Key Takeaways

- The **five-step ML system design template** — clarify requirements → data and features → model choice → evaluation metrics → serving and monitoring — is the structure this book uses for every system design problem from here forward; each step bounds the choices available to the next one, which is why the order matters.
- **Scoping an ambiguous prompt** means converting hidden unknowns (platform/context, business objective, existing data, latency budget, scale) into specific, answerable clarifying questions before any technical discussion begins.
- The worked spam-detection example showed the template applied concretely: precision/recall tradeoffs from an explicit false-positive cost (Step 1), feature engineering linking to Part 7 (Step 2), a justified model choice balancing latency against accuracy (Step 3), an imbalanced-class-aware metric (Step 4), and monitoring for an adversarial, non-stationary label distribution (Step 5).
- **Jumping to a model before defining requirements and metrics** is the most common interview failure mode; **ignoring latency constraints** when picking a model is the second most common.
- A rule-based fast path combined with a small ML model (the from-scratch hybrid filter) is a real production pattern, not just a teaching device: cheap, high-precision rules handle the obvious cases and save inference cost, while the model handles the ambiguous remainder — and the model can still make context-blind mistakes (like flagging "are you free for a call" as spam) that a better feature representation (TF-IDF vs. binary bag-of-words) measurably reduces.

## Further Reading

- **Chip Huyen, *Designing Machine Learning Systems*** — a full-length treatment of the system-design process this chapter compresses into five steps, with detailed chapters on each stage.
- **Alex Xu and Sahn Lam, *Machine Learning System Design Interview*** — a book specifically structured around interview-style worked examples, organized similarly to this chapter's template.
- **Google's "Rules of Machine Learning" (Martin Zinkevich)** — a widely cited internal-practices document whose early rules ("don't be afraid to launch a product without machine learning," "make your first model simple") directly support this chapter's ordering of requirements before model choice.
- **[Evaluating Models](../02-ml-foundations/04-evaluating-models.md)** — the metric machinery (precision, recall, thresholds) referenced throughout Step 4.
- **[Data Pipelines and Feature Engineering](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md)** and **[Deployment Basics](../07-practical-ml-engineering/03-deployment-basics.md)** — the Part 7 chapters this chapter's Steps 2 and 5 draw on directly.
