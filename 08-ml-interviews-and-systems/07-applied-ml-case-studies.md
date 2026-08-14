# Applied ML Case Studies

## Intuition

This chapter is a synthesis, not a new technique: three full system-design prompts, each worked all the way through [Chapter 1](01-ml-system-design-fundamentals.md)'s **five-step template** — clarify requirements, data and features, model choice, evaluation metrics, serving and monitoring — using the exact reuse pattern [Chapter 2](02-recommendation-systems.md) established for its e-commerce recommendation walkthrough. Nothing here introduces new math; every model, metric, and architecture named below was already derived, worked by hand, and implemented earlier in this book. What is new is the discipline of applying the *same* five steps, in the *same* order, to three prompts that look different on the surface — a news feed, a search box, and a content-moderation pipeline — and noticing how much of the reasoning transfers.

The three prompts: **(1) "design a news feed ranking system,"** which builds directly on [Chapter 3](03-ranking-and-search-systems.md)'s retrieval-then-ranking architecture; **(2) "design a search autocomplete system,"** which draws on [Tokenization](../06-large-language-models/01-tokenization.md) for how raw keystrokes become model input and on [Chapter 3](03-ranking-and-search-systems.md) again for how candidate completions get ranked; and **(3) "design a content moderation system for detecting policy-violating posts,"** which draws on a classical ML classifier from [Part 3](../03-classical-ml/02-logistic-regression.md) and the precision/recall machinery from [Evaluating Models](../02-ml-foundations/04-evaluating-models.md). An interviewer asking any of these three prompts is testing exactly the same five-step reasoning chain each time — a candidate who has genuinely internalized the template should sound similarly organized on all three, not visibly more comfortable on whichever one happens to match a technique they memorized.

## The Math

This chapter's "math" is the template applied three times, not a new derivation — each case study below states its five steps by name and links back to the specific prior chapter each step draws its content from, exactly as [Chapter 2](02-recommendation-systems.md)'s worked e-commerce example did.

### Case Study 1: Design a News Feed Ranking System

**Step 1: Clarify requirements.** *Users and decision:* every time a user opens the app, the system selects and orders a feed of posts (from people/pages they follow, plus some recommended content) to show at the top. *Business goal:* meaningful engagement — time spent, plus qualitative signals like comments and shares — rather than raw click volume, which a candidate should name explicitly, since optimizing pure clicks tends to reward sensational or misleading content ([Chapter 1](01-ml-system-design-fundamentals.md)'s spam-detection walkthrough made the analogous point about optimizing the wrong proxy). *Constraints:* the feed must render in well under a second on every app open; the candidate pool per user (everything posted by everyone they follow, plus a broader recommended pool) can be in the thousands to millions depending on how many people/pages the user follows; freshness matters (a post from ten seconds ago competing with one from ten hours ago is a materially different ranking problem than static document search). *Non-goals:* assume no ads-ranking interaction in this scope (ads are typically inserted by a separate auction layered on top of the organic feed).

**Step 2: Data and features.** *Labels/signals:* explicit and implicit engagement — likes, comments, shares, time spent viewing a post, and "hide"/"see less" as an explicit negative signal — each a different strength of evidence about whether ranking a post highly was the right call. *Features* ([Part 7](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md)): post-level features (age/freshness, content type, early engagement velocity), author-relationship features (how often this user engages with this author historically), and user-level features (general engagement propensity). Freshness is itself a **streaming feature** — a post's age changes every second — which is exactly the online-feature-serving problem [Chapter 4](04-feature-stores-and-data-at-scale.md) covers, and getting a post's age wrong by computing it inconsistently offline vs. online is a concrete instance of that chapter's training/serving-skew failure mode.

**Step 3: Model choice.** This is a direct instance of [Chapter 3](03-ranking-and-search-systems.md)'s **retrieval-then-ranking** architecture: a cheap **retrieval/candidate-generation** stage (all posts from followed authors within some recency window, plus an embedding-based recommended-content pool via approximate nearest neighbor search) narrows an unbounded stream down to a few hundred candidates, and a heavier **ranking** stage scores each candidate using a model trained with a **pointwise or pairwise loss** ([Chapter 3](03-ranking-and-search-systems.md)) over the richer per-candidate features from Step 2 — pairwise is often preferred here specifically because the business cares about relative order (which post goes first), which is exactly what a pairwise loss like this book's worked RankNet-style example directly optimizes, rather than each post's engagement probability in isolation.

**Step 4: Evaluation metrics.** *Offline:* **NDCG** ([Chapter 3](03-ranking-and-search-systems.md)) computed against a graded relevance signal derived from engagement (e.g., "share" graded higher than "like," which is graded higher than "no engagement"), because the position of a good post matters — burying a great post at position 40 is nearly as bad as never showing it. *Online:* an A/B test on the actual business metric from Step 1 (session time, meaningful-engagement rate), since offline NDCG gains do not automatically imply a real engagement lift, especially if the offline label itself imperfectly proxies for the true goal.

**Step 5: Serving and monitoring.** Candidate embeddings for the recommended-content pool are precomputed and refreshed on a batch cadence; the ranking model runs at request time over the short candidate list, and freshness features are recomputed on every request rather than cached, given how fast they change. *Monitor* for **engagement-bait drift** (the ranker increasingly favors content engineered to farm likes/comments rather than genuinely valued content — a feedback loop worth flagging explicitly, the feed-ranking analog of [Chapter 2](02-recommendation-systems.md)'s popularity-bias-drift concern) and for feature staleness in the freshness pipeline specifically, since a bug there silently and systematically biases the whole ranking rather than causing an obvious crash.

### Case Study 2: Design a Search Autocomplete System

**Step 1: Clarify requirements.** *Users and decision:* as a user types a query into a search box, the system suggests a short ranked list of likely full queries after every keystroke. *Business goal:* reduce the effort and time needed to reach a successful search — measured by suggestion-click rate and, more importantly, whether the eventual search (whether from a suggestion or fully typed) leads to a successful result. *Constraints:* this is the tightest latency budget in this chapter — suggestions must refresh within roughly 50-100ms of every keystroke to feel instantaneous, which rules out anything resembling a full forward pass through a large model per keystroke; scale is extreme (this endpoint is hit on every keystroke of every search, far higher request volume than a single feed load). *Non-goals:* assume this scope is suggesting query completions, not correcting misspellings (a related but distinct problem, sometimes handled by a separate spell-correction stage upstream).

**Step 2: Data and features.** *Labels/signals:* historical query logs — which full queries were eventually typed or selected from a suggestion, and how often each query occurs overall (raw query frequency is itself a strong prior signal: "how to bake a cake" is a vastly more likely completion of "how to bak" than an obscure query with the same prefix). *A key representation question this case study adds beyond Case Study 1:* how is the partial, in-progress keystroke sequence turned into something a model or lookup structure can use at all? This is precisely [Tokenization](../06-large-language-models/01-tokenization.md)'s subject — a **prefix-based lookup structure (a trie, or a subword-tokenized index)** built over historical query frequencies is the classical approach, and a subword tokenization scheme (the same **Byte-Pair Encoding** mechanics derived in that chapter) lets the system handle partial words and rare terms gracefully rather than needing every complete word ever typed to already exist in a fixed dictionary — the exact unbounded-vocabulary problem that chapter's intuition section motivates BPE with.

**Step 3: Model choice.** Given the sub-100ms constraint from Step 1, this is architecturally another instance of **retrieval-then-ranking** ([Chapter 3](03-ranking-and-search-systems.md)), compressed to fit an even tighter budget: a **trie or prefix index** does retrieval — an O(prefix length) lookup returning every historical query starting with the typed prefix, which is far cheaper than any learned retrieval step — and a lightweight **ranking** pass (often just historical frequency, blended with the user's own recent search history and a personalization term) orders that short candidate list; there is typically no budget left for a heavy cross-encoder ranking stage per keystroke the way Case Study 1's feed ranker has, which is the direct, load-bearing consequence of Step 1's tighter latency number.

**Step 4: Evaluation metrics.** *Offline:* **NDCG** again ([Chapter 3](03-ranking-and-search-systems.md)), evaluated against held-out query logs — given a user typed prefix $p$ and eventually issued full query $q$, was $q$ ranked highly among the suggestions shown for $p$? Mean Reciprocal Rank (the position of the one correct completion, averaged over many prefixes) is also a natural fit here specifically because there is usually exactly one "correct" completion per historical example, unlike the graded, multi-relevant-item feed-ranking setting. *Online:* suggestion-click-through rate, and — the more important number — whether the overall time-to-successful-search improves, since a candidate should recognize that a high click rate on suggestions could simply mean the box is doing part of the user's job for them without saving any real time if the suggestions themselves are low quality.

**Step 5: Serving and monitoring.** The trie/prefix index is typically precomputed in a batch job and refreshed periodically (query popularity shifts slowly for most queries, but must react quickly to breaking-news-style spikes — a genuine tension worth naming). Given the volume, this endpoint is usually served from an in-memory, heavily cached layer rather than hitting a database or a model per keystroke. *Monitor* for **trending-query lag** (a real-world event making a previously rare query suddenly common, which a stale index misses) and for **query safety** — autocomplete has historically been a well-known vector for surfacing offensive or harmful completions, which is precisely why a production system layers a content filter (a smaller instance of Case Study 3's problem) on top of the frequency-based ranking before anything is shown to a user.

### Case Study 3: Design a Content Moderation System for Policy-Violating Posts

**Step 1: Clarify requirements.** *Users and decision:* every newly created post is scored for policy violation before or shortly after it becomes visible; posts scored above some threshold are removed, demoted in distribution, or sent to human review. *Business goal:* protect users from harmful content while minimizing wrongful removal of legitimate content — an explicit, asymmetric **precision/recall tradeoff** exactly like [Chapter 1](01-ml-system-design-fundamentals.md)'s spam-detection example, but with a twist: unlike spam (where a false positive is merely annoying), a false positive here can mean **censoring legitimate speech**, and a false negative can mean **real-world harm reaching users** — both costs are high and the correct balance is as much a policy decision as an ML one, which a strong candidate says explicitly rather than picking a threshold unilaterally. *Constraints:* volume is very large; some policy categories (e.g., graphic violence) justify a lower latency budget for removal than others (e.g., borderline harassment, which can tolerate a slower human-review path); the label distribution is adversarial and non-stationary, just like spam, since bad actors actively adapt to evade detection.

**Step 2: Data and features.** *Labels:* a mix of user reports, human-moderator review decisions, and (for some categories) matches against known-violating content hashes — all noisy, and human-review labels themselves carry inter-rater disagreement that should be measured, not assumed away. *Features:* the post's text (using the same tokenization and text-representation machinery as [Tokenization](../06-large-language-models/01-tokenization.md) and, for a more capable model, a fine-tuned text encoder per [Part 6](../06-large-language-models/05-fine-tuning-and-peft.md)), plus non-text signals where the content includes images or video (out of this chapter's text-only scope, but worth naming as a real extension), plus author-level features (prior violation history, account age) analogous to [Chapter 1](01-ml-system-design-fundamentals.md)'s sender-level spam features.

**Step 3: Model choice.** A **logistic regression classifier over TF-IDF or bag-of-words text features** ([Logistic Regression](../03-classical-ml/02-logistic-regression.md)) is a reasonable, fast, and interpretable starting point for a first policy category, in the same spirit as [Chapter 1](01-ml-system-design-fundamentals.md)'s spam-filter baseline — fast to retrain as bad actors adapt their language, and its learned weights can be inspected per term, which matters for auditing why a specific post was flagged. In practice, most production moderation systems layer a fine-tuned text encoder on top for subtler violations that a bag-of-words linear model misses (sarcasm, coded language, context-dependent harassment), following the exact two-stage "cheap first-pass model, heavier second-pass model for ambiguous cases" pattern from [Chapter 1](01-ml-system-design-fundamentals.md)'s hybrid spam filter — the justification transfers directly: fast and interpretable for the obvious majority of cases, escalate to something more expensive only for what the fast model is unsure about.

**Step 4: Evaluation metrics.** *Offline:* precision and recall on a held-out labeled set, evaluated **per policy category separately** rather than as one aggregate number, since "hate speech" and "spam" have different base rates and different cost asymmetries and averaging across them can hide a category that is performing badly ([Evaluating Models](../02-ml-foundations/04-evaluating-models.md)'s point that accuracy misleads on imbalanced data applies with extra force here, since violating content is typically well under 1% of all posts). The operating threshold is set via the precision-recall curve to hit a policy-mandated target (e.g., "at least 95% precision on autonomous removals," reserving lower-confidence cases for human review rather than either auto-removing or ignoring them) — exactly [Evaluating Models](../02-ml-foundations/04-evaluating-models.md)'s demonstration that moving the threshold trades recall for precision without the model itself changing at all. *Online:* the appeals-and-reversal rate (what fraction of auto-removed posts are reinstated on appeal, a direct proxy for real-world false positives) and, separately, the rate at which reported-but-unactioned content is later confirmed as violating (a proxy for false negatives), since offline labels never perfectly capture what actually happens once a decision reaches real users.

**Step 5: Serving and monitoring.** Serving generally mirrors [Chapter 1](01-ml-system-design-fundamentals.md)'s spam architecture: a fast first-stage classifier runs inline near post-creation time, escalating ambiguous or high-severity-category cases to a slower model or a human review queue rather than blocking on the expensive path for every post. *Monitor* for **adversarial drift** (violating content is deliberately reworded to evade detection, requiring an ongoing retraining cadence, exactly as in [Chapter 1](01-ml-system-design-fundamentals.md)'s spam discussion) and for **disparate impact across content categories or languages** — a moderation model trained predominantly on one language or dialect can silently under- or over-moderate others, which aggregate precision/recall numbers can completely hide unless sliced by segment, the same aggregation-hides-problems pattern [Chapter 2](02-recommendation-systems.md) flagged for cold-start segments in recommendation.

## Where This Is Used in Machine Learning

**All three case studies are among the most frequently asked ML system design prompts at companies operating a social feed, a search product, or any user-generated-content platform** — feed ranking, search UX, and trust-and-safety are core ML-engineering teams at essentially every major consumer tech company, and each maps directly onto one of this chapter's three worked examples.

**The retrieval-then-ranking architecture from [Chapter 3](03-ranking-and-search-systems.md) recurs in two of the three case studies** (news feed, autocomplete) under different latency budgets, which is itself an interview-worthy observation: the *shape* of the solution repeats, but the specific engineering choices (whether the ranking stage can afford a cross-encoder, or must be reduced to raw frequency) are dictated entirely by Step 1's constraints — a concrete demonstration of why Step 1 has to come first.

**The precision/recall tradeoff from [Evaluating Models](../02-ml-foundations/04-evaluating-models.md) recurs in the content moderation case study exactly as it did in [Chapter 1](01-ml-system-design-fundamentals.md)'s spam example**, reinforcing that this asymmetric-cost framing is not a spam-specific quirk but the default shape of nearly every real-world binary classification deployment — fraud, medical screening, moderation, and spam are all the same metric problem wearing different clothes.

## Diagrams

**Case Study 1 — news feed ranking, end-to-end architecture.**

```mermaid
flowchart LR
    U["User opens app"] --> RET["Retrieval:<br/>followed-author posts (recency window)<br/>+ ANN recommended-content pool"]
    RET --> FEAT["Feature join:<br/>freshness, author-affinity,<br/>engagement velocity"]
    FEAT --> RANK["Ranking model<br/>pairwise loss over<br/>engagement-derived relevance"]
    RANK --> OUT["Ordered feed<br/>shown to user"]
    OUT -.->|"engagement labels<br/>feed back into training"| RET

    style RET fill:#dae8fc
    style RANK fill:#fff2cc
    style OUT fill:#d5e8d4
```

**Case Study 2 — search autocomplete, end-to-end architecture.**

```mermaid
flowchart LR
    K["Keystroke: partial query prefix"] --> TOK["Subword/BPE-aware<br/>prefix normalization"]
    TOK --> TRIE["Trie / prefix index<br/>(precomputed, batch-refreshed)<br/>O(prefix length) lookup"]
    TRIE --> RANK["Lightweight ranking:<br/>frequency + personalization"]
    RANK --> FILTER["Safety filter<br/>(mini content-moderation pass)"]
    FILTER --> OUT["Suggestions shown<br/>within ~50-100ms"]

    style TRIE fill:#dae8fc
    style RANK fill:#fff2cc
    style FILTER fill:#f8cecc
```

**Case Study 3 — content moderation, end-to-end architecture.**

```mermaid
flowchart LR
    POST["New post created"] --> FAST["Fast first-stage model:<br/>logistic regression over<br/>TF-IDF text features"]
    FAST -->|"confident violation"| ACT["Auto-remove /<br/>demote distribution"]
    FAST -->|"confident clean"| PUBLISH["Publish normally"]
    FAST -->|"ambiguous score"| SLOW["Slower model:<br/>fine-tuned text encoder"]
    SLOW -->|"high severity or<br/>still ambiguous"| HUMAN["Human review queue"]
    SLOW -->|"confident"| ACT
    HUMAN --> ACT
    HUMAN --> PUBLISH

    style FAST fill:#d5e8d4
    style SLOW fill:#fff2cc
    style HUMAN fill:#f8cecc
```

## From-Scratch Implementation

This chapter is a synthesis of techniques this book has already derived and implemented from scratch, not a source of new mechanics — so rather than duplicating code, this section explicitly recaps the specific from-scratch implementation each case study's proposed model draws on, with its already-verified output restated for reference.

**Case Study 1 (news feed ranking)** proposes a pairwise-loss ranker exactly as derived in [Chapter 3](03-ranking-and-search-systems.md)'s $pairwise_{rank}_loss$ function. Recapping its verified output on the two-document worked example from that chapter: a correct-order pair ($s_i=1.5, s_j=0.5$) gives $P_{ij}=0.7311, loss=0.3133$, while a backwards-order pair ($s_i=0.5, s_j=1.5$) gives $P_{ij}=0.2689, loss=1.3133$ — the same `dcg`/`ndcg` functions from that chapter ($DCG=6.1487, IDCG=6.3235, NDCG=0.9724$ on its worked 5-item list) are the offline metric this case study's Step 4 calls for directly.

**Case Study 2 (search autocomplete)** proposes a prefix/trie structure over subword-tokenized queries, drawing on [Tokenization](../06-large-language-models/01-tokenization.md)'s $train_{bpe}$/$bpe_{encode}$ functions. Recapping its verified output: trained on the toy corpus `{"low": 5, "lower": 2, "newest": 6, "widest": 3}`, BPE learns the merges $[('e','s'), ('es','t'), ('est','</\mathbf{w}>'), ('l','o')]$ and correctly encodes even an unseen word, `lowest`, as $['lo', '\mathbf{w}', 'est</\mathbf{w}>']$ — the exact mechanism a subword-aware autocomplete index needs to handle a query prefix it has never seen as a complete word.

```python
# Recap only -- this exact function is defined and verified in
# 06-large-language-models/01-tokenization.md's From-Scratch Implementation.
# Restated here to show precisely which piece Case Study 2 depends on:
def bpe_encode(word, merges):
    """Apply learned merges, in order, to tokenize a (possibly unseen) word."""
    symbols = list(word) + ["</w>"]
    for pair in merges:
        merged, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                merged.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        symbols = merged
    return symbols

# Verified output from the Tokenization chapter (not re-run here):
# bpe_encode("lowest", merges) -> ['lo', 'w', 'est</w>']
print("Case Study 2 depends on bpe_encode from 06-large-language-models/01-tokenization.md")
print("verified prior output: lowest -> ['lo', 'w', 'est</w>']")
```

Output:


$$
Case Study 2 depends on bpe_{encode} from 06-large-language-models/01-tokenization.md
verified prior output: lowest -> ['lo', '\mathbf{w}', 'est</\mathbf{w}>']
$$


**Case Study 3 (content moderation)** proposes exactly [Chapter 1](01-ml-system-design-fundamentals.md)'s hybrid rule-plus-logistic-regression spam filter, generalized from "spam" to "policy-violating," and [Logistic Regression](../03-classical-ml/02-logistic-regression.md)'s from-scratch gradient-descent fit for the underlying classifier. Recapping its verified output on that chapter's two-Gaussian-blob toy dataset: training accuracy `0.9500`, final binary cross-entropy loss `0.1272`, and decision boundary $x2 = -1.0619 * x1 + 6.1147$ — the same numerically stable $\text{sigmoid} $ and gradient-descent loop this case study's Step 3 model is built from.

## Library Implementation

Per the same synthesis principle, this section points to the library implementations already written for the model each case study proposes, rather than duplicating them.

**Case Study 1** reuses [Chapter 3](03-ranking-and-search-systems.md)'s `xgboost` `rank:pairwise` example almost unchanged (a real production feed ranker is far more often a gradient-boosted tree or a neural ranker than logistic regression, precisely because ranking quality benefits from modeling feature interactions) — that chapter's verified run reached $NDCG = 1.0$ on its 5-document toy query after 20 boosting rounds, with $set_{group}$ marking which documents share a query exactly as a feed ranker's query is "this one user's current session."

**Case Study 2** has no single dominant "library" the way the other two do — production autocomplete systems are more often built on custom-engineered trie/FST (finite-state transducer) data structures than a generic ML library, since the problem is closer to fast structured lookup than model inference; where a fine-tuned text encoder is used, it draws on [Fine-Tuning and PEFT](../06-large-language-models/05-fine-tuning-and-peft.md) rather than a new implementation defined here.

**Case Study 3** reuses [Logistic Regression](../03-classical-ml/02-logistic-regression.md)'s $sklearn.linear_{model}.LogisticRegression$ example directly, and [Chapter 1](01-ml-system-design-fundamentals.md)'s `TfidfVectorizer` + `LogisticRegression` spam-filter pipeline is architecturally identical to a first-pass content-moderation classifier, down to the same rule-based-fast-path-plus-model hybrid pattern.

```python
# Recap only -- this exact pipeline shape is defined and verified in
# 08-ml-interviews-and-systems/01-ml-system-design-fundamentals.md's
# Library Implementation (TfidfVectorizer + LogisticRegression), which
# Case Study 3 reuses architecturally unchanged for a moderation label
# instead of a spam label.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# vec = TfidfVectorizer(); clf = LogisticRegression(max_iter=1000)
# clf.fit(vec.fit_transform(train_texts), train_labels)
# -- identical structure to Chapter 1's spam filter; only the label
#    definition changes from "spam" to "policy-violating".
print("Case Study 3 reuses TfidfVectorizer + LogisticRegression from Chapter 1's Library Implementation.")
```

Output:


$$
Case Study 3 reuses TfidfVectorizer + LogisticRegression from Chapter 1's Library Implementation.
$$


## Exercises

1. **Apply the template to a 4th prompt.** "Design a system to detect fake product reviews." Working through the five-step template as concisely as this chapter's three case studies, sketch: (a) two clarifying questions, (b) the most important data/feature signal, (c) a justified model choice, (d) the offline and online metrics, (e) one monitoring concern.

   **Answer.**
   **(a) Clarifying questions:** "Are we detecting reviews from bot/fake accounts, incentivized-but-undisclosed reviews (real people paid to review), or both — the available signals differ substantially?" and "What is the cost of a false positive here — removing a genuine customer's honest review has a real trust cost, similar to Case Study 3's moderation tradeoff, so what precision floor is acceptable?"
   **(b) Most important feature signal:** reviewer-behavior features analogous to [Chapter 1](01-ml-system-design-fundamentals.md)'s sender-level spam features — account age, review velocity (many reviews posted in a short window is a strong bot signal), and whether the reviewer has ever actually purchased the product (verified-purchase status is often the single strongest signal available) — in addition to the review text itself.
   **(c) Model choice:** a **logistic regression or gradient-boosted tree over reviewer-behavior features plus TF-IDF text features** ([Logistic Regression](../03-classical-ml/02-logistic-regression.md)), justified the same way as Case Study 3 — fast, retrainable as fraud patterns adapt, and interpretable enough to audit a flagged review; a text encoder is a natural second-stage escalation for reviews that read as suspicious but lack a clear behavioral red flag.
   **(d) Metrics:** offline precision/recall on held-out labeled fake/genuine reviews ([Evaluating Models](../02-ml-foundations/04-evaluating-models.md)), thresholded to a target precision given the false-positive cost from (a); online, the rate of appealed/reinstated removed reviews (a false-positive proxy) and, if measurable, downstream purchase-decision quality (whether removing fake reviews measurably improves conversion or return-rate metrics, the actual business goal).
   **(e) Monitoring concern:** adversarial drift, exactly as in Case Study 3 — fraudulent review networks actively adapt their behavior (varying account ages, spacing out review timing) specifically to evade whatever signals the current model relies on, requiring an ongoing retraining cadence rather than a one-time model launch.

2. **Compare latency budgets across case studies.** Rank this chapter's three case studies from tightest to loosest latency budget, and explain how that ranking directly shaped each one's Step 3 model choice.

   **Answer.** Tightest to loosest: **autocomplete** (≈50-100ms per keystroke, extremely high request volume) > **content moderation** (near-real-time for high-severity categories, but many categories can tolerate a slower human-review path) > **news feed ranking** (rendered once per app open, a comparatively generous budget for a heavier ranking pass). This ordering directly explains each Step 3 choice: autocomplete's tight budget rules out anything resembling a full model forward pass per keystroke, forcing a precomputed trie/frequency lookup; content moderation's mixed budget (tight for severe categories, looser for borderline ones) justifies exactly the two-stage fast-model/slow-model/human-review architecture; and news feed ranking's comparatively loose per-load budget is what makes a heavier pairwise-loss ranking model (or a gradient-boosted tree, per the Library Implementation section) affordable at all. This is the concrete illustration of [Chapter 1](01-ml-system-design-fundamentals.md)'s claim that Step 1's constraints bound Step 3's choices, not the other way around.

3. **Spot the metric mismatch.** A candidate proposes evaluating the content-moderation system in Case Study 3 using a single aggregate accuracy number across all policy categories combined. Explain concretely why this is a weaker choice than this chapter's proposed per-category precision/recall, using a hypothetical numeric illustration.

   **Answer.** Suppose "spam" posts are 5% of traffic and "hate speech" posts are 0.1% of traffic. A model that is excellent at catching spam (95% recall) but useless at hate speech (5% recall) could still post a high blended accuracy number, because the hate-speech category is such a small fraction of total volume that its near-total failure barely moves an aggregate accuracy or even an aggregate recall number computed across all categories combined — exactly the imbalanced-class masking effect [Evaluating Models](../02-ml-foundations/04-evaluating-models.md) demonstrates with its "always predict negative" toy classifier scoring near-100% accuracy on a rare positive class. Reporting precision/recall **per policy category separately**, as this chapter's Step 4 specifies, would immediately surface the hate-speech failure that a single blended number hides.

4. **Coding exercise.** Using [Chapter 3](03-ranking-and-search-systems.md)'s `ndcg` function (reproduced below), compute the NDCG for a hypothetical news-feed ranking that shows 4 posts with true engagement-derived relevance `[1, 3, 0, 2]` in that displayed order (i.e., the position-1 post has relevance 1, not the highest). Show your code and output, and state whether this ranking is "good" by NDCG's standard of what counts as ideal.

   **Answer.**

   ```python
   import numpy as np

   def dcg(relevances):
       relevances = np.asarray(relevances, dtype=float)
       positions = np.arange(1, len(relevances) + 1)
       return np.sum(relevances / np.log2(positions + 1))

   def ndcg(relevances):
       d = dcg(relevances)
       idcg = dcg(sorted(relevances, reverse=True))
       return d / idcg if idcg > 0 else 0.0

   relevances = [1, 3, 0, 2]
   print("DCG  =", dcg(relevances))
   print("ideal order =", sorted(relevances, reverse=True))
   print("IDCG =", dcg(sorted(relevances, reverse=True)))
   print("NDCG =", ndcg(relevances))
   ```

   Output:

   
$$
DCG  = 3.7541423768611586
   ideal order = [3, 2, 1, 0]
   IDCG = 4.7618595071429155
   NDCG = 0.7883773914853737
$$


   $NDCG \approx  0.7884$, well below `1.0`, correctly flags this as a suboptimal ranking: the ideal order would show the relevance-3 post first, not second, and the relevance-0 post is buried in the middle rather than last, both of which cost real DCG since [Chapter 3](03-ranking-and-search-systems.md)'s discount $1/log2(position+1)$ penalizes a high-relevance item for appearing later. This is exactly the metric this case study's Step 4 calls for, applied to a slightly different (and less ideal) hypothetical ranking than the fully worked example in [Chapter 3](03-ranking-and-search-systems.md).

## Key Takeaways

- All three case studies in this chapter apply [Chapter 1](01-ml-system-design-fundamentals.md)'s exact **five-step template** — clarify requirements, data and features, model choice, evaluation metrics, serving and monitoring — the same reuse pattern [Chapter 2](02-recommendation-systems.md) established, confirming the template generalizes across visibly different-looking prompts.
- **News feed ranking** is a direct instance of [Chapter 3](03-ranking-and-search-systems.md)'s retrieval-then-ranking architecture with a pairwise-loss ranker and NDCG as the offline metric.
- **Search autocomplete** is the same retrieval-then-ranking shape compressed under a far tighter latency budget, relying on [Tokenization](../06-large-language-models/01-tokenization.md)'s subword mechanics (a trie over BPE-style units) rather than a learned retrieval stage.
- **Content moderation** reuses [Chapter 1](01-ml-system-design-fundamentals.md)'s hybrid rule-plus-classifier spam-filter pattern and [Logistic Regression](../03-classical-ml/02-logistic-regression.md)'s classifier, evaluated with [Evaluating Models](../02-ml-foundations/04-evaluating-models.md)'s precision/recall machinery, sliced **per policy category** to avoid the imbalanced-class masking effect.
- **Step 1's latency budget directly determines Step 3's model choice** across all three case studies — autocomplete's tight budget forces a precomputed lookup structure, while feed ranking's looser budget affords a heavier model — the concrete, repeated demonstration of why the template's steps are ordered the way they are.
- This chapter deliberately introduces no new mechanics: its From-Scratch and Library sections explicitly recap already-verified code and output from the chapters each case study draws on, rather than duplicating it.

## Further Reading

- **[ML System Design Fundamentals](01-ml-system-design-fundamentals.md)** — the five-step template this entire chapter applies three times.
- **[Ranking and Search Systems](03-ranking-and-search-systems.md)** — the retrieval-then-ranking architecture, pairwise loss, and NDCG underlying Case Studies 1 and 2.
- **[Tokenization](../06-large-language-models/01-tokenization.md)** — the subword mechanics Case Study 2's autocomplete index relies on.
- **[Logistic Regression](../03-classical-ml/02-logistic-regression.md)** and **[Evaluating Models](../02-ml-foundations/04-evaluating-models.md)** — the classifier and metric machinery underlying Case Study 3.
- **Alex Xu and Sahn Lam, *Machine Learning System Design Interview*** — worked case studies covering feed ranking, search, and moderation-adjacent systems in a format similar to this chapter's.
