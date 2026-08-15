# Naive Bayes

## Intuition

Every classifier in this part so far has drawn a boundary. Logistic regression fits a hyperplane, a decision tree carves out boxes, k-NN lets the training points vote. Naive Bayes does something categorically different: **it builds a model of how each class generates data, then asks which class was more likely to have produced the thing in front of it.**

The everyday version is a doctor. A patient presents with a fever and a cough. The doctor does not consult a decision boundary in fever-cough space; she asks *"if this were flu, how likely are these symptoms? and if it were a cold?"* — and then weighs those two answers against how common flu and cold are this month. That last clause matters. In February, a fever that is twice as likely under flu still might not mean flu if colds are ten times more common. Bayes' theorem is exactly the bookkeeping for that trade-off, and Naive Bayes is Bayes' theorem applied one feature at a time.

**Why "naive".** To ask "how likely are a fever *and* a cough under flu?", you would in principle need the joint distribution of every symptom combination. With 10 binary symptoms that is 1,023 numbers per class; with a 20,000-word vocabulary it is a number with 6,000 digits. Naive Bayes cuts the knot with an assumption that is flatly, obviously false: **given the class, the features are independent of each other.** Fever and cough are treated as unrelated coin flips that happen to share a bias. "Free" and "money" in an email are treated as if their co-occurrence were a coincidence.

The assumption is wrong. The classifier works anyway, and understanding *why* is the most interesting thing in this chapter. The short version: classification only needs the *argmax* of the posterior to be correct, not the posterior itself. Double-counting correlated evidence inflates the winning class's probability toward 1.0 without usually changing *which* class wins. In this chapter's measured example, deliberately triplicating every piece of evidence left the ranking quality (AUC) at exactly **0.6657 — unchanged to four decimals** — while log loss deteriorated from **0.6182 to 0.7659**. Naive Bayes gets the decision right and the confidence badly wrong.

**Why it is still worth your time in 2026.** It trains in one pass over the data with no iteration and no optimizer. It handles 100,000 features on 1,000 examples without blinking. It updates incrementally with a counter increment. It is the standard baseline for text classification and the standard warm-up question in an interview about generative models. And its failure mode — excellent ranking, atrocious calibration — is a lesson that transfers directly to every model you will later be asked to trust.

## The Math

### Bayes' Theorem, Applied to Classification

The starting point is the identity from [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md), rewritten with a class label $c$ and a feature vector $\mathbf{x} = (x_1, \dots, x_d)$.

**Step 1: start from the definition of conditional probability.** $\mathbf{P}(c | \mathbf{x}) = \mathbf{P}(c, \mathbf{x}) / \mathbf{P}(\mathbf{x})$ and $\mathbf{P}(\mathbf{x} | c) = \mathbf{P}(c, \mathbf{x}) / \mathbf{P}(c)$. Both express the same joint probability $\mathbf{P}(c, \mathbf{x})$, so setting them equal gives $\mathbf{P}(c | \mathbf{x}) \mathbf{P}(\mathbf{x}) = \mathbf{P}(\mathbf{x} | c) \mathbf{P}(c)$.

**Step 2: divide through by $\mathbf{P}(\mathbf{x})$.** This is **Bayes' theorem**:


$$
\mathbf{P}(c | \mathbf{x}) = \mathbf{P}(\mathbf{x} | c) \cdot  \mathbf{P}(c) / \mathbf{P}(\mathbf{x})
$$


**Step 3: name the four pieces**, because the names are what interviewers use.

| Term | Name | What it is |
|---|---|---|
| $\mathbf{P}(c \| \mathbf{x})$ | **posterior** | what we want: probability of class $c$ given this example |
| $\mathbf{P}(\mathbf{x} \| c)$ | **likelihood** | how plausible these features are if the class were $c$ |
| $\mathbf{P}(c)$ | **prior** | how common class $c$ is before seeing any features |
| $\mathbf{P}(\mathbf{x})$ | **evidence** | how plausible these features are overall |

**Step 4: notice the evidence is a constant.** $\mathbf{P}(\mathbf{x})$ does not depend on $c$. When comparing classes for the *same* $\mathbf{x}$, it is the same number in every numerator's denominator, so it cannot change which class wins. Drop it and write proportionality:


$$
\mathbf{P}(c | \mathbf{x}) \propto \mathbf{P}(\mathbf{x} | c) \cdot  \mathbf{P}(c)
$$


The quantity on the right — $\mathbf{P}(\mathbf{x} | c) \mathbf{P}(c)$ — is called the **joint likelihood** (or unnormalized posterior), and it is what an implementation actually computes.

**Step 5: recover the actual probability when you need one.** $\mathbf{P}(\mathbf{x})$ equals the sum of the numerators over all classes (the law of total probability), so:


$$
\mathbf{P}(c | \mathbf{x}) = \mathbf{P}(\mathbf{x} | c) \mathbf{P}(c) / \sum _{c'} \mathbf{P}(\mathbf{x} | c') \mathbf{P}(c')
$$


Compute one unnormalized score per class, then divide by their sum. That single division is the entire difference between a decision and a probability.

**Step 6: pick a class.** The **maximum a posteriori (MAP)** rule is $ĉ = argmax_c \mathbf{P}(\mathbf{x} | c) \mathbf{P}(c)$. If you drop the prior too, you get **maximum likelihood**, which is the right thing only when the classes are equally common.

### The "Naive" Conditional Independence Assumption

Step 4 left us needing $\mathbf{P}(\mathbf{x} | c) = \mathbf{P}(x₁, x₂, ..., x_d | c)$ — a joint distribution over all $d$ features.

**Step 1: see the size of the problem.** With $d$ binary features there are $2^d - 1$ free parameters per class. At $d = 20$ that is about a million numbers to estimate per class; at $d = 20,000$ (a modest vocabulary) it is hopeless. You would need more training examples than there are atoms in the observable universe to estimate them.

**Step 2: apply the chain rule exactly.** No approximation yet:


$$
\mathbf{P}(x₁, \dots, x_d | c) = \mathbf{P}(x₁ | c) \cdot  \mathbf{P}(x₂ | x₁, c) \cdot  \mathbf{P}(x₃ | x₁, x₂, c) \cdot  \dots
$$


**Step 3: make the naive assumption.** Assume each feature is conditionally independent of all the others **given the class**, so every conditioning set collapses:


$$
\mathbf{P}(x_j | x₁, \dots, x_{j-1}, c) = \mathbf{P}(x_j | c)
$$


**Step 4: the likelihood becomes a product.**


$$
\mathbf{P}(\mathbf{x} | c) = Π_{j=1}^{d} \mathbf{P}(x_j | c)
$$


**Step 5: count the parameters now.** One distribution per (feature, class) pair. With $d$ binary features and $k$ classes that is $d\cdot k$ numbers instead of $k(2^d - 1)$ — at $d = 20,000$ and $k = 2$ it is 40,000 numbers, each estimable from a single pass of counting. This is the whole trade.

**Step 6: assemble the classifier.**


$$
ĉ = argmax_c  \mathbf{P}(c) \cdot  Π_j \mathbf{P}(x_j | c)
$$


**Note precisely what is being assumed.** Conditional independence given the class is *not* the claim that the features are unrelated. "Free" and "money" are strongly correlated across a whole inbox; the assumption is only that *within the spam class* knowing an email contains "free" tells you nothing extra about whether it contains "money". That is still false, but it is a much weaker falsehood than plain independence, which is part of why the method survives.

### Why It Works Anyway

Three reasons, and they are the standard interview answer.

**Reason 1: classification needs the argmax, not the probability.** Write the two-class decision as a log-odds:


$$
\log  \mathbf{P}(c=1 | \mathbf{x}) / \mathbf{P}(c=0 | \mathbf{x}) = \log  \mathbf{P}(c=1)/\mathbf{P}(c=0) + \sum _j \log  \mathbf{P}(x_j | c=1)/\mathbf{P}(x_j | c=0)
$$


The decision is just the *sign* of this sum. If a piece of evidence is accidentally counted three times because three correlated features carry it, the sum is inflated by a factor of roughly three — but a positive number tripled is still positive. **The magnitude is wrong; the sign usually is not.** Zhang's 2004 paper "The Optimality of Naive Bayes" makes this precise: dependencies that are distributed evenly across classes cancel in the ratio.

**Reason 2: the estimates are low-variance.** Each $\mathbf{P}(x_j | c)$ is a one-dimensional count-based estimate with all $n_c$ examples of the class behind it. A model that estimated the full joint would have vastly lower bias and catastrophically higher variance ([Bias, Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md)). Naive Bayes sits at an extreme of that trade-off, which is exactly where you want to be when `d ≫ n`.

**Reason 3: with many weak features, the aggregate signal survives the noise.** Text is the ideal case — hundreds of individually feeble word-level cues, no one of them decisive, all pointing roughly the same way.

**And where it breaks:** when features are *exact duplicates* or near-duplicates (evidence counted $k$ times), and whenever you need the probability itself rather than the ranking. Both are measured later in this chapter.

### Multinomial Naive Bayes for Text

The **multinomial** variant models a document as a bag of word draws from a class-specific die with $\mathbf{V}$ faces, one per vocabulary word.

**Step 1: define the parameters.** For each class $c$ and word $\mathbf{w}$, $\theta _{c,\mathbf{w}} = \mathbf{P}(\mathbf{w} | c)$, with $\sum _w \theta _{c,\mathbf{w}} = 1$.

**Step 2: write the document likelihood.** A document $d$ with count `count(w, d)` of each word has


$$
\mathbf{P}(d | c) ∝ Π_w \theta _{c,\mathbf{w}}^{count(\mathbf{w}, d)}
$$


(The multinomial coefficient that would make this an exact probability does not depend on $c$, so it drops out of the argmax. scikit-learn omits it too.)

**Step 3: estimate $\theta $ by counting.** The maximum-likelihood estimate is the obvious one — the fraction of class-$c$ tokens that are word $\mathbf{w}$:


$$
\theta _{c,\mathbf{w}} = count(\mathbf{w}, c) / N_c        where N_c = \sum _w count(\mathbf{w}, c)
$$


**Step 4: estimate the prior by counting documents.** $\mathbf{P}(c) = n_c / n$.

### The Fully Worked Example

Eight training emails, labelled spam or ham. This corpus is used for every calculation in the rest of the chapter, including the code.

| # | document | label |
|---|---|---|
| 1 | `win money win` | spam |
| 2 | `free money now` | spam |
| 3 | `win free prize` | spam |
| 4 | `meeting tomorrow` | ham |
| 5 | `project report tomorrow` | ham |
| 6 | `money report meeting` | ham |
| 7 | `project meeting now` | ham |
| 8 | `report tomorrow` | ham |

**Step 1: build the vocabulary.** The distinct words are `free, meeting, money, now, prize, project, report, tomorrow, win` — so **$\mathbf{V} = 9$**.

**Step 2: compute the priors.** Three of the eight documents are spam:

- $\mathbf{P}(spam) = 3/8 = 0.375$
- $\mathbf{P}(ham) = 5/8 = 0.625$

**Step 3: count tokens per class.** Spam documents 1–3 contain $3 + 3 + 3 = 9$ tokens, so **$N_{spam} = 9$**. Ham documents 4–8 contain $2 + 3 + 3 + 3 + 2 = 13$ tokens, so **$N_{ham} = 13$**.

| word | count in spam | count in ham |
|---|---|---|
| free | 2 | 0 |
| meeting | 0 | 3 |
| money | 2 | 1 |
| now | 1 | 1 |
| prize | 1 | 0 |
| project | 0 | 2 |
| report | 0 | 3 |
| tomorrow | 0 | 3 |
| win | **3** | **0** |
| **total** | **9** | **13** |

**Step 4: classify the document `win money` — first without smoothing, to see the disaster.** The unsmoothed estimates are `P(win | ham) = 0/13 = 0`, so:

- spam: $0.375 \times  (3/9) \times  (2/9) = 0.375 \times  0.333333 \times  0.222222 = 0.027778$
- ham: $0.625 \times  (0/13) \times  (1/13) = 0.625 \times  0 \times  0.076923 = 0$

Normalizing gives $\mathbf{P}(spam | d) = 1.0$ exactly, and $\mathbf{P}(ham | d) = 0$. **One unseen word has vetoed an entire class.** Worse, the document `prize tomorrow` gives `0` under *both* classes — `prize` never appears in ham, `tomorrow` never appears in spam — and the normalization becomes $0/0$, which is undefined. This is not an edge case; with a real vocabulary it happens on almost every document.

**Step 5: fix it with Laplace (add-one) smoothing.** Pretend you saw every word one extra time in every class:


$$
\theta _{c,\mathbf{w}} = (count(\mathbf{w}, c) + \alpha ) / (N_c + \alpha \cdot \mathbf{V})
$$


with $\alpha  = 1$. The $\alpha \cdot \mathbf{V}$ in the denominator is what keeps the distribution summing to 1 — you added $\alpha $ to each of $\mathbf{V}$ words, so you added $\alpha \cdot \mathbf{V}$ in total. ($\alpha  = 1$ is **Laplace smoothing**; general $\alpha $ is **Lidstone smoothing**; $\alpha  < 1$ is common in practice for large vocabularies.)

The denominators become $N_{spam} + \mathbf{V} = 9 + 9 = 18$ and $N_{ham} + \mathbf{V} = 13 + 9 = 22$.

| word | $\mathbf{P}(\mathbf{w} \| spam)$ | value | $\mathbf{P}(\mathbf{w} \| ham)$ | value |
|---|---|---|---|---|
| free | (2+1)/18 | 0.166667 | (0+1)/22 | 0.045455 |
| meeting | (0+1)/18 | 0.055556 | (3+1)/22 | 0.181818 |
| money | (2+1)/18 | 0.166667 | (1+1)/22 | 0.090909 |
| now | (1+1)/18 | 0.111111 | (1+1)/22 | 0.090909 |
| prize | (1+1)/18 | 0.111111 | (0+1)/22 | 0.045455 |
| project | (0+1)/18 | 0.055556 | (2+1)/22 | 0.136364 |
| report | (0+1)/18 | 0.055556 | (3+1)/22 | 0.181818 |
| tomorrow | (0+1)/18 | 0.055556 | (3+1)/22 | 0.181818 |
| win | (3+1)/18 | 0.222222 | (0+1)/22 | 0.045455 |

Each column sums to 1.0 ✓. Note that no probability is zero any more, and note how gentle the correction is on well-attested words (`win` fell only from 0.3333 to 0.2222) versus how decisive it is on absent ones (`win` in ham rose from 0.0000 to 0.0455).

**Step 6: recompute the joint likelihood for `win money`.**

- spam: `P(spam) × P(win | spam) × P(money | spam) = 0.375 × 0.222222 × 0.166667 = 0.013889`
- ham: `P(ham) × P(win | ham) × P(money | ham) = 0.625 × 0.045455 × 0.090909 = 0.002583`

**Step 7: normalize.** The evidence is $\mathbf{P}(d) = 0.013889 + 0.002583 = 0.016472$, so:

- **`P(spam | win money) = 0.013889 / 0.016472 = 0.843206`**
- `P(ham | win money) = 0.002583 / 0.016472 = 0.156794`

The verdict is **spam**, with 84.3% confidence rather than the absurd 100% the unsmoothed version claimed.

**Step 8: read the decision as a sum of log-odds**, which shows exactly who voted for what:

| contribution | ratio | log |
|---|---|---|
| prior | $0.375 / 0.625 = 0.6$ | **−0.510826** (votes ham) |
| word `win` | $0.222222 / 0.045455 = 4.888889$ | **+1.586965** (votes spam, strongly) |
| word `money` | $0.166667 / 0.090909 = 1.833333$ | **+0.606136** (votes spam, mildly) |
| **total** | $0.6 \times  4.888889 \times  1.833333 = 5.377778$ | **+1.682275** |

Converting back: $\mathbf{P}(spam) = 5.377778 / (1 + 5.377778) = 0.843206$ ✓, matching Step 7 exactly. The word `win` alone carries almost three times the weight of `money`, and it more than overcomes the prior's preference for ham.

**Step 9: a document that goes the other way.** Classify `money tomorrow`:

- spam: $0.375 \times  (3/18) \times  (1/18) = 0.375 \times  0.166667 \times  0.055556 = 0.003472$
- ham: $0.625 \times  (2/22) \times  (4/22) = 0.625 \times  0.090909 \times  0.181818 = 0.010331$
- $\mathbf{P}(spam | d) = 0.003472 / (0.003472 + 0.010331) = 0.251559$ → **ham**

`money` still votes spam, but `tomorrow` (which appears three times in ham and never in spam) votes ham harder, and the prior agrees. This is the doctor weighing symptoms, made arithmetic.

### Working in Log Space

**Step 1: see the failure.** A 200-word document multiplies 200 numbers each around $10⁻^4$. The product is about `10⁻⁸⁰⁰`. IEEE double precision underflows to exactly `0.0` below roughly $10⁻^3⁰⁸$, so **both** class scores become `0.0` and the classifier returns $0/0$. This is a real bug, not a theoretical one — it appears in essentially every naive first implementation.

**Step 2: take logarithms.** $\log $ is strictly increasing, so it preserves the argmax, and it turns the product into a sum:


$$
\log  \mathbf{P}(c | \mathbf{x}) ∝ \log  \mathbf{P}(c) + \sum _j count(x_j) \cdot  \log  \mathbf{P}(x_j | c)
$$


**Step 3: check the magnitudes.** For `win money`: $\log  0.375 = -0.980829$, $\log  0.222222 = -1.504077$, $\log  0.166667 = -1.791759$, summing to **$-4.276666$** for spam. For ham: $-0.470004 - 3.091042 - 2.397895 = -5.958941$. Both comfortably representable, and spam wins because $-4.276666 > -5.958941$.

**Step 4: recover probabilities with the log-sum-exp trick.** To normalize without leaving log space, subtract the maximum before exponentiating:


$$
\mathbf{P}(c | \mathbf{x}) = \exp (sᶜ - m) / \sum _{c'} \exp (s^{c'} - m)      where m = max_c sᶜ
$$


Here $m = -4.276666$, so $\exp (0) = 1$ for spam and $\exp (-5.958941 + 4.276666) = \exp (-1.682275) = 0.185950$ for ham. Normalizing: $1 / 1.185950 = 0.843206$ ✓ — the same answer as Step 7, computed entirely safely. The subtraction guarantees the largest exponent is exactly `0`, so nothing can overflow and at most the negligible terms underflow.

Precompute $\log  \mathbf{P}(\mathbf{w} | c)$ once at training time and prediction is a sum of table lookups — which is why Naive Bayes prediction is essentially free.

### Gaussian Naive Bayes for Continuous Features

Counting works for words. For a continuous feature — height, income, latency — you cannot count, so you assume a parametric form. The standard choice is a **Gaussian per (feature, class) pair**.

**Step 1: write the likelihood.**


$$
\mathbf{P}(x_j | c) = (1 / \\sqrt {2\pi  \sigma ^2_{j,c}} ) \cdot  \exp ( -(x_j - \mu _{j,c})^2 / (2 \sigma ^2_{j,c}) )
$$


**Step 2: estimate the parameters.** The maximum-likelihood estimates are simply the class-conditional sample mean and variance: `μ_{j,c} = mean of feature j over class c`, `σ²_{j,c} = variance of feature j over class c` (dividing by $n_c$, not $n_c - 1$, which is what scikit-learn does).

**Step 3: worked example.** One feature: the fraction of characters in an email that are capitals. Five ham emails have values `0.05, 0.10, 0.15, 0.10, 0.20`; three spam emails have `0.30, 0.40, 0.50`. Priors are again 0.625 / 0.375.

- $\mu _ham = (0.05+0.10+0.15+0.10+0.20)/5 = 0.60/5 = 0.12$
- $\sigma ²_ham = (0.0049+0.0004+0.0009+0.0004+0.0064)/5 = 0.0130/5 = 0.0026$, so $\sigma _ham = 0.050990$
- $\mu _spam = (0.30+0.40+0.50)/3 = 1.20/3 = 0.40$
- $\sigma ²_spam = (0.01+0.00+0.01)/3 = 0.02/3 = 0.006667$, so $\sigma _spam = 0.081650$

**Step 4: evaluate the densities at $\mathbf{x} = 0.35$.**

For spam, the exponent is $-(0.35 - 0.40)² / (2 \times  0.006667) = -0.0025 / 0.013333 = -0.1875$, and the normalizing constant is $1 / (0.081650 \times  2.506628) = 4.886025$. So the density is $4.886025 \times  \exp (-0.1875) = 4.886025 \times  0.829029 = 4.050657$.

For ham, the exponent is $-(0.35 - 0.12)² / (2 \times  0.0026) = -0.0529 / 0.0052 = -10.173077$, and the constant is $1 / (0.050990 \times  2.506628) = 7.823902$. The density is $7.823902 \times  \exp (-10.173077) = 7.823902 \times  0.000038 = 0.000299$.

**Step 5: combine with the priors and normalize.**

- spam: $0.375 \times  4.050657 = 1.518996$
- ham: $0.625 \times  0.000299 = 0.000187$
- $\mathbf{P}(spam | \mathbf{x} = 0.35) = 1.518996 / 1.519183 = 0.999877$

**Step 6: sanity-check a value between the classes.** At $\mathbf{x} = 0.22$ the same arithmetic yields $\mathbf{P}(spam) = 0.184139$ — ham, but with real doubt, which is what you would hope for from a point sitting between $\mu _ham = 0.12$ and $\mu _spam = 0.40$. Note also that these densities exceed 1 (4.05 for spam); that is fine and expected — a *density* is not a probability, only its integral is.

**Two practical warnings.** First, if a feature has zero variance within a class (a constant column), the density is a division by zero; scikit-learn adds $var_{smoothing} \times  max(variance)$ with a default of $1e-9$ to every variance for exactly this reason. Second, Gaussian NB assumes each feature is unimodal and roughly symmetric within each class. Heavily skewed features should be transformed (a log transform is the usual fix — see [Data, Features and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md)) or discretized and handed to the multinomial variant instead.

### Which Variant? Bernoulli vs Multinomial vs Gaussian

| | **Bernoulli NB** | **Multinomial NB** | **Gaussian NB** |
|---|---|---|---|
| Feature type | binary (present / absent) | counts (or TF-IDF weights) | continuous real values |
| Per-feature model | one Bernoulli $p_{j,c}$ | one shared $\mathbf{V}$-face die per class | one Gaussian $(\mu , \sigma ²)$ per feature |
| Uses word *counts* | no — 5 occurrences = 1 | yes — 5 occurrences counts 5× | n/a |
| Penalizes *absent* words | **yes**, explicitly, via the $(1 - p)$ factor | no, absent words are simply skipped | n/a |
| Typical use | short texts, tweets, subject lines | documents, standard text baseline | tabular/sensor data, iris-style problems |
| sklearn class | `BernoulliNB` | `MultinomialNB` | `GaussianNB` |

The distinguishing detail is the row about absent words. Multinomial NB only looks at words that are *there*; Bernoulli NB multiplies in a factor for every vocabulary word that is *missing*, which makes it more informative on very short documents (where absence is meaningful) and worse on long ones (where absence is mostly noise). A common finding is that Bernoulli wins below roughly 30 tokens per document and multinomial wins above it. **`ComplementNB`** is a fourth variant worth knowing: it estimates each class's parameters from all the *other* classes' data and is markedly more robust on imbalanced text.

### Generative vs Discriminative: Naive Bayes and Logistic Regression

This pairing is one of the most reliable interview questions in classical ML, because the two models are related far more tightly than they look.

**Naive Bayes is generative.** It models $\mathbf{P}(\mathbf{x} | c)$ and $\mathbf{P}(c)$ — the full story of how data is produced — and derives $\mathbf{P}(c | \mathbf{x})$ through Bayes' theorem. Having a model of $\mathbf{P}(\mathbf{x} | c)$, you can literally sample new documents from it.

**[Logistic regression](02-logistic-regression.md) is discriminative.** It models $\mathbf{P}(c | \mathbf{x})$ directly, never claiming to know anything about how $\mathbf{x}$ arose, and it optimizes exactly the quantity used at decision time.

Now the surprise. Expand the Naive Bayes log-odds for binary features:


$$
\log  \mathbf{P}(c=1|\mathbf{x})/\mathbf{P}(c=0|\mathbf{x}) = \log  \mathbf{P}(c=1)/\mathbf{P}(c=0) + \sum _j x_j \cdot  \log ( \theta _{1,j} / \theta _{0,j} )
$$


That is $b + \sum _j w_j x_j$ — a **linear function of $\mathbf{x}$, with exactly the functional form of logistic regression.** Both models carve out a linear decision boundary in the same feature space. They differ only in how the weights are chosen: Naive Bayes sets $w_j = \log (\theta _{1,j}/\theta _{0,j})$ by independent counting, logistic regression finds the $\mathbf{w}$ that minimizes log loss jointly.

| | **Naive Bayes** | **Logistic Regression** |
|---|---|---|
| Models | $\mathbf{P}(\mathbf{x} \| c)$ and $\mathbf{P}(c)$ (generative) | $\mathbf{P}(c \| \mathbf{x})$ (discriminative) |
| Weights come from | counting, one feature at a time | joint numerical optimization |
| Training cost | one pass, closed form | iterative (L-BFGS / SGD) |
| Correlated features | double-counted → overconfident | down-weighted automatically |
| Small `n` | usually better | overfits |
| Large `n` | plateaus at a higher error | converges to a lower error |
| Calibration | poor | good |
| Incremental updates | trivial ($partial_{fit}$) | needs refitting or SGD |

Ng and Jordan's 2001 result is the compact summary: **Naive Bayes has higher asymptotic error but approaches it much faster.** The generative model's extra assumptions act as a strong prior — they hurt once you have enough data to do better, and they help enormously when you do not. The crossover in their experiments is often somewhere around $\mathbf{O}(\log  d)$ examples. That is the honest reason to reach for Naive Bayes: not because it is more accurate, but because it is accurate *sooner*.

### The Calibration Problem

Naive Bayes' probabilities are, bluntly, not probabilities. When correlated features each contribute their own log-odds term, the sum is inflated and the sigmoid saturates. In this chapter's measured experiment on a 30-feature medical dataset, Gaussian NB pushed **91.23% of all its test predictions past 0.9999 or below 0.0001**, and among the 104 predictions it made at an average confidence of 0.9998, only **95.19%** were actually correct. The AUC was an excellent 0.9768; the log loss was a terrible 1.0899.

The practical consequences:

- **Use `predict` and rankings freely.** Accuracy, AUC and top-$k$ retrieval are all fine.
- **Do not threshold $predict_{proba}$ at a business-meaningful value**, and never feed it into an expected-cost calculation. "Block if $\mathbf{P}(spam) > 0.99$" means nothing here.
- **If you need probabilities, calibrate.** `CalibratedClassifierCV` with $method="isotonic"$ or $"\text{sigmoid} "$ fits a monotone correction on held-out data. Since the ranking is already good, calibration usually works very well — see [Evaluating Models](../02-ml-foundations/04-evaluating-models.md).

## Where This Is Used in Machine Learning

**Spam filtering — the original killer app.** Paul Graham's 2002 essay "A Plan for Spam" popularized Bayesian filtering, and the technique underpinned SpamAssassin, Mozilla's junk filter, and a generation of mail servers. The properties that made it right were not accuracy alone: it trains in one pass, updates per-user from a single "mark as spam" click, and gives a per-word explanation of every decision ("this was flagged mostly because of `viagra` and `unsubscribe`"). Modern filters have moved on, but the shape of the solution has not.

**Text classification baselines everywhere.** Sentiment, topic labelling, language identification, intent routing, content moderation triage. `TfidfVectorizer` + `MultinomialNB` remains the standard "what does a five-line model get?" number, and the honest answer is often "within a few points of the transformer, at a millionth of the cost". Wang and Manning's **NBSVM** — Naive Bayes log-count ratios used as features for a linear SVM ([Support Vector Machines](06-support-vector-machines.md)) — was state of the art on sentiment benchmarks for years and is still a brutally strong baseline.

**Medical and diagnostic screening.** The prior/likelihood/posterior decomposition maps directly onto prevalence, test sensitivity and post-test probability, and Naive Bayes is used as a first-pass triage model where interpretability and speed matter more than the last point of accuracy.

**Real-time and streaming systems.** $partial_{fit}$ allows genuine online learning: no stored gradients, no revisiting old data, and constant memory. For high-throughput filtering (ad fraud, log anomaly triage, first-stage retrieval) this is a real operational advantage.

**As a component, not the whole model.** Naive Bayes features feed larger stacks; NB is the standard cheap first stage of a cascade (kill 95% of obvious negatives, hand the rest to something expensive); and NB is a routine sanity check that a labelling pipeline works at all before anyone spends a GPU-week.

**Where it is the wrong choice.** When features are strongly redundant (the assumption's failure becomes a real accuracy cost, not just a calibration one). When you need well-calibrated probabilities without a calibration step. When feature *interactions* carry the signal — Naive Bayes cannot represent XOR, ever, at any sample size, because it has no term that couples two features; use a [tree ensemble](05-ensemble-methods.md). And when `n` is large: with plenty of data, logistic regression or gradient boosting will simply be better.

## Diagrams

**Diagram 1: Bayes' theorem applied to classification** — the flow from priors and likelihoods to a normalized posterior, with the real numbers from the worked example.

```mermaid
flowchart TD
    D["INPUT DOCUMENT<br/>d = 'win money'"]
    P0["PRIORS P(c)<br/>count the documents<br/>spam 3/8 = 0.375<br/>ham  5/8 = 0.625<br/>(before looking at any word)"]
    L0["LIKELIHOODS P(d | c)<br/>how plausible is this text<br/>IF the class were c?<br/>estimated by counting tokens,<br/>then Laplace-smoothed"]
    D --> L0
    P0 --> J1["JOINT for SPAM<br/>P(spam) x P(win|spam) x P(money|spam)<br/>0.375 x 0.222222 x 0.166667<br/>= 0.013889"]
    L0 --> J1
    P0 --> J2["JOINT for HAM<br/>P(ham) x P(win|ham) x P(money|ham)<br/>0.625 x 0.045455 x 0.090909<br/>= 0.002583"]
    L0 --> J2
    J1 --> E["EVIDENCE P(d) = sum of the joints<br/>0.013889 + 0.002583 = 0.016472<br/><br/>It is the SAME number for every class,<br/>so it cannot change the argmax --<br/>drop it to decide, keep it to report<br/>a probability."]
    J2 --> E
    E --> POST["POSTERIORS P(c | d)<br/>spam 0.013889 / 0.016472 = 0.843206<br/>ham  0.002583 / 0.016472 = 0.156794<br/>sum = 1.000000"]
    POST --> DEC["DECISION: argmax -&gt; SPAM<br/>84.3% posterior, not the 100%<br/>an unsmoothed model would claim."]
    POST --> LOG["THE SAME THING IN LOG-ODDS<br/>prior     log(0.375/0.625) = -0.510826<br/>word win  log(4.888889)    = +1.586965<br/>word money log(1.833333)   = +0.606136<br/>total                      = +1.682275<br/>sigmoid(1.682275) = 0.843206 (matches)"]
```

**Diagram 2: the conditional independence assumption**, drawn as the graph it actually is, plus what it costs.

```mermaid
flowchart TD
    C["CLASS c<br/>the single common cause.<br/>Everything the features share<br/>is assumed to flow through here."]
    C --> X1["x1 = 'win'<br/>P(win | c)"]
    C --> X2["x2 = 'money'<br/>P(money | c)"]
    C --> X3["x3 = 'free'<br/>P(free | c)"]
    C --> X4["x4 = 'meeting'<br/>P(meeting | c)"]
    X1 --- N["NO EDGES BETWEEN FEATURES.<br/>That absence IS the naive assumption:<br/>P(x1,x2,x3,x4 | c) = P(x1|c)P(x2|c)P(x3|c)P(x4|c)<br/><br/>It is NOT 'the features are independent' --<br/>it is 'they are independent ONCE YOU KNOW c'."]
    X2 --- N
    X3 --- N
    X4 --- N
    N --> COST["PARAMETER COUNT, d binary features, k classes<br/>full joint : k(2^d - 1)   -- d=20 is ~2 million<br/>naive      : k x d        -- d=20 is 40<br/>d = 20000 words: 40000 numbers, one counting pass."]
    N --> TRUTH["IS IT TRUE? NO.<br/>'free' and 'money' co-occur inside spam.<br/>'New' and 'York' are not independent given<br/>ANY class. The assumption is simply false."]
    TRUTH --> WHY["SO WHY DOES IT WORK?<br/>1. The decision is the SIGN of a sum of<br/>   log-odds. Triple-counting evidence<br/>   triples a positive number -- still positive.<br/>2. Each P(x_j | c) is a 1-D count estimate<br/>   with the whole class behind it: low variance.<br/>3. Text has hundreds of weak cues that mostly<br/>   agree, so the aggregate survives the noise."]
    WHY --> MEAS["MEASURED IN THIS CHAPTER<br/>same corpus, each concept written as k synonyms<br/>that ALWAYS co-occur (so evidence counts k times)<br/>            AUC      log loss<br/>k = 1     0.6657      0.6182<br/>k = 3     0.6657      0.7659<br/>RANKING IDENTICAL. CALIBRATION WRECKED.<br/>That is the whole story of 'naive'."]
```

**Diagram 3: the worked decision, word by word**, including what smoothing rescues.

```mermaid
flowchart TD
    T["TRAINING CORPUS<br/>3 spam docs, 9 tokens<br/>5 ham docs, 13 tokens<br/>vocabulary V = 9"]
    T --> RAW["RAW COUNTS<br/>win : spam 3, ham 0<br/>money: spam 2, ham 1"]
    RAW --> NOSM["WITHOUT SMOOTHING<br/>P(win | ham) = 0/13 = 0<br/>ham joint = 0.625 x 0 x 0.076923 = 0<br/>-&gt; P(spam) = 1.000000 EXACTLY<br/><br/>One unseen word VETOES a whole class.<br/>And 'prize tomorrow' is 0 under BOTH<br/>classes -&gt; 0/0, undefined. Fatal."]
    RAW --> SM["LAPLACE SMOOTHING, alpha = 1<br/>theta = (count + 1) / (N_c + V)<br/>denominators: spam 9+9 = 18, ham 13+9 = 22<br/>P(win|spam)  = 4/18 = 0.222222<br/>P(win|ham)   = 1/22 = 0.045455<br/>P(money|spam)= 3/18 = 0.166667<br/>P(money|ham) = 2/22 = 0.090909"]
    SM --> LOGS["EVALUATE IN LOG SPACE<br/>(a 200-word doc underflows to 0.0 otherwise)<br/>spam: -0.980829 -1.504077 -1.791759 = -4.276666<br/>ham : -0.470004 -3.091042 -2.397895 = -5.958941"]
    LOGS --> LSE["LOG-SUM-EXP NORMALIZATION<br/>m = max = -4.276666<br/>exp(0) = 1 ; exp(-1.682275) = 0.185950<br/>P(spam) = 1 / 1.185950 = 0.843206"]
    LSE --> OUT1["'win money'   -&gt; SPAM, P = 0.843206"]
    LSE --> OUT2["'money tomorrow'<br/>spam 0.375 x 0.166667 x 0.055556 = 0.003472<br/>ham  0.625 x 0.090909 x 0.181818 = 0.010331<br/>-&gt; HAM, P(spam) = 0.251559<br/>'tomorrow' (3 in ham, 0 in spam) outvotes 'money'."]
    SM --> ALPHA["ALPHA IS A REGULARIZER<br/>measured P(spam | 'win money'):<br/>alpha = 0.01 -&gt; 0.998660<br/>alpha = 0.1  -&gt; 0.985916<br/>alpha = 1.0  -&gt; 0.843206<br/>alpha = 5.0  -&gt; 0.563713<br/>alpha = 100  -&gt; 0.386361 (-&gt; the prior 0.375)<br/>Large alpha washes the data out entirely."]
```

## From-Scratch Implementation

Multinomial Naive Bayes in pure Python — no NumPy, no scikit-learn, just dictionaries and $math.\log $. Everything the chapter derived by hand is here: counting, smoothing, log-space scoring, and log-sum-exp normalization.

```python
import math
from collections import Counter

# Pure Python -- no ML libraries. Multinomial Naive Bayes for text.

TRAIN = [
    ("win money win",            "spam"),
    ("free money now",           "spam"),
    ("win free prize",           "spam"),
    ("meeting tomorrow",         "ham"),
    ("project report tomorrow",  "ham"),
    ("money report meeting",     "ham"),
    ("project meeting now",      "ham"),
    ("report tomorrow",          "ham"),
]


class MultinomialNaiveBayes:
    """P(c | d) proportional to P(c) * prod_w P(w | c)^count(w, d), in log space."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha                      # Laplace / Lidstone smoothing

    def fit(self, docs, labels):
        n = len(docs)
        self.classes_ = sorted(set(labels))
        self.vocab_ = sorted({w for d in docs for w in d.split()})
        V = len(self.vocab_)

        self.log_prior_ = {}
        self.log_lik_ = {}                      # class -> {word: log P(w|c)}
        self.total_ = {}
        self.counts_ = {}
        for c in self.classes_:
            docs_c = [d for d, y in zip(docs, labels) if y == c]
            self.log_prior_[c] = math.log(len(docs_c) / n)
            counts = Counter(w for d in docs_c for w in d.split())
            total = sum(counts.values())
            self.counts_[c], self.total_[c] = counts, total
            denom = total + self.alpha * V
            self.log_lik_[c] = {
                w: (math.log((counts[w] + self.alpha) / denom)
                    if counts[w] + self.alpha > 0 else -math.inf)
                for w in self.vocab_}
        return self

    def joint_log_likelihood(self, doc):
        """log P(c) + sum_w count(w) * log P(w|c), for each class. UNNORMALIZED."""
        out = {}
        for c in self.classes_:
            s = self.log_prior_[c]
            for w, k in Counter(doc.split()).items():
                if w in self.vocab_:            # unseen words are simply dropped
                    s += k * self.log_lik_[c][w]
            out[c] = s
        return out

    def predict_proba(self, doc):
        """Normalize the log-joints with the log-sum-exp trick."""
        jll = self.joint_log_likelihood(doc)
        m = max(jll.values())
        if m == -math.inf:                      # every class impossible
            return {c: float('nan') for c in self.classes_}
        exps = {c: math.exp(v - m) for c, v in jll.items()}
        Z = sum(exps.values())
        return {c: e / Z for c, e in exps.items()}

    def predict(self, doc):
        jll = self.joint_log_likelihood(doc)
        return max(jll, key=jll.get)


docs, labels = zip(*TRAIN)
nb = MultinomialNaiveBayes(alpha=1.0).fit(docs, labels)

print(f"vocabulary (V = {len(nb.vocab_)}): {' '.join(nb.vocab_)}")
for c in nb.classes_:
    print(f"  {c:<4}  docs {labels.count(c)}  prior {math.exp(nb.log_prior_[c]):.4f}  "
          f"tokens N_{c} = {nb.total_[c]}")

print("\nsmoothed word likelihoods P(w | c) = (count + 1) / (N_c + V)")
print(f"{'word':<9} {'spam ct':>8} {'P(w|spam)':>11} {'ham ct':>8} {'P(w|ham)':>10}")
for w in nb.vocab_:
    print(f"{w:<9} {nb.counts_['spam'][w]:>8} "
          f"{math.exp(nb.log_lik_['spam'][w]):>11.6f} "
          f"{nb.counts_['ham'][w]:>8} {math.exp(nb.log_lik_['ham'][w]):>10.6f}")

print("\nclassifying test documents (log space)")
for d in ["win money", "money tomorrow", "free prize now", "report meeting"]:
    jll = nb.joint_log_likelihood(d)
    p = nb.predict_proba(d)
    print(f"  '{d}'")
    print(f"     log-joint  spam {jll['spam']:9.6f}   ham {jll['ham']:9.6f}"
          f"   -> {nb.predict(d).upper()}")
    print(f"     posterior  spam {p['spam']:.6f}   ham {p['ham']:.6f}")

print("\nwhat happens WITHOUT smoothing (alpha = 0)")
nb0 = MultinomialNaiveBayes(alpha=0.0).fit(docs, labels)
for d in ["win money", "prize tomorrow"]:
    jll, p = nb0.joint_log_likelihood(d), nb0.predict_proba(d)
    print(f"  '{d}': log-joint spam {jll['spam']:.6f}  ham {jll['ham']}  "
          f"-> P(spam) = {p['spam']}")

print("\nwhy log space: a 400-word document, product vs sum")
long_doc = " ".join(["money", "report", "meeting", "tomorrow"] * 100)
prod = 1.0
for c in ["spam", "ham"]:
    prod = math.exp(nb.log_prior_[c])
    for w in long_doc.split():
        prod *= math.exp(nb.log_lik_[c][w])
    print(f"  {c:<4}: naive product = {prod:.6e}      log-joint = "
          f"{nb.joint_log_likelihood(long_doc)[c]:.4f}")
print(f"  posterior via log-sum-exp: {nb.predict_proba(long_doc)}")
```

Output:


$$
vocabulary (\mathbf{V} = 9): free meeting money now prize project report tomorrow win
  ham   docs 5  prior 0.6250  tokens N_{ham} = 13
  spam  docs 3  prior 0.3750  tokens N_{spam} = 9

smoothed word likelihoods \mathbf{P}(\mathbf{w} | c) = (count + 1) / (N_c + \mathbf{V})
word       spam ct   \mathbf{P}(\mathbf{w}|spam)   ham ct   \mathbf{P}(\mathbf{w}|ham)
free             2    0.166667        0   0.045455
meeting          0    0.055556        3   0.181818
money            2    0.166667        1   0.090909
now              1    0.111111        1   0.090909
prize            1    0.111111        0   0.045455
project          0    0.055556        2   0.136364
report           0    0.055556        3   0.181818
tomorrow         0    0.055556        3   0.181818
win              3    0.222222        0   0.045455

classifying test documents (\log  space)
  'win money'
     \log -joint  spam -4.276666   ham -5.958941   -> SPAM
     posterior  spam 0.843206   ham 0.156794
  'money tomorrow'
     \log -joint  spam -5.662960   ham -4.572647   -> HAM
     posterior  spam 0.251559   ham 0.748441
  'free prize now'
     \log -joint  spam -7.167038   ham -9.049984   -> SPAM
     posterior  spam 0.867949   ham 0.132051
  'report meeting'
     \log -joint  spam -6.761573   ham -3.879500   -> HAM
     posterior  spam 0.053047   ham 0.946953

what happens WITHOUT smoothing (alpha = 0)
  'win money': \log -joint spam -3.583519  ham -inf  -> \mathbf{P}(spam) = 1.0
  'prize tomorrow': \log -joint spam -inf  ham -inf  -> \mathbf{P}(spam) = nan

why \log  space: a 400-word document, product vs sum
  spam: naive product = 0.000000e+00      \log -joint = -1047.2683
  ham : naive product = 0.000000e+00      \log -joint = -751.6840
  posterior via \log -sum-\exp : {'ham': 1.0, 'spam': 4.25941587432072e-129}
$$


**Reading the output.** Four things, in order of importance.

1. **Every hand-computed number is reproduced exactly.** The smoothed table matches Step 5 of the derivation cell for cell (`P(win | spam) = 0.222222`, `P(win | ham) = 0.045455`); the log-joints for `win money` are $-4.276666$ and $-5.958941$ as in the log-space section; and the posterior is **0.843206**, the number from Step 7. The two additional documents behave as the model's word statistics predict: `free prize now` scores 0.867949 spam (all three words lean spam), and `report meeting` scores 0.053047 — the most confident ham verdict of the four, since both words appear three times in ham and never in spam.

2. **The unsmoothed model is not merely miscalibrated, it is broken.** `win money` returns $\mathbf{P}(spam) = 1.0$ on the strength of a single word ham happens never to have used — a probability of exactly one, from eight training documents. And `prize tomorrow` returns **`nan`**: `prize` is impossible under ham, `tomorrow` is impossible under spam, both log-joints are $-inf$, and the normalization is $0/0$. **This is why smoothing is not optional.** It is the difference between a working classifier and a crash.

3. **The underflow demonstration is unambiguous.** Multiplying the per-word probabilities for a 400-token document gives $0.000000e+00$ for *both* classes — the true values are around $10⁻^4^55$ and $10⁻^3^26$, far below the $\approx 10⁻³⁰⁸$ floor of a float64. In log space the same quantities are $-1047.2683$ and $-751.6840$, perfectly ordinary numbers, and log-sum-exp turns them into $\mathbf{P}(spam) = 4.26e-129$. A naive implementation would have compared `0.0` with `0.0` and returned whichever class happened to be first.

4. **That $4.26e-129$ is also the calibration problem in miniature.** The document is 400 tokens of four words drawn from the ham-leaning part of the vocabulary; a sensible model would say "very probably ham". Naive Bayes says the odds against spam are $10¹^2⁸$ to one, because it multiplied 400 mildly ham-leaning factors as if each were independent fresh evidence. The *decision* is right. The *number* is science fiction.

## Library Implementation

The same corpus through scikit-learn's `CountVectorizer` and `MultinomialNB`, then a controlled experiment that isolates exactly what the independence assumption costs.

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score

TRAIN = ["win money win", "free money now", "win free prize",
         "meeting tomorrow", "project report tomorrow", "money report meeting",
         "project meeting now", "report tomorrow"]
y = np.array([1, 1, 1, 0, 0, 0, 0, 0])          # 1 = spam
TEST = ["win money", "money tomorrow", "free prize now", "report meeting"]

vec = CountVectorizer()
X = vec.fit_transform(TRAIN)
nb = MultinomialNB(alpha=1.0).fit(X, y)

print("vocabulary:", list(vec.get_feature_names_out()))
print("class priors ->", np.round(np.exp(nb.class_log_prior_), 4), "(ham, spam)")
print("\nfeature_log_prob_ exponentiated == P(w | c):")
print(f"{'word':<9} {'P(w|ham)':>10} {'P(w|spam)':>11}")
theta = np.exp(nb.feature_log_prob_)
for j, w in enumerate(vec.get_feature_names_out()):
    print(f"{w:<9} {theta[0, j]:>10.6f} {theta[1, j]:>11.6f}")

Xt = vec.transform(TEST)
jll = nb._joint_log_likelihood(Xt)
proba = nb.predict_proba(Xt)
print(f"\n{'document':<16} {'logjoint ham':>13} {'logjoint spam':>14} {'P(spam)':>9}  label")
for i, d in enumerate(TEST):
    print(f"{d:<16} {jll[i, 0]:>13.6f} {jll[i, 1]:>14.6f} {proba[i, 1]:>9.6f}  "
          f"{'SPAM' if proba[i, 1] > 0.5 else 'HAM'}")

print("\neffect of the smoothing parameter alpha on P(spam | 'win money'):")
for a in [1e-10, 0.01, 0.1, 0.5, 1.0, 5.0, 100.0]:
    m = MultinomialNB(alpha=a).fit(X, y)
    print(f"  alpha = {a:<8} P(spam) = {m.predict_proba(vec.transform(['win money']))[0, 1]:.8f}")

# ---- Gaussian NB on one continuous feature -----------------------------
caps = np.array([0.05, 0.10, 0.15, 0.10, 0.20, 0.30, 0.40, 0.50]).reshape(-1, 1)
yg = np.array([0, 0, 0, 0, 0, 1, 1, 1])
g = GaussianNB().fit(caps, yg)
print("\nGaussianNB on 'fraction of capital letters':")
print(f"  means     ham {g.theta_[0, 0]:.4f}    spam {g.theta_[1, 0]:.4f}")
print(f"  variances ham {g.var_[0, 0]:.6f}  spam {g.var_[1, 0]:.6f}")
print(f"  P(spam | x = 0.35) = {g.predict_proba([[0.35]])[0, 1]:.6f}")
print(f"  P(spam | x = 0.22) = {g.predict_proba([[0.22]])[0, 1]:.6f}")

# ---- a bigger corpus, generated twice: once obeying the independence ----
# ---- assumption, once violating it --------------------------------------
def make_corpus(k, seed=0, n_docs=4000, n_concepts=40, doc_len=6):
    """Each doc draws doc_len latent concepts; each concept is WRITTEN OUT as k
    synonyms that always co-occur. k = 1 satisfies conditional independence;
    k = 3 violates it badly (every piece of evidence is counted three times)."""
    rng = np.random.default_rng(seed)
    base = rng.dirichlet(np.full(n_concepts, 1.0))
    p0 = 0.85 * base + 0.15 * rng.dirichlet(np.full(n_concepts, 1.0))
    p1 = 0.85 * base + 0.15 * rng.dirichlet(np.full(n_concepts, 1.0))
    p0, p1 = p0 / p0.sum(), p1 / p1.sum()
    labels = (rng.random(n_docs) < 0.4).astype(int)
    corpus = [" ".join(f"w{c}_{s}"
                       for c in rng.choice(n_concepts, size=doc_len,
                                           p=(p1 if lab else p0))
                       for s in range(k))
              for lab in labels]
    return corpus, labels


models = {"MultinomialNB": MultinomialNB(),
          "BernoulliNB": BernoulliNB(),
          "LogisticRegression": LogisticRegression(max_iter=2000)}

for k, tag in [(1, "independence HOLDS"), (3, "independence VIOLATED")]:
    corpus, labels = make_corpus(k)
    Xb = CountVectorizer().fit_transform(corpus)
    tr, te = slice(0, 3000), slice(3000, 4000)
    ytr, yte = labels[tr], labels[te]
    print(f"\n=== k = {k} synonyms per concept: {tag} "
          f"({Xb.shape[1]} words, {6 * k} tokens/doc) ===")
    print(f"{'model':<22} {'acc':>7} {'AUC':>7} {'logloss':>9} {'Brier':>8}")
    probs = {}
    for name, m in models.items():
        m.fit(Xb[tr], ytr)
        p = m.predict_proba(Xb[te])[:, 1]
        probs[name] = p
        print(f"{name:<22} {accuracy_score(yte, p > 0.5):>7.4f} "
              f"{roc_auc_score(yte, p):>7.4f} "
              f"{log_loss(yte, p):>9.4f} {brier_score_loss(yte, p):>8.4f}")
    print(f"  calibration  {'P(spam) bin':<14} {'n':>5} {'mean pred':>10} {'actual':>8}")
    for name in ["MultinomialNB", "LogisticRegression"]:
        p = probs[name]
        for lo, hi in [(0.0, 0.01), (0.01, 0.5), (0.5, 0.99), (0.99, 1.0001)]:
            sel = (p >= lo) & (p < hi)
            if sel.sum():
                print(f"  {name:<12} [{lo:.2f}, {min(hi, 1.0):.2f})".ljust(28)
                      + f" {sel.sum():>5} {p[sel].mean():>10.4f} "
                        f"{yte[sel].mean():>8.4f}")
```

Output:

```
vocabulary: ['free', 'meeting', 'money', 'now', 'prize', 'project', 'report', 'tomorrow', 'win']
class priors -> [0.625 0.375] (ham, spam)

feature_log_prob_ exponentiated == P(w | c):
word        P(w|ham)   P(w|spam)
free        0.045455    0.166667
meeting     0.181818    0.055556
money       0.090909    0.166667
now         0.090909    0.111111
prize       0.045455    0.111111
project     0.136364    0.055556
report      0.181818    0.055556
tomorrow    0.181818    0.055556
win         0.045455    0.222222

document          logjoint ham  logjoint spam   P(spam)  label
win money            -5.958941      -4.276666  0.843206  SPAM
money tomorrow       -4.572647      -5.662960  0.251559  HAM
free prize now       -9.049984      -7.167038  0.867949  SPAM
report meeting       -3.879500      -6.761573  0.053047  HAM

effect of the smoothing parameter alpha on P(spam | 'win money'):
  alpha = 1e-10    P(spam) = 1.00000000
  alpha = 0.01     P(spam) = 0.99866010
  alpha = 0.1      P(spam) = 0.98591552
  alpha = 0.5      P(spam) = 0.92164660
  alpha = 1.0      P(spam) = 0.84320557
  alpha = 5.0      P(spam) = 0.56371340
  alpha = 100.0    P(spam) = 0.38636140

GaussianNB on 'fraction of capital letters':
  means     ham 0.1200    spam 0.4000
  variances ham 0.002600  spam 0.006667
  P(spam | x = 0.35) = 0.999877
  P(spam | x = 0.22) = 0.184139

=== k = 1 synonyms per concept: independence HOLDS (40 words, 6 tokens/doc) ===
model                      acc     AUC   logloss    Brier
MultinomialNB           0.6460  0.6657    0.6182   0.2156
BernoulliNB             0.6510  0.6675    0.6193   0.2159
LogisticRegression      0.6420  0.6610    0.6210   0.2169
  calibration  P(spam) bin        n  mean pred   actual
  MultinomialNB [0.01, 0.50)   767     0.3348   0.3377
  MultinomialNB [0.50, 0.99)   231     0.6502   0.5887
  MultinomialNB [0.99, 1.00)     2     0.9931   1.0000
  LogisticRegression [0.01, 0.50)   753     0.3343   0.3373
  LogisticRegression [0.50, 0.99)   246     0.6416   0.5772
  LogisticRegression [0.99, 1.00)     1     0.9927   1.0000

=== k = 3 synonyms per concept: independence VIOLATED (120 words, 18 tokens/doc) ===
model                      acc     AUC   logloss    Brier
MultinomialNB           0.6280  0.6657    0.7659   0.2508
BernoulliNB             0.6280  0.6675    0.7737   0.2516
LogisticRegression      0.6400  0.6606    0.6212   0.2170
  calibration  P(spam) bin        n  mean pred   actual
  MultinomialNB [0.00, 0.01)    33     0.0064   0.1212
  MultinomialNB [0.01, 0.50)   598     0.2104   0.3278
  MultinomialNB [0.50, 0.99)   320     0.7297   0.4844
  MultinomialNB [0.99, 1.00)    49     0.9974   0.8571
  LogisticRegression [0.01, 0.50)   753     0.3326   0.3386
  LogisticRegression [0.50, 0.99)   245     0.6451   0.5714
  LogisticRegression [0.99, 1.00)     2     0.9935   1.0000
```

**Reading the output.** Five results.

**1. scikit-learn agrees with the hand computation to every printed digit.** $feature_{\log }_prob_$ exponentiated is the Step-5 table exactly (`P(win | spam) = 0.222222`, $\mathbf{P}(tomorrow | ham) = 0.181818$), the log-joints are $-4.276666$ / $-5.958941$, and $predict_{proba}$ returns **0.843206**. This is worth internalizing: `MultinomialNB` uses $alpha = 1.0$ by default and fits the prior from class frequencies ($fit_{prior}=True$), which is precisely the model derived above. If you ever get a mismatch between hand arithmetic and sklearn, it is almost always one of those two settings, or the fact that sklearn omits the multinomial coefficient (which cannot affect the posterior).

**2. `alpha` is a regularization dial, and its range of effect is enormous.** As $alpha \rightarrow  0$ the posterior goes to a hard **1.00000000** — the zero-probability catastrophe. At $alpha = 1.0$ it is 0.843206. At $alpha = 100$ it has collapsed to **0.386361**, essentially the prior 0.375: massive smoothing drowns the counts and the model stops listening to the data at all. The right value depends on vocabulary size and corpus size, and `alpha` belongs in your cross-validation grid — for large text corpora, values well below 1 (0.01–0.1) usually win, because $\alpha \cdot \mathbf{V}$ with $\mathbf{V} = 50,000$ is otherwise a huge amount of fictitious data.

**3. Gaussian NB reproduces the hand-worked continuous example**: means 0.1200 / 0.4000, variances 0.002600 / 0.006667 (the maximum-likelihood estimates, dividing by $n_c$), and $\mathbf{P}(spam | \mathbf{x} = 0.35) = 0.999877$, matching Step 5 of that derivation. The nearby point $\mathbf{x} = 0.22$ gives 0.184139 — the model does express doubt between the classes, it is just extremely quick to stop doing so.

**4. The controlled experiment isolates the cost of the naive assumption, and the result is sharp.** The two corpora encode *identical* information; the only difference is that at $k = 3$ every latent concept is written out as three synonyms that always appear together, so Naive Bayes counts each piece of evidence three times.

| | AUC (ranking) | log loss (calibration) | Brier |
|---|---|---|---|
| $k = 1$, assumption holds | 0.6657 | **0.6182** | 0.2156 |
| $k = 3$, assumption violated | **0.6657** | **0.7659** | 0.2508 |

**The AUC is identical to four decimal places.** Triple-counting every feature applied the same monotone inflation to every document's log-odds, which cannot reorder them — so the ranking is untouched. Log loss, which cares about the actual values, deteriorated by 24%. This is the chapter's central claim, measured: **the independence assumption costs you calibration, not ranking.** Accuracy fell only slightly (0.6460 → 0.6280) and only because the fixed 0.5 threshold sits in a now-distorted place.

**5. The calibration bins make the damage visible.** At $k = 1$, Naive Bayes is well behaved — in the `[0.01, 0.50)` bin it predicts 0.3348 on average and 0.3377 of those documents are actually spam, an error of a third of a percentage point. At $k = 3$ the same model predicts **0.7297** for the `[0.50, 0.99)` bin where the true rate is **0.4844** — it claims 73% confidence in cases it gets right less than half the time — and in the `[0.00, 0.01)` bin it says 0.0064 where the truth is 0.1212, understating by a factor of nineteen. Logistic regression, meanwhile, is barely affected (log loss 0.6210 → 0.6212), because fitting the weights jointly lets it discover the redundancy and split one feature's worth of weight across the three synonyms. That contrast — same data, same linear form, wildly different probability quality — is the clearest statement of what "discriminative" buys you.

## Exercises

1. **Hand-compute the posteriors for a new corpus.** Training set: spam = {`cheap pills cheap`, `cheap watches now`}, ham = {`team lunch`, `lunch tomorrow team`, `team meeting now`}. Using Laplace smoothing with $\alpha  = 1$, compute (a) the vocabulary size and the priors, (b) $\mathbf{P}(spam | "cheap lunch")$, (c) $\mathbf{P}(spam | "cheap pills now")$, and (d) what happens to (b) without smoothing.

   **Answer.**

   *Step 1 — vocabulary.* The distinct words are `cheap, lunch, meeting, now, pills, team, tomorrow, watches`, so **$\mathbf{V} = 8$**.

   *Step 2 — priors.* Two of the five documents are spam: $\mathbf{P}(spam) = 2/5 = 0.4$, $\mathbf{P}(ham) = 3/5 = 0.6$.

   *Step 3 — token counts.* Spam: $3 + 3 = 6$ tokens, so $N_{spam} = 6$, with `cheap` 3, `pills` 1, `watches` 1, `now` 1. Ham: $2 + 3 + 3 = 8$ tokens, so $N_{ham} = 8$, with `team` 3, `lunch` 2, `tomorrow` 1, `now` 1, `meeting` 1.

   *Step 4 — smoothed denominators.* $N_{spam} + \mathbf{V} = 6 + 8 = 14$ and $N_{ham} + \mathbf{V} = 8 + 8 = 16$.

   *Step 5 — the four probabilities needed for (b).*
   - $\mathbf{P}(cheap | spam) = (3+1)/14 = 4/14 = 0.285714$
   - $\mathbf{P}(lunch | spam) = (0+1)/14 = 1/14 = 0.071429$
   - $\mathbf{P}(cheap | ham) = (0+1)/16 = 1/16 = 0.062500$
   - $\mathbf{P}(lunch | ham) = (2+1)/16 = 3/16 = 0.187500$

   *Step 6 — joints for `cheap lunch`.*
   - spam: $0.4 \times  0.285714 \times  0.071429 = 0.008163$
   - ham: $0.6 \times  0.062500 \times  0.187500 = 0.007031$

   *Step 7 — normalize.* $\mathbf{P}(d) = 0.008163 + 0.007031 = 0.015195$, so **$\mathbf{P}(spam | "cheap lunch") = 0.008163 / 0.015195 = 0.537251$**. Barely spam — one strongly spammy word against one strongly hammy word plus a prior favouring ham. In log space: spam $-0.916291 - 1.252763 - 2.639057 = -4.808111$, ham $-0.510826 - 2.772589 - 1.673976 = -4.957391$; the margin is only 0.14928 nats. A document this ambiguous is exactly the kind you would route to a human.

   *Step 8 — part (c), `cheap pills now`.* $\mathbf{P}(pills | spam) = 2/14 = 0.142857$, $\mathbf{P}(now | spam) = 2/14 = 0.142857$, $\mathbf{P}(pills | ham) = 1/16 = 0.062500$, $\mathbf{P}(now | ham) = 2/16 = 0.125000$.
   - spam: $0.4 \times  0.285714 \times  0.142857 \times  0.142857 = 0.002332$
   - ham: $0.6 \times  0.062500 \times  0.062500 \times  0.125000 = 0.000293$
   - **$\mathbf{P}(spam | "cheap pills now") = 0.002332 / 0.002625 = 0.888407$** — three spam-leaning words compound quickly.

   *Step 9 — part (d), no smoothing.* $\mathbf{P}(cheap | ham) = 0/8 = 0$ and $\mathbf{P}(lunch | spam) = 0/6 = 0$. Both joints are therefore exactly zero, the evidence $\mathbf{P}(d) = 0$, and the posterior is $0/0$ — **undefined**. Note that this is the *worse* failure: the genuinely close call of Step 7 becomes a crash rather than a wrong answer. (Verified against $MultinomialNB(alpha=1.0)$, which returns 0.53725079 and 0.88840690 for the two documents.)

2. **Explain, to an interviewer, why the naive assumption does not wreck accuracy — and name the two situations where it does.** Use the log-odds form in your answer.

   **Answer.** Write the two-class decision as

   
$$
\log  \mathbf{P}(c=1|\mathbf{x})/\mathbf{P}(c=0|\mathbf{x}) = \log  \mathbf{P}(c=1)/\mathbf{P}(c=0) + \sum _j \log ( \mathbf{P}(x_j|c=1) / \mathbf{P}(x_j|c=0) )
$$


   and observe that the *decision* depends only on the **sign** of the right-hand side, while the *probability* depends on its magnitude. Correlated features cause the same underlying evidence to be added into the sum more than once. If a concept is expressed by three correlated words, its log-odds contribution appears roughly three times, so the sum is inflated by roughly a factor of three — but a positive number multiplied by three is still positive. **The argmax survives; the magnitude does not.** This chapter measured exactly that: triplicating every feature left the AUC at 0.6657, unchanged to four decimals, while log loss rose from 0.6182 to 0.7659.

   There is a second, quieter reason. Each $\mathbf{P}(x_j | c)$ is a one-dimensional estimate computed from every example in the class, so it has very low variance. A model that tried to estimate the true joint would have lower bias and ruinously higher variance, and at the sample sizes text problems actually offer, the naive estimator wins that trade. Ng and Jordan's result formalizes the consequence: Naive Bayes has a higher asymptotic error than logistic regression but converges to its (worse) ceiling far faster, so it wins at small `n` and loses at large `n`.

   **Where it genuinely does hurt.** (a) **When you need the probability itself.** Any threshold other than the argmax, any expected-cost calculation, any downstream model consuming $predict_{proba}$ — all of these read the magnitude, which is the part that is wrong. (b) **When the signal lives in feature *interactions*.** Naive Bayes has no term coupling two features, so it cannot represent XOR at any sample size: if class 1 means "exactly one of $\mathbf{A}$, $\mathbf{B}$ present", then $\mathbf{P}(\mathbf{A} | c)$ and $\mathbf{P}(\mathbf{B} | c)$ are both 0.5 in both classes and every log-odds term is zero. Correlation that is *symmetric across classes* is survivable; correlation that *differs* between classes is the signal itself, and Naive Bayes is structurally blind to it.

3. **Pick a variant and justify it.** For each scenario say which of `MultinomialNB`, `BernoulliNB`, `GaussianNB` or logistic regression you would use, in one or two sentences. (a) Classifying 40-character SMS messages as spam. (b) Classifying 2,000-word news articles into 20 topics. (c) 50,000 labelled reviews, 30,000-word vocabulary, and the product team wants "the probability this review is negative" shown to users. (d) Sensor readings — temperature, vibration, current draw — labelled failure/normal, 300 examples. (e) A brand-new labelling pipeline produced 200 documents and you need to know today whether the labels contain any signal at all.

   **Answer.**

   *(a) `BernoulliNB`.* At 40 characters a document has perhaps 8 tokens, so word *repetition* carries almost no information while word *absence* carries a lot — which is precisely what the Bernoulli model encodes via its explicit $(1 - p)$ factor for every missing vocabulary term. This is the regime where Bernoulli reliably beats multinomial.

   *(b) `MultinomialNB`.* Long documents make counts informative and absence uninformative, which is the multinomial model's assumption exactly. Use TF-IDF features rather than raw counts, and consider `ComplementNB` if the 20 topics are unbalanced.

   *(c) Logistic regression.* Two independent reasons. With 50,000 examples you are past the crossover where the discriminative model's lower asymptotic error dominates; and a probability *shown to users* must be calibrated, which is the one thing Naive Bayes is guaranteed to get wrong. If you must use Naive Bayes for speed, wrap it in $CalibratedClassifierCV(method="isotonic")$ — its ranking is good, so the correction works well.

   *(d) `GaussianNB`.* Continuous features and only 300 examples: this is the small-`n` regime where the generative model's strong assumptions pay. Check first that each feature is roughly unimodal within each class, and log-transform anything heavily skewed. With 300 examples and 3 features a gradient-boosted model is also plausible, but Gaussian NB gives you an answer and a per-feature story in milliseconds.

   *(e) `MultinomialNB`.* Five lines of code, no tuning, no scaling, trains instantly on 200 documents, and cross-validated accuracy well above the majority-class baseline is strong evidence the labels are learnable. This "is there any signal here?" role is one of Naive Bayes' most durable practical uses.

4. **Coding exercise: implement Gaussian Naive Bayes from scratch**, verify it reproduces both the hand-worked one-feature example ($\mathbf{P}(spam | \mathbf{x} = 0.35) = 0.999877$) and scikit-learn's `GaussianNB` on a real 30-feature dataset, then measure its calibration.

   **Answer.**

   ```python
   import numpy as np
   from sklearn.naive_bayes import GaussianNB
   from sklearn.datasets import load_breast_cancer
   from sklearn.model_selection import train_test_split
   from sklearn.metrics import accuracy_score, log_loss, roc_auc_score


   class GaussianNaiveBayes:
       """P(c|x) prop to P(c) * prod_j N(x_j ; mu_jc, var_jc). One 1-D Gaussian per
       (feature, class) pair -- that is exactly what the naive assumption buys."""

       def __init__(self, var_smoothing=1e-9):
           self.var_smoothing = var_smoothing

       def fit(self, X, y):
           self.classes_ = np.unique(y)
           eps = self.var_smoothing * X.var(axis=0).max()   # sklearn's stabilizer
           self.theta_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
           self.var_ = np.array([X[y == c].var(axis=0) for c in self.classes_]) + eps
           self.log_prior_ = np.log([np.mean(y == c) for c in self.classes_])
           return self

       def joint_log_likelihood(self, X):
           # log N(x; mu, var) = -0.5*log(2*pi*var) - (x-mu)^2 / (2*var), summed over j
           out = []
           for i, _ in enumerate(self.classes_):
               ll = -0.5 * np.sum(np.log(2 * np.pi * self.var_[i])
                                  + (X - self.theta_[i]) ** 2 / self.var_[i], axis=1)
               out.append(self.log_prior_[i] + ll)
           return np.array(out).T

       def predict_proba(self, X):
           jll = self.joint_log_likelihood(X)
           jll = jll - jll.max(axis=1, keepdims=True)       # log-sum-exp trick
           e = np.exp(jll)
           return e / e.sum(axis=1, keepdims=True)

       def predict(self, X):
           return self.classes_[self.joint_log_likelihood(X).argmax(axis=1)]


   # --- 1. reproduce the one-feature worked example ------------------------
   Xc = np.array([[0.05], [0.10], [0.15], [0.10], [0.20], [0.30], [0.40], [0.50]])
   yc = np.array([0, 0, 0, 0, 0, 1, 1, 1])
   mine = GaussianNaiveBayes().fit(Xc, yc)
   print("one-feature 'fraction of capitals' example")
   print(f"  scratch means  {np.round(mine.theta_.ravel(), 6)}   "
         f"variances {np.round(mine.var_.ravel(), 8)}")
   print(f"  scratch P(spam | x = 0.35) = {mine.predict_proba([[0.35]])[0, 1]:.10f}")
   ref = GaussianNB().fit(Xc, yc)
   print(f"  sklearn P(spam | x = 0.35) = {ref.predict_proba([[0.35]])[0, 1]:.10f}")

   # --- 2. a real 30-feature dataset ---------------------------------------
   data = load_breast_cancer()
   Xtr, Xte, ytr, yte = train_test_split(data.data, data.target, test_size=0.3,
                                         random_state=0, stratify=data.target)
   mine = GaussianNaiveBayes().fit(Xtr, ytr)
   ref = GaussianNB().fit(Xtr, ytr)
   pm, pr = mine.predict_proba(Xte)[:, 1], ref.predict_proba(Xte)[:, 1]
   print(f"\nbreast cancer: {Xtr.shape[0]} train / {Xte.shape[0]} test, "
         f"{Xtr.shape[1]} continuous features")
   print(f"  max |scratch - sklearn| probability difference: {np.abs(pm - pr).max():.3e}")
   print(f"  accuracy  scratch {accuracy_score(yte, mine.predict(Xte)):.4f}   "
         f"sklearn {accuracy_score(yte, ref.predict(Xte)):.4f}")
   print(f"  AUC       {roc_auc_score(yte, pm):.4f}")
   print(f"  log loss  {log_loss(yte, pm):.4f}")
   print(f"  fraction of predictions with P > 0.9999 or P < 0.0001: "
         f"{np.mean((pm > 0.9999) | (pm < 0.0001)):.4f}")
   print("  calibration bins:")
   for lo, hi in [(0.0, 0.01), (0.01, 0.5), (0.5, 0.99), (0.99, 1.0001)]:
       sel = (pm >= lo) & (pm < hi)
       if sel.sum():
           print(f"    [{lo:.2f}, {min(hi, 1.0):.2f})  n = {sel.sum():>3}  "
                 f"mean pred {pm[sel].mean():.4f}  actual {yte[sel].mean():.4f}")
   ```

   Output:

   
$$
one-feature 'fraction of capitals' example
     scratch means  [0.12 0.4 ]   variances [0.0026     0.00666667]
     scratch \mathbf{P}(spam | \mathbf{x} = 0.35) = 0.9998770914
     sklearn \mathbf{P}(spam | \mathbf{x} = 0.35) = 0.9998770914

   breast cancer: 398 train / 171 test, 30 continuous features
     max |scratch - sklearn| probability difference: 1.998e-15
     accuracy  scratch 0.9240   sklearn 0.9240
     AUC       0.9768
     \log  loss  1.0899
     fraction of predictions with \mathbf{P} > 0.9999 or \mathbf{P} < 0.0001: 0.9123
     calibration bins:
       [0.00, 0.01)  n =  59  mean pred 0.0001  actual 0.0678
       [0.01, 0.50)  n =   4  mean pred 0.1470  actual 0.5000
       [0.50, 0.99)  n =   4  mean pred 0.8449  actual 0.5000
       [0.99, 1.00)  n = 104  mean pred 0.9998  actual 0.9519
$$


   What to read from it.

   The **implementation is correct**: it reproduces the hand-derived means (0.12, 0.40), the maximum-likelihood variances (0.0026, 0.006667), and $\mathbf{P}(spam | \mathbf{x} = 0.35) = 0.9998770914$ — identical to sklearn to ten decimals — and on 171 real test examples its probabilities differ from sklearn's by at most **$1.998e-15$**, which is floating-point round-off, not disagreement. The whole model is 20 lines: three lines of `mean`/`var`/$\log $ at fit time and one vectorized expression at predict time. **There is no optimizer anywhere.**

   The **accuracy is genuinely good**: 0.9240 on a 30-feature medical dataset whose features are strongly correlated by construction (`mean radius`, `mean perimeter` and `mean area` are essentially three views of one measurement, and the dataset repeats every feature three times as mean/standard-error/worst). Naive Bayes' assumption could hardly be more violated, and it still ranks at **AUC 0.9768**.

   The **probabilities are worthless**, and this is the point of the exercise. Log loss is **1.0899** — worse than the 0.693 you would get by predicting 0.5 for everything, despite 92.4% accuracy. **91.23% of all predictions are more extreme than 0.9999 or 0.0001.** Look at the largest bin: 104 predictions at an average confidence of 0.9998, of which **95.19%** are correct. The model is claiming odds of 5,000:1 while running at 20:1. The `[0.00, 0.01)` bin is the same story mirrored: predicted 0.0001, actual rate 0.0678.

   The mechanism is exactly the double-counting from the derivation. Thirty features, of which perhaps five carry independent information, each contribute a full log-odds term; the sum is roughly six times too large; the sigmoid saturates. **The fix is not to abandon the model** — its ranking is excellent — but to pass it through $CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5)$, which fits a monotone map from its scores to real frequencies. Because isotonic regression is monotone, it cannot damage the AUC, and it typically cuts log loss on this dataset by more than half.

## Key Takeaways

- **Naive Bayes is Bayes' theorem plus one assumption.** $\mathbf{P}(c | \mathbf{x}) ∝ \mathbf{P}(c) \cdot  Π_j \mathbf{P}(x_j | c)$. The evidence $\mathbf{P}(\mathbf{x})$ is the same for every class, so it never affects the decision — compute it only when you need to report a probability.
- **The naive assumption is conditional independence *given the class*, not plain independence.** It reduces the parameter count from $k(2^d - 1)$ to $k\cdot d$ — from about two million to forty at $d = 20$, and from impossible to trivial at $d = 20,000$.
- **The assumption is false and the classifier works anyway, because classification needs the *sign* of a sum of log-odds, not its magnitude.** Measured in this chapter: triplicating every feature left AUC unchanged at **0.6657** while log loss deteriorated from **0.6182 to 0.7659**. Naive Bayes ranks well and calibrates badly, and that is a structural property, not a bug in your code.
- **The fully worked example.** With 3 spam / 5 ham documents, $\mathbf{V} = 9$, $N_{spam} = 9$, $N_{ham} = 13$, and $\alpha  = 1$: `P(win | spam) = 4/18 = 0.222222`, `P(win | ham) = 1/22 = 0.045455`, giving joints $0.375 \times  0.222222 \times  0.166667 = 0.013889$ and $0.625 \times  0.045455 \times  0.090909 = 0.002583$, and **`P(spam | "win money") = 0.843206`**. As log-odds: $-0.510826$ (prior) $+1.586965$ (`win`) $+0.606136$ (`money`) $= +1.682275$.
- **Laplace smoothing is mandatory, not cosmetic.** $\theta  = (count + \alpha ) / (N_c + \alpha \cdot \mathbf{V})$. Without it, one word never seen in a class sets that class's entire likelihood to zero — measured $\mathbf{P}(spam) = 1.0$ from a single unseen word — and a document with a word unseen in *every* class returns `nan`. $\alpha $ is a real hyperparameter: on the worked example it moves the posterior from 0.998660 at $\alpha  = 0.01$ to 0.386361 at $\alpha  = 100$, where the data has been washed out entirely and only the prior 0.375 remains.
- **Always work in log space.** A 400-token document's likelihood product underflows to exactly `0.0` in float64 for *both* classes; the log-joints are $-1047.2683$ and $-751.6840$, perfectly ordinary numbers. Normalize with log-sum-exp: subtract the maximum before exponentiating.
- **Three variants for three feature types.** `MultinomialNB` for counts (long documents), `BernoulliNB` for presence/absence (short documents, where absence is informative), `GaussianNB` for continuous features via one $(\mu , \sigma ²)$ per feature-class pair. `ComplementNB` is the robust choice for imbalanced text.
- **Gaussian NB is fit by computing class-conditional means and variances — no optimizer at all.** Worked example: $\mu _ham = 0.12, \sigma ²_ham = 0.0026$; $\mu _spam = 0.40, \sigma ²_spam = 0.006667$; densities at $\mathbf{x} = 0.35$ of `4.050657` and `0.000299`, giving $\mathbf{P}(spam) = 0.999877$.
- **Naive Bayes is the generative twin of logistic regression.** Both produce a linear decision boundary of the form $b + \sum _j w_j x_j$; NB sets $w_j = \log (\theta _{1,j}/\theta _{0,j})$ by counting, logistic regression fits $\mathbf{w}$ jointly. NB has higher asymptotic error but reaches it much faster (Ng & Jordan), so it wins at small `n` and loses at large `n`, and it handles correlated features far worse.
- **Do not trust $predict_{proba}$.** Measured on a 30-feature medical dataset: accuracy 0.9240 and AUC 0.9768, but log loss **1.0899** (worse than predicting 0.5 for everything) with **91.23%** of predictions past 0.9999 or 0.0001, and a bin predicting 0.9998 that is right only 95.19% of the time. If you need probabilities, wrap the model in `CalibratedClassifierCV` — isotonic calibration is monotone, so it cannot hurt the ranking.
- **Naive Bayes cannot represent feature interactions.** It has no term coupling two features, so XOR is unlearnable at any sample size. Correlation that is symmetric across classes is survivable; correlation that *is* the signal is not.
- **Reach for it when:** you need a text baseline in five lines; `d ≫ n`; you need one-pass or online ($partial_{fit}$) training; you want a cheap first stage in a cascade; or you need to know today whether a new label set contains any signal at all.

## Further Reading

- **Jurafsky and Martin, *Speech and Language Processing*, Chapter 4 ("Naive Bayes and Sentiment Classification")** — the clearest textbook treatment anywhere, with worked count tables, binarized multinomial NB, and the connection to language modelling. Free online and updated regularly; read this first if you read only one thing.
- **Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, Sections 6.6.3 and 4.3** — Naive Bayes placed in the general framework of generative classifiers, and its relationship to linear and quadratic discriminant analysis, which are what you get if you keep the Gaussian assumption but *drop* the independence one.
- **Andrew Ng and Michael Jordan, "On Discriminative vs. Generative Classifiers" (NeurIPS 2001)** — the source of the "higher asymptotic error, faster convergence" result comparing Naive Bayes with logistic regression, with learning curves that make the crossover concrete. The single best citation for the generative-vs-discriminative interview question.
- **Harry Zhang, "The Optimality of Naive Bayes" (FLAIRS 2004)** — the paper that explains *why* the false independence assumption so often costs nothing: dependencies distributed evenly across classes cancel in the log-odds ratio. Short and readable.
- **Rennie, Shih, Teevan and Karger, "Tackling the Poor Assumptions of Naive Bayes Text Classifiers" (ICML 2003)** — the origin of `ComplementNB` and of the standard length-normalization and TF-IDF fixes for multinomial NB. This is where the practical tricks come from.
- **Wang and Manning, "Baselines and Bigrams: Simple, Good Sentiment and Topic Classification" (ACL 2012)** — NBSVM, which uses Naive Bayes log-count ratios as features for a linear SVM. A reminder that the strong baseline is often the thing you were about to skip.
- **The scikit-learn User Guide, section 1.9 ("Naive Bayes")** — the practical reference for all four estimators, the `alpha` and $var_{smoothing}$ parameters, $partial_{fit}$, and the documentation's own explicit warning that "$predict_{proba}$ outputs are not to be taken too seriously".
- **Niculescu-Mizil and Caruana, "Predicting Good Probabilities With Supervised Learning" (ICML 2005)** — the empirical study of which models are calibrated and which are not (Naive Bayes is among the worst), and how Platt scaling and isotonic regression fix them. Pair it with [Evaluating Models](../02-ml-foundations/04-evaluating-models.md).
