# Probability and Statistics

## Intuition

Machine learning is the science of making decisions from incomplete information. You never get to see every customer, every image, every sentence — you see a sample, and from it you have to say something about the rest. Probability is the mathematics of reasoning carefully when you cannot be certain, and statistics is the discipline of extracting reliable claims from a finite pile of data. Together they supply the vocabulary for almost everything a model does.

Three ideas from this chapter reappear on nearly every page of the rest of the book.

The first is that **a model's output is a probability, not a verdict**. A spam classifier does not say "spam." It says "0.93 probability of spam," and somebody downstream picks a threshold. A language model does not pick the next word; it produces a probability for every word in its vocabulary and then samples from that. Understanding what those numbers mean — and what makes one set of predicted probabilities better than another — is what makes it possible to evaluate a model rather than just run one.

The second is that **learning is updating beliefs in light of evidence**. You start with some belief about how the world works, you see data, and you revise. Bayes' theorem is the exact arithmetic of that revision, and it is worth learning carefully because human intuition about it is reliably terrible. The classic demonstration, worked in full below: a test that is 99% accurate at detecting a disease can still be wrong most of the time when it says you have it. That is not a trick; it is a fact about rare events that catches out doctors, engineers, and anyone building a fraud detector or a rare-disease classifier.

The third is that **every number you compute from data is itself uncertain**. The accuracy you measured is not the accuracy you will get. The average you computed from 30 samples is not the true average. Statistics tells you how much to trust a number computed from a finite sample, and it draws the crucial line between the **population** (the entire world you care about, which you cannot see) and the **sample** (the data you actually have). Confusing those two is the root cause of most bad ML results, from overfitting to fake A/B test wins.

As with the previous chapters, nothing here assumes prior exposure. Every symbol is defined at first use.

## The Math

### Basic Vocabulary

An **experiment** is any process with an uncertain outcome: flipping a coin, sampling a user, running a model on an input.

The **sample space**, written $S$ (or $Ω$), is the set of all possible outcomes. For one coin flip, $\mathbf{S} = {heads, tails}$. For one roll of a six-sided die, $\mathbf{S} = {1, 2, 3, 4, 5, 6}$. The curly braces mean "the set consisting of."

An **event** is any subset of the sample space — a collection of outcomes you might care about. "The die shows an even number" is the event `{2, 4, 6}`.

The **probability** of an event *A*, written $\mathbf{P}(\mathbf{A})$, is a number measuring how likely *A* is. Three rules define it:

1. $0 \leq  \mathbf{P}(\mathbf{A}) \leq  1$ for every event. Zero means impossible, one means certain.
2. $\mathbf{P}(\mathbf{S}) = 1$. Something must happen.
3. If two events cannot both occur (they are **mutually exclusive**), the probability that one *or* the other occurs is the sum: $\mathbf{P}(\mathbf{A} or \mathbf{B}) = \mathbf{P}(\mathbf{A}) + \mathbf{P}(\mathbf{B})$.

For a fair die, each of the six outcomes has probability $1/6$, and $\mathbf{P}(even) = \mathbf{P}(2) + \mathbf{P}(4) + \mathbf{P}(6) = 1/6 + 1/6 + 1/6 = 3/6 = 0.5$.

Two more symbols used constantly:
- $\mathbf{P}(\mathbf{A} and \mathbf{B})$, also written $\mathbf{P}(\mathbf{A} \cap \mathbf{B})$ — the probability that *both* happen. Read `∩` as "and."
- $\mathbf{P}(not \mathbf{A})$, also written $\mathbf{P}(A^c)$ — the probability *A* does not happen, which is always $1 - \mathbf{P}(\mathbf{A})$, because *A* either happens or it does not.

### Random Variables

A **random variable** is a rule that assigns a number to each outcome of an experiment. We write random variables with uppercase letters, usually *X* or *Y*, and specific values they might take with lowercase letters, *x* or *y*.

Why bother? Because outcomes are often not numbers ("heads," "spam," "clicked"), and we want to do arithmetic. A random variable is the bridge: define $\mathbf{X} = 1$ if the coin lands heads and $\mathbf{X} = 0$ if it lands tails, and now you can average, sum, and plot.

$\mathbf{P}(\mathbf{X} = \mathbf{x})$ means "the probability that the random variable *X* takes the specific value *x*." For the fair-die random variable, $\mathbf{P}(\mathbf{X} = 3) = 1/6$.

Random variables come in two flavors:

- **Discrete** — the possible values can be listed one at a time: 0 or 1; 0, 1, 2, ..., 10; any whole number. Number of clicks, number of spam emails, which class a data point belongs to.
- **Continuous** — the possible values fill a range with no gaps: any real number, any positive real number, any number between 0 and 1. Height, temperature, a model's predicted probability, a pixel's brightness.

In ML, the **label** you are predicting is a discrete random variable in classification and a continuous one in regression. That single distinction drives which loss function and which metrics you use, as Part 2 will show.

### Probability Distributions

A **probability distribution** is the complete specification of how probability is spread across a random variable's possible values. For discrete variables it is a table (or formula) giving $\mathbf{P}(\mathbf{X} = \mathbf{x})$ for every *x*; this function is called the **probability mass function** (PMF). The whole table must sum to 1.

For continuous variables there is a wrinkle: the probability of any *exact* value is zero (what is the probability someone is exactly 170.000000... cm tall?). So instead we specify a **probability density function** (PDF), written $p(\mathbf{x})$, and probability is the *area under the curve* over a range. The whole area under the curve must be 1. Density is not probability — a density value can exceed 1 — but density times a small width is approximately a probability.

Three distributions run through this entire book.

#### The Bernoulli Distribution

The simplest possible distribution: a single yes/no trial. $\mathbf{X}$ takes the value 1 (call it "success") with probability *p*, and 0 with probability $1 - p$. The parameter *p* is a number between 0 and 1.


$$
\mathbf{P}(\mathbf{X} = 1) = p
\mathbf{P}(\mathbf{X} = 0) = 1 - p
$$


Both cases can be written in one formula, which is a trick worth noticing because it reappears in the cross-entropy loss:

```
P(X = x) = p^x (1 − p)^(1−x)     for x in {0, 1}
```

**Why this works, step by step.**

**Step 1:** Plug in $\mathbf{x} = 1$. The formula gives $p^1(1-p)^0$.

**Step 2:** Anything raised to the power 0 equals 1, so $(1-p)^0 = 1$, and the expression reduces to $p$. Correct.

**Step 3:** Plug in $\mathbf{x} = 0$. The formula gives $p^0(1-p)^1 = 1 \cdot  (1-p) = 1 - p$. Correct.

**Step 4:** So the exponents act as switches: whichever of *x* and $1-\mathbf{x}$ is 0 turns its factor off. This is exactly the mechanism that produces binary cross-entropy loss in Part 3.

**Worked numeric example.** An email is spam with probability $p = 0.3$. Let $\mathbf{X} = 1$ mean spam.

**Step 1:** $\mathbf{P}(\mathbf{X} = 1) = 0.3$.

**Step 2:** $\mathbf{P}(\mathbf{X} = 0) = 1 - 0.3 = 0.7$.

**Step 3:** Check the distribution sums to 1: $0.3 + 0.7 = 1$ ✓.

Every binary classifier in this book models its output as a Bernoulli distribution whose parameter *p* depends on the input.

#### The Binomial Distribution

Now repeat the Bernoulli trial *n* independent times and count the successes. $\mathbf{X}$ = number of successes in *n* trials, each with success probability *p*.


$$
\mathbf{P}(\mathbf{X} = k) = \mathbf{C}(n, k) \cdot  p^k \cdot  (1 - p)^(n-k)
$$


where $\mathbf{C}(n, k)$, read "n choose k," is the number of different ways to pick *k* items out of *n*:


$$
\mathbf{C}(n, k) = n! / ( k! \cdot  (n - k)! )
$$


The exclamation mark is the **factorial**: $5! = 5 \times  4 \times  3 \times  2 \times  1 = 120$, and by convention $0! = 1$.

**Derivation, step by step.**

**Step 1:** Fix one specific sequence of outcomes with exactly *k* successes — say success, success, failure, failure, failure for $n = 5, k = 2$.

**Step 2:** Because the trials are independent, the probability of that exact sequence is the product of the individual probabilities: $p \cdot  p \cdot  (1-p) \cdot  (1-p) \cdot  (1-p) = p^2(1-p)^3$.

**Step 3:** Notice that probability depends only on *how many* successes there were, not on where they fell. Any sequence with 2 successes out of 5 has probability $p^2(1-p)^3$.

**Step 4:** So we need to count how many such sequences exist and multiply. Choosing which 2 of the 5 positions are successes can be done in $\mathbf{C}(5, 2)$ ways.

**Step 5:** Multiplying the count by the per-sequence probability gives $\mathbf{C}(n,k) p^k (1-p)^(n-k)$.

**Worked numeric example.** You send 5 emails; each is spam independently with probability $p = 0.3$. What is the probability exactly 2 are spam?

**Step 1: Compute the count $\mathbf{C}(5, 2)$.** $5! = 120$, $2! = 2$, $3! = 6$, so $\mathbf{C}(5,2) = 120 / (2 \times  6) = 120/12 = 10$. There are 10 ways to choose which 2 of the 5 emails are spam.

**Step 2: Compute $p^k = 0.3^2 = 0.09$.**

**Step 3: Compute $(1-p)^(n-k) = 0.7^3$.** $0.7 \times  0.7 = 0.49$, and $0.49 \times  0.7 = 0.343$.

**Step 4: Multiply all three factors.** $10 \times  0.09 \times  0.343 = 0.9 \times  0.343 = 0.3087$.

So $\mathbf{P}(\mathbf{X} = 2) \approx  30.87%$.

**Step 5: Spot-check against a neighboring value.** For $k = 1$: $\mathbf{C}(5,1) = 5$, $0.3^1 = 0.3$, $0.7^4 = 0.2401$, giving $5 \times  0.3 \times  0.2401 = 0.36015$. Since the average number of spam emails is $5 \times  0.3 = 1.5$, the probabilities should peak around 1 and 2 — and indeed $k=1$ (0.360) and $k=2$ (0.309) are the two largest, which is the right shape.

#### The Gaussian (Normal) Distribution

The most important continuous distribution. It is the familiar bell curve, described by two parameters: the **mean** *μ* (Greek "mu"), which sets where the peak sits, and the **standard deviation** *σ* (Greek "sigma"), which sets how wide the bell is. We write $\mathbf{X} \sim \mathbf{N}(\mu , \sigma ^2)$, read "*X* is distributed normally with mean *μ* and variance *σ²*."

Its density function is


$$
p(\mathbf{x}) = ( 1 / (\sigma  \cdot  \sqrt (2\pi )) ) \cdot  e^( -(\mathbf{x} - \mu )^2 / (2\sigma ^2) )
$$


**Reading the formula piece by piece, step by step.**

**Step 1:** Look at $(\mathbf{x} - \mu )^2$. This is the squared distance from the center. It is 0 at the peak and grows as you move away in either direction — which is why the curve is symmetric.

**Step 2:** That squared distance is divided by $2\sigma ^2$, so a large *σ* shrinks the exponent's magnitude, meaning you must move much further from the center before the density falls appreciably. Large *σ* = wide bell.

**Step 3:** The whole thing sits in $e^(-...)$, i.e. *e* raised to a negative number. At the peak the exponent is 0 and $e^0 = 1$, the maximum. As $(\mathbf{x}-\mu )^2$ grows, the exponent becomes very negative and $e^(negative)$ shrinks rapidly toward 0. That produces the tails.

**Step 4:** The leading factor $1/(\sigma  \sqrt (2\pi ))$ is a normalizing constant, chosen purely so that the total area under the curve equals exactly 1, as any probability distribution must. It contains *σ* because a wider bell needs a lower peak to keep the same area.

**Worked numeric example.** For the **standard normal** ($\mu  = 0$, $\sigma  = 1$), compute the density at $\mathbf{x} = 1$.

**Step 1: Compute the leading constant.** $\sqrt (2\pi ) = \sqrt (6.28318) \approx  2.50663$, so $1/(1 \times  2.50663) \approx  0.39894$.

**Step 2: Compute the exponent.** $(\mathbf{x} - \mu )^2 = (1 - 0)^2 = 1$, and $2\sigma ^2 = 2(1)^2 = 2$, so the exponent is $-1/2 = -0.5$.

**Step 3: Compute $e^(-0.5) \approx  0.60653$.**

**Step 4: Multiply.** $0.39894 \times  0.60653 \approx  0.24197$.

So $p(1) \approx  0.242$. Compare with the peak: at $\mathbf{x} = 0$ the exponent is 0, so $p(0) \approx  0.39894$. One standard deviation out, the density has dropped to about 61% of its peak.

**Step 5: Check a wider bell.** With $\mu  = 0$, $\sigma  = 2$, the density at $\mathbf{x} = 0$ is $1/(2 \times  2.50663) \approx  0.19947$ — exactly half the peak height of the $\sigma  = 1$ curve, because the same unit area is spread over twice the width.

**The 68-95-99.7 rule.** For any Gaussian, about 68% of the probability lies within one standard deviation of the mean, about 95% within two, and about 99.7% within three. This is the fastest way to sanity-check data: if you are told a latency distribution has mean 100 ms and standard deviation 20 ms, then roughly 95% of requests land between 60 and 140 ms.

**Why the Gaussian is everywhere.** The **Central Limit Theorem** — a named classical result, stated here without proof (see Further Reading) — says that if you add up many independent random quantities, their sum tends toward a Gaussian shape *regardless of what the individual quantities' distributions looked like*. Since most measured quantities are the accumulation of many small independent influences, Gaussians appear constantly in practice. In ML they are the default assumption for regression errors, the standard initialization for neural network weights, and the noise model in diffusion models.

### Expectation

The **expectation** (or **expected value**, or **mean**) of a random variable is its long-run average value: the value you would converge to by repeating the experiment forever and averaging. It is written `E[X]`, and often denoted *μ*.

**The formula, discrete case:**


$$
E[\mathbf{X}] = \sum _{all \mathbf{x}} \mathbf{x} \cdot  \mathbf{P}(\mathbf{X} = \mathbf{x})
$$


Read: multiply each possible value by its probability, and add up all those products.

**Derivation, step by step.**

**Step 1:** Suppose you run the experiment *N* times, for a huge *N*, and record all the values.

**Step 2:** The ordinary average is $(sum of all recorded values) / N$.

**Step 3:** Group identical values together. If the value *x* appeared `count(x)` times, the sum is $\sum _x \mathbf{x} \cdot  count(\mathbf{x})$, so the average is $\sum _x \mathbf{x} \cdot  count(\mathbf{x})/\mathbf{N}$.

**Step 4:** But $count(\mathbf{x})/N$ is the *fraction* of trials that produced *x*, and over many trials that fraction approaches $\mathbf{P}(\mathbf{X} = \mathbf{x})$.

**Step 5:** Substituting gives $\mathbf{E}[\mathbf{X}] = \sum _x \mathbf{x} \cdot  \mathbf{P}(\mathbf{X} = \mathbf{x})$. So expectation is just "average, with probabilities standing in for observed frequencies."

**Worked numeric example 1: a fair six-sided die.**

**Step 1:** The possible values are 1 through 6, each with probability $1/6$.

**Step 2:** Form each product: $1(1/6), 2(1/6), 3(1/6), 4(1/6), 5(1/6), 6(1/6)$.

**Step 3:** Add them: $(1 + 2 + 3 + 4 + 5 + 6)/6 = 21/6$.

**Step 4:** Divide: $\mathbf{E}[\mathbf{X}] = 3.5$.

Notice the expected value is 3.5 — a number the die can never actually show. Expectation is a long-run average, not a prediction of any single outcome.

**Worked numeric example 2: a Bernoulli variable.** With $p = 0.3$:

**Step 1:** Possible values are 0 and 1.

**Step 2:** Products: $0 \times  \mathbf{P}(\mathbf{X}=0) = 0 \times  0.7 = 0$, and $1 \times  \mathbf{P}(\mathbf{X}=1) = 1 \times  0.3 = 0.3$.

**Step 3:** Sum: $\mathbf{E}[\mathbf{X}] = 0 + 0.3 = 0.3$.

So $\mathbf{E}[\mathbf{X}] = p$ for a Bernoulli variable — the expectation of a 0/1 indicator is exactly the probability of a 1. This tiny fact is why "the average of a column of 0s and 1s" is an estimate of a probability, which is how click-through rates, conversion rates, and accuracy are all computed.

**Two properties used constantly** (stated with a one-line reason, since both follow directly from the sum formula):
- **Linearity:** $\mathbf{E}[aX + b] = a\cdot \mathbf{E}[\mathbf{X}] + b$, because multiplying every value by *a* and adding *b* does the same to the weighted average.
- **Additivity:** $\mathbf{E}[\mathbf{X} + \mathbf{Y}] = \mathbf{E}[\mathbf{X}] + \mathbf{E}[\mathbf{Y}]$, and remarkably this holds *even when X and Y are not independent*.

**For continuous variables**, the sum becomes an integral: $\mathbf{E}[\mathbf{X}] = ∫ \mathbf{x} \cdot  p(\mathbf{x}) dx$. The symbol `∫` is a stretched "S" for "sum," and it means the same thing as $\sum $ but over a continuum rather than a list — add up $\mathbf{x} \cdot  p(\mathbf{x})$ across infinitely many infinitesimally narrow slices. You do not need to compute integrals anywhere in this book; you only need to read `∫` as "the continuous version of Σ." For a Gaussian, symmetry makes the answer obvious: $\mathbf{E}[\mathbf{X}] = \mu $, the center of the bell.

### Variance and Standard Deviation

Expectation tells you where the center is. **Variance** tells you how spread out the values are around that center.

**The formula:**


$$
Var(\mathbf{X}) = E[ (\mathbf{X} - \mu )^2 ]     where \mu  = E[\mathbf{X}]
$$


In words: take each value's distance from the mean, square it, and average those squared distances, weighting by probability.

**Why squared?** Because raw distances from the mean always cancel out to exactly zero (that is what "mean" means), so averaging them measures nothing. Squaring makes every deviation positive, and additionally penalizes large deviations disproportionately, which is usually what you want.

The **standard deviation** is the square root of the variance, $\sigma  = \sqrt (Var(\mathbf{X}))$. Its virtue is being in the same units as *X*: if *X* is in dollars, variance is in dollars-squared (meaningless to a human) but standard deviation is in dollars.

**A more computable form, derived step by step.**

**Step 1:** Start from the definition and expand the square inside: $Var(\mathbf{X}) = \mathbf{E}[(\mathbf{X} - \mu )^2] = \mathbf{E}[X^2 - 2\mu \mathbf{X} + \mu ^2]$.

**Step 2:** Split using additivity of expectation: $= \mathbf{E}[X^2] - \mathbf{E}[2\mu \mathbf{X}] + \mathbf{E}[\mu ^2]$.

**Step 3:** Pull out constants. *μ* is a fixed number (not random), so $\mathbf{E}[2\mu \mathbf{X}] = 2\mu \cdot \mathbf{E}[\mathbf{X}] = 2\mu \cdot \mu  = 2\mu ^2$, and the expectation of the constant $\mu ^2$ is just $\mu ^2$.

**Step 4:** Substitute: $Var(\mathbf{X}) = \mathbf{E}[X^2] - 2\mu ^2 + \mu ^2 = \mathbf{E}[X^2] - \mu ^2$.

So:


$$
Var(\mathbf{X}) = E[\mathbf{X}^2] - (E[\mathbf{X}])^2
$$


"The mean of the squares minus the square of the mean." This version requires only one pass through the data, which is why it is what implementations use.

**Worked numeric example 1: the fair die.**

**Step 1:** We already have $\mu  = \mathbf{E}[\mathbf{X}] = 3.5$.

**Step 2:** Compute $E[\mathbf{X}^2]$ by squaring each value and averaging: the squares are `1, 4, 9, 16, 25, 36`, summing to `91`. Dividing by 6: $\mathbf{E}[X^2] = 91/6 \approx  15.1667$.

**Step 3:** Compute $\mu ^2 = 3.5^2 = 12.25$.

**Step 4:** Subtract: $Var(\mathbf{X}) = 15.1667 - 12.25 = 2.9167$ (exactly $35/12$).

**Step 5:** Standard deviation: $\sigma  = \sqrt (2.9167) \approx  1.708$. So a die roll typically lands about 1.7 away from 3.5 — which matches intuition, since the values run from 1 to 6.

**Step 6: Verify with the original definition** as a cross-check. The squared deviations from 3.5 are $(1-3.5)^2 = 6.25$, $(2-3.5)^2 = 2.25$, $(3-3.5)^2 = 0.25$, $(4-3.5)^2 = 0.25$, $(5-3.5)^2 = 2.25$, $(6-3.5)^2 = 6.25$. Their sum is `17.5`, and $17.5/6 = 2.9167$ ✓. The two formulas agree.

**Worked numeric example 2: a Bernoulli variable with $p = 0.3$.**

**Step 1:** $\mu  = p = 0.3$, computed earlier.

**Step 2:** Compute $E[\mathbf{X}^2]$. Since *X* is only ever 0 or 1, $X^2 = \mathbf{X}$ (because $0^2 = 0$ and $1^2 = 1$), so $\mathbf{E}[X^2] = \mathbf{E}[\mathbf{X}] = 0.3$.

**Step 3:** Apply the formula: $Var(\mathbf{X}) = 0.3 - 0.3^2 = 0.3 - 0.09 = 0.21$.

**Step 4:** Note the general result: $Var = p - p^2 = p(1 - p)$. Check: $0.3 \times  0.7 = 0.21$ ✓.

**Step 5:** Observe when this is largest. $p(1-p)$ peaks at $p = 0.5$, where it equals 0.25, and shrinks to 0 at $p = 0$ or $p = 1$. A coin you are completely unsure about is maximally variable; a coin that always lands heads has no variability at all. This is the same shape as the sigmoid's derivative from the calculus chapter — not a coincidence, and it means a classifier's predictions are least certain, and its gradient largest, exactly where its predicted probability is near 0.5.

**For the Binomial**, $\mathbf{E}[\mathbf{X}] = np$ and $Var(\mathbf{X}) = np(1-p)$. With $n = 5, p = 0.3$: mean $= 1.5$, variance $= 5(0.3)(0.7) = 1.05$, standard deviation $\approx  1.025$.

### Conditional Probability

Conditional probability answers: given that I already know *B* happened, how likely is *A*?

**The formula:**


$$
\mathbf{P}(\mathbf{A} | \mathbf{B}) = \mathbf{P}(\mathbf{A} and \mathbf{B}) / \mathbf{P}(\mathbf{B})          defined whenever \mathbf{P}(\mathbf{B}) > 0
$$


The vertical bar is read "given."

**Derivation, step by step.**

**Step 1:** Learning that *B* happened eliminates every outcome outside *B*. Your world has shrunk from the full sample space to just *B*.

**Step 2:** Within that shrunken world, the outcomes that still make *A* true are exactly the ones in both *A* and *B* — that is, `A and B`.

**Step 3:** So the answer is the size of `A and B` relative to the size of *B*: $\mathbf{P}(\mathbf{A} and \mathbf{B}) / \mathbf{P}(\mathbf{B})$.

**Step 4:** The division by $\mathbf{P}(\mathbf{B})$ is a *renormalization*: it rescales probabilities so the new, smaller world sums to 1 again. Check that it does: $\mathbf{P}(\mathbf{B} | \mathbf{B}) = \mathbf{P}(\mathbf{B} and \mathbf{B})/\mathbf{P}(\mathbf{B}) = \mathbf{P}(\mathbf{B})/\mathbf{P}(\mathbf{B}) = 1$ ✓.

**Worked numeric example.** Out of 100 emails: 30 are spam, and of those 30, 24 contain the word "free." Among the 70 non-spam emails, 7 contain "free."

**Step 1: Convert counts to probabilities.** $\mathbf{P}(spam) = 30/100 = 0.30$. $\mathbf{P}(spam and "free") = 24/100 = 0.24$. $\mathbf{P}("free") = (24 + 7)/100 = 31/100 = 0.31$.

**Step 2: Compute $\mathbf{P}("free" | spam)$** — among spam, how often does "free" appear? $= \mathbf{P}("free" and spam)/\mathbf{P}(spam) = 0.24/0.30 = 0.80$. Cross-check with raw counts: 24 of 30 = 80% ✓.

**Step 3: Compute $\mathbf{P}(spam | "free")$** — the reverse question, which is the one you actually care about when filtering. $= 0.24/0.31 \approx  0.774$.

**Step 4: Notice these are different numbers** (0.80 versus 0.774). $\mathbf{P}(\mathbf{A}|\mathbf{B})$ and $\mathbf{P}(\mathbf{B}|\mathbf{A})$ are *not* the same quantity, and confusing them is the single most common probability error. "80% of spam contains 'free'" is a very different claim from "77% of emails containing 'free' are spam" — and as the next section shows, when the underlying rates are lopsided, the two can differ enormously.

**Independence.** Two events are **independent** when knowing one tells you nothing about the other:


$$
\mathbf{P}(\mathbf{A} | \mathbf{B}) = \mathbf{P}(\mathbf{A})     equivalently     \mathbf{P}(\mathbf{A} and \mathbf{B}) = \mathbf{P}(\mathbf{A}) \cdot  \mathbf{P}(\mathbf{B})
$$


**Worked example.** Roll a fair die once. Let $\mathbf{A}$ = "the result is even" = {2,4,6}, and $\mathbf{B}$ = "the result is 3 or less" = {1,2,3}.

**Step 1:** $\mathbf{P}(\mathbf{A}) = 3/6 = 0.5$, and $\mathbf{P}(\mathbf{B}) = 3/6 = 0.5$.

**Step 2:** `A and B` = the outcomes that are both even and ≤ 3 = `{2}`, so $\mathbf{P}(\mathbf{A} and \mathbf{B}) = 1/6 \approx  0.1667$.

**Step 3:** Test independence: $\mathbf{P}(\mathbf{A})\cdot \mathbf{P}(\mathbf{B}) = 0.5 \times  0.5 = 0.25$. Since $0.1667 \neq  0.25$, these events are **not** independent — learning the roll was ≤ 3 makes "even" less likely (only 1 of the 3 low values is even).

**Step 4: Contrast with a genuinely independent pair.** Flip two coins. $\mathbf{P}(first is heads) = 0.5$, $\mathbf{P}(second is heads) = 0.5$, and $\mathbf{P}(both heads) = 0.25 = 0.5 \times  0.5$ ✓ — independent, as expected, since the coins do not communicate.

Independence is the assumption that makes the Binomial's product-of-probabilities derivation valid, and it is the assumption that gives Naive Bayes (Part 3) its name and its speed.

### Bayes' Theorem

Bayes' theorem lets you flip a conditional probability around — to go from $\mathbf{P}(evidence | hypothesis)$, which is often easy to measure, to $\mathbf{P}(hypothesis | evidence)$, which is what you actually want to know.

**The formula:**


$$
\mathbf{P}(\mathbf{A} | \mathbf{B}) = ( \mathbf{P}(\mathbf{B} | \mathbf{A}) \cdot  \mathbf{P}(\mathbf{A}) ) / \mathbf{P}(\mathbf{B})
$$


The four pieces have names worth learning, because they are used verbatim throughout ML:
- $\mathbf{P}(\mathbf{A})$ — the **prior**: how likely *A* was before seeing any evidence.
- $\mathbf{P}(\mathbf{B} | \mathbf{A})$ — the **likelihood**: how likely the evidence would be if *A* were true.
- $\mathbf{P}(\mathbf{B})$ — the **evidence** or **marginal likelihood**: how likely the evidence is overall, across all hypotheses.
- $\mathbf{P}(\mathbf{A} | \mathbf{B})$ — the **posterior**: your updated belief about *A* after seeing the evidence.

The denominator is usually computed by splitting across the two cases (this is the **law of total probability**):


$$
\mathbf{P}(\mathbf{B}) = \mathbf{P}(\mathbf{B} | \mathbf{A})\cdot \mathbf{P}(\mathbf{A}) + \mathbf{P}(\mathbf{B} | not \mathbf{A})\cdot \mathbf{P}(not \mathbf{A})
$$


**Derivation, step by step.** It follows in three lines from the definition of conditional probability.

**Step 1:** By definition, $\mathbf{P}(\mathbf{A} | \mathbf{B}) = \mathbf{P}(\mathbf{A} and \mathbf{B}) / \mathbf{P}(\mathbf{B})$.

**Step 2:** Also by definition, applied the other way round, $\mathbf{P}(\mathbf{B} | \mathbf{A}) = \mathbf{P}(\mathbf{A} and \mathbf{B}) / \mathbf{P}(\mathbf{A})$. Multiplying both sides by $\mathbf{P}(\mathbf{A})$ gives $\mathbf{P}(\mathbf{A} and \mathbf{B}) = \mathbf{P}(\mathbf{B} | \mathbf{A}) \cdot  \mathbf{P}(\mathbf{A})$.

**Step 3:** Substitute that expression for $\mathbf{P}(\mathbf{A} and \mathbf{B})$ into Step 1:


$$
\mathbf{P}(\mathbf{A} | \mathbf{B}) = ( \mathbf{P}(\mathbf{B} | \mathbf{A}) \cdot  \mathbf{P}(\mathbf{A}) ) / \mathbf{P}(\mathbf{B})
$$


That is the whole theorem. Its power is not mathematical depth — it is that it forces the prior into the calculation, and human intuition habitually leaves the prior out.

**Step 4:** For the denominator, note that *B* can happen in exactly two mutually exclusive ways: alongside *A*, or alongside not-*A*. So $\mathbf{P}(\mathbf{B}) = \mathbf{P}(\mathbf{B} and \mathbf{A}) + \mathbf{P}(\mathbf{B} and not \mathbf{A})$, and rewriting each term with Step 2's identity gives the total-probability formula above.

**Fully worked numeric example: the diagnostic test.** This is the classic problem, and it is worth doing digit by digit.

A disease affects **1%** of the population. A test for it has:
- **Sensitivity 99%**: if you *have* the disease, the test is positive 99% of the time.
- **False positive rate 5%**: if you *do not* have the disease, the test is still positive 5% of the time (i.e. specificity is 95%).

**You test positive. What is the probability you have the disease?** Most people answer "about 99%." Let us compute it.

**Step 1: Name the events and write down every given number.**
- $D$ = "has the disease," `notD` = "does not have the disease."
- $+$ = "tests positive."
- Prior: $\mathbf{P}(\mathbf{D}) = 0.01$, and therefore $\mathbf{P}(notD) = 1 - 0.01 = 0.99$.
- Likelihood if diseased: $\mathbf{P}(+ | \mathbf{D}) = 0.99$.
- Likelihood if healthy: $\mathbf{P}(+ | notD) = 0.05$.
- We want the posterior: $\mathbf{P}(\mathbf{D} | +)$.

**Step 2: Compute the probability of being diseased AND testing positive.** By the multiplication rule from Step 2 of the derivation:


$$
\mathbf{P}(+ and D) = \mathbf{P}(+ | D) \cdot  \mathbf{P}(D) = 0.99 \times  0.01 = 0.0099
$$


Out of every 10,000 people, about 99 are diseased *and* correctly flagged.

**Step 3: Compute the probability of being healthy AND testing positive** (the false positives):


$$
\mathbf{P}(+ and notD) = \mathbf{P}(+ | notD) \cdot  \mathbf{P}(notD) = 0.05 \times  0.99 = 0.0495
$$


Out of every 10,000 people, about 495 are healthy *and* wrongly flagged. Notice this is **five times larger** than the true-positive group — because the healthy group is 99 times bigger, even a small 5% error rate produces a lot of false alarms.

**Step 4: Compute the total probability of testing positive** by adding the two disjoint ways it can happen:


$$
\mathbf{P}(+) = 0.0099 + 0.0495 = 0.0594
$$


So about 5.94% of everyone tested comes back positive.

**Step 5: Apply Bayes' theorem** — divide the "true positive" slice by the total positive slice:


$$
\mathbf{P}(D | +) = 0.0099 / 0.0594 = 0.1667
$$


**Step 6: Read the answer.** The probability you actually have the disease, given a positive result from a 99%-sensitive test, is only about **16.7%** — roughly 1 in 6. Five out of every six positive results are false alarms.

**Step 7: Verify with plain counting**, which is the best way to build intuition here. Imagine 10,000 people:
- 100 have the disease (1%). Of those, 99 test positive.
- 9,900 do not. Of those, 5% = 495 test positive.
- Total positives: $99 + 495 = 594$.
- Fraction of positives who are truly sick: $99/594 = 0.1667$ ✓ — the same answer, obtained by counting people.

**Step 8: See why the prior dominates.** Re-run the calculation with a disease affecting 30% of the population instead of 1%: $\mathbf{P}(+ and \mathbf{D}) = 0.99 \times  0.3 = 0.297$; $\mathbf{P}(+ and notD) = 0.05 \times  0.7 = 0.035$; $\mathbf{P}(+) = 0.332$; $\mathbf{P}(\mathbf{D}|+) = 0.297/0.332 \approx  0.894$. Now a positive result means an 89% chance of disease. **The test did not change — only the prior did.** This is exactly why a fraud detector with excellent accuracy still drowns operations in false positives when fraud is rare, and it is the reason Part 2 insists on precision and recall rather than accuracy for imbalanced problems.

### Population versus Sample Statistics

Everything above described a distribution you were handed. In practice you are handed *data* and must estimate the distribution from it. This is where the population/sample distinction becomes critical.

- The **population** is everyone or everything you care about — all emails that will ever arrive, all users who might sign up. Its true mean *μ* and true variance *σ²* are fixed but unknown, and are called **parameters**.
- A **sample** is the finite set of data you actually collected. Numbers computed from it — the sample mean `x̄` (read "x-bar") and sample variance $s^2$ — are called **statistics**, and they are estimates of the parameters. Collect a different sample and you get different values.

**The sample mean:**


$$
\bar{x} = (1/n) \sum _{i=1}^{n} x_i
$$


Add up your *n* data values and divide by *n*. This is the ordinary average.

**The sample variance:**


$$
s^2 = ( 1 / (n - 1) ) \sum _{i=1}^{n} (x_i - \bar{x})^2
$$


Note the $n - 1$ in the denominator, not *n*. That is not a typo, and it is the part everyone gets wrong.

**Why $n - 1$? Derivation of the intuition, step by step.** (This adjustment is called **Bessel's correction**; the full algebraic justification is a standard statistics result, referenced in Further Reading.)

**Step 1:** Variance measures spread around the *true* population mean *μ*. But you do not know *μ*, so you use `x̄` in its place.

**Step 2:** Here is the catch: `x̄` is computed *from the very same data*, so it is pulled toward wherever your particular sample happened to land.

**Step 3:** Consequently your data is, on average, closer to `x̄` than it is to the true *μ*. Sums of squared deviations from `x̄` come out systematically too small.

**Step 4:** Dividing by the smaller number $n - 1$ instead of *n* inflates the result by exactly the right factor $n/(n-1)$ to correct that bias on average.

**Step 5:** Sanity check the extreme case: with $n = 1$ you have one data point, `x̄` equals it exactly, the sum of squared deviations is 0, and $n - 1 = 0$ gives $0/0$ — undefined. That is the correct answer: one data point tells you nothing at all about spread. Dividing by *n* would have reported a variance of 0, confidently and wrongly.

**Step 6:** Note that as *n* grows, $n/(n-1)$ approaches 1, so the correction stops mattering for large datasets. With $n = 10$ it is a 11% adjustment; with $n = 10,000$ it is 0.01%.

**Fully worked numeric example.** Take the dataset


$$
\mathbf{x} = [2, 4, 4, 4, 5, 5, 7, 9]        (n = 8)
$$


**Step 1: Compute the sample mean.** Sum the values: $2 + 4 = 6$, $+4 = 10$, $+4 = 14$, $+5 = 19$, $+5 = 24$, $+7 = 31$, $+9 = 40$. Divide by $n = 8$:


$$
\bar{x} = 40 / 8 = 5
$$


**Step 2: Compute each deviation from the mean,** $x_i - \bar{x}$:


$$
2-5 = -3,  4-5 = -1,  4-5 = -1,  4-5 = -1,  5-5 = 0,  5-5 = 0,  7-5 = 2,  9-5 = 4
$$


**Step 3: Sanity-check by summing the deviations.** $-3 -1 -1 -1 + 0 + 0 + 2 + 4 = 0$. They must sum to zero — that is a property of the mean, and it is a free correctness check on your arithmetic. (It is also why we square them: their raw sum is always uninformative.)

**Step 4: Square each deviation:**

```
9, 1, 1, 1, 0, 0, 4, 16
```

**Step 5: Sum the squared deviations.** $9 + 1 + 1 + 1 = 12$, $+ 0 + 0 = 12$, $+ 4 = 16$, $+ 16 = 32$. The sum of squares is **32**.

**Step 6: Compute the *population* variance** (if these 8 values were the entire population), dividing by $n = 8$:


$$
\sigma ^2 = 32 / 8 = 4          and       \sigma  = \sqrt (4) = 2
$$


**Step 7: Compute the *sample* variance** (these 8 values are a sample from something larger), dividing by $n - 1 = 7$:


$$
s^2 = 32 / 7 \approx  4.5714     and       s = \sqrt (4.5714) \approx  2.1381
$$


**Step 8: Compare.** The sample version is larger, as it must be — it corrects for the mean having been estimated from the data. Which one to use depends on the question: if the 8 numbers *are* everything, use `n`; if they are a sample from a larger population, use $n - 1$. In ML you are almost always in the sample case, which is why NumPy's default `np.var(x)` (which divides by *n*) is a common quiet bug, and pandas' `.var()` (which divides by $n-1$) disagrees with it.

### Covariance and Correlation

Variance describes one variable's spread. **Covariance** describes how two variables move together:


$$
Cov(\mathbf{X}, \mathbf{Y}) = ( 1 / (n - 1) ) \sum _{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})
$$


If *x* tends to be above its mean when *y* is above its mean, the products are mostly positive and covariance is positive. If they move oppositely, covariance is negative.

Covariance has an awkward property: its size depends on the units. Measure heights in millimeters instead of meters and the covariance changes by a factor of a thousand, without anything about the relationship changing. **Correlation** fixes this by dividing out both standard deviations, which produces a unitless number always between −1 and +1:


$$
r = Cov(\mathbf{X}, \mathbf{Y}) / ( s_X \cdot  s_Y )
$$


This is the **Pearson correlation coefficient**. $r = +1$ means a perfect straight-line increasing relationship; $r = -1$ a perfect decreasing one; $r = 0$ no *linear* relationship.

**Worked numeric example.** Let


$$
\mathbf{x} = [1, 2, 3, 4, 5]
\mathbf{y} = [2, 4, 5, 4, 5]
$$


**Step 1: Compute the means.** $\bar{x} = (1+2+3+4+5)/5 = 15/5 = 3$. $\bar{y} = (2+4+5+4+5)/5 = 20/5 = 4$.

**Step 2: Compute the deviations.**
$dx = [-2, -1, 0, 1, 2]$ and $dy = [-2, 0, 1, 0, 1]$.
(Check both sum to zero: $-2-1+0+1+2 = 0$ ✓; $-2+0+1+0+1 = 0$ ✓.)

**Step 3: Multiply the paired deviations.**
$(-2)(-2) = 4$, $(-1)(0) = 0$, $(0)(1) = 0$, $(1)(0) = 0$, $(2)(1) = 2$.

**Step 4: Sum the products.** $4 + 0 + 0 + 0 + 2 = 6$. Divide by $n - 1 = 4$: $Cov(\mathbf{X},\mathbf{Y}) = 6/4 = 1.5$.

**Step 5: Compute the two standard deviations.** Squared deviations of *x*: `4, 1, 0, 1, 4`, summing to `10`, so $s_X^2 = 10/4 = 2.5$ and $s_X = \sqrt (2.5) \approx  1.5811$. Squared deviations of *y*: `4, 0, 1, 0, 1`, summing to `6`, so $s_Y^2 = 6/4 = 1.5$ and $s_Y \approx  1.2247$.

**Step 6: Compute the correlation.**


$$
r = 1.5 / (1.5811 \times  1.2247) = 1.5 / 1.9365 \approx  0.7746
$$


**Step 7: Shortcut check.** Because the $n-1$ factors cancel, $r$ can be computed directly from the sums: $r = 6 / \sqrt (10 \times  6) = 6 / \sqrt (60) = 6/7.746 \approx  0.7746$ ✓. Same answer, fewer operations.

**Step 8: Interpret.** $r \approx  0.77$ is a strong positive relationship: as *x* rises, *y* generally rises. But not perfectly — the fourth point breaks the pattern (*y* dips from 5 to 4 while *x* rises), which is what keeps $r$ below 1.

**Correlation is not causation.** This slogan is worn out and still routinely violated in ML work. $r \approx  0.77$ between two variables is consistent with at least four different worlds:

1. *X* causes *Y*. (Advertising spend raises sales.)
2. *Y* causes *X*. (Sales growth funds a bigger ad budget.)
3. A third variable *Z* causes both — a **confounder**. (Ice cream sales and drowning deaths correlate strongly; summer causes both.)
4. Coincidence, especially when you have tested many variable pairs and reported the one that looked best.

The data alone cannot distinguish these. Only an intervention — an experiment where you change *X* yourself and hold everything else fixed, i.e. an A/B test — can. This matters practically because a model trained on correlations will happily exploit a confounder and then fail the moment the confounder's relationship shifts. A classic failure: a model that "detects pneumonia from chest X-rays" turns out to have learned to recognize the portable X-ray machine used for the sickest patients. It was highly accurate on the test set and useless in deployment.

One more caution: $r = 0$ means no *linear* relationship, not no relationship. The points $(-2,4), (-1,1), (0,0), (1,1), (2,4)$ sit exactly on the parabola $\mathbf{y} = x^2$ — a perfect, deterministic relationship — yet their correlation is exactly 0, because the rising and falling halves cancel. Always plot your data; do not trust a single correlation number.

## Where This Is Used in Machine Learning

**Classification outputs and losses (Parts 3-4).** A binary classifier outputs a Bernoulli parameter *p*. Its loss, **binary cross-entropy**, is $-[\mathbf{y}\cdot ln(p) + (1-\mathbf{y})\cdot ln(1-p)]$ — literally the negative logarithm of the Bernoulli formula $p^\mathbf{y} (1-p)^(1-\mathbf{y})$ from this chapter. The multi-class version, categorical cross-entropy with softmax, is the same idea over more than two outcomes. You will not be able to understand why these losses look the way they do without this chapter's Bernoulli.

**Maximum likelihood (Part 2).** The general principle behind nearly every loss function in the book: choose the parameters that make the observed data most probable. Applying maximum likelihood with Gaussian noise assumptions yields mean squared error; applying it with Bernoulli outputs yields cross-entropy. Both derivations are exercises in expectation and probability distributions.

**Naive Bayes (Part 3).** A classifier built directly from Bayes' theorem, with the "naive" simplifying assumption that features are conditionally independent given the class — the independence definition from this chapter, applied verbatim.

**Evaluation metrics (Part 2).** Precision is $\mathbf{P}(actually positive | predicted positive)$ and recall is $\mathbf{P}(predicted positive | actually positive)$ — a conditional probability and its reverse, exactly the pair the diagnostic-test example showed can differ wildly. The confusion matrix is a joint probability table. The base rate problem is the prior problem from the Bayes example.

**Feature engineering and data understanding (Part 7).** Correlation matrices identify redundant features (which cause the singular-matrix problem from the linear algebra chapter). Distribution checks catch **data drift**, where production data no longer matches training data.

**Weight initialization and regularization (Parts 4-5).** Network weights are initialized by sampling from carefully scaled Gaussians (He and Xavier initialization) so that activations neither explode nor vanish. Dropout is a Bernoulli random variable applied to each unit.

**Language models (Part 6).** A language model is exactly a probability distribution over the next token given previous tokens: $\mathbf{P}(token | context)$. Sampling strategies (temperature, top-k, nucleus sampling) are ways of reshaping that distribution before drawing from it. **Perplexity**, the standard language-model metric, is defined directly from cross-entropy.

**A/B testing and experiment design (Part 7).** Deciding whether a model improvement is real rather than sampling noise requires the sample-versus-population distinction, sample variance, and the Central Limit Theorem's guarantee that averages of many observations are approximately Gaussian.

## Diagrams

**Diagram 1: Bayes' theorem as a flow from prior to posterior.** The numbers are the diagnostic-test example, traced end to end.

```mermaid
flowchart TD
    POP["Start: 10,000 people tested"] --> PRIOR{"PRIOR: does the person<br/>have the disease?<br/>P(D) = 0.01"}
    PRIOR -->|"1% = 100 people"| D["Has disease"]
    PRIOR -->|"99% = 9,900 people"| ND["Healthy"]
    D --> L1{"LIKELIHOOD: test result?<br/>P(+ given D) = 0.99"}
    ND --> L2{"LIKELIHOOD: test result?<br/>P(+ given not D) = 0.05"}
    L1 -->|"99%"| TP["TRUE POSITIVES: 99 people<br/>joint prob 0.0099"]
    L1 -->|"1%"| FN["false negatives: 1 person"]
    L2 -->|"5%"| FP["FALSE POSITIVES: 495 people<br/>joint prob 0.0495"]
    L2 -->|"95%"| TN["true negatives: 9,405 people"]
    TP --> EV["EVIDENCE: total positives<br/>99 + 495 = 594<br/>P(+) = 0.0594"]
    FP --> EV
    EV --> POST["POSTERIOR: P(D given +)<br/>= 99 / 594 = 0.167<br/>only 1 positive in 6 is real"]
```

**Diagram 2: How the Gaussian's two parameters shape the curve.** Everything about a bell curve is controlled by *μ* and *σ*, and this is how each one acts.

```mermaid
flowchart TD
    G["Gaussian density<br/>p(x) = 1/(sigma*sqrt(2pi)) * e^(-(x-mu)^2 / (2 sigma^2))"]
    G --> MU["Parameter mu: the MEAN<br/>appears only inside (x - mu)^2"]
    G --> SD["Parameter sigma: the STANDARD DEVIATION<br/>appears in the front factor and in 2*sigma^2"]
    MU --> MU1["Sets WHERE the peak sits.<br/>Changing mu slides the whole curve<br/>left or right; shape unchanged."]
    MU --> MU2["Curve is symmetric about mu,<br/>so mean = median = mode = peak."]
    SD --> SD1["Sets HOW WIDE the bell is.<br/>Large sigma = wide and short,<br/>small sigma = narrow and tall."]
    SD --> SD2["Peak height = 1/(sigma*sqrt(2pi)).<br/>sigma=1 gives 0.399; sigma=2 gives 0.199."]
    SD --> SD3["68-95-99.7 rule:<br/>68% within 1 sigma of mu,<br/>95% within 2 sigma, 99.7% within 3 sigma."]
    MU1 --> AREA["Total area under the curve = 1 always,<br/>which is what the front factor enforces"]
    SD1 --> AREA
```

**Diagram 3: How this chapter feeds the rest of the book.** Each probability concept becomes a specific loss function, metric, or algorithm later.

```mermaid
flowchart LR
    BERN["Bernoulli distribution<br/>P(x) = p^x (1-p)^(1-x)"] --> BCE["Binary cross-entropy loss<br/>Parts 3-4"]
    BERN --> DROP["Dropout regularization<br/>Part 5"]
    CAT["Distributions over<br/>many outcomes"] --> SOFT["Softmax + categorical<br/>cross-entropy - Part 4"]
    CAT --> LM["Next-token distribution,<br/>perplexity, sampling - Part 6"]
    GAUSS["Gaussian distribution"] --> MSE["Mean squared error<br/>via maximum likelihood - Part 3"]
    GAUSS --> INIT["Xavier / He weight<br/>initialization - Part 4"]
    COND["Conditional probability<br/>P(A given B)"] --> PR["Precision and recall,<br/>confusion matrix - Part 2"]
    BAYES["Bayes theorem"] --> NB["Naive Bayes classifier<br/>Part 3"]
    BAYES --> BASE["Base-rate / class-imbalance<br/>reasoning - Part 2 and 7"]
    EXPVAR["Expectation and variance"] --> BV["Bias-variance tradeoff<br/>Part 2"]
    EXPVAR --> NORM["Feature standardization<br/>Part 2"]
    SAMP["Sample vs population"] --> SPLIT["Train / validation / test splits<br/>and overfitting - Part 2"]
    SAMP --> AB["A/B testing and<br/>significance - Part 7"]
    CORR["Correlation vs causation"] --> LEAK["Data leakage and<br/>spurious features - Part 7"]
```

## From-Scratch Implementation

Plain Python, standard library only. Everything here matches a hand computation done earlier in the chapter, so you can verify the code against the text.

```python
"""Probability and statistics from scratch: pure Python (math module only)."""

from math import exp, pi, sqrt, factorial


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def mean(data):
    """Sample mean: sum of values divided by the count."""
    if not data:
        raise ValueError("mean of an empty dataset is undefined")
    return sum(data) / len(data)


def variance(data, sample=True):
    """Variance. sample=True divides by n-1 (Bessel's correction, the usual
    choice for data drawn from a larger population); sample=False divides
    by n (correct only when the data IS the entire population)."""
    n = len(data)
    if sample and n < 2:
        raise ValueError("sample variance needs at least 2 data points")
    if n == 0:
        raise ValueError("variance of an empty dataset is undefined")
    mu = mean(data)
    total_squared_deviation = 0.0
    for x in data:
        deviation = x - mu
        total_squared_deviation += deviation * deviation
    divisor = (n - 1) if sample else n
    return total_squared_deviation / divisor


def std_dev(data, sample=True):
    """Standard deviation: the square root of the variance."""
    return variance(data, sample) ** 0.5


def covariance(xs, ys):
    """Sample covariance: average product of paired deviations."""
    if len(xs) != len(ys):
        raise ValueError("covariance needs paired data of equal length")
    n = len(xs)
    mx, my = mean(xs), mean(ys)
    total = 0.0
    for i in range(n):
        total += (xs[i] - mx) * (ys[i] - my)
    return total / (n - 1)


def correlation(xs, ys):
    """Pearson correlation: covariance divided by both standard deviations.
    Always lands between -1 and +1, and is unit-free."""
    denominator = std_dev(xs) * std_dev(ys)
    if denominator == 0:
        raise ValueError("correlation undefined when a variable has no spread")
    return covariance(xs, ys) / denominator


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------

def bernoulli_pmf(x, p):
    """P(X = x) for a Bernoulli variable: p^x * (1-p)^(1-x), x in {0, 1}."""
    if x not in (0, 1):
        raise ValueError("a Bernoulli variable takes only the values 0 and 1")
    return (p ** x) * ((1 - p) ** (1 - x))


def n_choose_k(n, k):
    """Number of ways to choose k items out of n: n! / (k! (n-k)!)."""
    return factorial(n) // (factorial(k) * factorial(n - k))


def binomial_pmf(k, n, p):
    """P(exactly k successes in n independent trials of probability p)."""
    return n_choose_k(n, k) * (p ** k) * ((1 - p) ** (n - k))


def gaussian_pdf(x, mu=0.0, sigma=1.0):
    """Gaussian DENSITY at x. Note: a density, not a probability -- it can
    exceed 1. Probability comes from the AREA under this curve."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    front = 1.0 / (sigma * sqrt(2 * pi))
    exponent = -((x - mu) ** 2) / (2 * sigma ** 2)
    return front * exp(exponent)


def expectation_discrete(values, probabilities):
    """E[X] = sum over x of x * P(X = x)."""
    if abs(sum(probabilities) - 1.0) > 1e-9:
        raise ValueError("probabilities must sum to 1")
    total = 0.0
    for value, prob in zip(values, probabilities):
        total += value * prob
    return total


def variance_discrete(values, probabilities):
    """Var(X) = E[X^2] - (E[X])^2."""
    mu = expectation_discrete(values, probabilities)
    e_of_x_squared = expectation_discrete([v * v for v in values], probabilities)
    return e_of_x_squared - mu * mu


# ---------------------------------------------------------------------------
# Bayes' theorem
# ---------------------------------------------------------------------------

def bayes(prior, likelihood, false_positive_rate):
    """Posterior probability of the hypothesis given a positive observation.

    prior               P(H)          -- belief before seeing evidence
    likelihood          P(E | H)      -- e.g. a test's sensitivity
    false_positive_rate P(E | not H)  -- e.g. 1 - specificity

    Returns P(H | E).
    """
    joint_true = likelihood * prior                            # P(E and H)
    joint_false = false_positive_rate * (1 - prior)            # P(E and not H)
    evidence = joint_true + joint_false                        # P(E)
    if evidence == 0:
        raise ValueError("this evidence is impossible under both hypotheses")
    return joint_true / evidence


if __name__ == "__main__":
    print("--- Descriptive statistics on [2,4,4,4,5,5,7,9] ---")
    data = [2, 4, 4, 4, 5, 5, 7, 9]
    print(f"  mean                = {mean(data)}")                        # 5.0
    print(f"  population variance = {variance(data, sample=False)}")      # 4.0
    print(f"  population std dev  = {std_dev(data, sample=False)}")       # 2.0
    print(f"  sample variance     = {variance(data):.4f}")                # 4.5714
    print(f"  sample std dev      = {std_dev(data):.4f}")                 # 2.1381

    print("\n--- Covariance and correlation ---")
    xs = [1, 2, 3, 4, 5]
    ys = [2, 4, 5, 4, 5]
    print(f"  covariance  = {covariance(xs, ys):.4f}")                    # 1.5000
    print(f"  correlation = {correlation(xs, ys):.4f}")                   # 0.7746

    print("\n--- Distributions ---")
    print(f"  Bernoulli(p=0.3): P(1) = {bernoulli_pmf(1, 0.3)}, "
          f"P(0) = {bernoulli_pmf(0, 0.3)}")                              # 0.3, 0.7
    print(f"  Binomial(n=5, p=0.3): P(X=2) = {binomial_pmf(2, 5, 0.3):.4f}")  # 0.3087
    total = sum(binomial_pmf(k, 5, 0.3) for k in range(6))
    print(f"  Binomial probabilities sum to {total:.10f}")                # 1.0
    print(f"  Gaussian(0,1) density at x=0: {gaussian_pdf(0):.5f}")       # 0.39894
    print(f"  Gaussian(0,1) density at x=1: {gaussian_pdf(1):.5f}")       # 0.24197

    print("\n--- Expectation and variance ---")
    die_values = [1, 2, 3, 4, 5, 6]
    die_probs = [1 / 6] * 6
    print(f"  fair die: E[X]   = {expectation_discrete(die_values, die_probs):.4f}")  # 3.5
    print(f"  fair die: Var(X) = {variance_discrete(die_values, die_probs):.4f}")     # 2.9167
    print(f"  Bernoulli(0.3): E[X]   = {expectation_discrete([0, 1], [0.7, 0.3]):.4f}")  # 0.3
    print(f"  Bernoulli(0.3): Var(X) = {variance_discrete([0, 1], [0.7, 0.3]):.4f}")     # 0.21

    print("\n--- Bayes' theorem: the diagnostic test ---")
    posterior = bayes(prior=0.01, likelihood=0.99, false_positive_rate=0.05)
    print(f"  P(disease | positive test) = {posterior:.4f}")              # 0.1667
    print("  With a 30% prevalence instead of 1%:")
    print(f"  P(disease | positive test) = "
          f"{bayes(0.30, 0.99, 0.05):.4f}")                               # 0.8946
    print("  Same test, different prior -- the prior does most of the work.")
```

Every printed value matches a number derived by hand earlier in this chapter: mean 5, population variance 4, sample variance 4.5714, correlation 0.7746, binomial 0.3087, Gaussian densities 0.39894 and 0.24197, die expectation 3.5 and variance 2.9167, and the Bayes posteriors 0.1667 and 0.8946.

## Library Implementation

NumPy handles descriptive statistics and random sampling; SciPy provides the standard distributions with their densities, cumulative probabilities, and sampling in one object each.

```python
# pip install numpy scipy
import numpy as np
from scipy import stats

# --- Descriptive statistics ------------------------------------------------
data = np.array([2, 4, 4, 4, 5, 5, 7, 9])

print(np.mean(data))            # 5.0
print(np.var(data))             # 4.0     <- ddof=0 by DEFAULT: population variance
print(np.var(data, ddof=1))     # 4.5714  <- ddof=1: SAMPLE variance (n-1)
print(np.std(data))             # 2.0
print(np.std(data, ddof=1))     # 2.1381
print(np.median(data))          # 4.5

# ddof means "delta degrees of freedom": the divisor is n - ddof.
# NumPy defaults to ddof=0 while pandas' .var() defaults to ddof=1.
# Getting a different variance from NumPy and pandas on the same data is
# almost always this. In ML you nearly always want ddof=1.

# --- Covariance and correlation -------------------------------------------
xs = np.array([1, 2, 3, 4, 5])
ys = np.array([2, 4, 5, 4, 5])

print(np.cov(xs, ys, ddof=1))   # [[2.5 1.5]
                                #  [1.5 1.5]]   off-diagonal is the covariance
print(np.corrcoef(xs, ys))      # [[1.     0.7746]
                                #  [0.7746 1.    ]]
r, p_value = stats.pearsonr(xs, ys)
print(r, p_value)               # 0.7746 ... (plus a significance p-value)

# --- Distributions via SciPy ----------------------------------------------
# Bernoulli
bern = stats.bernoulli(p=0.3)
print(bern.pmf(1), bern.pmf(0))     # 0.3 0.7
print(bern.mean(), bern.var())      # 0.3 0.21

# Binomial
binom = stats.binom(n=5, p=0.3)
print(binom.pmf(2))                 # 0.3087
print(binom.mean(), binom.var())    # 1.5 1.05
print(binom.cdf(2))                 # 0.83692  = P(X <= 2)

# Gaussian ("norm" in SciPy)
normal = stats.norm(loc=0, scale=1)   # loc = mu, scale = sigma
print(normal.pdf(0))                  # 0.39894   density at the peak
print(normal.pdf(1))                  # 0.24197
print(normal.cdf(1) - normal.cdf(-1)) # 0.68269   <- the "68" in 68-95-99.7
print(normal.cdf(2) - normal.cdf(-2)) # 0.95450   <- the "95"
print(normal.cdf(3) - normal.cdf(-3)) # 0.99730   <- the "99.7"

# --- Sampling, and watching estimates converge on the truth ---------------
rng = np.random.default_rng(seed=0)     # always seed for reproducibility

for n in [10, 100, 10_000, 1_000_000]:
    sample = rng.normal(loc=5.0, scale=2.0, size=n)
    print(f"n={n:>9}  sample mean={sample.mean():.4f}  "
          f"sample std={sample.std(ddof=1):.4f}")
# The estimates wander around the true mu=5 and sigma=2 for small n and
# tighten up as n grows. This is the population/sample distinction made
# visible, and it is why a metric measured on 50 test examples is not
# trustworthy.

# --- Bayes' theorem, vectorized over many priors --------------------------
priors = np.array([0.001, 0.01, 0.05, 0.10, 0.30, 0.50])
sensitivity, fpr = 0.99, 0.05
posteriors = (sensitivity * priors) / (sensitivity * priors + fpr * (1 - priors))
for prior, post in zip(priors, posteriors):
    print(f"  prior={prior:<6} -> P(disease | positive) = {post:.4f}")
# prior=0.001 -> 0.0194     prior=0.01  -> 0.1667
# prior=0.05  -> 0.5103     prior=0.1   -> 0.6875
# prior=0.3   -> 0.8946     prior=0.5   -> 0.9519
# The test never changed. Only the base rate did.
```

The last block is the single most useful thing in this section to internalize: an unchanged, highly accurate test produces a posterior anywhere from 2% to 95% depending purely on the base rate. Whenever someone quotes a model's accuracy on a rare-event problem, ask what the base rate is before believing anything.

## Exercises

1. **Expectation and variance by hand.** A biased four-sided die shows 1 with probability 0.1, 2 with probability 0.2, 3 with probability 0.3, and 4 with probability 0.4. Compute `E[X]`, $E[\mathbf{X}^2]$, `Var(X)`, and the standard deviation.

   **Answer.**
   **Step 1: Check the probabilities sum to 1.** $0.1 + 0.2 + 0.3 + 0.4 = 1.0$ ✓.
   **Step 2: Compute E[X].** $1(0.1) + 2(0.2) + 3(0.3) + 4(0.4) = 0.1 + 0.4 + 0.9 + 1.6$ = **3.0**.
   **Step 3: Compute E[X²]** by squaring each value while keeping its probability: $1(0.1) + 4(0.2) + 9(0.3) + 16(0.4) = 0.1 + 0.8 + 2.7 + 6.4$ = **10.0**.
   **Step 4: Apply the variance formula.** $Var(\mathbf{X}) = \mathbf{E}[X^2] - (\mathbf{E}[\mathbf{X}])^2 = 10.0 - 9.0$ = **1.0**.
   **Step 5: Standard deviation.** $\sqrt (1.0)$ = **1.0**.
   **Step 6: Sanity check with the definition.** Squared deviations from 3: $(1-3)^2=4$, $(2-3)^2=1$, $(3-3)^2=0$, $(4-3)^2=1$. Weighted: $4(0.1) + 1(0.2) + 0(0.3) + 1(0.4) = 0.4 + 0.2 + 0 + 0.4 = 1.0$ ✓. Both routes agree.

2. **Bayes' theorem by hand.** A spam filter flags 95% of spam emails as spam (sensitivity 0.95) and wrongly flags 2% of legitimate emails as spam. Overall, 20% of incoming email is spam. An email arrives and is flagged as spam. (a) What is the probability it is actually spam? (b) Recompute for an inbox where only 1% of email is spam, and explain the difference.

   **Answer, part (a).**
   **Step 1: Write down the givens.** $\mathbf{P}(spam) = 0.20$, so $\mathbf{P}(legit) = 0.80$. $\mathbf{P}(flag | spam) = 0.95$. $\mathbf{P}(flag | legit) = 0.02$.
   **Step 2: Joint probability of spam AND flagged.** $0.95 \times  0.20 = 0.19$.
   **Step 3: Joint probability of legit AND flagged.** $0.02 \times  0.80 = 0.016$.
   **Step 4: Total probability of being flagged.** $0.19 + 0.016 = 0.206$.
   **Step 5: Posterior.** $\mathbf{P}(spam | flag) = 0.19 / 0.206$ ≈ **0.9223**, about 92%.

   **Answer, part (b).**
   **Step 1:** Now $\mathbf{P}(spam) = 0.01$ and $\mathbf{P}(legit) = 0.99$.
   **Step 2:** $\mathbf{P}(flag and spam) = 0.95 \times  0.01 = 0.0095$.
   **Step 3:** $\mathbf{P}(flag and legit) = 0.02 \times  0.99 = 0.0198$.
   **Step 4:** $\mathbf{P}(flag) = 0.0095 + 0.0198 = 0.0293$.
   **Step 5:** $\mathbf{P}(spam | flag) = 0.0095 / 0.0293$ ≈ **0.3242**, about 32%.
   **Step 6: Explain.** The filter is unchanged — same sensitivity, same false-positive rate. What changed is the prior. When spam is rare, the enormous legitimate-email population generates more false alarms (0.0198) than the tiny spam population generates true alarms (0.0095), so most flagged emails are legitimate. A filter tuned on a spammy inbox will infuriate users on a clean one. This is the base-rate effect, and it is why a rare-event classifier needs a much lower false-positive rate than its accuracy figure suggests.

3. **Sample versus population variance.** For the dataset `[10, 12, 14, 16, 18]`, compute the mean, the population variance, and the sample variance, showing the sum of squared deviations. Then explain in one or two sentences when each divisor is the right one.

   **Answer.**
   **Step 1: Mean.** $(10 + 12 + 14 + 16 + 18)/5 = 70/5$ = **14**.
   **Step 2: Deviations.** $-4, -2, 0, 2, 4$. (They sum to 0 ✓.)
   **Step 3: Squared deviations.** `16, 4, 0, 4, 16`, summing to **40**.
   **Step 4: Population variance.** $40/5$ = **8**, so $\sigma  = \sqrt (8) \approx  2.828$.
   **Step 5: Sample variance.** $40/4$ = **10**, so $s = \sqrt (10) \approx  3.162$.
   **Step 6: When to use which.** Divide by *n* only when these five numbers are the entire population you care about (e.g. the exact five servers in your cluster). Divide by $n - 1$ when they are a sample drawn from a larger population you want to make claims about (e.g. five sampled requests out of millions) — the correction compensates for having estimated the mean from the same data, which otherwise makes the spread look artificially small.

4. **Conceptual: correlation, causation, and confounders.** A team finds that users who open the mobile app more than 10 times per week are 4× more likely to renew their subscription (a strong positive correlation). They propose sending push notifications to drive app opens, expecting renewals to rise. Identify at least two ways this reasoning could fail, and name the one kind of evidence that would settle it.

   **Answer.** The correlation is consistent with several worlds, and only one of them makes the intervention work.
   (a) **Reverse causation:** users who already intend to renew — because they find the product valuable — open the app often. Engagement is a *symptom* of intent to renew, not a cause of it. Forcing opens through notifications would then move the symptom without touching the cause.
   (b) **Confounding:** a third variable, such as the user's job role or company size, drives both heavy usage and renewal. Push notifications do not change anyone's job role, so renewals would not move.
   (c) **Intervention changes the mechanism:** even where engagement genuinely helps, *voluntary* opens and *notification-prompted* opens are different behaviors. Notification-driven opens may annoy users and *reduce* renewals — the metric goes up while the outcome goes down. This is a classic case of a proxy metric being gamed, discussed further in Part 7.
   (d) **Selection effect:** if the 10-opens-per-week threshold was chosen by scanning many thresholds for the biggest effect, some of the observed gap is just noise that will not reproduce.
   The only evidence that settles it is a **randomized controlled experiment** (an A/B test): randomly assign users to receive notifications or not, and measure renewal in both groups. Randomization breaks the link between the treatment and every confounder, observed or not, which is exactly what observational correlation cannot do.

5. **Coding exercise.** Implement a function $naive_{bayes}_spam(word_{counts}_spam, word_{counts}_ham, prior_{spam}, message_{words})$ that classifies a message using Bayes' theorem with the naive conditional-independence assumption, in plain Python with no libraries. Use **add-one (Laplace) smoothing** so an unseen word does not zero out the whole product, and work in **log space** so that multiplying many small probabilities does not underflow to zero. Test it on a small corpus and explain both design choices.

   **Answer.**

   ```python
   from math import log


   def naive_bayes_spam(word_counts_spam, word_counts_ham, prior_spam, message_words):
       """Return P(spam | message) using naive Bayes with Laplace smoothing.

       word_counts_spam / word_counts_ham: dict of word -> count in that class
       prior_spam: P(spam) before seeing the message
       message_words: list of words in the message being classified
       """
       vocab = set(word_counts_spam) | set(word_counts_ham)
       vocab_size = len(vocab)
       total_spam = sum(word_counts_spam.values())
       total_ham = sum(word_counts_ham.values())

       # Work with log probabilities: products become sums, which avoids
       # underflow when multiplying dozens of numbers below 1.
       log_p_spam = log(prior_spam)
       log_p_ham = log(1 - prior_spam)

       for word in message_words:
           # Add-one smoothing: every word gets a +1 pseudo-count, and the
           # denominator grows by the vocabulary size to keep it a valid
           # distribution. Without this, one unseen word makes P(msg|class)
           # exactly 0 and permanently vetoes that class.
           p_word_given_spam = (word_counts_spam.get(word, 0) + 1) / (total_spam + vocab_size)
           p_word_given_ham = (word_counts_ham.get(word, 0) + 1) / (total_ham + vocab_size)
           log_p_spam += log(p_word_given_spam)
           log_p_ham += log(p_word_given_ham)

       # Convert the two log scores back to a normalized posterior. Subtract
       # the larger score first (the "log-sum-exp trick") so exp() never
       # overflows or underflows.
       from math import exp
       biggest = max(log_p_spam, log_p_ham)
       spam_score = exp(log_p_spam - biggest)
       ham_score = exp(log_p_ham - biggest)
       return spam_score / (spam_score + ham_score)


   spam_counts = {"free": 30, "win": 20, "money": 25, "meeting": 1, "report": 2}
   ham_counts = {"free": 3, "win": 2, "money": 5, "meeting": 40, "report": 35}

   print(round(naive_bayes_spam(spam_counts, ham_counts, 0.3, ["free", "money"]), 4))
   print(round(naive_bayes_spam(spam_counts, ham_counts, 0.3, ["meeting", "report"]), 4))
   print(round(naive_bayes_spam(spam_counts, ham_counts, 0.3, ["free", "meeting"]), 4))
   print(round(naive_bayes_spam(spam_counts, ham_counts, 0.3, ["quarterly"]), 4))
   # 0.9442   both words are strongly spammy
   # 0.0020   both words are strongly legitimate
   # 0.1600   conflicting evidence: "meeting" is the stronger signal here
   # 0.3173   an unseen word barely moves the 0.30 prior -- exactly right
   ```

   **Why Laplace smoothing:** the naive Bayes score is a product of per-word probabilities. If a word never appeared in the spam training set, $\mathbf{P}(word | spam) = 0$, and multiplying by zero makes the entire spam probability zero no matter how damning every other word is. Adding one pseudo-count to every word in the vocabulary (and adding the vocabulary size to the denominator so it remains a valid distribution) guarantees no probability is ever exactly zero.

   **Why log space:** a 50-word message multiplies 50 numbers, each perhaps around 0.001. Their product is about $10^-150$, which rounds to exactly 0 in double-precision floating point, destroying the comparison. Taking logarithms turns the product into a sum of manageable negative numbers, and because the logarithm is strictly increasing, whichever class has the larger log score also has the larger probability. This same technique is why every real classifier in this book computes $log_{\text{softmax} }$ rather than $\text{softmax} $ followed by $\log $.

6. **Conceptual: what the Bernoulli formula has to do with cross-entropy.** Starting from $\mathbf{P}(\mathbf{X} = \mathbf{x}) = p^\mathbf{x} (1-p)^(1-\mathbf{x})$, take the natural logarithm of both sides and negate the result. What do you get, and why does a training procedure minimize that quantity instead of maximizing the probability directly?

   **Answer.**
   **Step 1:** Take logs. Using $ln(ab) = ln a + ln b$ and $ln(a^b) = b\cdot ln a$:
   $ln \mathbf{P}(\mathbf{X} = \mathbf{x}) = \mathbf{x}\cdot ln(p) + (1 - \mathbf{x})\cdot ln(1 - p)$.
   **Step 2:** Negate: $-ln \mathbf{P}(\mathbf{X} = \mathbf{x}) = -[\mathbf{x}\cdot ln(p) + (1 - \mathbf{x})\cdot ln(1 - p)]$. That expression, with $\mathbf{x}$ renamed to the true label $\mathbf{y}$ and $p$ renamed to the model's predicted probability $ŷ$, is **exactly binary cross-entropy loss**.
   **Step 3: Why logs?** Over a whole dataset, the probability of all the observations is a *product* of per-example probabilities. Products of thousands of numbers below 1 underflow to zero and have awkward derivatives. Taking the log converts the product to a sum, which is numerically stable and differentiates term by term.
   **Step 4: Why negate?** We want the model to make the data *most* probable, so we want to maximize the log-probability. Optimization machinery is conventionally written to *minimize*, so we flip the sign and minimize the negative log-probability instead. Maximizing $\ln  \mathbf{P}$ and minimizing $-ln \mathbf{P}$ are the same problem.
   **Step 5: Sanity-check the numbers.** If the true label is $\mathbf{y} = 1$ and the model confidently and correctly predicts $ŷ = 0.99$, the loss is $-ln(0.99) \approx  0.01$ — nearly zero. If it confidently and wrongly predicts $ŷ = 0.01$, the loss is $-ln(0.01) \approx  4.6$ — large. And as $ŷ \rightarrow  0$ with $\mathbf{y} = 1$, the loss goes to infinity, which is the mathematical statement that being confidently wrong should be punished without limit.

## Key Takeaways

- A **random variable** assigns a number to each outcome; it is **discrete** if its values can be listed and **continuous** if they fill a range. A **probability distribution** specifies how probability is spread over those values — a PMF for discrete variables, a PDF (density, where probability is the *area*) for continuous ones.
- The **Bernoulli** distribution $\mathbf{P}(\mathbf{X}=\mathbf{x}) = p^\mathbf{x}(1-p)^(1-\mathbf{x})$ models one yes/no trial and underlies every binary classifier and binary cross-entropy. The **Binomial** counts successes over *n* independent trials. The **Gaussian** is the bell curve set entirely by its mean *μ* and standard deviation *σ*, with the 68-95-99.7 rule as a quick sanity check.
- **Expectation** $\mathbf{E}[\mathbf{X}] = \sum  \mathbf{x}\cdot \mathbf{P}(\mathbf{X}=\mathbf{x})$ is the long-run average. **Variance** $Var(\mathbf{X}) = \mathbf{E}[X^2] - (\mathbf{E}[\mathbf{X}])^2$ is the average squared distance from that average; its square root, the **standard deviation**, is in the original units.
- **Conditional probability** $\mathbf{P}(\mathbf{A}|\mathbf{B}) = \mathbf{P}(\mathbf{A} and \mathbf{B})/\mathbf{P}(\mathbf{B})$ restricts the world to *B* and renormalizes. $\mathbf{P}(\mathbf{A}|\mathbf{B})$ and $\mathbf{P}(\mathbf{B}|\mathbf{A})$ are different quantities, and confusing them is the most common probability mistake in ML.
- **Bayes' theorem** $\mathbf{P}(\mathbf{A}|\mathbf{B}) = \mathbf{P}(\mathbf{B}|\mathbf{A})\mathbf{P}(\mathbf{A})/\mathbf{P}(\mathbf{B})$ converts prior belief plus evidence into a posterior. When the prior is small, even a highly accurate test yields a low posterior: a 99% sensitive test for a 1%-prevalence disease gives only a 16.7% chance of disease given a positive result.
- **Independence** means $\mathbf{P}(\mathbf{A} and \mathbf{B}) = \mathbf{P}(\mathbf{A})\mathbf{P}(\mathbf{B})$ — knowing one event tells you nothing about the other.
- The **population** is what you care about; the **sample** is what you have. Sample variance divides by $n - 1$ (Bessel's correction) to compensate for having estimated the mean from the same data. NumPy defaults to $ddof=0$; in ML you almost always want $ddof=1$.
- **Correlation** $r = Cov(\mathbf{X},\mathbf{Y})/(s_X s_Y)$ is a unit-free measure between −1 and 1 of *linear* association only. It cannot establish causation — reverse causation, confounders, and selection effects all produce correlation. Only a randomized experiment settles the question.

## Further Reading

- **Joseph Blitzstein and Jessica Hwang, *Introduction to Probability*** — the clearest modern first course; the chapters on conditional probability and Bayes' rule cover the diagnostic-test paradox at length, and the free Harvard Stat 110 lecture videos follow the book directly.
- **Sheldon Ross, *A First Course in Probability*** — the standard reference, including the full proof of the Central Limit Theorem and the algebraic justification of Bessel's $n-1$ correction, both of which this chapter stated without proof.
- **David MacKay, *Information Theory, Inference, and Learning Algorithms*** (free online) — links probability to information theory and shows exactly why cross-entropy is the natural loss for a probabilistic classifier.
- **Judea Pearl and Dana Mackenzie, *The Book of Why*** — a readable treatment of the correlation-versus-causation problem, confounders, and what randomized experiments actually buy you. Directly relevant to avoiding spurious features in production models.
- **The SciPy `scipy.stats` documentation** ($docs.scipy.org/doc/scipy/reference/stats.html$) — the catalog of distributions, each with `.pdf`, `.pmf`, `.cdf`, `.mean`, `.var`, and `.rvs` sampling, which is the practical toolkit for everything in this chapter.
