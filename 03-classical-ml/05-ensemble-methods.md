# Ensemble Methods

## Intuition

The previous chapter ended on an uncomfortable note: a single decision tree is unstable, overfits by default, and is rarely the best model for anything. This chapter is about the discovery that turned that weakness into the most reliable family of models for tabular data — **combine many mediocre models and the combination is excellent.**

The everyday version is a jury. No individual juror is a perfect judge of guilt, but twelve people voting together are more reliable than any one of them, provided their mistakes are not all the same mistake. That proviso is the entire technical content of this chapter. If all twelve jurors share a bias, the vote inherits it and averaging accomplishes nothing.

**A concrete miniature.** Three trees classify five test points, and each tree is individually mediocre — one gets 3/5, the others 4/5:

| Point | truth | tree 1 | tree 2 | tree 3 | majority |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 1 | 0 | **1** ✓ |
| 2 | 0 | 0 | 1 | 0 | **0** ✓ |
| 3 | 1 | 1 | 1 | 1 | **1** ✓ |
| 4 | 1 | 0 | 1 | 1 | **1** ✓ |
| 5 | 0 | 1 | 0 | 0 | **0** ✓ |

Individually: 0.60, 0.80, 0.80. Together: **1.00**. Every mistake gets outvoted, because no two trees make the *same* mistake. That is the whole idea, and the rest of the chapter is about how to build models whose mistakes differ.

**The math behind the intuition.** If each of $\mathbf{B}$ models is right with probability $p$ and their errors are *independent*, the majority vote is right with probability $\sum _{k>\mathbf{B}/2} \mathbf{C}(\mathbf{B},k) p^k (1-p)^{\mathbf{B}-k}$. At $p = 0.7$: three models give **0.784**, five give **0.837**, and the number climbs toward 1 as $\mathbf{B}$ grows. This is Condorcet's jury theorem, and note the crucial condition: **$p > 0.5$ and independent errors.** With $p < 0.5$ the vote makes things worse, and with perfectly correlated errors nothing changes at all.

**Two families, two philosophies.**

**Bagging** builds many models *in parallel*, each on a slightly different random sample of the data, and averages them. Each model is deliberately allowed to overfit — deep, unpruned trees with high variance — and averaging cancels the variance out. The metaphor is polling: ask many noisy sources and average away the noise. **Random forests** are bagging plus one more trick, and are the archetype.

**Boosting** builds models *sequentially*, each one focused on the mistakes of its predecessors, and adds them up. Each model is deliberately weak — often a single-split stump — and the sequence gradually assembles a strong one. The metaphor is a student reviewing wrong answers: each round works only on what is still unlearned. **AdaBoost** and **gradient boosting** (XGBoost, LightGBM) are the archetypes.

The distinction maps cleanly onto [Bias, Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md): **bagging attacks variance, boosting attacks bias.** That single sentence predicts almost every behavioural difference between them, including why bagging is nearly impossible to overfit with and boosting very much is. This chapter measures both.

## The Math

### Bagging: Bootstrap Aggregating

**Step 1: the problem to solve.** A deep decision tree has low bias (it can fit anything) and high variance (retrain it on a slightly different sample and you get a different tree). If we could train $\mathbf{B}$ trees on $\mathbf{B}$ *independent* datasets and average their predictions, the bias would stay put and the variance would fall by a factor of $\mathbf{B}$ — the standard result that averaging $\mathbf{B}$ independent quantities of variance $\sigma ²$ yields variance $\sigma ²/\mathbf{B}$.

**Step 2: the obstacle.** We do not have $\mathbf{B}$ independent datasets. We have one.

**Step 3: the bootstrap.** Simulate extra datasets by resampling the one you have, **with replacement**, to the same size `n`. Each such **bootstrap sample** contains some examples multiple times and omits others entirely, so each is a slightly different view of the data, and a high-variance model trained on it comes out slightly different.

**Step 4: how different, exactly?** The probability that a specific example is *not* chosen on any one of the `n` draws is $1 - 1/n$, so the probability it is missing from the entire sample is $(1 - 1/n)^n$. As `n` grows this converges to $1/e = 0.3679$. So a bootstrap sample contains roughly **63.2% of the distinct original examples**, and each tree misses about a third of the data — which is exactly the source of the diversity.

| n | $1 - (1 - 1/n)^n$ (fraction distinct) |
|---|---|
| 5 | 0.6723 |
| 10 | 0.6513 |
| 100 | 0.6340 |
| 1000 | 0.6323 |

**Step 5: aggregate.** For classification, take a majority vote (**hard voting**) or average the predicted probabilities (**soft voting**, usually better because it uses the models' confidence). For regression, take the mean.

**Step 6: get validation for free.** Each example is out-of-bag for roughly 36.8% of the trees — those that never saw it. Predicting each example with only *its* out-of-bag trees gives an unbiased held-out estimate without a separate validation split. That is the **OOB score**, and it is bagging's most underused feature.

**Worked example: bagging on a 5-row dataset.** Suppose $n = 5$ with examples labelled A–E.

**Step 1:** Draw bootstrap sample 1: `[C, A, C, E, B]`. Distinct examples: {A, B, C, E} = 4 of 5. Out-of-bag: **{D}**. C appears twice, so it counts double in the tree's loss.

**Step 2:** Bootstrap sample 2: `[B, B, D, A, D]`. Distinct: {A, B, D} = 3 of 5. Out-of-bag: **{C, E}**.

**Step 3:** Bootstrap sample 3: `[E, D, A, E, C]`. Distinct: {A, C, D, E} = 4. Out-of-bag: **{B}**.

**Step 4:** Train one tree per sample. They differ because their training sets differ — tree 2 has never seen C or E at all and cannot possibly carve out a leaf for them.

**Step 5:** Average of distinct fractions: $(4 + 3 + 4)/15 = 0.7333$. Small-`n` noise around the theoretical 0.6723 for $n = 5$; with 2,000 simulated samples the observed average is 0.6749, matching the theory.

**Step 6:** OOB scoring: example C is out-of-bag only for tree 2, so its OOB prediction comes from tree 2 alone. With 100 trees rather than 3, each example would have roughly 37 votes — plenty for a stable estimate.

**Why it works, and the limit.** Averaging $\mathbf{B}$ models each of variance $\sigma ²$ and pairwise correlation $\rho$ gives a variance of $\rho \sigma ² + (1-\rho )\sigma ²/\mathbf{B}$. The second term vanishes as $\mathbf{B} \rightarrow  ∞$, but **the first term does not.** Bootstrap samples overlap by about 63%, so the trees are correlated, $\rho$ is well above zero, and there is a floor below which adding trees stops helping. Removing that floor is exactly what random forests do.

Note also what bagging does *not* do: it leaves bias untouched. Averaging 100 stumps gives you approximately one stump. This is measured directly in the code below, where 100 bagged stumps score 0.6433 against a single stump's 0.6400 — no improvement at all — while 100 bagged unpruned trees go from 0.7733 to **0.8733**.

### Random Forests: Bagging Plus Feature Randomness

**Step 1: identify the correlation.** In bagging, every tree sees every feature. If one feature is dominant, *every* tree splits on it at the root, and the trees end up structurally similar. Their errors correlate, $\rho$ stays high, and the variance floor stays high.

**Step 2: the fix.** At **each split**, restrict the tree to a random subset of $m$ of the $d$ features, chosen fresh at every node. A tree that does not get to see the dominant feature at its root is forced to find a different, weaker split, and the resulting trees are structurally diverse.

**Step 3: the tradeoff.** Each individual tree gets *worse* (it is sometimes denied its best split, so its bias rises), but the correlation $\rho$ falls, which lowers the ensemble variance. Empirically the second effect wins comfortably. This is the counter-intuitive heart of random forests: **deliberately handicapping each member improves the whole.**

**Step 4: choosing $m$.** The conventional defaults are $m = \\sqrt {d} $ for classification and $m = d/3$ for regression. Small $m$ means more decorrelation and more per-tree bias; $m = d$ recovers plain bagging. In scikit-learn this is $max_{features}$.

**Worked example.** With $d = 9$ features, $m = \\sqrt {9}  = 3$. At the root, the tree draws 3 features at random — say {age, income, region} — and picks the best split among only those, even if the globally best split is on {credit_score}. At the next node down it draws a *fresh* 3 — perhaps {credit_score, tenure, age} — and can now use credit_score. Over 500 trees, credit_score appears at the root in only about $1 - (1 - 3/9)^1 = 33%$ of them, so two-thirds of the forest is built around something else. That is the decorrelation, made concrete.

### Boosting: AdaBoost

Boosting inverts every assumption. The learners are **weak** (barely better than chance), they are built **sequentially**, and each one is trained on a *reweighted* version of the data that emphasizes what the previous ones got wrong.

**The AdaBoost algorithm.** Labels are $\mathbf{y} ∈ {-1, +1}$ (not 0/1 — the arithmetic below depends on it).


$$
1. Initialize weights wᵢ = 1/n\quad \text{for} \quad all examples.
2. For m = 1..M:
   a. Fit a weak learner h_m minimizing the WEIGHTED error.
   b. Compute the weighted error rate  \epsilon ₘ = \sum _{i: h(xᵢ)\neq yᵢ} wᵢ.
   c. Compute the learner's weight     \alpha ₘ = ½ \ln ((1 - \epsilon ₘ)/\epsilon ₘ).
   d. Update  wᵢ \leftarrow  wᵢ \cdot  \exp (-\alpha ₘ yᵢ h_m(xᵢ)),  then normalize so \sum wᵢ = 1.
3. Final model: H(\mathbf{x}) = sign( \sum ₘ \alpha ₘ h_m(\mathbf{x}) ).
$$


**Reading step 2c.** $\alpha ₘ$ is how much the ensemble trusts learner $m$, and its shape is exactly right:

- $\epsilon  = 0.5$ (chance) → $\alpha  = ½ ln(1) = 0$ — the learner is ignored entirely.
- $\epsilon  = 0.3$ → $\alpha  = ½ ln(2.333) = 0.4236$ — a decent vote.
- $\epsilon  = 0.1$ → $\alpha  = ½ ln(9) = 1.0986$ — a strong vote.
- $\epsilon  \rightarrow  0$ → $\alpha  \rightarrow  ∞$ — a perfect learner takes over (real implementations cap this).
- $\epsilon  > 0.5$ → $\alpha  < 0$ — a learner *worse* than chance gets a negative weight, i.e. the ensemble inverts it, which is the correct thing to do.

**Reading step 2d.** The exponent $-\alpha ₘ yᵢ h_m(xᵢ)$ uses a trick that only works with ±1 labels: if the prediction is correct then $yᵢ h(xᵢ) = +1$ and the weight is multiplied by $e^{-\alpha } < 1$ (shrunk); if it is wrong then $yᵢ h(xᵢ) = -1$ and the weight is multiplied by $e^{+\alpha } > 1$ (grown). **Misclassified examples get heavier, so the next learner is forced to attend to them.**

**Worked example: two rounds of AdaBoost, by hand.** Ten points on a line, $\mathbf{x} = 0, 1, ..., 9$, with labels:

| x | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| y | +1 | +1 | +1 | −1 | −1 | −1 | +1 | +1 | +1 | −1 |

The weak learners available are **decision stumps**: "predict $+1$ if $\mathbf{x} < t$, else $-1$" (or its negation). No single stump can do well here — the labels change sign three times and a stump changes sign once.

**Round 1**

**Step 1: initialize.** $wᵢ = 1/10 = 0.1$ for all ten points, so $\sum \mathbf{w} = 1.0$ ✓.

**Step 2: find the best stump.** Every stump is scored by its weighted error. The stump "$\mathbf{x} < 2.5 \rightarrow  +1$, else $-1$" gets the first six points right (0,1,2 are $+1$ ✓; 3,4,5 are $-1$ ✓) and the last one right (9 is $-1$ ✓), missing only $\mathbf{x} = 6, 7, 8$.

**Step 3: compute the weighted error.** Three misclassified points, each of weight 0.1: $\epsilon ₁ = 0.1 + 0.1 + 0.1 = 0.3$. (No other stump does better; check a few — "$\mathbf{x} < 5.5 \rightarrow  +1$" misses 6,7,8 as well as nothing else? No: it also gets 3,4,5 wrong, giving $\epsilon  = 0.6$.)

**Step 4: compute the learner weight.** $\alpha ₁ = ½ ln((1 - 0.3)/0.3) = ½ ln(0.7/0.3) = ½ ln(2.33333) = ½ (0.847298) = 0.423649$.

**Step 5: update the weights.** Correct points are multiplied by $e^{-0.423649} = 0.654654$; wrong points by $e^{+0.423649} = 1.527525$.

- Seven correct points: $0.1 \times  0.654654 = 0.065465$ each.
- Three wrong points (6, 7, 8): $0.1 \times  1.527525 = 0.152753$ each.

**Step 6: normalize.** $Z₁ = 7(0.065465) + 3(0.152753) = 0.458258 + 0.458258 = 0.916515$. Note the two halves are exactly equal — that is a general property of AdaBoost's update, and a useful correctness check: **after every round, the misclassified points collectively carry exactly half the total weight.** Dividing:

- Correct: $0.065465/0.916515 = 0.071429 = 1/14$
- Wrong: $0.152753/0.916515 = 0.166667 = 1/6$

New weights: $[1/14, 1/14, 1/14, 1/14, 1/14, 1/14, 1/6, 1/6, 1/6, 1/14]$, summing to $7/14 + 3/6 = 0.5 + 0.5 = 1$ ✓. Points 6, 7, 8 now weigh **2.33× more** than the rest.

**Round 2**

**Step 7: refit under the new weights.** Because points 6–8 are now expensive to get wrong, the best stump changes. It is "$\mathbf{x} < 8.5 \rightarrow  +1$, else $-1$", which predicts $+1$ for $\mathbf{x} = 0..8$ and $-1$ for $\mathbf{x} = 9$. It is right on 0,1,2 and 6,7,8 and 9, and wrong on 3, 4, 5.

**Step 8: weighted error.** The three errors are points 3, 4, 5, each now carrying weight $1/14 = 0.071429$: $\epsilon ₂ = 3/14 = 0.214286$. Note this stump gets three points wrong — the same count as round 1 — but a *lower* error, because the points it misses are now the cheap ones. **The reweighting is what makes a different learner look best.**

**Step 9: learner weight.** $\alpha ₂ = ½ ln((1 - 0.214286)/0.214286) = ½ ln(0.785714/0.214286) = ½ ln(3.66667) = ½ (1.299283) = 0.649641$. Larger than $\alpha ₁$, as it should be for a lower error.

**Step 10: update again.** $e^{-\alpha ₂} = 0.522233$, $e^{+\alpha ₂} = 1.914854$.

- Points 0, 1, 2 and 9 (correct, weight 1/14): $0.071429 \times  0.522233 = 0.037302$
- Points 3, 4, 5 (wrong, weight 1/14): $0.071429 \times  1.914854 = 0.136775$
- Points 6, 7, 8 (correct, weight 1/6): $0.166667 \times  0.522233 = 0.087039$

$Z₂ = 4(0.037302) + 3(0.136775) + 3(0.087039) = 0.149208 + 0.410325 + 0.261117 = 0.820650$. Normalizing:

- Points 0, 1, 2, 9: $0.045455 = 1/22$
- Points 3, 4, 5: $0.166667 = 1/6$
- Points 6, 7, 8: `0.106061`

Check: $4(0.045455) + 3(0.166667) + 3(0.106061) = 0.181818 + 0.5 + 0.318182 = 1.0$ ✓, and once again the three misclassified points carry exactly `0.5` ✓. Attention has now shifted to points 3–5.

**Round 3 and the payoff.** A third round selects "$\mathbf{x} < 5.5 \rightarrow  -1$, else $+1$" with $\epsilon ₃ = 0.181818$ and $\alpha ₃ = 0.752039$. The final model is:


$$
H(\mathbf{x}) = sign( 0.4236\cdot h₁(\mathbf{x}) + 0.6496\cdot h₂(\mathbf{x}) + 0.7520\cdot h₃(\mathbf{x}) )
$$


Evaluate it at four representative points:

- $\mathbf{x} = 0$: $h₁=+1, h₂=+1, h₃=-1$ → $0.4236 + 0.6496 - 0.7520 = +0.3212$ → **+1** ✓
- $\mathbf{x} = 3$: $h₁=-1, h₂=+1, h₃=-1$ → $-0.4236 + 0.6496 - 0.7520 = -0.5260$ → **−1** ✓
- $\mathbf{x} = 6$: $h₁=-1, h₂=+1, h₃=+1$ → $-0.4236 + 0.6496 + 0.7520 = +0.9780$ → **+1** ✓
- $\mathbf{x} = 9$: $h₁=-1, h₂=-1, h₃=+1$ → $-0.4236 - 0.6496 + 0.7520 = -0.3212$ → **−1** ✓

All ten points are classified correctly. **Three stumps scoring 7/10, 7/10 and 6/10 individually combine into a model scoring 10/10** — on a problem no single stump can get above 70% on. That is boosting.

### Gradient Boosting: Fitting the Residuals

Gradient boosting reframes boosting so it works for any differentiable loss, and the regression case is the one to understand first because it is almost embarrassingly simple: **each new model is fit to the errors the current ensemble is still making.**


$$
1. F₀(\mathbf{x}) = the mean of \mathbf{y}            (the best possible constant prediction)
2. For m = 1..M:
   a. Compute residuals  rᵢ = yᵢ - F_{m-1}(xᵢ)
   b. Fit a small regression tree h_m to those residuals
   c. Update  F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu  \cdot  h_m(\mathbf{x})
3. Return F_M
$$


$\nu$ is the **learning rate** (shrinkage), typically 0.01–0.1 in practice. It deliberately takes only a fraction of each correction, which requires more trees but generalizes markedly better — the same "many small steps beat few large ones" principle as in [Optimization Basics](../01-math-foundations/04-optimization-basics.md).

**Where the name comes from.** For squared loss $\mathbf{L} = ½(\mathbf{y} - \mathbf{F})²$, the derivative with respect to the prediction is $\partial \mathbf{L}/\partial \mathbf{F} = \mathbf{F} - \mathbf{y}$, so the *negative* gradient is $\mathbf{y} - \mathbf{F}$ — exactly the residual. Fitting a tree to the residuals is therefore fitting a tree to the negative gradient, i.e. taking a gradient descent step in *function* space rather than parameter space. Swap in a different loss (log loss for classification, absolute error for robustness, quantile loss for intervals) and step 2a changes to that loss's negative gradient; everything else stays.

**Worked example: two rounds of gradient boosting.** Four points: $\mathbf{x} = [1, 2, 3, 4]$, $\mathbf{y} = [10, 12, 20, 26]$. Weak learner: a depth-1 regression tree (a stump), chosen by variance reduction as in the [previous chapter](04-decision-trees.md). Learning rate $\nu  = 1.0$ for clarity.

**Step 1: initialize.** $F₀ = ȳ = (10 + 12 + 20 + 26)/4 = 68/4 = 17$ for every point. Initial MSE: deviations $-7, -5, 3, 9$, squares `49, 25, 9, 81`, sum `164`, $MSE = 41.0$.

**Step 2: compute residuals.** $r = \mathbf{y} - F₀ = [-7, -5, 3, 9]$.

**Step 3: fit a stump to the residuals.** Score the three candidate thresholds by variance reduction (parent variance $= 41.0$):

| threshold | left residuals | right residuals | weighted child variance | reduction |
|---|---|---|---|---|
| 1.5 | $[-7]$ (var 0) | $[-5, 3, 9]$ (mean 2.3333, var 32.8889) | 24.6667 | 16.3333 |
| **2.5** | $[-7, -5]$ (mean −6, var 1) | `[3, 9]` (mean 6, var 9) | **5.0000** | **36.0000** |
| 3.5 | $[-7, -5, 3]$ (mean −3, var 18.6667) | `[9]` (var 0) | 14.0000 | 27.0000 |

The winner is $\mathbf{x} < 2.5$, predicting **−6** on the left and **+6** on the right.

**Step 4: update.** $F₁ = F₀ + 1.0 \times  h₁ = [17-6, 17-6, 17+6, 17+6] = [11, 11, 23, 23]$. New residuals: $[-1, +1, -3, +3]$. New MSE: $(1 + 1 + 9 + 9)/4 = 5.0$ — down from 41.0.

**Step 5: round 2, refit on the new residuals.** Parent variance is now 5.0. Candidates:

| threshold | left | right | weighted variance | reduction |
|---|---|---|---|---|
| 1.5 | $[-1]$ | $[1, -3, 3]$ (mean 0.3333, var 6.2222) | 4.6667 | 0.3333 |
| 2.5 | $[-1, 1]$ (mean 0, var 1) | $[-3, 3]$ (mean 0, var 9) | 5.0000 | 0.0000 |
| **3.5** | $[-1, 1, -3]$ (mean −1, var 2.6667) | `[3]` (var 0) | **2.0000** | **3.0000** |

Winner: $\mathbf{x} < 3.5$, predicting **−1** on the left and **+3** on the right. Note the threshold *moved* — round 2 addresses a completely different part of the data than round 1, because round 1 already handled that part.

**Step 6: update again.** $F₂ = [11-1, 11-1, 23-1, 23+3] = [10, 10, 22, 26]$. Residuals: $[0, +2, -2, 0]$. MSE: $(0 + 4 + 4 + 0)/4 = 2.0$.

**Step 7: read the trajectory.** MSE went $41.0 \rightarrow  5.0 \rightarrow  2.0$, and the predictions $[17,17,17,17] \rightarrow  [11,11,23,23] \rightarrow  [10,10,22,26]$ marched toward the targets `[10, 12, 20, 26]`. Two of the four are now exact. Continue and the fit keeps improving on training data — and this is precisely the danger. **Unlike bagging, boosting will happily drive the training error to zero and keep going into overfitting.** The defences are the learning rate $\nu$, a small $max_{depth}$ (2–6 is typical), and early stopping on a validation set.

**Step 8: the effect of shrinkage.** With $\nu  = 0.5$ and the same data, round 1 gives $F₁ = [14, 14, 20, 20]$ (MSE 14.0 instead of 5.0), and round 2 selects a *different* stump (threshold 3.5, leaves −2 and +6) reaching MSE 5.0. Slower per round, but each tree is a smaller, less committal correction, and the sequence explores more before settling. In practice $\nu  = 0.05$ with 500 trees beats $\nu  = 1.0$ with 20 almost every time.

### Random Forest or Gradient Boosting? A Practical Comparison

Both are ensembles of trees; the choice comes up in almost every tabular project and in most interviews.

| | **Random Forest** | **Gradient Boosting** (XGBoost/LightGBM) |
|---|---|---|
| Trees are built | in parallel, independently | sequentially, each fixing the last |
| Individual trees | deep, low bias, high variance | shallow (depth 2–6), high bias |
| Attacks | **variance** | **bias** |
| More trees | monotonically safe; plateaus | can start to overfit |
| Key hyperparameters | $n_{estimators}$, $max_{features}$ | $learning_{rate}$, $n_{estimators}$, $max_{depth}$ |
| Tuning effort | low — defaults are usually fine | high — $learning_{rate}$ × $n_{estimators}$ interact |
| Training | embarrassingly parallel | inherently sequential |
| Typical accuracy | very good | usually the best, when tuned |
| Noise robustness | high | lower — it will chase mislabeled points |
| Free validation | OOB score | none (use early stopping) |

**When to reach for a random forest:** as a first model on any tabular problem; when you have little time to tune; when labels are noisy; when you need a quick, trustworthy feature-importance read; when training must parallelize across many cores; when you want an honest score without carving out a validation set.

**When to reach for gradient boosting:** when the last 1–3% of accuracy is worth real effort; on a Kaggle-style leaderboard (where boosted trees win almost everything tabular); when you have clean labels and a proper validation set for early stopping; when you need a custom loss (ranking, quantile, Poisson) — gradient boosting accepts any differentiable loss and random forests do not.

**In practice**, fit a random forest first to establish a baseline and read the feature importances, then try LightGBM or XGBoost and see whether the tuning effort pays for itself. Often it does not.

## Where This Is Used in Machine Learning

**Tabular data, essentially everywhere.** Fraud detection, credit risk, churn prediction, demand forecasting, insurance pricing, click-through-rate prediction — gradient-boosted trees are the default and frequently the final answer. On structured data with fewer than a few million rows, a well-tuned LightGBM model is very hard to beat with a neural network, and multiple published benchmarks confirm this. If a job description says "ML on tabular data", it means this chapter.

**Learning to rank.** Search and recommendation systems rank candidates with **LambdaMART**, a gradient-boosted tree model with a ranking-specific loss. XGBoost and LightGBM both ship `rank:pairwise` / `lambdarank` objectives, and they remain a strong component of production ranking stacks. See [Ranking and Search Systems](../08-ml-interviews-and-systems/03-ranking-and-search-systems.md).

**Feature importance and model explanation.** Forests and boosted models supply $feature_{importances}_$ cheaply, and **SHAP values** — which have an exact, fast algorithm for tree ensembles (TreeSHAP) — give per-prediction attributions. This combination is why boosted trees dominate in regulated industries that need both accuracy and per-decision explanations.

**Random forests as a robust default.** Because they need almost no tuning and no feature scaling, forests are the standard "just get me a number" model: baselining a new dataset, imputing missing values (`MissForest`), estimating feature relevance before building something bigger, or serving as a quick sanity check that a labelling pipeline works.

**Ensembling beyond trees.** The idea generalizes. **Voting/averaging** across genuinely different model families (a linear model, a forest, a neural net) exploits their different biases. **Stacking** trains a meta-model on the base models' out-of-fold predictions and is the standard way competition winners squeeze out the final fraction of a percent. And in deep learning, **model ensembles** (train the same architecture with $k$ seeds and average) reliably beat any single run — while **dropout** is often described as an implicit ensemble of subnetworks (Part 4).

**Where ensembles are the wrong choice:** when you need a model a human can read (an ensemble of 500 trees is not interpretable, however good its importances are); when inference latency or memory is tight (500 trees is 500 traversals, though tools like `treelite` help); and on raw images/audio/text, where the feature representation matters far more than the ensembling and deep networks win outright.

## Diagrams

**Diagram 1: bagging — parallel trees, bootstrap samples, majority vote.**

```mermaid
flowchart TD
    D["TRAINING SET, n = 500 examples"]
    D -->|"bootstrap: draw 500 WITH replacement"| B1["Sample 1<br/>~63.2% distinct examples<br/>some rows duplicated<br/>OOB: the other ~36.8%"]
    D -->|"bootstrap"| B2["Sample 2<br/>a different ~63.2%<br/>OOB: a different ~36.8%"]
    D -->|"bootstrap"| B3["Sample 3 ... Sample 200"]
    B1 --> T1["TREE 1<br/>grown DEEP and unpruned:<br/>low bias, HIGH VARIANCE.<br/>Overfitting each tree is fine --<br/>it is the point."]
    B2 --> T2["TREE 2<br/>different data, different splits,<br/>different mistakes"]
    B3 --> T3["TREES 3 ... 200"]
    T1 --> AGG["AGGREGATE<br/>classification: majority vote, or average<br/>the predicted probabilities (soft voting)<br/>regression: mean of the predictions"]
    T2 --> AGG
    T3 --> AGG
    AGG --> OUT["MEASURED RESULT on noisy circular data:<br/>single unpruned tree  test 0.7733<br/>200 bagged trees      test 0.8733<br/>+10 points from averaging alone"]
    AGG --> OOB["FREE VALIDATION (OOB score)<br/>score each example using ONLY the<br/>~37% of trees that never saw it.<br/>Measured OOB 0.8440 vs true test 0.8733 --<br/>slightly pessimistic, no split needed."]
    OUT --> LIM["THE LIMIT: variance of an average is<br/>rho x sigma^2 + (1-rho) sigma^2 / B.<br/>The second term dies as B grows;<br/>the FIRST does not. Bootstrap samples<br/>overlap ~63%, so trees are correlated<br/>and rho > 0. Killing rho is what<br/>random forests add."]
    OUT --> BIAS["AND WHAT BAGGING CANNOT DO:<br/>it averages away VARIANCE, not BIAS.<br/>single stump      test 0.6400<br/>100 bagged stumps test 0.6433<br/>Averaging 100 stumps gives you a stump."]
```

**Diagram 2: boosting — sequential learners on reweighted data.** The actual AdaBoost numbers from the worked example.

```mermaid
flowchart TD
    W0["ROUND 1 WEIGHTS<br/>all ten points equal: w = 0.1<br/>sum = 1.0"]
    W0 --> H1["WEAK LEARNER h1<br/>stump: x &lt; 2.5 -> +1, else -1<br/>misses points 6, 7, 8<br/>weighted error eps1 = 0.300000<br/>alpha1 = 0.5 ln(0.7/0.3) = 0.423649"]
    H1 --> U1["REWEIGHT: w x exp(-alpha y h)<br/>correct x e^-0.4236 = 0.654654<br/>wrong   x e^+0.4236 = 1.527525<br/>normalize by Z1 = 0.916515"]
    U1 --> W1["ROUND 2 WEIGHTS<br/>points 0-5, 9: 1/14 = 0.071429<br/>points 6, 7, 8: 1/6 = 0.166667<br/>the three errors now weigh 2.33x more<br/>CHECK: errors carry exactly half the mass"]
    W1 --> H2["WEAK LEARNER h2<br/>stump: x &lt; 8.5 -> +1, else -1<br/>misses points 3, 4, 5<br/>SAME error COUNT as h1, but they are<br/>now the CHEAP points:<br/>eps2 = 3/14 = 0.214286<br/>alpha2 = 0.649641 (higher trust)"]
    H2 --> U2["REWEIGHT again, Z2 = 0.820650"]
    U2 --> W2["ROUND 3 WEIGHTS<br/>points 0,1,2,9: 1/22 = 0.045455<br/>points 3,4,5:   1/6  = 0.166667<br/>points 6,7,8:   0.106061"]
    W2 --> H3["WEAK LEARNER h3<br/>stump: x &lt; 5.5 -> -1, else +1<br/>eps3 = 0.181818, alpha3 = 0.752039"]
    H3 --> FIN["FINAL MODEL<br/>H(x) = sign(0.4236 h1 + 0.6496 h2 + 0.7520 h3)<br/><br/>x=0: +0.4236 +0.6496 -0.7520 = +0.3212 -> +1<br/>x=3: -0.4236 +0.6496 -0.7520 = -0.5260 -> -1<br/>x=6: -0.4236 +0.6496 +0.7520 = +0.9780 -> +1<br/>x=9: -0.4236 -0.6496 +0.7520 = -0.3212 -> -1<br/><br/>10/10 CORRECT, from stumps scoring<br/>7/10, 7/10 and 6/10 alone."]
    FIN --> RISK["THE FLIP SIDE: boosting attacks BIAS,<br/>and it does not stop on its own.<br/>Measured: GradientBoosting test accuracy<br/>0.8200 at 20 trees, 0.8033 at 1000.<br/>Defences: small learning rate, shallow<br/>trees, EARLY STOPPING on validation."]
```

**Diagram 3: random forest feature sampling — the extra randomness on top of bagging.**

```mermaid
flowchart TD
    P["PROBLEM WITH PLAIN BAGGING<br/>every tree sees all d features.<br/>If one feature is dominant, EVERY tree<br/>splits on it at the root, so the trees<br/>look alike, their errors correlate,<br/>and the variance floor rho x sigma^2 stays high."]
    P --> R["RANDOM FOREST FIX<br/>at EVERY node (not once per tree),<br/>draw m of the d features at random<br/>and split only among those.<br/>m = sqrt(d) for classification,<br/>m = d/3 for regression."]
    R --> EX["EXAMPLE: d = 9 features, so m = 3"]
    EX --> N1["TREE 17, ROOT NODE<br/>drew {age, income, region}<br/>credit_score NOT AVAILABLE<br/>-> must split on income instead"]
    EX --> N2["TREE 17, LEFT CHILD<br/>drew {credit_score, tenure, age}<br/>-> credit_score usable here"]
    EX --> N3["TREE 17, RIGHT CHILD<br/>drew {region, balance, tenure}<br/>-> another different split"]
    N1 --> EFF["EFFECT ON ONE TREE: WORSE.<br/>Sometimes denied its best split,<br/>so its individual bias goes UP."]
    N2 --> EFF
    N3 --> EFF
    EFF --> ENS["EFFECT ON THE ENSEMBLE: BETTER.<br/>Correlation rho between trees drops,<br/>so the rho x sigma^2 floor drops.<br/>The decorrelation gain beats the<br/>per-tree bias cost -- deliberately<br/>handicapping each member helps the whole."]
    ENS --> MEAS["MEASURED (200 trees, noisy circles, d=2)<br/>Bagging      test 0.8467  OOB 0.8060<br/>RandomForest test 0.8533  OOB 0.8280<br/>Small gap here because d = 2 leaves<br/>almost no room to decorrelate.<br/>With d = 50 the gap is usually large."]
    ENS --> TUNE["TUNING m (max_features)<br/>m = d      -> plain bagging, max correlation<br/>m = sqrt(d)-> the default, usually right<br/>m = 1      -> maximum decorrelation,<br/>              each tree nearly random<br/>              ('extremely randomized trees')"]
```

## From-Scratch Implementation

The ensembling logic — bootstrap sampling, out-of-bag bookkeeping, soft voting, and feature randomness — written from scratch. The weak learner is scikit-learn's `DecisionTreeClassifier`, since the [previous chapter](04-decision-trees.md) already built a tree by hand and what is being taught here is the ensembling.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

# The ENSEMBLING logic below is written from scratch; sklearn supplies only the
# weak learner (a single tree), which the previous chapter already built by hand.

rng = np.random.default_rng(0)


def bootstrap_sample(n, rng):
    """Draw n indices WITH replacement. Returns (in-bag, out-of-bag) indices."""
    in_bag = rng.integers(0, n, size=n)
    oob = np.setdiff1d(np.arange(n), np.unique(in_bag))
    return in_bag, oob


class Bagging:
    """Bootstrap aggregating: fit B models on B bootstrap samples, then vote."""

    def __init__(self, n_estimators=100, max_depth=None, max_features=None, seed=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features      # set this and it becomes a forest
        self.seed = seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n = len(y)
        self.models_, self.oob_sets_ = [], []
        for b in range(self.n_estimators):
            in_bag, oob = bootstrap_sample(n, rng)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=self.max_features,       # feature randomness
                random_state=int(rng.integers(1 << 30)))
            tree.fit(X[in_bag], y[in_bag])
            self.models_.append(tree)
            self.oob_sets_.append(oob)
        return self

    def predict_proba1(self, X):
        """Average the members' P(class 1) -- 'soft voting'."""
        return np.mean([m.predict_proba(X)[:, 1] for m in self.models_], axis=0)

    def predict(self, X):
        return (self.predict_proba1(X) >= 0.5).astype(int)

    def oob_score(self, X, y):
        """Score each example using only the trees that did NOT train on it."""
        votes = np.zeros((len(y), 2))
        for tree, oob in zip(self.models_, self.oob_sets_):
            if len(oob):
                votes[oob, tree.predict(X[oob]).astype(int)] += 1
        seen = votes.sum(axis=1) > 0
        return float(np.mean(votes[seen].argmax(axis=1) == y[seen]))


# --- the tiny 3-tree majority vote, spelled out -------------------------
print("three trees voting on five test points")
tiny_votes = np.array([[1, 0, 1, 0, 1],      # tree 1: 3/5 correct
                       [1, 1, 1, 1, 0],      # tree 2: 4/5 correct
                       [0, 0, 1, 1, 0]])     # tree 3: 4/5 correct
truth = np.array([1, 0, 1, 1, 0])
for i in range(5):
    col = tiny_votes[:, i]
    maj = int(col.sum() >= 2)
    print(f"  point {i + 1}: votes {col.tolist()} -> majority {maj}  (truth {truth[i]})"
          f"{'  <-- one tree was wrong, the vote fixed it' if maj == truth[i] and col.sum() in (1, 2) else ''}")
for t in range(3):
    print(f"  tree {t + 1} alone: {np.mean(tiny_votes[t] == truth):.2f} accuracy")
print(f"  majority vote  : "
      f"{np.mean((tiny_votes.sum(axis=0) >= 2).astype(int) == truth):.2f} accuracy")

# --- bootstrap coverage --------------------------------------------------
print("\nfraction of DISTINCT examples in one bootstrap sample:")
for n in [5, 10, 100, 1000]:
    frac = np.mean([len(np.unique(rng.integers(0, n, n))) / n for _ in range(2000)])
    print(f"  n = {n:5d}: observed {frac:.4f}   theory 1-(1-1/n)^n = {1 - (1 - 1/n) ** n:.4f}")

# --- a real comparison ---------------------------------------------------
n = 800
X = rng.normal(0.0, 1.0, size=(n, 2))
y = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.5).astype(int)
y = np.where(rng.random(n) < 0.10, 1 - y, y)          # 10% label noise
tr, te = np.arange(500), np.arange(500, n)

print("\nmodel                                 train    test     oob")
single = DecisionTreeClassifier(random_state=0).fit(X[tr], y[tr])
print(f"{'single unpruned tree':<36}  {single.score(X[tr], y[tr]):.4f}  "
      f"{single.score(X[te], y[te]):.4f}     -")

stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X[tr], y[tr])
print(f"{'single stump (depth 1)':<36}  {stump.score(X[tr], y[tr]):.4f}  "
      f"{stump.score(X[te], y[te]):.4f}     -")

for name, kwargs in [("bagged stumps (depth 1) x100", dict(max_depth=1)),
                     ("bagged trees (unpruned) x100", dict()),
                     ("+ feature randomness = forest", dict(max_features=1))]:
    bag = Bagging(n_estimators=100, seed=1, **kwargs).fit(X[tr], y[tr])
    print(f"{name:<36}  {np.mean(bag.predict(X[tr]) == y[tr]):.4f}  "
          f"{np.mean(bag.predict(X[te]) == y[te]):.4f}  "
          f"{bag.oob_score(X[tr], y[tr]):.4f}")

# --- how test accuracy grows with the number of trees -------------------
print("\nbagged unpruned trees, varying ensemble size:")
for B in [1, 3, 10, 30, 100, 300]:
    bag = Bagging(n_estimators=B, seed=1).fit(X[tr], y[tr])
    print(f"  B = {B:3d}: test accuracy {np.mean(bag.predict(X[te]) == y[te]):.4f}")
```

Output:


$$
three trees voting on five test points
  point 1: votes [1, 1, 0] -> majority 1  (truth 1)  <-- one tree was wrong, the vote fixed it
  point 2: votes [0, 1, 0] -> majority 0  (truth 0)  <-- one tree was wrong, the vote fixed it
  point 3: votes [1, 1, 1] -> majority 1  (truth 1)
  point 4: votes [0, 1, 1] -> majority 1  (truth 1)  <-- one tree was wrong, the vote fixed it
  point 5: votes [1, 0, 0] -> majority 0  (truth 0)  <-- one tree was wrong, the vote fixed it
  tree 1 alone: 0.60 accuracy
  tree 2 alone: 0.80 accuracy
  tree 3 alone: 0.80 accuracy
  majority vote  : 1.00 accuracy

fraction of DISTINCT examples in one bootstrap sample:
  n =     5: observed 0.6749   theory 1-(1-1/n)^n = 0.6723
  n =    10: observed 0.6556   theory 1-(1-1/n)^n = 0.6513
  n =   100: observed 0.6351   theory 1-(1-1/n)^n = 0.6340
  n =  1000: observed 0.6322   theory 1-(1-1/n)^n = 0.6323

model                                 train    test     oob
single unpruned tree                  1.0000  0.7733     -
single stump (depth 1)                0.6540  0.6400     -
bagged stumps (depth 1) x100          0.6520  0.6433  0.6500
bagged trees (unpruned) x100          1.0000  0.8733  0.8440
+ feature randomness = forest         1.0000  0.8667  0.8420

bagged unpruned trees, varying ensemble size:
  \mathbf{B} =   1: test accuracy 0.7800
  \mathbf{B} =   3: test accuracy 0.8100
  \mathbf{B} =  10: test accuracy 0.8033
  \mathbf{B} =  30: test accuracy 0.8433
  \mathbf{B} = 100: test accuracy 0.8733
  \mathbf{B} = 300: test accuracy 0.8633
$$


**Reading the output.** Four results, in order of importance.

1. **Bagging works, and the size of the effect is large.** A single unpruned tree scores 0.7733 on held-out data; 100 bagged copies of the same kind of tree score **0.8733** — ten points, purchased with no new data, no new features, and no tuning. Both have training accuracy 1.0000, so the improvement is pure variance reduction, exactly as the theory predicts.
2. **Bagging cannot fix bias, and the contrast is stark.** A single depth-1 stump scores 0.6400. One hundred bagged stumps score **0.6433**. Averaging 100 high-bias models gives you one high-bias model. **This is why bagging uses deep trees and boosting uses shallow ones** — they are exploiting opposite ends of the bias-variance decomposition, and using the wrong base learner wastes the method entirely.
3. **The bootstrap coverage matches theory** almost exactly: 0.6322 observed against 0.6323 predicted at $n = 1000$, converging to $1 - 1/e$ from above as `n` grows.
4. **The OOB estimate is a usable substitute for a test set** — 0.8440 against the true 0.8733. It is slightly pessimistic, and systematically so: each example is scored by only ~37 of the 100 trees, so the OOB "ensemble" is smaller and therefore a bit weaker than the full one. Treat OOB as a conservative estimate, which is the safe direction for an error to lean.

Two smaller notes. The ensemble-size sweep is **not monotone** — 0.8033 at $\mathbf{B} = 10$ dips below 0.8100 at $\mathbf{B} = 3$, and 0.8633 at $\mathbf{B} = 300$ sits below 0.8733 at $\mathbf{B} = 100$. Those wobbles are sampling noise on a 300-point test set (one point is 0.0033); the trend is a rise to a plateau, and more trees never systematically hurt. And the feature-randomness variant ($max_{features}=1$) is essentially tied with plain bagging here (0.8667 vs 0.8733) because there are only **two** features — with $d = 2$, restricting to one feature per split is a blunt instrument and there is barely any correlation to remove. Random forests earn their keep when $d$ is large.

## Library Implementation

`RandomForestClassifier` and `GradientBoostingClassifier` on the same problem, with `AdaBoostClassifier` and `BaggingClassifier` for context.

```python
import time
import numpy as np
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier, BaggingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, log_loss

rng = np.random.default_rng(0)
n = 800
X = rng.normal(0.0, 1.0, size=(n, 2))
y = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.5).astype(int)
y = np.where(rng.random(n) < 0.10, 1 - y, y)          # 10% label noise
X_tr, y_tr, X_te, y_te = X[:500], y[:500], X[500:], y[500:]

models = {
    "DecisionTree (unpruned)": DecisionTreeClassifier(random_state=0),
    "DecisionTree (depth 5)": DecisionTreeClassifier(max_depth=5, random_state=0),
    "Bagging x200": BaggingClassifier(DecisionTreeClassifier(),
                                      n_estimators=200, oob_score=True,
                                      random_state=0),
    "RandomForest x200": RandomForestClassifier(n_estimators=200, oob_score=True,
                                                random_state=0),
    "AdaBoost x200 (stumps)": AdaBoostClassifier(n_estimators=200, random_state=0),
    "GradientBoosting x200": GradientBoostingClassifier(n_estimators=200,
                                                        random_state=0),
    "GradientBoosting lr=0.05": GradientBoostingClassifier(n_estimators=200,
                                                           learning_rate=0.05,
                                                           max_depth=2,
                                                           random_state=0),
}

print(f"{'model':<28} {'train':>7} {'test':>7} {'logloss':>8} {'fit s':>7} {'oob':>7}")
for name, model in models.items():
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    tr = accuracy_score(y_tr, model.predict(X_tr))
    te = accuracy_score(y_te, model.predict(X_te))
    ll = log_loss(y_te, model.predict_proba(X_te)[:, 1])
    oob = getattr(model, "oob_score_", None)
    oob_s = f"{oob:.4f}" if oob is not None else "     -"
    print(f"{name:<28} {tr:7.4f} {te:7.4f} {ll:8.4f} {fit_s:7.3f} {oob_s:>7}")

# --- boosting can overfit if you keep going; bagging basically cannot ----
print("\ntest accuracy as the ensemble grows:")
print(f"{'n_estimators':>12} {'RandomForest':>13} {'GradientBoosting':>17}")
for B in [1, 5, 20, 50, 200, 1000]:
    rf = RandomForestClassifier(n_estimators=B, random_state=0).fit(X_tr, y_tr)
    gb = GradientBoostingClassifier(n_estimators=B, random_state=0).fit(X_tr, y_tr)
    print(f"{B:12d} {rf.score(X_te, y_te):13.4f} {gb.score(X_te, y_te):17.4f}")

# --- feature importances on a problem with a junk column ----------------
Xj = np.hstack([X, rng.normal(0, 1, size=(n, 1))])     # a third, useless feature
rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xj[:500], y_tr)
gb = GradientBoostingClassifier(n_estimators=200, random_state=0).fit(Xj[:500], y_tr)
print("\nfeature importances (x1, x2 informative; x3 pure noise):")
print(f"  RandomForest     : {np.round(rf.feature_importances_, 4)}")
print(f"  GradientBoosting : {np.round(gb.feature_importances_, 4)}")
```

Output:


$$
model                          train    test  logloss   fit s     oob
DecisionTree (unpruned)       1.0000  0.7833   7.8095   0.003       -
DecisionTree (depth 5)        0.8900  0.8300   0.5913   0.001       -
Bagging x200                  1.0000  0.8467   1.3561   0.166  0.8060
RandomForest x200             1.0000  0.8533   0.7956   0.107  0.8280
AdaBoost x200 (stumps)        0.8720  0.8300   0.6324   0.086       -
GradientBoosting x200         0.9800  0.8067   0.4886   0.057       -
GradientBoosting lr=0.05      0.8940  0.8133   0.4533   0.041       -

test accuracy as the ensemble grows:
n_{estimators}  RandomForest  GradientBoosting
           1        0.7833            0.6467
           5        0.8100            0.7700
          20        0.8500            0.8200
          50        0.8500            0.8200
         200        0.8533            0.8067
        1000        0.8567            0.8033

feature importances (x1, x2 informative; x3 pure noise):
  RandomForest     : [0.3977 0.4254 0.1768]
  GradientBoosting : [0.4152 0.5115 0.0733]
$$


**Reading the output.** This table contains several lessons that are easy to state and easy to forget.

**Every ensemble beats the single unpruned tree** (0.7833). Bagging reaches 0.8467, random forest 0.8533, AdaBoost 0.8300. Note that a simple **depth-5 tree also reaches 0.8300** — on a two-feature problem with a clean circular boundary, a well-regularized single tree is competitive, and it trains in 1 millisecond instead of 100. Do not reach for an ensemble before you have tried tuning the simple thing.

**Boosting overfits here and bagging does not.** Follow the growth table: the random forest climbs 0.7833 → 0.8567 and stays flat, while gradient boosting peaks at **0.8200 around 20–50 trees and then declines to 0.8033 at 1000**. This dataset has 10% label noise, and boosting's defining behaviour — spend the next tree on whatever is still wrong — means it eventually devotes its capacity to fitting the *flipped labels*. That is the single most important practical difference between the two families: **$n_{estimators}$ is a safety-free knob for a forest and a critical hyperparameter for boosting.** In production you set it high and use early stopping ($n_{iter}_no_{change}$ in sklearn, $early_{stopping}_rounds$ in XGBoost/LightGBM).

**The regularized boosting configuration behaves better on probabilities.** $GradientBoosting lr=0.05, max_{depth}=2$ has the **lowest log loss in the table (0.4533)** despite not having the highest accuracy. Log loss measures calibration, not just ranking, and shrinkage plus shallow trees produce probabilities you can actually threshold or feed into an expected-cost calculation ([Evaluating Models](../02-ml-foundations/04-evaluating-models.md)). Meanwhile the single unpruned tree's log loss is **7.8095** — catastrophic — because its leaves are pure, so it emits probabilities of exactly 0 and 1 and gets savagely punished for every confident mistake. A tree's $predict_{proba}$ is nearly worthless; an ensemble's is not, and that is a reason to ensemble even when accuracy does not improve.

**The noise-feature test** shows both models correctly concentrating on `x1` and `x2`, but gradient boosting is notably cleaner: it gives the pure-noise third feature 0.0733 while the random forest gives it **0.1768** — nearly 18% of the credit, for a column of random numbers. This is the well-documented bias of impurity-based importances toward continuous, high-cardinality features: every noise column offers many possible split points, so it occasionally produces a spurious gain, and a forest with $max_{features}$ restrictions is forced to use it sometimes. **Never read impurity importances as truth**; use $permutation_{importance}$ or SHAP when the answer matters.

**Timing** (which varies by machine and by run — treat the `fit s` column as indicative only) favours boosting here, roughly 0.06s against 0.11s for the forest, only because these trees are shallow; the forest is also embarrassingly parallel ($n_{jobs}=-1$) while boosting is inherently sequential, so at scale the ordering usually reverses.

In real work, replace `GradientBoostingClassifier` with **`HistGradientBoostingClassifier`** (sklearn's fast histogram-based implementation, natively handling missing values and categorical features), or with **LightGBM**/**XGBoost**. sklearn's original `GradientBoostingClassifier` is a reference implementation and is orders of magnitude slower on large data.

## Exercises

1. **Hand-compute updated AdaBoost sample weights for one round.** You have six training examples with current weights $\mathbf{w} = [0.1, 0.1, 0.3, 0.2, 0.2, 0.1]$ (already normalized). A weak learner misclassifies examples 3 and 5. Compute $\epsilon $, $\alpha $, each unnormalized updated weight, the normalizer $\mathbf{Z}$, and the final normalized weights. Verify the "errors carry half the mass" property.

   **Answer.**

   *Step 1 — weighted error.* Sum the weights of the misclassified examples: $\epsilon  = w₃ + w₅ = 0.3 + 0.2 = 0.5$.

   *Step 2 — learner weight.* $\alpha  = ½ ln((1 - 0.5)/0.5) = ½ ln(1) = 0$.

   **Stop and read that.** An $\epsilon $ of exactly 0.5 means the learner is no better than a weighted coin flip, so $\alpha  = 0$: the ensemble gives it **zero weight and ignores it entirely**, and since $e^0 = 1$, the weight update multiplies every weight by 1 and nothing changes. AdaBoost has stalled. In a real implementation this triggers a restart with a different weak learner or an early stop — and it is why $\epsilon $ is required to be strictly below 0.5.

   *Step 3 — redo with a usable learner.* Suppose instead the learner misclassifies only examples 1 and 6, so $\epsilon  = 0.1 + 0.1 = 0.2$. Then $\alpha  = ½ ln(0.8/0.2) = ½ ln(4) = ½(1.386294) = 0.693147$. (Neatly, $\alpha  = ln 2$ here.)

   *Step 4 — multipliers.* $e^{-\alpha } = e^{-0.693147} = 0.5$ for correct examples, $e^{+\alpha } = 2.0$ for wrong ones.

   *Step 5 — unnormalized weights.*
   - Example 1 (wrong): $0.1 \times  2.0 = 0.20$
   - Example 2 (right): $0.1 \times  0.5 = 0.05$
   - Example 3 (right): $0.3 \times  0.5 = 0.15$
   - Example 4 (right): $0.2 \times  0.5 = 0.10$
   - Example 5 (right): $0.2 \times  0.5 = 0.10$
   - Example 6 (wrong): $0.1 \times  2.0 = 0.20$

   *Step 6 — normalizer.* $\mathbf{Z} = 0.20 + 0.05 + 0.15 + 0.10 + 0.10 + 0.20 = 0.80$.

   *Step 7 — normalized weights.* Divide each by 0.80: `[0.2500, 0.0625, 0.1875, 0.1250, 0.1250, 0.2500]`. They sum to 1.0000 ✓.

   *Step 8 — check the property.* The two misclassified examples now carry $0.2500 + 0.2500 = 0.5000$ — exactly half the total mass, up from 0.2 before the update. This holds for every AdaBoost round, and it is the cleanest way to verify an implementation: **after the update, the previous round's errors always weigh exactly 0.5 in total.** Their weight rose by a factor of 2.5 while every correct example's fell by a factor of 0.625.

2. **Why does bagging help deep trees but not stumps, and why does boosting show the opposite pattern?** Answer in terms of bias and variance, using the measured numbers from this chapter, and state what happens if you bag 100 copies of the *same* model trained on the *same* data.

   **Answer.** Expected test error decomposes into bias² + variance + irreducible noise ([Bias, Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md)). Averaging $\mathbf{B}$ models leaves the *bias* of the family unchanged — the average of $\mathbf{B}$ predictions each systematically 3 units too low is still 3 units too low — while reducing the *variance* term, since averaging noisy quantities cancels their independent fluctuations.

   A **deep unpruned tree** is low-bias and high-variance, so its error is dominated by exactly the term averaging removes. Measured: 0.7733 → 0.8733 for 100 bagged trees, a 10-point gain, with training accuracy pinned at 1.0000 throughout.

   A **stump** is the opposite: it can only make one split, so it is massively biased and has very little variance to remove. Measured: 0.6400 → 0.6433 for 100 bagged stumps, i.e. nothing. The averaging worked perfectly; there was simply nothing there to average away.

   **Boosting inverts this** because it does not average, it *sums corrections*. Each new stump is fit to what the current sum still gets wrong, so the ensemble's capacity grows with every round and its bias falls. Starting from a high-bias base learner is therefore ideal — there is plenty of bias to remove — and starting from deep, already-low-bias trees leads straight to overfitting, which is why boosted trees use $max_{depth}$ of 2–6 while forests use unlimited depth.

   If you bag 100 copies of the same model on the same data with no bootstrap and no randomness, every member is identical, so the average *is* that model and nothing changes at all. Diversity is not a nice-to-have, it is the mechanism. That is also why random forests add feature sampling: the bootstrap alone leaves the trees correlated ($\rho  > 0$), and the variance of the average, $\rho \sigma ² + (1-\rho )\sigma ²/\mathbf{B}$, floors out at $\rho \sigma ²$ no matter how many trees you add.

3. **You must choose between a random forest and gradient boosting.** For each scenario, pick one and justify it in one or two sentences. (a) A fraud model on 2 million rows of tabular data, where the last percent of AUC is worth millions and you have a month. (b) A first pass at a brand-new dataset, due tomorrow. (c) Labels come from a noisy crowd-sourcing pipeline with an estimated 15% error rate. (d) You need per-decision explanations for a regulator. (e) You need a model that predicts the 90th percentile of delivery time, not the mean.

   **Answer.**

   *(a) Gradient boosting* (LightGBM or XGBoost). When accuracy is worth real money and you have time to tune $learning_{rate}$, $max_{depth}$, $min_{child}_weight$ and to set up early stopping on a proper validation split, boosting is the strongest tabular model available and this is exactly the regime where its tuning cost pays for itself.

   *(b) Random forest.* Defaults work, it needs no feature scaling, $n_{estimators}$ cannot hurt you, and the OOB score gives you an honest estimate without spending time designing a validation split. It gets you a number and a feature-importance read in one fit.

   *(c) Random forest.* Boosting's defining move — devote the next tree to whatever is still misclassified — turns pathological when 15% of the "mistakes" are mislabeled ground truth, and it will spend its capacity memorizing them. This chapter measured that directly at just 10% noise: gradient boosting peaked at 0.8200 around 20 trees and fell to 0.8033 by 1000, while the forest rose monotonically to 0.8567. (If you must boost, use a heavy learning-rate shrink, shallow trees, and aggressive early stopping.)

   *(d) Either, plus SHAP — but neither is intrinsically explainable.* An ensemble of hundreds of trees is not readable, so "explanation" here means per-prediction attributions from TreeSHAP, which is exact and fast for both families. If the regulator requires an inspectable *model* rather than per-decision attributions, do not use an ensemble at all: use a single shallow tree or a logistic regression and accept the accuracy cost.

   *(e) Gradient boosting,* which is the only option of the two. Gradient boosting works with any differentiable loss; substituting the **quantile (pinball) loss** at $q = 0.9$ makes it predict the 90th percentile directly ($loss="quantile", alpha=0.9$ in sklearn, $objective="quantile"$ in LightGBM). A random forest always predicts the mean of its leaf, and while you can approximate quantiles from the distribution of member predictions (quantile regression forests), it is not what the model optimizes.

4. **Coding exercise: implement gradient boosting for regression from scratch** using depth-1 regression stumps, verify it reproduces the two rounds worked by hand ($\mathbf{x} = [1,2,3,4]$, $\mathbf{y} = [10,12,20,26]$, MSE $41.0 \rightarrow  5.0 \rightarrow  2.0$), and then measure the effect of the learning rate on held-out error.

   **Answer.**

   ```python
   import numpy as np
   from sklearn.tree import DecisionTreeRegressor

   class GradientBoostingRegressorScratch:
       """F_m(x) = F_{m-1}(x) + lr * h_m(x), where h_m is fit to the residuals."""

       def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=1):
           self.n_estimators = n_estimators
           self.lr = learning_rate
           self.max_depth = max_depth

       def fit(self, X, y, trace=0):
           self.f0_ = float(np.mean(y))          # best constant prediction
           self.trees_ = []
           F = np.full(len(y), self.f0_)
           for m in range(self.n_estimators):
               residual = y - F                  # negative gradient of squared loss
               if m < trace:
                   print(f"  round {m + 1}: MSE {np.mean(residual ** 2):8.4f}  "
                         f"residuals {np.round(residual, 4)}")
               tree = DecisionTreeRegressor(max_depth=self.max_depth).fit(X, residual)
               F = F + self.lr * tree.predict(X)
               self.trees_.append(tree)
           if trace:
               print(f"  final  : MSE {np.mean((y - F) ** 2):8.4f}")
           return self

       def predict(self, X):
           F = np.full(len(X), self.f0_)
           for tree in self.trees_:
               F = F + self.lr * tree.predict(X)
           return F

   # --- reproduce the hand-worked example ------------------------------
   X = np.array([[1.0], [2], [3], [4]])
   y = np.array([10.0, 12, 20, 26])
   print("hand-worked example, lr = 1.0, depth-1 stumps:")
   gb = GradientBoostingRegressorScratch(n_estimators=2, learning_rate=1.0).fit(
       X, y, trace=2)
   print(f"  predictions after 2 rounds: {gb.predict(X)}")

   # --- learning rate on a held-out split -------------------------------
   rng = np.random.default_rng(0)
   n = 500
   Xr = rng.uniform(-3, 3, size=(n, 1))
   yr = np.sin(Xr[:, 0]) * 5 + 0.5 * Xr[:, 0] ** 2 + rng.normal(0, 1.0, n)
   Xtr, ytr, Xte, yte = Xr[:350], yr[:350], Xr[350:], yr[350:]

   print(f"\n{'lr':>6} {'trees':>6} {'train MSE':>10} {'test MSE':>10}")
   for lr in [1.0, 0.5, 0.1, 0.05]:
       for B in [10, 100, 500]:
           m = GradientBoostingRegressorScratch(n_estimators=B, learning_rate=lr,
                                                max_depth=2).fit(Xtr, ytr)
           print(f"{lr:6.2f} {B:6d} {np.mean((m.predict(Xtr) - ytr) ** 2):10.4f} "
                 f"{np.mean((m.predict(Xte) - yte) ** 2):10.4f}")
   ```

   Output:

   
$$
hand-worked example, lr = 1.0, depth-1 stumps:
     round 1: MSE  41.0000  residuals [-7. -5.  3.  9.]
     round 2: MSE   5.0000  residuals [-1.  1. -3.  3.]
     final  : MSE   2.0000
     predictions after 2 rounds: [10. 10. 22. 26.]

       lr  trees  train MSE   test MSE
     1.00     10     0.7423     1.0889
     1.00    100     0.0979     1.5422
     1.00    500     0.0000     1.6761
     0.50     10     0.7997     1.0141
     0.50    100     0.2264     1.1378
     0.50    500     0.0027     1.5928
     0.10     10     3.2828     3.1347
     0.10    100     0.6519     0.9610
     0.10    500     0.2786     1.0753
     0.05     10     6.8224     6.4543
     0.05    100     0.7359     0.9527
     0.05    500     0.4752     1.0069
$$


   What to read from it. The first block reproduces the hand derivation exactly: MSE $41.0000 \rightarrow  5.0000 \rightarrow  2.0000$, residuals $[-7,-5,3,9]$ then $[-1,1,-3,3]$, and final predictions `[10, 10, 22, 26]` against targets `[10, 12, 20, 26]` — every number matches Steps 1–6 above.

   The learning-rate grid is the practical lesson. The target is $5\cdot sin(\mathbf{x}) + 0.5x²$ plus Gaussian noise of standard deviation 1, so **no model can beat a test MSE of about 1.0** — that is the irreducible noise. Read the table against that floor.

   - **Training MSE always falls with more trees, at every learning rate**, right down to `0.0000` at $lr = 1.0$ with 500 trees: perfect memorization of 350 noisy points. Training error tells you nothing about when to stop.
   - **Test MSE does not.** At $lr = 1.0$ it is *best at 10 trees* (1.0889) and degrades steadily to 1.6761 at 500. Each tree applies its full correction, so the ensemble reaches the signal quickly and then spends everything after that on noise.
   - **Shrinkage buys both a better optimum and a gentler decline.** The best cell in the table is $lr = 0.05$ with 100 trees at **0.9527**, essentially the noise floor, with $lr = 0.10$ at 100 trees just behind (0.9610); both beat anything $lr = 1.0$ achieves. And the fall-off past the optimum is far milder — $lr = 0.05$ degrades only to 1.0069 by 500 trees while $lr = 1.0$ degrades to 1.6761. **Small learning rates are forgiving of a too-large $n_{estimators}$; large ones are not.**
   - **Small learning rates need more trees to get anywhere.** At $lr = 0.05$ with only 10 trees the model has barely left its constant initialization (test MSE 6.4543, versus 1.0889 for $lr = 1.0$). Learning rate and $n_{estimators}$ trade off directly, which is why they must be tuned as a pair.
   - **Every configuration eventually overfits.** Even $lr = 0.05$ is worse at 500 trees than at 100. Shrinkage slows the descent into overfitting; it does not prevent it.

   The practical recipe follows: **fix a small learning rate (0.05 or 0.1), set $n_{estimators}$ generously high, and let early stopping on a validation set choose the actual number.** That is what every production gradient-boosting configuration does.

## Key Takeaways

- **Ensembles beat their members when the members' errors differ.** Three trees scoring 0.60, 0.80 and 0.80 combined to 1.00 in the opening example. Formally, $\mathbf{B}$ independent models each right with probability $p = 0.7$ give a majority-vote accuracy of 0.784 at $\mathbf{B} = 3$ and 0.837 at $\mathbf{B} = 5$ — but only if $p > 0.5$ and the errors are uncorrelated.
- **Bagging attacks variance; boosting attacks bias.** Everything else follows from that one sentence, including which base learner each needs (deep trees for bagging, shallow stumps for boosting) and which overfits (boosting).
- **A bootstrap sample contains about 63.2% of the distinct examples**, since $(1 - 1/n)^n \rightarrow  1/e = 0.368$. The omitted third is what makes the trees differ — and it also provides the **out-of-bag score**, a free held-out estimate (measured: OOB 0.8440 versus true test 0.8733, slightly pessimistic because each example is scored by only ~37% of the trees).
- **Bagging's measured effect: 0.7733 → 0.8733** on held-out data from averaging 100 unpruned trees, with training accuracy unchanged at 1.0000. **Bagged stumps: 0.6400 → 0.6433, i.e. nothing** — averaging removes variance, never bias.
- **The variance of an average of correlated models is $\rho \sigma ² + (1-\rho )\sigma ²/\mathbf{B}$.** The second term vanishes with more trees; the first does not. That floor is why random forests exist.
- **Random forests = bagging + a fresh random subset of $m$ features considered at every split** ($m = \\sqrt {d} $ for classification, $d/3$ for regression). Each tree gets worse and the ensemble gets better, because decorrelation beats the added per-tree bias.
- **AdaBoost reweights the data each round:** $\alpha  = ½ ln((1-\epsilon )/\epsilon )$, then $\mathbf{w} ← \mathbf{w}\cdot \exp (-\alpha  \mathbf{y} h(\mathbf{x}))$ and renormalize. Correct examples shrink by $e^{-\alpha }$, errors grow by $e^{+\alpha }$. On the worked 10-point problem: round 1 had $\epsilon  = 0.3, \alpha  = 0.4236$ and weights became $1/14$ and $1/6$; round 2 had $\epsilon  = 0.2143, \alpha  = 0.6496$. **Three stumps scoring 7/10, 7/10 and 6/10 combined to 10/10.**
- **A useful AdaBoost invariant: after every update, the misclassified examples carry exactly half the total weight.** Check it in any implementation. And $\epsilon  = 0.5$ gives $\alpha  = 0$, meaning a chance-level learner is ignored entirely and the algorithm stalls.
- **Gradient boosting fits each new tree to the current residuals**, which for squared loss are the negative gradient of the loss with respect to the prediction — hence the name. Worked example: MSE $41.0 \rightarrow  5.0 \rightarrow  2.0$ in two rounds of depth-1 stumps, with the second stump splitting at a completely different threshold from the first.
- **The learning rate $\nu$ is gradient boosting's most important hyperparameter and trades off directly against $n_{estimators}$.** Measured on a noisy sine-plus-quadratic target whose noise floor is MSE 1.0: $lr = 1.0$ was best at just 10 trees (1.0889) and decayed to 1.6761 by 500, while $lr = 0.05$ reached 0.9527 at 100 trees and degraded only to 1.0069 by 500. Fix a small `lr`, set $n_{estimators}$ generously high, and let early stopping decide.
- **Boosting overfits and bagging does not.** With 10% label noise, gradient boosting peaked at test 0.8200 near 20 trees and decayed to 0.8033 at 1000, while the random forest rose to 0.8567 and stayed there. $n_{estimators}$ is a safe knob for a forest and a critical one for boosting.
- **Ensembles fix a tree's terrible probabilities.** A single unpruned tree scored log loss **7.8095** (pure leaves emit 0 and 1); the shrunken, shallow boosted model scored **0.4533**. Even when accuracy is comparable, ensembling buys usable calibration.
- **Impurity-based feature importances lie.** A random forest gave 17.7% of the credit to a column of pure noise. Use permutation importance or SHAP when the answer matters.
- **Choose the forest for speed, robustness to noisy labels, and zero tuning; choose gradient boosting for maximum accuracy, custom losses, and when you can afford to tune and early-stop.** In production, prefer $HistGradientBoosting*$, LightGBM, or XGBoost over sklearn's original $GradientBoosting*$.

## Further Reading

- **Leo Breiman, "Bagging Predictors" (*Machine Learning*, 1996) and "Random Forests" (*Machine Learning*, 2001)** — the two primary sources, both readable. The second contains the correlation-versus-strength argument that explains exactly why feature subsampling helps, and it is where the OOB estimate is introduced.
- **Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, Chapters 10, 15 and 16** — the definitive treatment: AdaBoost derived as forward stagewise additive modelling under exponential loss (Chapter 10.4, the result that made boosting make sense), random forests analysed properly (15), and a comparison of ensemble methods (16). Free online.
- **Jerome Friedman, "Greedy Function Approximation: A Gradient Boosting Machine" (*Annals of Statistics*, 2001)** — the paper that introduced gradient boosting as gradient descent in function space, and the source of shrinkage as a regularizer. The companion "Stochastic Gradient Boosting" (2002) adds row subsampling.
- **Chen and Guestrin, "XGBoost: A Scalable Tree Boosting System" (KDD 2016)** — what made boosted trees fast and ubiquitous: the second-order loss approximation, explicit regularization on leaf weights, sparsity-aware split finding, and the systems engineering. Essential if you will use XGBoost in anger. Ke et al., "LightGBM" (NeurIPS 2017) covers the histogram and leaf-wise growth strategy that usually makes LightGBM faster still.
- **The scikit-learn User Guide, section 1.11 ("Ensembles")** — the practical reference for every estimator used here, including $HistGradientBoosting*$, `VotingClassifier`, `StackingClassifier`, and the documentation's own warning about impurity-based feature importances.
- **Grinsztajn, Oyallon and Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" (NeurIPS 2022)** — a careful benchmark plus an explanation (rotation invariance, robustness to uninformative features, non-smooth target functions). The best single citation for "should I use a neural network on this spreadsheet?"
- **Lundberg and Lee, "A Unified Approach to Interpreting Model Predictions" (NeurIPS 2017)** and the TreeSHAP follow-up — how to get exact, fast per-prediction attributions from tree ensembles. This is what makes boosted trees usable in regulated settings.
