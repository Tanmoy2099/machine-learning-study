# Evaluating Models

## Intuition

Chapter 1 established that a machine learning model is never simply "correct" — it is accurate to some degree, measured on data it has not seen. Chapter 2 built the held-out set that makes such measurement possible. Chapter 3 showed that the training score is worthless for the purpose. This chapter is about the measurement itself, and it is the most immediately practical chapter in the book: the vocabulary defined here — confusion matrix, precision, recall, F1, ROC-AUC, MSE, RMSE, MAE, cross-validation — is used without further explanation in every part that follows, and it is what interviewers probe first.

The core insight is that **there is no such thing as "how good is this model."** There is only "how good is this model *at the thing you care about*," and different things you might care about produce different numbers, sometimes opposite orderings.

Consider a cancer screening test. It sees 1,000 patients, of whom 10 actually have cancer.

**Model A** says "no cancer" to everyone. It is right 990 times out of 1,000 — **99% accurate**. It is also completely useless, and would be lethal in deployment. Yet by the single most commonly cited metric, it beats most serious models.

**Model B** flags 48 patients, of whom 8 genuinely have cancer, missing 2. Its accuracy is 95.8%, *worse* than Model A. It is also the only one of the two that could save a life.

The lesson is not that accuracy is a bad metric; it is that a single number compresses a two-dimensional (or worse) reality, and the compression you choose encodes a value judgment. In screening, missing a cancer is catastrophic and a false alarm costs a follow-up scan, so you want **recall** — of the patients who have cancer, what fraction did we catch? In spam filtering, the tradeoff inverts: a spam email in the inbox is an annoyance, but a job offer in the spam folder is a disaster, so you want **precision** — of the emails we flagged, what fraction really were spam.

Everything in this chapter follows from one small table, the **confusion matrix**, which refuses to do the compression. It records all four possible outcomes separately — correct positives, correct negatives, false alarms, and misses — and every classification metric you will ever meet is some arithmetic combination of those four numbers. Learn to build it and you can derive the rest.

Two more ideas complete the picture. **Thresholds:** most classifiers output a probability, not a label, and the label only appears when you compare that probability to a cutoff. Move the cutoff and every metric changes. The **ROC curve** is what you get by plotting the model's behavior across *every* cutoff at once, and **AUC** compresses that curve back into one threshold-independent number. And **cross-validation**: with a small dataset, a single held-out set gives a noisy estimate, so you rotate the held-out set through the data and average, using every example for both training and evaluation without ever training and evaluating on the same example.

## The Math

### The Confusion Matrix

For binary classification, name one class **positive** (usually the rare or interesting one — has cancer, is fraud, is spam) and the other **negative**. Every prediction then falls into exactly one of four boxes:

|  | **Predicted Positive** | **Predicted Negative** |
|---|---|---|
| **Actually Positive** | **TP** — true positive (correct hit) | **FN** — false negative (a miss, "Type II error") |
| **Actually Negative** | **FP** — false positive (a false alarm, "Type I error") | **TN** — true negative (correct rejection) |

The naming rule that makes this stick: the **second** word is what the model *said*, and the **first** word says whether it was right. "False negative" = the model said negative and was wrong.

Two structural facts, worth internalizing before any formula:

- $TP + FN$ is the number of **actual positives** — a property of your data, not your model. Nothing you do changes it.
- $TP + FP$ is the number of **predicted positives** — entirely a property of your model, and it moves as you move the threshold.

Almost every metric confusion comes from mixing up those two denominators.

**Worked example: building the matrix by hand.** A screening model scores 20 patients. Column $\mathbf{y}$ is the truth (1 = has the disease), column $p$ is the model's predicted probability, and $ŷ$ is the label you get by thresholding at $p \geq  0.5$.

| Patient | y | p | ŷ | Cell |
|---------|---|------|---|------|
| P1  | 1 | 0.92 | 1 | TP |
| P2  | 1 | 0.88 | 1 | TP |
| P3  | 1 | 0.75 | 1 | TP |
| P4  | 1 | 0.68 | 1 | TP |
| P5  | 1 | 0.61 | 1 | TP |
| P6  | 1 | 0.54 | 1 | TP |
| P7  | 1 | 0.43 | 0 | **FN** |
| P8  | 1 | 0.21 | 0 | **FN** |
| P9  | 0 | 0.83 | 1 | **FP** |
| P10 | 0 | 0.66 | 1 | **FP** |
| P11 | 0 | 0.52 | 1 | **FP** |
| P12 | 0 | 0.47 | 0 | TN |
| P13 | 0 | 0.39 | 0 | TN |
| P14 | 0 | 0.35 | 0 | TN |
| P15 | 0 | 0.28 | 0 | TN |
| P16 | 0 | 0.22 | 0 | TN |
| P17 | 0 | 0.18 | 0 | TN |
| P18 | 0 | 0.11 | 0 | TN |
| P19 | 0 | 0.07 | 0 | TN |
| P20 | 0 | 0.03 | 0 | TN |

**Step 1: Threshold the probabilities.** For each patient, $ŷ = 1$ if $p \geq  0.5$, else $ŷ = 0$. Patients P1-P6, P9, P10, and P11 clear the bar; the other eleven do not.

**Step 2: Count TP** — rows with $\mathbf{y} = 1$ **and** $ŷ = 1$: P1, P2, P3, P4, P5, P6. **TP = 6**.

**Step 3: Count FN** — rows with $\mathbf{y} = 1$ but $ŷ = 0$: P7 (p = 0.43) and P8 (p = 0.21). **FN = 2**.

**Step 4: Count FP** — rows with $\mathbf{y} = 0$ but $ŷ = 1$: P9 (0.83), P10 (0.66), P11 (0.52). **FP = 3**.

**Step 5: Count TN** — rows with $\mathbf{y} = 0$ and $ŷ = 0$: P12 through P20, nine patients. **TN = 9**.

**Step 6: Verify.** The four counts must total the number of examples: $6 + 2 + 3 + 9 = 20$ ✓. Actual positives $= TP + FN = 6 + 2 = 8$, matching the eight rows with $\mathbf{y} = 1$ ✓. Actual negatives $= FP + TN = 3 + 9 = 12$ ✓. Predicted positives $= TP + FP = 6 + 3 = 9$, matching the nine rows with $p \geq  0.5$ ✓.

The assembled matrix:

|  | Predicted + | Predicted − | row total |
|---|---|---|---|
| **Actual +** | TP = 6 | FN = 2 | 8 |
| **Actual −** | FP = 3 | TN = 9 | 12 |
| **col total** | 9 | 11 | 20 |

### Accuracy


$$
Accuracy = (TP + TN) / (TP + TN + FP + FN)
$$


**Derivation.**

**Step 1:** A prediction is correct in exactly two of the four cells: the model said positive and it was positive (TP), or it said negative and it was negative (TN).

**Step 2:** So the number of correct predictions is $TP + TN$.

**Step 3:** The total number of predictions is all four cells, $TP + TN + FP + FN$, which is just `n`.

**Step 4:** Accuracy is the fraction correct, so divide.

**Worked example.** $(6 + 9)/20 = 15/20$ = **0.75**, or 75%.

### Precision and Recall


$$
Precision = TP / (TP + FP) \quad \text{"of what we flagged, how much was real?"}
Recall = TP / (TP + FN) \quad \text{"of what was real, how much did we flag?"}
$$


**Derivation of precision.**

**Step 1:** The question is about the model's positive predictions. Which cells are those? The model predicted positive in the TP cell and the FP cell.

**Step 2:** So there are $TP + FP$ positive predictions in total — the **left column** of the matrix.

**Step 3:** Of those, the correct ones are the TP cell.

**Step 4:** $Precision = TP/(TP + FP)$. Note the denominator is under your control: predict positive less often and it shrinks.

**Derivation of recall.**

**Step 1:** The question is about the actual positives. Which cells are those? $\mathbf{y} = 1$ in the TP cell and the FN cell.

**Step 2:** So there are $TP + FN$ actual positives — the **top row** of the matrix. This number is fixed by the data.

**Step 3:** Of those, the ones the model found are the TP cell.

**Step 4:** $Recall = TP/(TP + FN)$.

**The mnemonic:** both metrics have `TP` on top and differ only in the denominator. **Precision divides by the column** (what the model predicted); **recall divides by the row** (what was actually true). Recall is also called **sensitivity** or the **true positive rate**.

**Worked example.**
**Step 1: Precision.** $TP/(TP + FP) = 6/(6 + 3) = 6/9$ = **0.6667**. Of the 9 patients we flagged, 6 genuinely had the disease — a third of our alarms were false.
**Step 2: Recall.** $TP/(TP + FN) = 6/(6 + 2) = 6/8$ = **0.75**. Of the 8 patients who had the disease, we caught 6 and missed 2.

**Two more from the same matrix**, which you need for ROC:
**Specificity** (true negative rate) $= TN/(TN + FP) = 9/(9 + 3) = 9/12$ = **0.75** — of the healthy patients, what fraction did we correctly clear?
**False positive rate** $= FP/(FP + TN) = 3/12$ = **0.25** = $1 - specificity$.

**The tradeoff is structural, not incidental.** You can always get recall = 1.0 by predicting positive for everyone — you will miss nothing because you flag everything — at the cost of terrible precision. You can usually push precision very high by flagging only the single case you are most confident about, at the cost of terrible recall. **Any claim about a model's precision that does not state its recall is meaningless**, and vice versa.

Watch this happen by moving the threshold on the same 20 patients:

| Threshold | Predicted + | TP | FP | FN | TN | Precision | Recall | Accuracy | F1 |
|-----------|-------------|----|----|----|----|-----------|--------|----------|-----|
| 0.70 | P1,P2,P3,P9 | 3 | 1 | 5 | 11 | 3/4 = 0.750 | 3/8 = 0.375 | 14/20 = 0.700 | 0.500 |
| 0.50 | 9 patients | 6 | 3 | 2 | 9 | 6/9 = 0.667 | 6/8 = 0.750 | 15/20 = 0.750 | 0.706 |
| 0.40 | 11 patients | 7 | 4 | 1 | 8 | 7/11 = 0.636 | 7/8 = 0.875 | 15/20 = 0.750 | 0.737 |

Check the `0.70` row by hand: patients with $p \geq  0.70$ are P1 (0.92), P2 (0.88), P3 (0.75) — all actually positive — and P9 (0.83), actually negative. So $TP = 3$, $FP = 1$, and the remaining 5 positives (P4-P8) become false negatives, leaving $TN = 12 - 1 = 11$. Totals: $3 + 1 + 5 + 11 = 20$ ✓.

Check the `0.40` row: $p \geq  0.40$ adds P7 (0.43, actually positive → a new TP) and P12 (0.47, actually negative → a new FP) to the 0.50 set. So $TP = 7$, $FP = 4$, $FN = 1$, $TN = 8$; total $= 20$ ✓.

As the threshold falls from 0.70 to 0.40, recall climbs monotonically (0.375 → 0.750 → 0.875) and precision falls monotonically (0.750 → 0.667 → 0.636). **The model never changed. Only the cutoff did.** This is why "improving the model" and "moving the threshold" are entirely different actions that people constantly conflate.

### F1 Score

To compare models with a single number you need to combine precision and recall. F1 is their **harmonic mean**:


$$
F1 = 2 \cdot  (Precision \cdot  Recall) / (Precision + Recall)
$$


**Derivation, and why it reduces to a formula in the raw counts.**

**Step 1:** The harmonic mean of two numbers is $2/(1/a + 1/b)$. Applied to precision $\mathbf{P}$ and recall $R$: $F1 = 2/(1/\mathbf{P} + 1/\mathbf{R})$.

**Step 2:** Combine the fractions in the denominator: $1/\mathbf{P} + 1/\mathbf{R} = (\mathbf{R} + \mathbf{P})/(PR)$.

**Step 3:** So $F1 = 2 \cdot  PR/(\mathbf{P} + \mathbf{R})$, the form usually quoted.

**Step 4:** Now substitute the definitions. $1/\mathbf{P} = (TP + FP)/TP$ and $1/\mathbf{R} = (TP + FN)/TP$.

**Step 5:** Add them: $1/\mathbf{P} + 1/\mathbf{R} = (TP + FP + TP + FN)/TP = (2TP + FP + FN)/TP$.

**Step 6:** Therefore


$$
F1 = 2TP / (2TP + FP + FN)
$$


which is often the easier form to compute, and which makes something visible: **TN does not appear anywhere.** F1 is completely blind to true negatives. That is exactly the property you want on imbalanced data, where the TN cell is enormous and swamps accuracy.

**Worked example.**
**Step 1: Via precision and recall.** $\mathbf{P} = 0.6667$, $R = 0.75$. Product $= 0.6667 \times  0.75 = 0.5000$. Sum $= 0.6667 + 0.75 = 1.4167$. So $F1 = 2 \times  0.5000/1.4167 = 1.0000/1.4167$ = **0.7059**.
**Step 2: Via the counts, as a check.** $2TP/(2TP + FP + FN) = 12/(12 + 3 + 2) = 12/17$ = **0.7059** ✓. Identical, and no division of decimals required.

**Why harmonic and not arithmetic?** The harmonic mean punishes imbalance. Consider a model with $\mathbf{P} = 1.00$ and $R = 0.01$ — it flags exactly one case, gets it right, and misses 99% of the positives. Useless.

**Step 1: Arithmetic mean.** $(1.00 + 0.01)/2$ = **0.505** — a respectable-looking score for a useless model.
**Step 2: Harmonic mean.** $2(1.00 \times  0.01)/(1.00 + 0.01) = 0.02/1.01$ = **0.0198** — correctly damning.
**Step 3: The general property.** The harmonic mean is always ≤ the arithmetic mean, with equality only when the two values are equal, and it is dominated by the *smaller* value. F1 is high only when **both** precision and recall are high, which is precisely the summary you want.

**A caution about F1.** It weights precision and recall equally, which is a value judgment and usually the wrong one. If missing a cancer is 10× worse than a false alarm, use $F_\beta $ with $\beta  = 3$ ($F_\beta  = (1 + \beta ²)PR/(\beta ²P + \mathbf{R})$, where $\beta  > 1$ favors recall and $\beta  < 1$ favors precision), or better, compute the expected cost directly in whatever units the business actually cares about.

### Why Accuracy Misleads on Imbalanced Data

**Worked example.** 1,000 credit card transactions, 10 of them fraudulent — a 1% positive rate.

**Model A: predict "not fraud" for everything.**
**Step 1: Fill in the matrix.** It never predicts positive, so $TP = 0$ and $FP = 0$. All 10 frauds are missed: $FN = 10$. All 990 legitimate transactions are correctly passed: $TN = 990$.
**Step 2: Accuracy.** $(0 + 990)/1000$ = **0.990** — 99%.
**Step 3: Recall.** $0/(0 + 10)$ = **0.0**. It catches nothing.
**Step 4: Precision.** $0/(0 + 0)$ is $0/0$, undefined; by convention libraries report 0 and emit a warning.
**Step 5: F1.** $2(0)/(2(0) + 0 + 10) = 0/10$ = **0.0**.

**Model B: a real classifier that flags 48 transactions, of which 8 are genuinely fraud.**
**Step 1: Fill in the matrix.** $TP = 8$. It missed 2 of the 10 frauds, so $FN = 2$. It flagged $48 - 8 = 40$ legitimate transactions, so $FP = 40$. The rest are correct passes: $TN = 990 - 40 = 950$. Check: $8 + 2 + 40 + 950 = 1000$ ✓.
**Step 2: Accuracy.** $(8 + 950)/1000 = 958/1000$ = **0.958** — **lower than Model A's 99%.**
**Step 3: Precision.** $8/(8 + 40) = 8/48$ = **0.1667**. Five out of six alarms are false.
**Step 4: Recall.** $8/(8 + 2) = 8/10$ = **0.80**. It catches 80% of the fraud.
**Step 5: F1.** $2(8)/(2(8) + 40 + 2) = 16/58$ = **0.2759**.

**Step 6: The comparison.**

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Model A (predict all negative) | **0.990** | 0.0 | 0.000 | 0.0000 |
| Model B (real classifier) | 0.958 | 0.1667 | 0.800 | **0.2759** |

Accuracy ranks the useless model first; F1 ranks the useful one first. The mechanism is that accuracy's numerator is dominated by TN, which is huge when the positive class is rare — 990 of the 1,000 examples are negatives, so getting negatives right is nearly all of the score. F1 does not contain TN at all.

**The rules that follow.** Always report the **base rate** (the fraction of positives) alongside accuracy, because an accuracy figure is uninterpretable without it — the "always predict the majority" baseline is exactly $1 - base rate$, and if your model does not clearly beat that, it has learned nothing. On imbalanced problems, report precision, recall, F1, and PR-AUC. And when the classes are extremely imbalanced (fraud at 0.1%, ad clicks at 0.2%), even ROC-AUC becomes optimistic, because the false positive rate has an enormous denominator; the **precision-recall curve** is the more honest instrument.

### ROC Curves and AUC

Thresholding throws information away: a model that assigns 0.99 and one that assigns 0.51 both produce the label "positive," but they are not equally confident. The **ROC curve** (Receiver Operating Characteristic, a name inherited from World War II radar operators) evaluates a model across *all* thresholds at once.

Plot, for every possible threshold:


$$
\mathbf{y}-axis:  TPR = Recall      = TP / (TP + FN)      the good thing that goes up
\mathbf{x}-axis:  FPR = 1 - Spec    = FP / (FP + TN)      the bad thing that comes with it
$$


Both denominators are fixed by the data, which is the key property: **ROC is invariant to class balance** in a way accuracy is not.

Reading the plot: the top-left corner `(0, 1)` is perfection (catch everything, no false alarms). The diagonal from `(0,0)` to `(1,1)` is random guessing. A good curve bows toward the top-left. **AUC** is the area under the curve — 1.0 for a perfect ranker, 0.5 for random guessing, and below 0.5 means your model is systematically anti-correlated (flip its sign and you have a good model).

**AUC has a second, more useful interpretation:** it equals the probability that a randomly chosen positive example receives a *higher score* than a randomly chosen negative example. So AUC measures **ranking quality**, not classification quality, and it never depends on the threshold you eventually pick.

**Worked example.** Eight samples, four positive and four negative, with model scores:

| Sample | y | score |
|--------|---|-------|
| A | 1 | 0.95 |
| B | 1 | 0.80 |
| C | 0 | 0.70 |
| D | 1 | 0.60 |
| E | 0 | 0.50 |
| F | 0 | 0.40 |
| G | 1 | 0.30 |
| H | 0 | 0.10 |

So $\mathbf{P} = 4$ actual positives and $N = 4$ actual negatives.

**Step 1: Sort by score, descending.** $\mathbf{A}(1), \mathbf{B}(1), \mathbf{C}(0), D(1), E(0), F(0), G(1), H(0)$. The ROC curve is built by sweeping the threshold from above the highest score down to below the lowest, adding one sample at a time to the "predicted positive" set.

**Step 2: Start above all scores.** Nothing is predicted positive: $TP = 0$, $FP = 0$, so $TPR = 0/4 = 0$ and $FPR = 0/4 = 0$. The point is `(0, 0)`.

**Step 3: Threshold 0.95** — admit A, a positive. $TP = 1$, $FP = 0$ → $TPR = 0.25$, $FPR = 0$. Point `(0, 0.25)`. **Adding a positive moves the curve straight up.**

**Step 4: Threshold 0.80** — admit B, positive. $TP = 2$, $FP = 0$ → `(0, 0.50)`. Up again.

**Step 5: Threshold 0.70** — admit C, a **negative**. $TP = 2$, $FP = 1$ → $TPR = 0.50$, $FPR = 0.25$. Point `(0.25, 0.50)`. **Adding a negative moves the curve straight right.**

**Step 6: Threshold 0.60** — admit D, positive. $TP = 3$, $FP = 1$ → `(0.25, 0.75)`.

**Step 7: Threshold 0.50** — admit E, negative. $TP = 3$, $FP = 2$ → `(0.50, 0.75)`.

**Step 8: Threshold 0.40** — admit F, negative. $TP = 3$, $FP = 3$ → `(0.75, 0.75)`.

**Step 9: Threshold 0.30** — admit G, positive. $TP = 4$, $FP = 3$ → `(0.75, 1.00)`.

**Step 10: Threshold 0.10** — admit H, negative. $TP = 4$, $FP = 4$ → `(1.00, 1.00)`. The curve always ends at the top-right corner.

**Step 11: Compute AUC by trapezoids.** Area only accumulates on the rightward moves (a vertical move has zero width). Each rightward move here has width $1/\mathbf{N} = 0.25$, and its height is the current TPR:

| Rightward move (adding a negative) | width | height (TPR at that point) | area |
|---|---|---|---|
| C, FPR 0 → 0.25 | 0.25 | 0.50 | 0.1250 |
| E, FPR 0.25 → 0.50 | 0.25 | 0.75 | 0.1875 |
| F, FPR 0.50 → 0.75 | 0.25 | 0.75 | 0.1875 |
| H, FPR 0.75 → 1.00 | 0.25 | 1.00 | 0.2500 |

Total: $0.1250 + 0.1875 + 0.1875 + 0.2500$ = **0.75**.

**Step 12: Verify with the ranking interpretation.** AUC should equal the fraction of (positive, negative) pairs in which the positive scores higher. There are $4 \times  4 = 16$ such pairs.
- `A (0.95)` beats C, E, F, H — all 4.
- `B (0.80)` beats C (0.70), E, F, H — all 4.
- `D (0.60)` beats E (0.50), F (0.40), H (0.10) — 3 — but loses to C (0.70).
- `G (0.30)` beats only H (0.10) — 1.
Total correctly ordered pairs: $4 + 4 + 3 + 1 = 12$. So $AUC = 12/16$ = **0.75** ✓ — exactly the trapezoid answer, confirming that AUC is a ranking statistic.

**Reading the number.** 0.75 means: pick a random diseased patient and a random healthy one, and this model gives the diseased one a higher score 75% of the time. It is better than the 0.5 of random guessing and well short of perfect. Rough (very rough) field conventions: 0.5 useless, 0.7 modest, 0.8 good, 0.9+ excellent, and above 0.99 on a real problem, suspect leakage before celebrating.

**The two big caveats.** First, **AUC evaluates ranking, not calibration.** A model that outputs 0.9 for every positive and 0.1 for every negative and a model that outputs 0.51 and 0.49 have identical AUC, but only one gives probabilities you could put in an expected-value calculation. If you need probabilities to *mean* something, measure calibration or log loss instead. Second, **on severely imbalanced data AUC is optimistic**, because FPR's denominator $FP + TN$ is dominated by the huge TN count, so hundreds of false positives barely move the x-axis. Use the precision-recall curve and its average precision there.

### Regression Metrics: MSE, RMSE, MAE

For regression, the predictions are numbers, so you measure the size of the errors. Write $eᵢ = yᵢ - ŷᵢ$ for the error on example *i*.


$$
MSE  = (1/n) \sum  eᵢ^2                mean squared error
RMSE = \\sqrt {MSE}                        root mean squared error
MAE  = (1/n) \sum  |eᵢ|               mean absolute error
$$


**Derivation of each.**

**Step 1:** The raw errors `eᵢ` cannot simply be averaged: a $+10$ and a $-10$ would cancel to zero, reporting a perfect model that is wrong by 10 on every point. You must remove the sign first.

**Step 2: Route one — square it.** $eᵢ^2$ is non-negative and penalizes large errors disproportionately (an error of 4 costs 16, four times what two errors of 2 cost combined). Averaging gives **MSE**. Its problem is units: if $\mathbf{y}$ is in dollars, MSE is in dollars-squared, which is uninterpretable.

**Step 3:** Fix the units by taking the square root: **RMSE** is in the same units as $\mathbf{y}$, so "RMSE = $12,000" is a sentence a stakeholder can act on. Because $\\sqrt  $ is monotone, RMSE and MSE always rank models identically — use MSE for optimization (it is differentiable everywhere, which matters for the gradients of [Calculus](../01-math-foundations/02-calculus.md)), RMSE for reporting.

**Step 4: Route two — absolute value.** $|eᵢ|$ is also non-negative and treats an error of 4 as exactly twice as bad as an error of 2. Averaging gives **MAE**, already in the units of $\mathbf{y}$.

**Step 5: The consequence of the choice.** MSE/RMSE is dominated by the worst errors, so minimizing it produces a model that avoids large mistakes and is sensitive to outliers. MAE treats all errors proportionally and is robust to outliers. Choose by asking whether one error of 10 is worse than ten errors of 1: if yes, use RMSE; if they are equally bad, use MAE. (Related fact, from Chapter 1's centroid derivation: the constant minimizing MSE is the **mean**, while the constant minimizing MAE is the **median** — the same mean/median robustness distinction, in metric form.)

**Worked example.** Five house-price predictions, in units of $10k:

| House | y (true) | ŷ (pred) | e = y − ŷ | \|e\| | e² |
|-------|----------|----------|-----------|------|-----|
| H1 | 3  | 2  | 1  | 1 | 1  |
| H2 | 5  | 6  | −1 | 1 | 1  |
| H3 | 8  | 7  | 1  | 1 | 1  |
| H4 | 10 | 12 | −2 | 2 | 4  |
| H5 | 14 | 10 | 4  | 4 | 16 |
| | | | **sums** | **9** | **23** |

**Step 1: Errors.** $3 - 2 = 1$, $5 - 6 = -1$, $8 - 7 = 1$, $10 - 12 = -2$, $14 - 10 = 4$.

**Step 2: MAE.** Absolute values `1, 1, 1, 2, 4` sum to `9`, so $MAE = 9/5$ = **1.8** ($18k).

**Step 3: MSE.** Squares `1, 1, 1, 4, 16` sum to `23`, so $MSE = 23/5$ = **4.6** (in units of $10k *squared*, which is why nobody quotes it to a stakeholder).

**Step 4: RMSE.** $\\sqrt {4} .6$ ≈ **2.1448** ($21.4k).

**Step 5: Note that RMSE > MAE.** $2.1448 > 1.8$. This is always true (with equality only when every error has the same magnitude), and the size of the gap measures how uneven your errors are. Here one house, H5, contributes `16` of the `23` total squared error — 70% of MSE comes from 20% of the data.

**Step 6: Confirm the outlier effect by deleting H5.** The remaining four errors are $1, -1, 1, -2$. $MAE = (1+1+1+2)/4 = 5/4$ = **1.25**, a drop of 31%. $MSE = (1+1+1+4)/4 = 7/4$ = **1.75**, and $RMSE = \\sqrt {1} .75$ ≈ **1.3229**, a drop of 38%. RMSE fell further, exactly as predicted: it was more invested in that single bad prediction.

**Step 7: R², for context.** Squared-error metrics have no natural scale — is RMSE 2.14 good? The **coefficient of determination** answers by comparing against the best constant prediction. The mean of $\mathbf{y}$ is $(3+5+8+10+14)/5 = 40/5 = 8$. Deviations from it: $-5, -3, 0, 2, 6$; squares `25, 9, 0, 4, 36` summing to $SS_{tot} = 74$. Our model's squared errors sum to $SS_{res} = 23$. So


$$
R^2 = 1 - SS_{res}/SS_{tot} = 1 - 23/74 = 1 - 0.3108 = 0.6892
$$


The model explains about 69% of the variance in $\mathbf{y}$. $R² = 1$ is perfect, $R² = 0$ means you did no better than always predicting the mean, and $R^2 < 0$ means you did *worse* than that — which is entirely possible on a test set and is a useful humiliation to be able to detect.

### k-Fold Cross-Validation

A single train/validation split has two problems on modest datasets. The score depends on which rows happened to land in validation, so it is noisy; and the rows in validation are never trained on, so with 1,000 examples you are throwing away 20% of your data for every fit.

**k-fold cross-validation** fixes both. Split the data into $k$ equal parts (**folds**). Train $k$ times; each time, hold out a different fold for evaluation and train on the other $k - 1$. Average the $k$ scores.

**Derivation of the procedure.**

**Step 1:** Shuffle the rows (with a fixed seed), then partition them into $k$ disjoint folds of size $n/k$.

**Step 2:** For each `i` from 1 to $k$: train a *fresh* model on all folds except fold `i`, and score it on fold `i`. Freshness matters — reusing a model across folds leaks.

**Step 3:** You now have $k$ scores. Report their mean as the performance estimate and their standard deviation as the uncertainty.

**Step 4:** Two properties fall out. **Every example is used for validation exactly once** and for training exactly $k - 1$ times, so no data is wasted. And the estimate is an average of $k$ numbers rather than one, so it is substantially less noisy.

**Step 5:** The cost is $k$ times the compute. That is why $k = 5$ and $k = 10$ are the standard choices — enough averaging to help, not enough cost to hurt. $k = n$ is **leave-one-out** cross-validation, which uses the maximum training data per fit but requires `n` fits and gives a high-variance estimate because the `n` training sets are nearly identical.

**Worked example: 5-fold CV on 10 rows.** After shuffling, rows are numbered 0-9 and split into 5 folds of 2:

| Fold | Row indices |
|------|-------------|
| 1 | 0, 1 |
| 2 | 2, 3 |
| 3 | 4, 5 |
| 4 | 6, 7 |
| 5 | 8, 9 |

**Step 1: Lay out the rotation.** Each round holds out one fold and trains on the remaining eight rows:

| Round | Validation rows | Training rows | Validation MSE |
|-------|-----------------|---------------|----------------|
| 1 | 0, 1 | 2,3,4,5,6,7,8,9 | 4.0 |
| 2 | 2, 3 | 0,1,4,5,6,7,8,9 | 6.0 |
| 3 | 4, 5 | 0,1,2,3,6,7,8,9 | 3.0 |
| 4 | 6, 7 | 0,1,2,3,4,5,8,9 | 5.0 |
| 5 | 8, 9 | 0,1,2,3,4,5,6,7 | 7.0 |

**Step 2: Verify the bookkeeping.** Each row appears in the validation column exactly once (0 and 1 in round 1, 2 and 3 in round 2, and so on) and in the training column exactly $k - 1 = 4$ times. No row is ever in both columns of the same round.

**Step 3: Average the scores.** $(4.0 + 6.0 + 3.0 + 5.0 + 7.0)/5 = 25.0/5$ = **5.0**. That is the cross-validated MSE.

**Step 4: Compute the spread.** Deviations from 5.0: $-1, +1, -2, 0, +2$. Squares: `1, 1, 4, 0, 4`, summing to `10`. Population standard deviation $= \\sqrt {10/5}  = \\sqrt {2} $ ≈ **1.414**; the sample version (dividing by $k - 1 = 4$) is $\\sqrt {2} .5$ ≈ **1.581**, which is what `numpy.std(..., ddof=1)` reports.

**Step 5: Read the result.** Report $MSE = 5.0 ± 1.4$. That spread is doing real work: if model X scores `5.0 ± 1.4` and model Y scores `4.6 ± 1.4`, the difference is well inside the noise and **you have not shown that Y is better.** Reporting a cross-validated mean without its standard deviation is how teams convince themselves of improvements that do not exist.

**Variants you will actually use.**

- **Stratified k-fold** — preserves the class proportions in every fold. With 10% positives and $k = 10$, an unstratified fold could easily contain zero positives, making recall undefined for that fold. Use it by default for classification; scikit-learn already does.
- **Group k-fold** — keeps all rows sharing a group (patient, user, document) inside a single fold, so the model never trains on one photo of a patient and tests on another. Without it, you measure memorization.
- **Time-series split** — always trains on the past and validates on the future, growing the training window forward. Ordinary k-fold trains on the future to predict the past, which is the temporal leakage from Chapter 2.
- **Nested cross-validation** — an inner CV loop selects hyperparameters and an outer loop estimates performance, so the reported score is not contaminated by the selection. Use when you are tuning aggressively on a small dataset.

**And the discipline from Chapter 2 still applies.** Any preprocessing that learns from data — scaling, imputation, feature selection, target encoding — must be refit **inside each fold**, on that fold's training rows only. Scaling the whole dataset before cross-validating leaks every fold's validation rows into its own training statistics and inflates the score. This is exactly what a scikit-learn `Pipeline` passed to $cross_{val}_score$ handles automatically, and it is the single most common way cross-validation is done wrong.

## Where This Is Used in Machine Learning

**Every model in Parts 3 through 7 is reported with these numbers.** Classification results are quoted as accuracy / precision / recall / F1 / AUC; regression results as RMSE / MAE / R². When Part 3 says a random forest "achieved 0.91 AUC," the definition is the one derived above and will not be restated.

**Choosing the operating threshold is a product decision, not a modeling one.** The model produces a ranking; a human decides where to cut it, using the precision-recall curve and the actual cost of each error type. Doubling a fraud team's headcount and lowering the threshold can be a better intervention than three months of modeling — a point worth making out loud in an interview.

**Cross-validation is the backbone of hyperparameter search.** `GridSearchCV` and `RandomizedSearchCV` in Part 3 are loops over hyperparameter values, each evaluated by k-fold CV. The $\lambda $ of Chapter 3, the $k$ of k-nearest-neighbors, and the depth of a decision tree are all selected this way.

**Deep learning (Parts 4-5) mostly drops k-fold** — training a network $k$ times is prohibitive — and uses a single large validation set instead, which is acceptable because the datasets are large enough that a single split is not noisy. Everything else carries over: the same metrics, the same confusion matrix, per-class precision and recall for multiclass problems, mean average precision for object detection (a direct descendant of the PR curve here).

**LLM evaluation (Part 6) needs new metrics on top of these** — perplexity, BLEU, ROUGE, pass@k, win rates from human or model judges — because there is no single correct output to compare against. But the underlying logic is identical: define what "good" means numerically, hold out data, and never evaluate on what you trained on. Contamination of benchmark data into pretraining corpora is exactly the train/test leakage of Chapter 2, at internet scale.

**In interviews (Part 8) this is the most reliably tested chapter in the book.** "Explain precision and recall." "Your model is 99% accurate — is it good?" "When would you optimize for recall over precision?" "What does AUC mean?" "Why is F1 a harmonic mean?" Being able to build a confusion matrix on a whiteboard and derive every metric from it, rather than reciting formulas, is what a strong answer looks like.

## Diagrams

**The confusion matrix and everything derived from it.** Follow the arrows: each metric is a different slice of the same four numbers.

```mermaid
flowchart TB
    subgraph CM["Confusion matrix - the 20-patient example"]
        direction TB
        H["&nbsp;"]
        TP["<b>TP = 6</b><br/>actually +, predicted +<br/><i>correct hit</i>"]
        FN["<b>FN = 2</b><br/>actually +, predicted -<br/><i>MISS (Type II)</i>"]
        FP["<b>FP = 3</b><br/>actually -, predicted +<br/><i>FALSE ALARM (Type I)</i>"]
        TN["<b>TN = 9</b><br/>actually -, predicted -<br/><i>correct rejection</i>"]
    end

    TP --> ROW["ROW: actual positives<br/>TP + FN = 8<br/><i>fixed by the DATA</i>"]
    FN --> ROW
    TP --> COL["COLUMN: predicted positives<br/>TP + FP = 9<br/><i>fixed by the MODEL + threshold</i>"]
    FP --> COL

    ROW --> REC["<b>RECALL = TP / (TP+FN)</b><br/>= 6/8 = 0.750<br/>'of what was real,<br/>how much did we catch?'"]
    COL --> PRE["<b>PRECISION = TP / (TP+FP)</b><br/>= 6/9 = 0.667<br/>'of what we flagged,<br/>how much was real?'"]

    REC --> F1["<b>F1 = 2TP / (2TP+FP+FN)</b><br/>= 12/17 = 0.706<br/>harmonic mean;<br/><i>ignores TN entirely</i>"]
    PRE --> F1

    TP --> ACC["<b>ACCURACY = (TP+TN)/n</b><br/>= 15/20 = 0.750<br/><i>dominated by TN when<br/>the positive class is rare</i>"]
    TN --> ACC

    FP --> FPR["<b>FPR = FP / (FP+TN)</b><br/>= 3/12 = 0.250<br/><i>the x-axis of ROC</i>"]
    TN --> FPR

    style TP fill:#d5e8d4
    style TN fill:#d5e8d4
    style FN fill:#f8cecc
    style FP fill:#ffe6cc
    style H fill:none,stroke:none
```

**The ROC curve for the 8-sample worked example.** Every rightward step is a negative admitted; every upward step is a positive admitted. AUC = 0.75.

```mermaid
xychart-beta
    title "ROC curve (8 samples, AUC = 0.75)"
    x-axis "False Positive Rate = FP / (FP + TN)" [0.0, 0.25, 0.5, 0.75, 1.0]
    y-axis "True Positive Rate = Recall" 0 --> 1.0
    line "this model (AUC 0.75)" [0.50, 0.75, 0.75, 1.00, 1.00]
    line "random guessing (AUC 0.50)" [0.0, 0.25, 0.5, 0.75, 1.0]
```

The upper line is the model, the lower straight line is the chance diagonal. The vertical distance between them is the model's value; the area between them is $AUC - 0.5 = 0.25$. A perfect model would jump immediately to TPR 1.0 at FPR 0 and stay there, enclosing the entire unit square.

**Threshold movement: the precision-recall tradeoff on the same 20 patients.** The model is identical in all three columns.

```mermaid
flowchart LR
    M["One trained model<br/>outputs a PROBABILITY per patient<br/>(p ranges 0.03 to 0.92)"]

    M --> T1["threshold 0.70<br/>flag 4 patients"]
    M --> T2["threshold 0.50<br/>flag 9 patients"]
    M --> T3["threshold 0.40<br/>flag 11 patients"]

    T1 --> C1["TP 3 | FP 1<br/>FN 5 | TN 11"]
    T2 --> C2["TP 6 | FP 3<br/>FN 2 | TN 9"]
    T3 --> C3["TP 7 | FP 4<br/>FN 1 | TN 8"]

    C1 --> R1["precision 0.750 (high)<br/>recall 0.375 (low)<br/>F1 0.500"]
    C2 --> R2["precision 0.667<br/>recall 0.750<br/>F1 0.706"]
    C3 --> R3["precision 0.636 (low)<br/>recall 0.875 (high)<br/>F1 0.737"]

    R1 --> U1["USE WHEN a false alarm<br/>is expensive:<br/>spam filtering,<br/>auto-blocking a payment"]
    R3 --> U3["USE WHEN a miss<br/>is expensive:<br/>cancer screening,<br/>fraud triage"]

    style R1 fill:#dae8fc
    style R3 fill:#f8cecc
```

**5-fold cross-validation: fold rotation on 10 rows.** Each row is validated exactly once and trained on exactly four times.

```mermaid
flowchart TD
    D["Shuffled dataset, 10 rows<br/>indices 0-9, split into 5 folds of 2"]
    D --> F["Fold 1: rows 0,1 | Fold 2: rows 2,3 | Fold 3: rows 4,5<br/>Fold 4: rows 6,7 | Fold 5: rows 8,9"]

    F --> R1["<b>Round 1</b><br/>VALIDATE on 0,1<br/>train on 2,3,4,5,6,7,8,9<br/>-> MSE 4.0"]
    F --> R2["<b>Round 2</b><br/>VALIDATE on 2,3<br/>train on 0,1,4,5,6,7,8,9<br/>-> MSE 6.0"]
    F --> R3["<b>Round 3</b><br/>VALIDATE on 4,5<br/>train on 0,1,2,3,6,7,8,9<br/>-> MSE 3.0"]
    F --> R4["<b>Round 4</b><br/>VALIDATE on 6,7<br/>train on 0,1,2,3,4,5,8,9<br/>-> MSE 5.0"]
    F --> R5["<b>Round 5</b><br/>VALIDATE on 8,9<br/>train on 0,1,2,3,4,5,6,7<br/>-> MSE 7.0"]

    R1 --> AVG["Mean = (4+6+3+5+7)/5 = <b>5.0</b><br/>Std dev = sqrt(10/5) = <b>1.41</b><br/>Report: MSE 5.0 +/- 1.4"]
    R2 --> AVG
    R3 --> AVG
    R4 --> AVG
    R5 --> AVG

    AVG --> W["Each row: validated exactly ONCE,<br/>trained on exactly k-1 = 4 times.<br/>Refit ALL preprocessing inside every fold."]

    style AVG fill:#d5e8d4
    style W fill:#fff2cc
```

## From-Scratch Implementation

Every metric in this chapter from raw label and prediction arrays, in pure Python — no NumPy, no scikit-learn.

```python
from math import sqrt

# ----------------------------------------------------------------------
# The 20-patient example from The Math
# ----------------------------------------------------------------------
y_true = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
probs  = [0.92, 0.88, 0.75, 0.68, 0.61, 0.54, 0.43, 0.21,
          0.83, 0.66, 0.52, 0.47, 0.39, 0.35, 0.28, 0.22,
          0.18, 0.11, 0.07, 0.03]


def threshold(probs, t):
    return [1 if p >= t else 0 for p in probs]


def confusion_matrix(y_true, y_pred):
    """Returns (TP, FP, FN, TN). The four numbers everything else comes from."""
    tp = fp = fn = tn = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 1 and p == 0:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def accuracy(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    return (tp + tn) / total if total else 0.0


def precision(tp, fp, fn, tn):
    denom = tp + fp                       # the COLUMN: what we predicted positive
    return tp / denom if denom else 0.0   # 0/0 when nothing was flagged


def recall(tp, fp, fn, tn):
    denom = tp + fn                       # the ROW: what actually was positive
    return tp / denom if denom else 0.0


def f1(tp, fp, fn, tn):
    """F1 = 2TP / (2TP + FP + FN) -- note TN never appears."""
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def fpr(tp, fp, fn, tn):
    denom = fp + tn
    return fp / denom if denom else 0.0


# ----------------------------------------------------------------------
# Regression metrics
# ----------------------------------------------------------------------
def mse(y_true, y_pred):
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)


def rmse(y_true, y_pred):
    return sqrt(mse(y_true, y_pred))


def mae(y_true, y_pred):
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)


def r2(y_true, y_pred):
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    ss_tot = sum((t - mean_y) ** 2 for t in y_true)
    return 1 - ss_res / ss_tot if ss_tot else 0.0


# ----------------------------------------------------------------------
# ROC and AUC: sweep every threshold, then integrate
# ----------------------------------------------------------------------
def roc_points(y_true, scores):
    """Return (FPR, TPR) points by lowering the threshold one sample at a time."""
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    P = sum(y_true)
    N = len(y_true) - P
    tp = fp = 0
    points = [(0.0, 0.0)]
    for i in order:
        if y_true[i] == 1:
            tp += 1          # a positive admitted -> the curve steps UP
        else:
            fp += 1          # a negative admitted -> the curve steps RIGHT
        points.append((fp / N, tp / P))
    return points


def auc_trapezoid(points):
    """Area under the ROC curve. Vertical steps have zero width, so only
    the rightward steps contribute."""
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        area += (x1 - x0) * (y0 + y1) / 2      # trapezoid rule
    return area


def auc_by_ranking(y_true, scores):
    """The other definition: P(random positive scores above random negative).
    Ties count as half. Must agree with the trapezoid area."""
    pos = [s for s, t in zip(scores, y_true) if t == 1]
    neg = [s for s, t in zip(scores, y_true) if t == 0]
    wins = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


# ======================================================================
# Run everything
# ======================================================================
print("=== Classification: 20 patients, threshold sweep ===")
print(f"{'thr':>5} {'TP':>3} {'FP':>3} {'FN':>3} {'TN':>3} "
      f"{'acc':>7} {'prec':>7} {'rec':>7} {'F1':>7}")
for t in (0.70, 0.50, 0.40):
    cm = confusion_matrix(y_true, threshold(probs, t))
    print(f"{t:>5.2f} {cm[0]:>3} {cm[1]:>3} {cm[2]:>3} {cm[3]:>3} "
          f"{accuracy(*cm):>7.4f} {precision(*cm):>7.4f} "
          f"{recall(*cm):>7.4f} {f1(*cm):>7.4f}")

print("\n=== Imbalanced data: accuracy vs F1 ===")
# Model A: predict negative for all 1000 (10 frauds)
a = (0, 0, 10, 990)
# Model B: flags 48, of which 8 are real fraud
b = (8, 40, 2, 950)
for name, cm in (("A: all-negative", a), ("B: real model ", b)):
    print(f"{name}  acc={accuracy(*cm):.4f}  prec={precision(*cm):.4f}  "
          f"rec={recall(*cm):.4f}  F1={f1(*cm):.4f}")

print("\n=== ROC / AUC: 8 samples ===")
roc_y = [1, 1, 0, 1, 0, 0, 1, 0]
roc_s = [0.95, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.10]
pts = roc_points(roc_y, roc_s)
print("(FPR, TPR):", [(round(x, 2), round(y, 2)) for x, y in pts])
print(f"AUC by trapezoid: {auc_trapezoid(pts):.4f}")
print(f"AUC by ranking  : {auc_by_ranking(roc_y, roc_s):.4f}   <- must match")

print("\n=== Regression: 5 houses ===")
reg_true = [3, 5, 8, 10, 14]
reg_pred = [2, 6, 7, 12, 10]
print(f"MAE  = {mae(reg_true, reg_pred):.4f}")
print(f"MSE  = {mse(reg_true, reg_pred):.4f}")
print(f"RMSE = {rmse(reg_true, reg_pred):.4f}   (RMSE >= MAE always)")
print(f"R^2  = {r2(reg_true, reg_pred):.4f}")
print("without the outlier H5:")
print(f"MAE  = {mae(reg_true[:4], reg_pred[:4]):.4f}   "
      f"RMSE = {rmse(reg_true[:4], reg_pred[:4]):.4f}")

print("\n=== 5-fold cross-validation on 10 rows ===")
def k_fold_indices(n, k):
    fold_size = n // k
    folds = [list(range(i * fold_size, (i + 1) * fold_size)) for i in range(k)]
    for i in range(k):
        val = folds[i]
        train = [j for f, fold in enumerate(folds) if f != i for j in fold]
        yield i + 1, train, val

fold_scores = [4.0, 6.0, 3.0, 5.0, 7.0]        # pretend per-fold MSEs
for (rnd, train, val), score in zip(k_fold_indices(10, 5), fold_scores):
    print(f"round {rnd}: validate {val}  train {train}  -> MSE {score}")
mean_score = sum(fold_scores) / len(fold_scores)
var = sum((s - mean_score) ** 2 for s in fold_scores) / len(fold_scores)
print(f"mean MSE = {mean_score:.4f}   std = {sqrt(var):.4f}")
```

Output:


$$
=== Classification: 20 patients, threshold sweep ===
  thr  TP  FP  FN  TN     acc    prec     rec      F1
 0.70   3   1   5  11  0.7000  0.7500  0.3750  0.5000
 0.50   6   3   2   9  0.7500  0.6667  0.7500  0.7059
 0.40   7   4   1   8  0.7500  0.6364  0.8750  0.7368

=== Imbalanced data: accuracy vs F1 ===
\mathbf{A}: all-negative  acc=0.9900  prec=0.0000  rec=0.0000  F1=0.0000
\mathbf{B}: real model   acc=0.9580  prec=0.1667  rec=0.8000  F1=0.2759

=== ROC / AUC: 8 samples ===
(FPR, TPR): [(0.0, 0.0), (0.0, 0.25), (0.0, 0.5), (0.25, 0.5), (0.25, 0.75), (0.5, 0.75), (0.75, 0.75), (0.75, 1.0), (1.0, 1.0)]
AUC by trapezoid: 0.7500
AUC by ranking  : 0.7500   <- must match

=== Regression: 5 houses ===
MAE  = 1.8000
MSE  = 4.6000
RMSE = 2.1448   (RMSE >= MAE always)
R^2  = 0.6892
without the outlier H5:
MAE  = 1.2500   RMSE = 1.3229

=== 5-fold cross-validation on 10 rows ===
round 1: validate [0, 1]  train [2, 3, 4, 5, 6, 7, 8, 9]  -> MSE 4.0
round 2: validate [2, 3]  train [0, 1, 4, 5, 6, 7, 8, 9]  -> MSE 6.0
round 3: validate [4, 5]  train [0, 1, 2, 3, 6, 7, 8, 9]  -> MSE 3.0
round 4: validate [6, 7]  train [0, 1, 2, 3, 4, 5, 8, 9]  -> MSE 5.0
round 5: validate [8, 9]  train [0, 1, 2, 3, 4, 5, 6, 7]  -> MSE 7.0
mean MSE = 5.0000   std = 1.4142
$$


Every number matches the hand computation: the confusion matrix `(6, 3, 2, 9)` at threshold 0.5, precision $6/9$, recall $6/8$, F1 $12/17$, the imbalanced-data reversal where the useless model wins on accuracy and loses on F1, AUC $= 0.75$ by both independent routes, $MAE = 1.8$ versus $RMSE = 2.1448$, and the cross-validated `5.0 ± 1.414`.

## Library Implementation

The same metrics via `sklearn.metrics`, plus `KFold` and $cross_{val}_score$ for cross-validation done correctly.

```python
import numpy as np
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, classification_report,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             mean_squared_error, mean_absolute_error, r2_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

y_true = np.array([1] * 8 + [0] * 12)
probs = np.array([0.92, 0.88, 0.75, 0.68, 0.61, 0.54, 0.43, 0.21,
                  0.83, 0.66, 0.52, 0.47, 0.39, 0.35, 0.28, 0.22,
                  0.18, 0.11, 0.07, 0.03])
y_pred = (probs >= 0.5).astype(int)

# --- 1. Confusion matrix -------------------------------------------------
# sklearn's layout is [[TN, FP], [FN, TP]] -- note it is NOT the textbook
# layout used in this chapter, and mixing them up is a classic bug.
cm = confusion_matrix(y_true, y_pred)
print("sklearn confusion_matrix (rows=actual 0,1; cols=predicted 0,1):\n", cm)
tn, fp, fn, tp = cm.ravel()
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")

# --- 2. The scalar metrics ----------------------------------------------
print(f"\naccuracy  {accuracy_score(y_true, y_pred):.4f}")
print(f"precision {precision_score(y_true, y_pred):.4f}")
print(f"recall    {recall_score(y_true, y_pred):.4f}")
print(f"f1        {f1_score(y_true, y_pred):.4f}")
print("\n", classification_report(y_true, y_pred, target_names=["healthy", "disease"]))

# --- 3. Threshold sweep --------------------------------------------------
print(f"{'thr':>5} {'prec':>7} {'rec':>7} {'f1':>7}")
for t in (0.70, 0.50, 0.40):
    yp = (probs >= t).astype(int)
    print(f"{t:>5.2f} {precision_score(y_true, yp):>7.4f} "
          f"{recall_score(y_true, yp):>7.4f} {f1_score(y_true, yp):>7.4f}")

# --- 4. ROC / AUC on the 8-sample example --------------------------------
roc_y = np.array([1, 1, 0, 1, 0, 0, 1, 0])
roc_s = np.array([0.95, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.10])
fpr, tpr, thr = roc_curve(roc_y, roc_s)
print("\nFPR:", fpr, "\nTPR:", tpr)
print("AUC:", roc_auc_score(roc_y, roc_s))

# --- 5. Regression metrics -----------------------------------------------
rt = np.array([3, 5, 8, 10, 14]); rp = np.array([2, 6, 7, 12, 10])
print(f"\nMAE  {mean_absolute_error(rt, rp):.4f}")
print(f"MSE  {mean_squared_error(rt, rp):.4f}")
print(f"RMSE {np.sqrt(mean_squared_error(rt, rp)):.4f}")
print(f"R^2  {r2_score(rt, rp):.4f}")

# --- 6. KFold: see exactly which rows land in which fold -----------------
X10 = np.arange(10).reshape(-1, 1)
y10 = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
print("\nKFold(5, shuffle=False):")
for i, (tr, va) in enumerate(KFold(n_splits=5).split(X10), 1):
    print(f"  round {i}: validate {va.tolist()}  train {tr.tolist()}")

print("\nStratifiedKFold(5) keeps the class balance in every fold:")
for i, (tr, va) in enumerate(StratifiedKFold(n_splits=5).split(X10, y10), 1):
    print(f"  round {i}: validate {va.tolist()}  labels {y10[va].tolist()}")

# --- 7. cross_val_score, with preprocessing INSIDE the folds -------------
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 3)) * [1, 50, 1000]     # wildly different scales
y = X @ [2.0, 0.1, 0.01] + rng.normal(0, 1, 100)

# CORRECT: the Pipeline refits StandardScaler on each fold's TRAINING rows.
pipe = make_pipeline(StandardScaler(), LinearRegression())
scores = -cross_val_score(pipe, X, y, cv=KFold(5, shuffle=True, random_state=0),
                          scoring="neg_mean_squared_error")
print(f"\n5-fold MSE per fold: {np.round(scores, 4)}")
print(f"mean {scores.mean():.4f}  +/- {scores.std():.4f} (population sd)")
print(f"         +/- {scores.std(ddof=1):.4f} (sample sd, ddof=1)")
```

Key output:


$$
sklearn confusion_{matrix} (rows=actual 0,1; cols=predicted 0,1):
 [[9 3]
 [2 6]]
TP=6 FP=3 FN=2 TN=9

accuracy  0.7500
precision 0.6667
recall    0.7500
f1        0.7059

  thr    prec     rec      f1
 0.70  0.7500  0.3750  0.5000
 0.50  0.6667  0.7500  0.7059
 0.40  0.6364  0.8750  0.7368

FPR: [0.   0.   0.   0.25 0.25 0.75 0.75 1.  ]
TPR: [0.   0.25 0.5  0.5  0.75 0.75 1.   1.  ]
AUC: 0.75
$$


Three things to take from this. **The layouts differ:** scikit-learn's $confusion_{matrix}$ returns `[[TN, FP], [FN, TP]]`, transposed and reordered relative to the textbook layout used in The Math above. Always `ravel()` it into named variables rather than indexing positionally from memory. **$roc_{curve}$ reports fewer points than the hand computation** — it drops collinear intermediate vertices that do not change the area, so you see 8 points instead of the 9 computed by hand (the point `(0.5, 0.75)` is dropped because it lies on the straight segment from `(0.25, 0.75)` to `(0.75, 0.75)`); the AUC is identical at 0.75. **And $cross_{val}_score$ with a `Pipeline` is the whole point of step 7:** the scaler is refit on each fold's training rows, so no validation row ever contributes to the statistics used to transform it. Calling $StandardScaler().fit_{transform}(\mathbf{X})$ before $cross_{val}_score$ would leak, and the resulting score would be optimistic in a way nothing downstream could detect.

## Exercises

1. **Build a confusion matrix and compute every metric.** A spam filter processes 200 emails. 50 are genuinely spam. The filter flags 60 emails, of which 45 are genuinely spam. Compute TP, FP, FN, TN, accuracy, precision, recall, specificity, and F1. Then say whether this filter is well-tuned for its job.

   **Answer.**
   **Step 1: TP.** Flagged *and* genuinely spam: **TP = 45**.
   **Step 2: FP.** Flagged but not spam: $60 - 45$ = **FP = 15**. These are legitimate emails sent to the spam folder.
   **Step 3: FN.** Genuinely spam but not flagged: $50 - 45$ = **FN = 5**. Spam that reached the inbox.
   **Step 4: TN.** Everything else: $200 - 45 - 15 - 5$ = **TN = 135**. Check against the rows: actual negatives are $200 - 50 = 150$, and $FP + TN = 15 + 135 = 150$ ✓.
   **Step 5: Accuracy.** $(TP + TN)/n = (45 + 135)/200 = 180/200$ = **0.900**.
   **Step 6: Precision.** $TP/(TP + FP) = 45/60$ = **0.750**. One in four flagged emails is legitimate.
   **Step 7: Recall.** $TP/(TP + FN) = 45/50$ = **0.900**. It catches 90% of the spam.
   **Step 8: Specificity.** $TN/(TN + FP) = 135/150$ = **0.900**.
   **Step 9: F1.** $2TP/(2TP + FP + FN) = 90/(90 + 15 + 5) = 90/110$ = **0.818**. Cross-check via the other formula: $2(0.75)(0.90)/(0.75 + 0.90) = 1.35/1.65 = 0.818$ ✓.
   **Step 10: Is it well-tuned?** **No.** For spam filtering the costs are asymmetric in the *opposite* direction from this model's tuning: a spam email in the inbox costs a second of annoyance, while a legitimate email in the spam folder can cost a job offer or an invoice. This filter has recall 0.90 and precision 0.75, meaning it is aggressive — 15 legitimate emails were quarantined to catch 5 more spams. The right move is to **raise the threshold**, trading recall for precision, targeting precision above 0.99 even if recall drops to 0.70. Note this requires no retraining at all, only a different cutoff.

2. **Compute precision, recall, and F1 from three given confusion matrices, and pick the best model for a stated purpose.** All three are evaluated on the same 1,000 patients, 50 of whom have the disease.
   Model X: TP = 40, FP = 160, FN = 10, TN = 790.
   Model Y: TP = 25, FP = 5, FN = 25, TN = 945.
   Model Z: TP = 35, FP = 35, FN = 15, TN = 915.
   Compute accuracy, precision, recall, and F1 for each. Which would you deploy as (a) a first-line screening test where anyone flagged gets a cheap follow-up, and (b) a test that directly triggers invasive surgery?

   **Answer.**
   **Model X, Step 1:** Check the totals: $40 + 160 + 10 + 790 = 1000$ ✓, actual positives $40 + 10 = 50$ ✓.
   **Step 2:** Accuracy $= (40 + 790)/1000$ = **0.830**. Precision $= 40/(40 + 160) = 40/200$ = **0.200**. Recall $= 40/50$ = **0.800**. F1 $= 2(40)/(80 + 160 + 10) = 80/250$ = **0.320**.
   **Model Y, Step 3:** Totals $25 + 5 + 25 + 945 = 1000$ ✓.
   **Step 4:** Accuracy $= (25 + 945)/1000$ = **0.970**. Precision $= 25/30$ = **0.833**. Recall $= 25/50$ = **0.500**. F1 $= 50/(50 + 5 + 25) = 50/80$ = **0.625**.
   **Model Z, Step 5:** Totals $35 + 35 + 15 + 915 = 1000$ ✓.
   **Step 6:** Accuracy $= (35 + 915)/1000$ = **0.950**. Precision $= 35/70$ = **0.500**. Recall $= 35/50$ = **0.700**. F1 $= 70/(70 + 35 + 15) = 70/120$ = **0.583**.
   **Step 7: The table.**

   | | Accuracy | Precision | Recall | F1 |
   |---|---|---|---|---|
   | X | 0.830 | 0.200 | **0.800** | 0.320 |
   | Y | **0.970** | **0.833** | 0.500 | **0.625** |
   | Z | 0.950 | 0.500 | 0.700 | 0.583 |

   **Step 8: (a) First-line screening.** Choose **Model X**. A missed disease is the costly error and a false positive costs one cheap follow-up test, so recall dominates: X catches 40 of 50 cases versus Y's 25. X's 160 false positives are 160 follow-up tests — acceptable if the follow-up is cheap. Note X is the *worst* model by accuracy and by F1, which is the point: neither metric encodes your cost structure, and deferring to F1 here would cost ten patients their diagnosis.
   **Step 9: (b) Triggering surgery.** Choose **Model Y**. Now a false positive means operating on a healthy person, a severe harm, so precision dominates: Y is right 83% of the time it fires, versus X's 20% — X would send 160 healthy people to surgery. The 25 missed cases are a real cost, which is why in practice you would deploy X as the screen and Y as the confirmatory test in series.
   **Step 10: The general lesson.** The same three models rank X < Z < Y by F1 and X > Z > Y by recall. **The metric you choose determines the model you ship**, so choose it from the cost structure before you look at any results, not after.

3. **Compute regression metrics and interpret them.** True values $\mathbf{y} = [10, 20, 30, 40, 50]$; predictions $ŷ = [12, 18, 33, 37, 70]$. (a) Compute MAE, MSE, RMSE, and R². (b) Which single point contributes most to MSE, and what fraction of the total does it contribute? (c) Recompute MAE and RMSE with that point removed and explain the difference in how much each changed. (d) Your stakeholder asks "how wrong is the model, typically?" — which number do you quote and why?

   **Answer.**
   **Step 1: Errors $e = \mathbf{y} - ŷ$.** $10 - 12 = -2$, $20 - 18 = 2$, $30 - 33 = -3$, $40 - 37 = 3$, $50 - 70 = -20$.
   **Step 2: Absolute errors.** `2, 2, 3, 3, 20`, summing to `30`. **MAE = 30/5 = 6.0**.
   **Step 3: Squared errors.** `4, 4, 9, 9, 400`, summing to `426`. **MSE = 426/5 = 85.2**.
   **Step 4: RMSE.** $\\sqrt {85} .2$ ≈ **9.2304**.
   **Step 5: R².** Mean of $\mathbf{y}$ is $(10+20+30+40+50)/5 = 150/5 = 30$. Deviations $-20, -10, 0, 10, 20$; squares `400, 100, 0, 100, 400` summing to $SS_{tot} = 1000$. $SS_{res} = 426$. So $R² = 1 - 426/1000$ = **0.574** — the model explains 57.4% of the variance, which is mediocre.
   **Step 6: (b)** The fifth point contributes `400` of the `426` total squared error: $400/426$ = **93.9%**. One point out of five, 94% of MSE.
   **Step 7: (c) Without it.** Absolute errors `2, 2, 3, 3` sum to `10`, so $MAE = 10/4$ = **2.5** (down from 6.0, a **58% drop**). Squared errors `4, 4, 9, 9` sum to `26`, so $MSE = 26/4 = 6.5$ and $RMSE = \\sqrt {6} .5$ ≈ **2.5495** (down from 9.2304, a **72% drop**).
   **Step 8: Why RMSE fell further.** Squaring amplifies the outlier before averaging: the error of 20 enters MAE as 20 but enters MSE as 400. So the outlier held a far larger share of RMSE than of MAE, and removing it released more. This is the defining behavioral difference between the two metrics, and it means a large RMSE/MAE ratio (here $9.23/6.0 = 1.54$) is itself a diagnostic that your errors are concentrated in a few bad predictions — worth investigating those rows directly.
   **Step 9: (d)** Quote **MAE = 6.0**, and say "the model is off by about 6 on a typical prediction." MAE is a genuine average error in the units of $\mathbf{y}$, so the sentence is literally true. RMSE = 9.23 is *not* a typical error — no single prediction was off by 9.23 — it is a root-mean-square inflated by one bad case, and quoting it invites the stakeholder to form a wrong mental model. Report both, with the honest gloss: "typically off by 6, but with one prediction off by 20, which is what drives RMSE to 9.2." If the business genuinely cares more about avoiding catastrophic misses than about typical accuracy, then RMSE is the number to optimize — but say so explicitly.

4. **Cross-validation reasoning.** You have 500 labeled examples and are choosing between 5-fold CV and a single 80/20 split. (a) How many models does each fit, and how many examples train each one? (b) 5-fold CV returns per-fold accuracies `0.82, 0.79, 0.88, 0.81, 0.85` — compute the mean and sample standard deviation, and state what you would report. (c) A competing model returns a CV mean of 0.86 with the same spread. Have you shown it is better? (d) Name the mistake in this code and the damage it does: $X_{scaled} = StandardScaler().fit_{transform}(\mathbf{X}); cross_{val}_score(model, X_{scaled}, \mathbf{y}, cv=5)$.

   **Answer.**
   **(a) Step 1: Single split.** Fits **1** model, trained on $0.8 \times  500 = 400$ examples, evaluated on 100.
   **Step 2: 5-fold CV.** Fits **5** models. Each fold has $500/5 = 100$ examples, so each model trains on $500 - 100 = 400$ examples and is evaluated on 100. **Identical training-set size, five times the compute, and every one of the 500 examples is used for evaluation exactly once** instead of only 100 of them. That last point is the whole benefit: the estimate averages over 5 held-out sets rather than depending on the luck of one.
   **(b) Step 3: Mean.** $(0.82 + 0.79 + 0.88 + 0.81 + 0.85)/5 = 4.15/5$ = **0.830**.
   **Step 4: Deviations.** $-0.01, -0.04, +0.05, -0.02, +0.02$. They sum to 0 ✓.
   **Step 5: Squares.** `0.0001, 0.0016, 0.0025, 0.0004, 0.0004`, summing to `0.0050`.
   **Step 6: Sample standard deviation** (divide by $k - 1 = 4$): $\\sqrt {0.0050/4}  = \\sqrt {0} .00125$ ≈ **0.0354**. (The population version divides by 5: $\\sqrt {0} .001 \approx  0.0316$.)
   **Step 7: Report** $accuracy = 0.830 ± 0.035$. Never the mean alone — the spread is what makes the next question answerable.
   **(c) Step 8: No.** The difference is $0.86 - 0.83 = 0.03$, smaller than the ~0.035 standard deviation of either estimate. The fold-to-fold variation comfortably explains it. To claim a real difference you would need to compare the two models **on the same folds** and test the paired per-fold differences (a paired comparison removes the fold-difficulty variation and is far more sensitive), increase $k$, use repeated CV with several different shuffles, or simply collect more data. The failure mode this guards against is real and common: run enough model variants and one will win a noisy comparison by chance, which is the validation-set overfitting Chapter 2 warned about, now happening through CV.
   **(d) Step 9: The mistake is fitting the scaler on all 500 rows before cross-validating.** Each fold's validation rows contributed to the $\mu $ and $\sigma $ used to transform them, so information flows from validation data into the transform — **leakage**. Every one of the 5 reported scores is optimistic, and the effect is worse for stronger preprocessing (target encoding, feature selection by correlation with $\mathbf{y}$, PCA), where it can invent apparent skill from pure noise. Nothing downstream detects it; the numbers simply look good.
   **Step 10: The fix.** Put the scaler in a `Pipeline` and pass the pipeline: $cross_{val}_score(make_{pipeline}(StandardScaler(), model), \mathbf{X}, \mathbf{y}, cv=5)$. Now `StandardScaler` is refit inside each fold on that fold's training rows only. As a rule: **anything that learns from data belongs inside the pipeline**, never applied to $\mathbf{X}$ beforehand.

5. **Coding exercise.** Implement $evaluate_{binary}(y_{true}, scores, thresholds)$ in pure Python that, for each threshold, returns the confusion matrix and accuracy, precision, recall, and F1; plus $best_{threshold}(y_{true}, scores, metric)$ that finds the threshold maximizing a chosen metric; plus $expected_{cost}(y_{true}, scores, threshold, cost_{fp}, cost_{fn})$ that computes the total business cost. Run all three on the 20-patient dataset with $cost_{fp} = 1$ (a follow-up test) and $cost_{fn} = 50$ (a missed diagnosis), and report the cost-minimizing threshold.

   **Answer.**

   ```python
   def confusion(y_true, y_pred):
       tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
       fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
       fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
       tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
       return tp, fp, fn, tn


   def metrics_from(tp, fp, fn, tn):
       n = tp + fp + fn + tn
       return {
           "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "accuracy": (tp + tn) / n if n else 0.0,
           "precision": tp / (tp + fp) if (tp + fp) else 0.0,
           "recall": tp / (tp + fn) if (tp + fn) else 0.0,
           "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
       }


   def evaluate_binary(y_true, scores, thresholds):
       out = {}
       for t in thresholds:
           y_pred = [1 if s >= t else 0 for s in scores]
           out[t] = metrics_from(*confusion(y_true, y_pred))
       return out


   def best_threshold(y_true, scores, metric="f1"):
       # Only thresholds AT observed scores can change the predictions, so
       # sweeping those (plus one above the maximum) covers every distinct model.
       candidates = sorted(set(scores)) + [max(scores) + 1e-9]
       results = evaluate_binary(y_true, scores, candidates)
       best = max(candidates, key=lambda t: results[t][metric])
       return best, results[best]


   def expected_cost(y_true, scores, threshold, cost_fp, cost_fn):
       y_pred = [1 if s >= threshold else 0 for s in scores]
       tp, fp, fn, tn = confusion(y_true, y_pred)
       return fp * cost_fp + fn * cost_fn


   y_true = [1] * 8 + [0] * 12
   scores = [0.92, 0.88, 0.75, 0.68, 0.61, 0.54, 0.43, 0.21,
             0.83, 0.66, 0.52, 0.47, 0.39, 0.35, 0.28, 0.22,
             0.18, 0.11, 0.07, 0.03]

   print(f"{'thr':>5} {'TP':>3} {'FP':>3} {'FN':>3} {'TN':>3} "
         f"{'acc':>6} {'prec':>6} {'rec':>6} {'f1':>6} {'cost':>6}")
   for t in (0.90, 0.70, 0.50, 0.40, 0.20, 0.05):
       m = evaluate_binary(y_true, scores, [t])[t]
       c = expected_cost(y_true, scores, t, cost_fp=1, cost_fn=50)
       print(f"{t:>5.2f} {m['tp']:>3} {m['fp']:>3} {m['fn']:>3} {m['tn']:>3} "
             f"{m['accuracy']:>6.3f} {m['precision']:>6.3f} "
             f"{m['recall']:>6.3f} {m['f1']:>6.3f} {c:>6.0f}")

   for metric in ("f1", "accuracy", "precision", "recall"):
       t, m = best_threshold(y_true, scores, metric)
       print(f"best threshold for {metric:>9}: {t:.2f}  ({metric} = {m[metric]:.4f})")

   cands = sorted(set(scores)) + [1.01]
   cheapest = min(cands, key=lambda t: expected_cost(y_true, scores, t, 1, 50))
   print(f"\ncost-minimizing threshold (FP=1, FN=50): {cheapest:.2f}  "
         f"cost = {expected_cost(y_true, scores, cheapest, 1, 50):.0f}")
   ```

   Output:

   
$$
thr  TP  FP  FN  TN    acc   prec    rec     f1   cost
    0.90   1   0   7  12  0.650  1.000  0.125  0.222    350
    0.70   3   1   5  11  0.700  0.750  0.375  0.500    251
    0.50   6   3   2   9  0.750  0.667  0.750  0.706    103
    0.40   7   4   1   8  0.750  0.636  0.875  0.737     54
    0.20   8   8   0   4  0.600  0.500  1.000  0.667      8
    0.05   8  11   0   1  0.450  0.421  1.000  0.593     11
   best threshold\quad \text{for} \quad f1: 0.54  (f1 = 0.7500)
   best threshold\quad \text{for} \quad accuracy: 0.54  (accuracy = 0.8000)
   best threshold\quad \text{for} \quad precision: 0.88  (precision = 1.0000)
   best threshold\quad \text{for} \quad recall: 0.03  (recall = 1.0000)

   cost-minimizing threshold (FP=1, FN=50): 0.21  cost = 8
$$


   **What to read from it.** The same trained model produces wildly different behavior depending only on where you cut. F1 and accuracy both peak at threshold **0.54** (F1 = 0.7500, accuracy = 0.8000 — check by hand: at 0.54 the positives P1-P6 are flagged giving TP = 6, and only P9 (0.83) and P10 (0.66) among the negatives, giving FP = 2, so accuracy $= (6 + 10)/20 = 0.80$ and F1 $= 12/(12 + 2 + 2) = 12/16 = 0.75$). Precision peaks at **0.88**, where only the two most confident cases are flagged and both are correct — precision 1.0 on two predictions, and recall 0.25. Recall peaks at **0.03**, flagging all 20 patients. **The precision and recall optima are degenerate**, which is exactly why neither is ever optimized on its own.
   The cost column is the honest answer, and it disagrees with all four. With a missed diagnosis 50× more expensive than a follow-up test, cost falls monotonically from 350 at threshold 0.90 to **8 at threshold 0.21** — the point at which every one of the 8 diseased patients is caught ($FN = 0$) while only 8 healthy patients are flagged, giving $8 \times  1 + 0 \times  50 = 8$. Lower it further to 0.05 and cost rises again to 11, because you have already caught everyone and are now only adding false positives.
   Note that the cost-optimal threshold of 0.21 scores an accuracy of just 0.600 and an F1 of 0.667 — **the metrics in this chapter would all have told you to pick 0.54, which costs 102, nearly thirteen times more.** When you actually know the costs, optimize the cost. F1 is what you use when you do not.

## Key Takeaways

- **Every classification metric comes from the confusion matrix's four numbers.** $TP + FN$ is the actual positives (fixed by your data); $TP + FP$ is the predicted positives (fixed by your model and threshold). Confusing those two denominators is the source of nearly all metric errors.
- $Accuracy = (TP + TN)/n$. $Precision = TP/(TP + FP)$ — divide by the **column**, what you predicted. $Recall = TP/(TP + FN)$ — divide by the **row**, what was true. Recall is also sensitivity and the true positive rate.
- **Precision and recall trade off structurally.** In the 20-patient example, moving the threshold from 0.70 to 0.40 raised recall from 0.375 to 0.875 and dropped precision from 0.750 to 0.636 — with no change to the model at all. Quoting one without the other is meaningless.
- $F1 = 2\cdot PR/(\mathbf{P} + \mathbf{R}) = 2TP/(2TP + FP + FN)$. It is the **harmonic** mean, so it is dominated by the smaller of the two ($\mathbf{P} = 1.0, \mathbf{R} = 0.01$ gives F1 = 0.0198, not 0.505), and **TN never appears in it**, which is why it survives class imbalance.
- **Accuracy is misleading whenever the classes are imbalanced.** On 1,000 transactions with 10 frauds, "predict nothing is fraud" scores 99% accuracy with F1 = 0, while a real model scoring 95.8% accuracy has recall 0.80 and F1 = 0.276. Always report the base rate; the majority-class baseline is exactly $1 - base rate$.
- **ROC** plots TPR against FPR across all thresholds; **AUC** is the area under it, and equals the probability that a random positive outranks a random negative. It measures **ranking**, is threshold-independent, and is insensitive to class balance. 0.5 = random, 1.0 = perfect. It says nothing about calibration and is optimistic on severe imbalance — use precision-recall curves there.
- Regression: $MSE = mean(e²)$, $RMSE = \\sqrt {MSE} $ (same units as $\mathbf{y}$, so report this one), $MAE = mean(|e|)$. **RMSE ≥ MAE always**, and the gap measures how uneven your errors are. RMSE punishes outliers; MAE does not. Worked example: errors $1, -1, 1, -2, 4$ give $MAE = 1.8$, $MSE = 4.6$, $RMSE = 2.145$, $R² = 0.689$.
- **$R² = 1 - SS_{res}/SS_{tot}$** puts squared error on an interpretable scale: 1 is perfect, 0 means you matched the constant-mean baseline, negative means you did worse than it.
- **k-fold cross-validation** trains $k$ models, each holding out a different fold, and averages. Every example is validated exactly once and trained on $k - 1$ times. Report the **mean and standard deviation** — a difference smaller than the spread is not a result. $k = 5$ or `10` is standard.
- Use **stratified** k-fold for classification, **group** k-fold when rows share an entity, and **time-series** splits for temporal data. **Refit every preprocessing step inside each fold** by putting it in a `Pipeline`; scaling before cross-validating leaks and silently inflates every score.
- **Choose your metric from the cost structure before you look at results.** Missing a cancer costs far more than a false alarm (favor recall); quarantining a real email costs far more than letting spam through (favor precision). When you actually know the costs, optimize expected cost directly — F1 is the fallback for when you do not.

## Further Reading

- **The scikit-learn User Guide, section 3.4 ("Metrics and scoring")** — the authoritative catalog: every metric named here plus balanced accuracy, Matthews correlation coefficient, log loss, Brier score, and the multiclass averaging conventions (`macro`, `micro`, `weighted`) you will need the moment you leave binary classification.
- **Tom Fawcett, "An Introduction to ROC Analysis" (Pattern Recognition Letters, 2006)** — the standard reference on ROC curves, why they are class-balance invariant, how to average them across cross-validation folds, and when to prefer precision-recall curves. Highly readable.
- **Davis and Goadrich, "The Relationship Between Precision-Recall and ROC Curves" (ICML 2006)** — the precise argument for why PR curves are the right instrument under severe imbalance, with the worked examples that make the ROC-is-optimistic claim concrete.
- **Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 7.10** — cross-validation done properly, including the classic worked example of how doing feature selection *before* cross-validating produces spectacular scores on pure noise. The definitive cure for the leakage in Exercise 4(d). Free online.
- **Gareth James et al., *An Introduction to Statistical Learning*, Chapter 5** — the gentler treatment of cross-validation and the bootstrap, with clear pictures of fold rotation and a discussion of how $k$ trades bias against variance in the estimate. Free online.
- **Google's Machine Learning Crash Course, "Classification" module** — short interactive lessons on thresholds, precision/recall, and ROC-AUC with sliders that let you move the threshold and watch the confusion matrix change. Worth twenty minutes if the tradeoff still feels abstract.
