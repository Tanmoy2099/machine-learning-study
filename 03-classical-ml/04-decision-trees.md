# Decision Trees

## Intuition

A decision tree is a flowchart of yes/no questions that ends in an answer. That is the whole model, and it is the reason trees are the only algorithm in this book you could explain to someone with no mathematical background at all.

> Is it overcast? → **Play tennis.**
> Otherwise, is it raining? → Is the wind strong? → **Don't play.** Otherwise → **Play.**
> Otherwise (sunny) → Is the humidity high? → **Don't play.** Otherwise → **Play.**

That is a real, fitted model — it is the tree this chapter derives from data below, and it classifies all fourteen training days correctly. No weights, no gradients, no distance metric. Just nested if/else.

**What a tree is doing geometrically.** Each question splits the feature space with an axis-aligned cut: "is $humidity > 70$?" is a vertical line, "is $temperature < 20$?" is a horizontal one. Repeated splitting carves the space into rectangular boxes, and every box gets one constant prediction. So a decision tree is a **piecewise-constant function on axis-aligned rectangles.** That single sentence explains almost all of a tree's strengths and weaknesses:

- It can represent wildly nonlinear relationships and interactions without you specifying them — enough boxes approximate any shape.
- It does not care about feature *scale* at all, because a threshold on a feature is unaffected by multiplying that feature by 1000. (Contrast with KNN, where that same rescaling was catastrophic.)
- It handles mixed categorical and numeric features naturally.
- But it struggles to represent a *diagonal* boundary, because it can only cut along axes. A line at 45° requires a staircase of many splits and is approximated, never captured.
- And it will happily keep splitting until every training point sits in its own box, achieving 100% training accuracy and learning pure noise. **Overfitting is the default behaviour of an unconstrained tree, not an edge case.**

**The central question: which question to ask first?** A tree is built greedily, one split at a time, and at each node it must pick the feature (and threshold) that helps most. "Helps most" needs a number. The number is **impurity**: how mixed the class labels are inside a node. A node with 9 Yes and 5 No is impure; a node with 4 Yes and 0 No is pure and needs no further questions. The two standard measures are **entropy** and **Gini impurity**, both of which peak when the classes are balanced and fall to zero when a node is pure.

The tree then chooses the split that produces the biggest drop in impurity — the **information gain** — and recurses. That is the entire training algorithm, and this chapter works it out by hand on a fourteen-row dataset.

**Why trees matter beyond their own merits.** A single decision tree is rarely the best model for anything: it is unstable (change a few training rows and the whole structure can change) and its accuracy is mediocre. But **an ensemble of trees is the best off-the-shelf model for tabular data, full stop.** Random forests and gradient boosting — the next chapter — are what actually wins on structured data in industry and in competitions, and both are made of the trees built here. You cannot understand XGBoost without understanding this chapter.

## The Math

### Entropy

**Entropy** measures how surprising or unpredictable a node's labels are, in bits. For a node $S$ whose examples fall into classes with proportions $p_1, \ldots, p_C$:


$$
H(S) = -\sum_i p_i \log_2(p_i)
$$


with the convention that $0 \log_2 0 = 0$ (a class that never occurs contributes nothing).

**Reading the formula.** $\log_2(p_i)$ is negative for any probability below 1, so the leading minus sign makes $H$ non-negative. $-\log_2(p_i)$ is the "surprise" of seeing class `i`: a class with probability 1 has surprise $-\log_2(1) = 0$ (no information in a certainty), and a class with probability 1/8 has surprise 3 bits. Entropy is the *average* surprise, weighted by how often each class occurs. The units are bits because the log is base 2: entropy is literally the average number of yes/no questions needed to identify an example's class.

**Worked example: entropy of a 9-Yes, 5-No node.** This is the root of the dataset used throughout the chapter.

**Step 1: compute the class proportions.** $p(Yes) = 9/14 = 0.642857$ and $p(No) = 5/14 = 0.357143$.

**Step 2: compute each log.** $\log_2(0.642857) = -0.637429$ and $\log_2(0.357143) = -1.485427$. (Recall $\log_2(\mathbf{u}) = \ln(\mathbf{u})/\ln(2)$; $\ln(0.642857) = -0.441833$ and $0.441833/0.693147 = 0.637429$.)

**Step 3: multiply each probability by its log.** $0.642857 \times  (-0.637429) = -0.409776$ and $0.357143 \times  (-1.485427) = -0.530510$.

**Step 4: sum and negate.** $-(-0.409776 - 0.530510) = 0.940286$, which rounds to **H = 0.9403 bits**.

**Step 5: sanity-check the magnitude.** The maximum possible entropy for two classes is 1 bit (at a 50/50 split), and the minimum is 0 (a pure node). 0.9403 is close to 1, so this node is nearly as mixed as it could be — which is exactly right for 9 versus 5.

**The entropy curve for two classes**, worth committing to memory:

| p (fraction of class 1) | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 1 |
|---|---|---|---|---|---|---|---|
| H | **0.000** | 0.469 | 0.811 | **1.000** | 0.811 | 0.469 | **0.000** |

It is a symmetric arch: zero at both pure ends, maximal at 0.5, and — importantly — **steep near the ends**. Going from 90/10 to 100/0 buys you 0.469 bits; going from 50/50 to 60/40 buys only 0.029. Entropy rewards splits that produce *nearly pure* children far more than splits that merely tilt the balance.

### Gini Impurity

**Gini impurity** measures the same thing with cheaper arithmetic:


$$
G(S) = 1 - \sum_i p_i^2
$$


**Reading the formula.** $\sum_i p_i^2$ is the probability that two examples drawn at random (with replacement) from the node have the *same* class. So $G$ is the probability they differ — the chance you would mislabel a random example if you guessed by drawing another random example's label. Zero for a pure node, maximal at a balanced one.

**Worked example: Gini of the same 9-Yes, 5-No node.**

**Step 1: square each proportion.** $(9/14)^2 = 0.642857^2 = 0.413265$ and $(5/14)^2 = 0.357143^2 = 0.127551$.

**Step 2: sum them.** $0.413265 + 0.127551 = 0.540816$.

**Step 3: subtract from 1.** $1 - 0.540816 = 0.459184$, so **G = 0.4592**.

Compare against the same node's entropy of 0.9403. The two are on different scales — for two classes, entropy maxes at 1 and Gini at 0.5 — but they order splits almost identically:

| p | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 1 |
|---|---|---|---|---|---|---|---|
| Entropy | 0.000 | 0.469 | 0.811 | 1.000 | 0.811 | 0.469 | 0.000 |
| Gini | 0.000 | 0.180 | 0.375 | **0.500** | 0.375 | 0.180 | 0.000 |

**Which to use?** In practice it does not matter — published comparisons find they disagree on the chosen split a small percentage of the time and almost never change accuracy meaningfully. Gini avoids computing logarithms, so it is faster, which is why it is scikit-learn's default. Entropy's arch is a little steeper near the pure ends, so it has a marginally stronger preference for splits that isolate a pure subset. Choose Gini unless you have a reason; do not spend hyperparameter budget on it.

### Information Gain

A split is judged by how much impurity it removes. Splitting node $S$ on feature $\mathbf{A}$ produces children $S_v$, one per value $\mathbf{v}$ of $\mathbf{A}$. The **information gain** is the parent's impurity minus the *size-weighted average* of the children's:


$$
IG(S, \mathbf{A}) = H(S) - \sum _v (|S_v|/|S|) \cdot  H(S_v)
$$


The size weighting is essential: a split that isolates one example into a pure leaf and leaves the other thirteen untouched should not score well, and weighting by $|S_v|/|\mathbf{S}|$ ensures that tiny children contribute little. (Substituting $G$ for $H$ gives "Gini gain"; the structure is identical.)

**The whole training algorithm, in five lines:**

```
build(S, features):
    if S is pure, or features is empty, or a stopping rule fires:
        return a leaf predicting the majority class of S
    A* = the feature maximizing IG(S, A)
    return a node splitting on A*, with a child build(S_v, features − {A*}) for each value v
```

This is **ID3**. Its descendants add numeric thresholds (C4.5), binary splits and pruning (CART, which is what scikit-learn implements), but the core is this.

### A Fully Worked First Split

Fourteen days of weather, and whether tennis was played.

| Day | Outlook | Temperature | Humidity | Wind | Play |
|---|---|---|---|---|---|
| 1 | Sunny | Hot | High | Weak | No |
| 2 | Sunny | Hot | High | Strong | No |
| 3 | Overcast | Hot | High | Weak | Yes |
| 4 | Rain | Mild | High | Weak | Yes |
| 5 | Rain | Cool | Normal | Weak | Yes |
| 6 | Rain | Cool | Normal | Strong | No |
| 7 | Overcast | Cool | Normal | Strong | Yes |
| 8 | Sunny | Mild | High | Weak | No |
| 9 | Sunny | Cool | Normal | Weak | Yes |
| 10 | Rain | Mild | Normal | Weak | Yes |
| 11 | Sunny | Mild | Normal | Strong | Yes |
| 12 | Overcast | Mild | High | Strong | Yes |
| 13 | Overcast | Hot | Normal | Weak | Yes |
| 14 | Rain | Mild | High | Strong | No |

**Step 1: the parent's entropy.** 9 Yes, 5 No, computed above: $\mathbf{H}(\mathbf{S}) = 0.9403$.

**Step 2: split on Outlook and count each child.**

- **Overcast** (days 3, 7, 12, 13): 4 Yes, 0 No — $n = 4$
- **Rain** (days 4, 5, 6, 10, 14): 3 Yes, 2 No — $n = 5$
- **Sunny** (days 1, 2, 8, 9, 11): 2 Yes, 3 No — $n = 5$

**Step 3: entropy of each child.**

- Overcast is **pure**: $p(Yes) = 1$, so $\mathbf{H} = -1\cdot \log_2(1) = 0.0000$. Once you know it is overcast, there is nothing left to ask.
- Rain: $p(Yes) = 3/5 = 0.6$, $p(No) = 0.4$. $\mathbf{H} = -(0.6 \log_2 0.6 + 0.4 \log_2 0.4) = -(0.6(-0.736966) + 0.4(-1.321928)) = 0.442180 + 0.528771 = 0.9710$.
- Sunny: 2 Yes, 3 No — the same proportions mirrored, so the same value, $H = 0.9710$.

**Step 4: weight by child size and sum.** The weights are the child sizes over 14: $4/14 = 0.285714$ for Overcast and $5/14 = 0.357143$ for each of Rain and Sunny.


```
(4/14)(0.000000) = 0.000000
(5/14)(0.970951) = 0.346768
(5/14)(0.970951) = 0.346768
                   --------
weighted average =  0.693536
```


So the weighted child entropy is **0.6935 bits**. Note that Overcast contributes nothing at all, because a pure node has zero entropy no matter how many examples it holds.

**Step 5: subtract from the parent.** $IG(\mathbf{S}, Outlook) = 0.940286 - 0.693536 = 0.246750$, i.e. **0.2467 bits**.

**Step 6: repeat for all four features.** The same procedure applied to Temperature, Humidity and Wind gives:

| Feature | children | weighted entropy | **information gain** | Gini gain |
|---|---|---|---|---|
| **Outlook** | 4/0, 3/2, 2/3 | 0.6935 | **0.2467** | 0.1163 |
| Humidity | 3/4 (High), 6/1 (Normal) | 0.7885 | 0.1518 | 0.0918 |
| Wind | 6/2 (Weak), 3/3 (Strong) | 0.8922 | 0.0481 | 0.0306 |
| Temperature | 2/2, 4/2, 3/1 | 0.9111 | 0.0292 | 0.0187 |

**Step 7: pick the winner.** Outlook wins with 0.2467 bits, and it is not close — it gains 63% more than the runner-up. The reason is visible in Step 2: Outlook is the only feature with a **pure child**. Four of the fourteen days are settled completely by one question, and entropy rewards that heavily. Note also that Gini gain ranks the four features in exactly the same order, which is the usual outcome.

**Step 8: recurse into the Sunny child.** Five days (1, 2, 8, 9, 11), 2 Yes and 3 No, so $H = 0.9710$. Outlook is used up. Evaluate the remaining three:

- **Humidity**: High → days 1, 2, 8, all No ($H = 0$); Normal → days 9, 11, both Yes ($H = 0$). Weighted entropy $= 0$. Gain $= 0.9710 - 0 = 0.9710$. **A perfect split.**
- **Temperature**: Hot → 2 No ($H = 0$); Cool → 1 Yes ($H = 0$); Mild → 1 Yes, 1 No ($H = 1$). Weighted $= (2/5)(0) + (1/5)(0) + (2/5)(1) = 0.4$. Gain $= 0.5710$.
- **Wind**: Weak → 1 Yes, 2 No ($H = 0.9183$); Strong → 1 Yes, 1 No ($H = 1$). Weighted $= (3/5)(0.9183) + (2/5)(1) = 0.5510 + 0.4 = 0.9510$. Gain $= 0.0200$.

Humidity wins outright, and both its children are pure, so that branch is finished.

**Step 9: recurse into the Rain child.** Five days (4, 5, 6, 10, 14), 3 Yes and 2 No, $H = 0.9710$. By the same procedure, **Wind** splits it perfectly (Weak → days 4, 5, 10, all Yes; Strong → days 6, 14, both No) for a gain of 0.9710, while Temperature and Humidity each gain only 0.0200.

**Step 10: assemble the tree.**


$$
Outlook = Overcast  -> Yes
Outlook = Sunny     -> Humidity = High   -> No
                       Humidity = Normal -> Yes
Outlook = Rain      -> Wind = Weak   -> Yes
                       Wind = Strong -> No
$$


Five leaves, depth 2, 14/14 training examples correct, and **Temperature never appears** — the greedy search found it irrelevant given the others. Classify a new sunny, cool, high-humidity, weak-wind day: Outlook = Sunny → Humidity = High → **No**.

### Overfitting and How to Control It

The tree above is honest because the dataset is small, clean, and the features genuinely determine the label. Real data is not like that, and an unconstrained tree responds by splitting until every leaf is pure — which, if some of your labels are noise, means **carving out a private leaf for each mislabelled example.**

**Measured example.** 600 points on a circular decision boundary with **10% of labels randomly flipped**, 400 for training and 200 for test:

| max_depth | train acc | test acc | 5-fold CV | leaves |
|---|---|---|---|---|
| 1 | 0.6525 | 0.6700 | 0.6250 | 2 |
| 2 | 0.7350 | 0.7300 | 0.7075 | 4 |
| 3 | 0.8050 | 0.7700 | 0.7550 | 8 |
| **5** | 0.8775 | **0.8300** | **0.8100** | 19 |
| 10 | 0.9550 | 0.8050 | 0.7750 | 60 |
| None | **1.0000** | 0.7450 | 0.7575 | 87 |

Read the last row against the fourth. An unlimited tree reaches **perfect** training accuracy with 87 leaves — and scores 0.745 on held-out data, *worse than a depth-3 tree with 8 leaves*. Depth 5 is the peak at 0.830. Going from depth 5 to unlimited adds 68 leaves, gains 12 points of training accuracy, and **loses 8.5 points of test accuracy**. That is textbook overfitting, and it is the single most important fact about decision trees.

Note also the ceiling: with 10% of labels flipped, no model can exceed about 0.90 test accuracy. The depth-5 tree at 0.830 is close to the achievable limit; the unlimited tree is spending its extra capacity memorizing the flips.

**The knobs that stop it**, all available in scikit-learn:

- **$max_{depth}$** — the bluntest and most effective. Caps how many questions can be chained. Start here.
- **$min_{samples}_leaf$** — refuses to create a leaf with fewer than $m$ examples, which directly prevents one-example-per-leaf memorization. In the same experiment: $min_{samples}_leaf=1$ gave train 1.0000 / test 0.7450 with 87 leaves, while $min_{samples}_leaf=20$ gave train 0.8500 / **test 0.8300** with 14 leaves — the same test score as the tuned depth, from a completely different constraint.
- **$min_{samples}_split$** — refuses to split a node with too few examples. Similar effect, applied one level earlier.
- **$max_{leaf}_nodes$** — a direct budget on model size, grown best-first.
- **$ccp_{alpha}$** — cost-complexity (post-)pruning: grow the full tree, then remove subtrees whose contribution does not justify their size. Principled, and often better than pre-pruning by depth, because a split that looks useless can enable a great one below it — something $max_{depth}$ can never discover.

All of these are chosen by cross-validation ([Evaluating Models](../02-ml-foundations/04-evaluating-models.md)), never by training score, which is monotone in tree size and would always say "deeper".

### Regression Trees

Swap the impurity measure and the same algorithm does regression. Instead of entropy you use **variance** (equivalently, mean squared error within the node), and each leaf predicts the **mean** of its training targets:


$$
Var(S) = (1/|S|) \sum ᵢ (yᵢ - ȳ_S)^2
variance reduction = Var(S) - \sum _v (|S_v|/|S|) Var(S_v)
$$


The logic is identical: a good split makes the children internally consistent, and "consistent" for a numeric target means low variance rather than low class-mixing.

**Worked example.** Six points: $\mathbf{x} = [1, 2, 3, 4, 5, 6]$, $\mathbf{y} = [5, 7, 6, 20, 22, 21]$.

**Step 1: parent variance.** Mean $ȳ = (5 + 7 + 6 + 20 + 22 + 21)/6 = 81/6 = 13.5$. Deviations: $-8.5, -6.5, -7.5, 6.5, 8.5, 7.5$. Squares: `72.25, 42.25, 56.25, 42.25, 72.25, 56.25`, summing to `341.5`. Variance $= 341.5/6 = 56.9167$.

**Step 2: try the split $\mathbf{x} < 3.5$.** Left child $\mathbf{y} = [5, 7, 6]$, mean 6, deviations $-1, 1, 0$, variance $= 2/3 = 0.6667$. Right child $\mathbf{y} = [20, 22, 21]$, mean 21, deviations $-1, 1, 0$, variance $= 0.6667$.

**Step 3: weighted child variance.** $(3/6)(0.6667) + (3/6)(0.6667) = 0.6667$.

**Step 4: reduction.** $56.9167 - 0.6667 = 56.2500$. Enormous — the split explains 98.8% of the variance.

**Step 5: try a competitor, $\mathbf{x} < 2.5$.** Left `[5, 7]`, mean 6, variance 1.0. Right `[6, 20, 22, 21]`, mean 17.25, squared deviations `126.5625, 7.5625, 22.5625, 14.0625` summing to `170.75`, variance $= 42.6875$. Weighted: $(2/6)(1.0) + (4/6)(42.6875) = 0.3333 + 28.4583 = 28.7917$. Reduction $= 28.1250$ — only half as good, because the right child still mixes a 6 with three values near 21.

**Step 6: check every candidate threshold.** Reductions are `14.45` at 1.5, `28.125` at 2.5, **`56.25` at 3.5**, `32.00` at 4.5, `11.25` at 5.5. The best split is where the data actually has a jump, which is the right answer and matches what $DecisionTreeRegressor(max_{depth}=1)$ produces in the code below (predicting 6.0 and 21.0, residual MSE 0.6667).

**One caution about regression trees:** because each leaf outputs a constant, a regression tree produces a **staircase**, not a curve, and it **cannot extrapolate**. Feed it $\mathbf{x} = 100$ and it returns 21.0 — the mean of the rightmost leaf — forever. For any trending series, that is a serious limitation, and it is a standard interview question.

## Where This Is Used in Machine Learning

**As the building block of the models that actually win on tabular data.** This is the main reason to learn trees. Random forests average hundreds of deep trees to cancel their variance; gradient boosting (XGBoost, LightGBM, CatBoost) chains hundreds of shallow trees, each correcting the last. Both are the subject of the [next chapter](05-ensemble-methods.md), and on structured/tabular problems they routinely beat neural networks. Every hyperparameter you tune in XGBoost ($max_{depth}$, $min_{child}_weight$, `gamma`) is a version of a knob from this chapter.

**Where a decision must be explainable.** A single shallow tree can be printed on one page and audited: loan approval rules, clinical triage protocols, and eligibility screens are often deliberately implemented as trees so a human can inspect and defend every decision. This is the one setting where a *single* tree, not an ensemble, is the right choice.

**Feature importance and exploratory analysis.** $feature_{importances}_$ reports how much total impurity each feature removed, weighted by the examples it affected. It is a fast first look at which columns carry signal. Treat it with care: it is biased toward high-cardinality and continuous features, and it splits credit arbitrarily between correlated features. **Permutation importance** ($sklearn.inspection.permutation_{importance}$) is the more trustworthy alternative and should be your default when the answer matters.

**Automatic feature interaction discovery.** A path down a tree is a conjunction: "Outlook = Sunny AND Humidity = High". Linear models require you to construct such interaction terms by hand; trees find them for free. This is a major reason boosted trees dominate on tabular data with many interacting features.

**Handling mixed and messy data.** Trees need no feature scaling, tolerate monotone transformations of features exactly (a threshold on $\log  \mathbf{x}$ is a threshold on $\mathbf{x}$), and some implementations (LightGBM, CatBoost, and sklearn's $HistGradientBoosting*$) handle categorical features and missing values natively by learning which way missing values should go at each split. Compared with the preprocessing pipeline a linear model or KNN needs ([Data, Features and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md)), this is a large practical advantage.

**Where they are the wrong choice:** images, audio, and text, where the raw features are pixels or tokens with strong spatial/sequential structure that axis-aligned splits cannot exploit; and any problem with a smooth or diagonal decision boundary, which a tree can only approximate with a staircase. Also anywhere you need to extrapolate beyond the training range.

## Diagrams

**Diagram 1: the learned tree for the tennis dataset**, with the class counts and entropy at every node.

```mermaid
flowchart TD
    ROOT["ROOT: 14 days<br/>9 Yes / 5 No<br/>H = 0.9403 bits, Gini = 0.4592<br/><br/>best split: OUTLOOK (gain 0.2467)"]
    ROOT -->|"Outlook = Overcast"| OVC["4 days: 4 Yes / 0 No<br/>H = 0.0000 -- PURE<br/>LEAF: predict YES<br/>no further questions needed"]
    ROOT -->|"Outlook = Sunny"| SUN["5 days: 2 Yes / 3 No<br/>H = 0.9710<br/>best remaining split:<br/>HUMIDITY (gain 0.9710)<br/>Temp gains 0.5710, Wind 0.0200"]
    ROOT -->|"Outlook = Rain"| RAIN["5 days: 3 Yes / 2 No<br/>H = 0.9710<br/>best remaining split:<br/>WIND (gain 0.9710)<br/>Temp and Humidity gain 0.0200"]
    SUN -->|"Humidity = High"| SH["days 1, 2, 8<br/>0 Yes / 3 No, H = 0<br/>LEAF: predict NO"]
    SUN -->|"Humidity = Normal"| SN["days 9, 11<br/>2 Yes / 0 No, H = 0<br/>LEAF: predict YES"]
    RAIN -->|"Wind = Weak"| RW["days 4, 5, 10<br/>3 Yes / 0 No, H = 0<br/>LEAF: predict YES"]
    RAIN -->|"Wind = Strong"| RS["days 6, 14<br/>0 Yes / 2 No, H = 0<br/>LEAF: predict NO"]
    OVC --> DONE["FINAL TREE: 5 leaves, depth 2<br/>14/14 training days correct<br/>TEMPERATURE IS NEVER USED --<br/>the greedy search found it redundant<br/>given the other three features"]
    SH --> DONE
    SN --> DONE
    RW --> DONE
    RS --> DONE
```

**Diagram 2: entropy and Gini as functions of class balance**, and why the shape matters for split selection.

```mermaid
flowchart TD
    P["p = fraction of class 1 in a node<br/>Both curves: 0 at the pure ends,<br/>maximum at the 50/50 middle"]
    P --> A["p = 0.00 (or 1.00)<br/>H = 0.000  Gini = 0.000<br/>PURE -- stop splitting"]
    P --> B["p = 0.10 (or 0.90)<br/>H = 0.469  Gini = 0.180"]
    P --> C["p = 0.25 (or 0.75)<br/>H = 0.811  Gini = 0.375"]
    P --> D["p = 0.50<br/>H = 1.000  Gini = 0.500<br/>MAXIMALLY MIXED -- a coin flip"]
    A --> SHAPE["THE SHAPE IS A SYMMETRIC ARCH<br/>and it is STEEP NEAR THE ENDS:<br/>90/10 to 100/0 buys 0.469 bits,<br/>but 50/50 to 60/40 buys only 0.029.<br/>So impurity measures strongly prefer<br/>splits that ISOLATE A PURE SUBSET<br/>over splits that merely tilt the balance."]
    B --> SHAPE
    C --> SHAPE
    D --> SHAPE
    SHAPE --> CMP["ENTROPY vs GINI<br/>Entropy: -sum p log2 p, max 1.0, needs logs<br/>Gini: 1 - sum p^2, max 0.5, arithmetic only<br/>Gini = P(two random draws differ in class)<br/><br/>They rank splits almost identically --<br/>on the tennis data BOTH rank the four<br/>features in the same order. Gini is<br/>sklearn's default because it is faster.<br/>Do not spend tuning budget on this choice."]
    CMP --> USE["A tree uses these ONLY to compare<br/>candidate splits at one node.<br/>The absolute value never matters;<br/>only the drop from parent to children does."]
```

**Diagram 3: how information gain is computed at a single split**, using the actual Outlook numbers.

```mermaid
flowchart TD
    S["PARENT NODE S<br/>14 examples: 9 Yes, 5 No<br/>p(Yes) = 9/14 = 0.6429<br/>p(No) = 5/14 = 0.3571<br/>H(S) = -(0.6429 x -0.6374 + 0.3571 x -1.4854)<br/>H(S) = 0.9403 bits"]
    S -->|"partition on OUTLOOK"| SPLIT["Three children, one per value.<br/>Every one of the 14 examples lands<br/>in exactly one child."]
    SPLIT --> C1["CHILD: Overcast<br/>n = 4, counts 4 Yes / 0 No<br/>H = 0.0000<br/>weight 4/14 = 0.2857"]
    SPLIT --> C2["CHILD: Rain<br/>n = 5, counts 3 Yes / 2 No<br/>H = -(0.6 x -0.7370 + 0.4 x -1.3219)<br/>H = 0.9710<br/>weight 5/14 = 0.3571"]
    SPLIT --> C3["CHILD: Sunny<br/>n = 5, counts 2 Yes / 3 No<br/>H = 0.9710 (mirror image of Rain)<br/>weight 5/14 = 0.3571"]
    C1 --> W["SIZE-WEIGHTED AVERAGE CHILD IMPURITY<br/>0.2857 x 0.0000 = 0.0000<br/>0.3571 x 0.9710 = 0.3468<br/>0.3571 x 0.9710 = 0.3468<br/>TOTAL = 0.6935<br/><br/>The weighting is what stops the tree<br/>from loving a split that peels off one<br/>example into a pure leaf."]
    C2 --> W
    C3 --> W
    W --> G["INFORMATION GAIN<br/>IG = H(parent) - weighted H(children)<br/>IG = 0.9403 - 0.6935 = 0.2467 bits"]
    G --> CMP2["COMPARE AGAINST EVERY OTHER FEATURE<br/>Outlook      0.2467  &lt;-- WINNER<br/>Humidity     0.1518<br/>Wind         0.0481<br/>Temperature  0.0292<br/><br/>Outlook wins because it is the only<br/>feature producing a PURE child."]
    CMP2 --> REC["Split on Outlook, then RECURSE:<br/>run this identical procedure inside<br/>the Rain and Sunny children, using<br/>only the features not yet consumed.<br/>Overcast is pure, so it becomes a leaf."]
```

## From-Scratch Implementation

An ID3 tree in pure Python — entropy, information gain, recursive splitting, and prediction. No NumPy needed, because the dataset is categorical.

```python
import math
from collections import Counter

# --- the 14-day tennis dataset -----------------------------------------
FEATURES = ["Outlook", "Temperature", "Humidity", "Wind"]
DATA = [
    ({"Outlook": "Sunny",    "Temperature": "Hot",  "Humidity": "High",   "Wind": "Weak"},   "No"),
    ({"Outlook": "Sunny",    "Temperature": "Hot",  "Humidity": "High",   "Wind": "Strong"}, "No"),
    ({"Outlook": "Overcast", "Temperature": "Hot",  "Humidity": "High",   "Wind": "Weak"},   "Yes"),
    ({"Outlook": "Rain",     "Temperature": "Mild", "Humidity": "High",   "Wind": "Weak"},   "Yes"),
    ({"Outlook": "Rain",     "Temperature": "Cool", "Humidity": "Normal", "Wind": "Weak"},   "Yes"),
    ({"Outlook": "Rain",     "Temperature": "Cool", "Humidity": "Normal", "Wind": "Strong"}, "No"),
    ({"Outlook": "Overcast", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Strong"}, "Yes"),
    ({"Outlook": "Sunny",    "Temperature": "Mild", "Humidity": "High",   "Wind": "Weak"},   "No"),
    ({"Outlook": "Sunny",    "Temperature": "Cool", "Humidity": "Normal", "Wind": "Weak"},   "Yes"),
    ({"Outlook": "Rain",     "Temperature": "Mild", "Humidity": "Normal", "Wind": "Weak"},   "Yes"),
    ({"Outlook": "Sunny",    "Temperature": "Mild", "Humidity": "Normal", "Wind": "Strong"}, "Yes"),
    ({"Outlook": "Overcast", "Temperature": "Mild", "Humidity": "High",   "Wind": "Strong"}, "Yes"),
    ({"Outlook": "Overcast", "Temperature": "Hot",  "Humidity": "Normal", "Wind": "Weak"},   "Yes"),
    ({"Outlook": "Rain",     "Temperature": "Mild", "Humidity": "High",   "Wind": "Strong"}, "No"),
]


def entropy(rows):
    """H(S) = -sum p log2 p over the class distribution of `rows`."""
    n = len(rows)
    if n == 0:
        return 0.0
    counts = Counter(label for _, label in rows)
    h = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return 0.0 if h <= 0.0 else h          # avoid printing "-0.0" for pure nodes


def gini(rows):
    """Gini impurity = 1 - sum p^2."""
    n = len(rows)
    if n == 0:
        return 0.0
    counts = Counter(label for _, label in rows)
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def split_on(rows, feature):
    """Partition rows into a dict {feature value: list of rows}."""
    parts = {}
    for x, label in rows:
        parts.setdefault(x[feature], []).append((x, label))
    return parts


def information_gain(rows, feature, impurity=entropy):
    """Parent impurity minus the size-weighted average child impurity."""
    n = len(rows)
    weighted = sum(len(part) / n * impurity(part)
                   for part in split_on(rows, feature).values())
    return impurity(rows) - weighted


def build_tree(rows, features, depth=0):
    """ID3: recursively split on whichever feature maximizes information gain."""
    labels = [label for _, label in rows]
    if len(set(labels)) == 1:                 # pure node: stop
        return labels[0]
    if not features:                          # no features left: majority vote
        return Counter(labels).most_common(1)[0][0]

    best = max(features, key=lambda f: information_gain(rows, f))
    if information_gain(rows, best) <= 0:     # no split helps: stop
        return Counter(labels).most_common(1)[0][0]

    remaining = [f for f in features if f != best]
    node = {"feature": best, "children": {}, "majority":
            Counter(labels).most_common(1)[0][0]}
    for value, part in sorted(split_on(rows, best).items()):
        node["children"][value] = build_tree(part, remaining, depth + 1)
    return node


def predict(tree, x):
    while isinstance(tree, dict):
        value = x.get(tree["feature"])
        if value not in tree["children"]:     # unseen value: fall back
            return tree["majority"]
        tree = tree["children"][value]
    return tree


def show(tree, indent=""):
    if not isinstance(tree, dict):
        print(f"{indent}--> {tree}")
        return
    for value, child in tree["children"].items():
        print(f"{indent}[{tree['feature']} = {value}]")
        show(child, indent + "    ")


# --- root statistics ----------------------------------------------------
print(f"root: {dict(Counter(l for _, l in DATA))}  "
      f"entropy = {entropy(DATA):.4f}  gini = {gini(DATA):.4f}\n")

print(f"{'feature':<12} {'weighted H':>10} {'info gain':>10} {'gini gain':>10}")
for f in FEATURES:
    parts = split_on(DATA, f)
    wh = sum(len(p) / len(DATA) * entropy(p) for p in parts.values())
    print(f"{f:<12} {wh:10.4f} {information_gain(DATA, f):10.4f} "
          f"{information_gain(DATA, f, gini):10.4f}")

print("\nsplit detail for Outlook:")
for value, part in sorted(split_on(DATA, "Outlook").items()):
    print(f"  {value:<9} n={len(part)}  {dict(Counter(l for _, l in part))}  "
          f"H={entropy(part):.4f}  gini={gini(part):.4f}")

# --- build and print the tree ------------------------------------------
tree = build_tree(DATA, FEATURES)
print("\nlearned tree:")
show(tree)

correct = sum(predict(tree, x) == label for x, label in DATA)
print(f"\ntraining accuracy: {correct}/{len(DATA)} = {correct / len(DATA):.4f}")

new_day = {"Outlook": "Sunny", "Temperature": "Cool",
           "Humidity": "High", "Wind": "Weak"}
print(f"new day {new_day} -> {predict(tree, new_day)}")
```

Output:


$$
root: {'No': 5, 'Yes': 9}  entropy = 0.9403  gini = 0.4592

feature      weighted H  info gain  gini gain
Outlook          0.6935     0.2467     0.1163
Temperature      0.9111     0.0292     0.0187
Humidity         0.7885     0.1518     0.0918
Wind             0.8922     0.0481     0.0306

split detail\quad \text{for} \quad Outlook:
  Overcast  n=4  {'Yes': 4}  H=0.0000  gini=0.0000
  Rain      n=5  {'Yes': 3, 'No': 2}  H=0.9710  gini=0.4800
  Sunny     n=5  {'No': 3, 'Yes': 2}  H=0.9710  gini=0.4800

learned tree:
[Outlook = Overcast]
    --> Yes
[Outlook = Rain]
    [Wind = Strong]
        --> No
    [Wind = Weak]
        --> Yes
[Outlook = Sunny]
    [Humidity = High]
        --> No
    [Humidity = Normal]
        --> Yes

training accuracy: 14/14 = 1.0000
new day {'Outlook': 'Sunny', 'Temperature': 'Cool', 'Humidity': 'High', 'Wind': 'Weak'} -> No
$$


**Reading the output.** Every number matches the hand derivation: root entropy 0.9403, Gini 0.4592, the four information gains 0.2467 / 0.1518 / 0.0481 / 0.0292 in the same order as Gini's 0.1163 / 0.0918 / 0.0306 / 0.0187, the pure Overcast child at $H = 0$, and the final five-leaf tree with Temperature unused. The new sunny/cool/high-humidity day is classified **No**, exactly as traced by hand.

Three implementation details worth noting.

- **$build_{tree}$ removes the chosen feature from the candidate list** (`remaining = [f for f in features if f != best]`). That is correct for ID3's multi-way categorical splits — once you have branched on every value of Outlook, there is nothing left for Outlook to say inside a branch. It is *not* correct for numeric features, where a threshold split leaves plenty of information behind; CART and scikit-learn therefore allow the same feature to be reused at multiple depths.
- **The `majority` field on each node** handles a feature value never seen during training. Without it, `predict` would raise `KeyError` on the first unusual input in production. Real implementations need a policy here, and "predict the node's majority" is the standard one.
- **The $information_{gain}(rows, best) <= 0$ check** is the only stopping rule besides purity. Adding $max_{depth}$ or $min_{samples}_leaf$ means one more condition at the top of $build_{tree}$ — that is literally all regularization amounts to for a tree.

## Library Implementation

`DecisionTreeClassifier` on the same data, with $export_{text}$ for the tree structure, plus the depth/leaf-size experiments that produced the overfitting table above.

```python
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import cross_val_score

# --- the same 14-day tennis dataset, as a DataFrame ---------------------
df = pd.DataFrame({
    "Outlook":     ["Sunny", "Sunny", "Overcast", "Rain", "Rain", "Rain", "Overcast",
                    "Sunny", "Sunny", "Rain", "Sunny", "Overcast", "Overcast", "Rain"],
    "Temperature": ["Hot", "Hot", "Hot", "Mild", "Cool", "Cool", "Cool",
                    "Mild", "Cool", "Mild", "Mild", "Mild", "Hot", "Mild"],
    "Humidity":    ["High", "High", "High", "High", "Normal", "Normal", "Normal",
                    "High", "Normal", "Normal", "Normal", "High", "Normal", "High"],
    "Wind":        ["Weak", "Strong", "Weak", "Weak", "Weak", "Strong", "Strong",
                    "Weak", "Weak", "Weak", "Strong", "Strong", "Weak", "Strong"],
})
y = np.array(["No", "No", "Yes", "Yes", "Yes", "No", "Yes",
              "No", "Yes", "Yes", "Yes", "Yes", "Yes", "No"])

# sklearn trees need numbers, so encode the categories as integers.
enc = OrdinalEncoder()
X = enc.fit_transform(df)
for name, cats in zip(df.columns, enc.categories_):
    print(f"{name:<12} -> {dict(enumerate(cats))}")

clf = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(X, y)
print("\ntree structure (export_text):")
print(export_text(clf, feature_names=list(df.columns)))

print(f"training accuracy : {clf.score(X, y):.4f}")
print(f"tree depth        : {clf.get_depth()}, leaves: {clf.get_n_leaves()}")
print("feature importances:")
for name, imp in zip(df.columns, clf.feature_importances_):
    print(f"  {name:<12} {imp:.4f}")

# the same new day the from-scratch tree classified
new_day = pd.DataFrame([{"Outlook": "Sunny", "Temperature": "Cool",
                         "Humidity": "High", "Wind": "Weak"}])
print(f"new day -> {clf.predict(enc.transform(new_day))[0]}")

# --- depth control on a noisy, larger problem ---------------------------
rng = np.random.default_rng(0)
n = 600
Xb = rng.normal(0.0, 1.0, size=(n, 2))
yb = (Xb[:, 0] ** 2 + Xb[:, 1] ** 2 > 1.5).astype(int)      # a circular boundary
flip = rng.random(n) < 0.10                                  # 10% label noise
yb = np.where(flip, 1 - yb, yb)
tr, te = np.arange(400), np.arange(400, n)

print("\n max_depth   train acc   test acc   5-fold CV   leaves")
for depth in [1, 2, 3, 5, 10, None]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xb[tr], yb[tr])
    cv = cross_val_score(DecisionTreeClassifier(max_depth=depth, random_state=0),
                         Xb[tr], yb[tr], cv=5).mean()
    label = "None" if depth is None else str(depth)
    print(f"{label:>10}      {t.score(Xb[tr], yb[tr]):.4f}      "
          f"{t.score(Xb[te], yb[te]):.4f}      {cv:.4f}   {t.get_n_leaves():6d}")

print("\nmin_samples_leaf, unlimited depth:")
for msl in [1, 5, 20, 50]:
    t = DecisionTreeClassifier(min_samples_leaf=msl, random_state=0).fit(Xb[tr], yb[tr])
    print(f"  min_samples_leaf={msl:3d}: train {t.score(Xb[tr], yb[tr]):.4f}  "
          f"test {t.score(Xb[te], yb[te]):.4f}  leaves {t.get_n_leaves()}")

# --- a regression tree, on the 6-point example from the chapter ---------
xr = np.array([[1.0], [2], [3], [4], [5], [6]])
yr = np.array([5.0, 7, 6, 20, 22, 21])
reg = DecisionTreeRegressor(max_depth=1).fit(xr, yr)
print("\nregression stump on the 6-point example:")
print(export_text(reg, feature_names=["x"]))
print(f"predictions: {reg.predict(xr)}")
print(f"MSE: {np.mean((reg.predict(xr) - yr) ** 2):.4f}")
```

Output:


$$
Outlook      -> {0: 'Overcast', 1: 'Rain', 2: 'Sunny'}
Temperature  -> {0: 'Cool', 1: 'Hot', 2: 'Mild'}
Humidity     -> {0: 'High', 1: 'Normal'}
Wind         -> {0: 'Strong', 1: 'Weak'}

tree structure (export_{text}):
|--- Outlook <= 0.50
|   |--- class: Yes
|--- Outlook >  0.50
|   |--- Humidity <= 0.50
|   |   |--- Outlook <= 1.50
|   |   |   |--- Wind <= 0.50
|   |   |   |   |--- class: No
|   |   |   |--- Wind >  0.50
|   |   |   |   |--- class: Yes
|   |   |--- Outlook >  1.50
|   |   |   |--- class: No
|   |--- Humidity >  0.50
|   |   |--- Wind <= 0.50
|   |   |   |--- Temperature <= 1.00
|   |   |   |   |--- class: No
|   |   |   |--- Temperature >  1.00
|   |   |   |   |--- class: Yes
|   |   |--- Wind >  0.50
|   |   |   |--- class: Yes

training accuracy : 1.0000
tree depth        : 4, leaves: 7
feature importances:
  Outlook      0.3626
  Temperature  0.1519
  Humidity     0.2112
  Wind         0.2742
new day -> No

 max_{depth}   train acc   test acc   5-fold CV   leaves
         1      0.6525      0.6700      0.6250        2
         2      0.7350      0.7300      0.7075        4
         3      0.8050      0.7700      0.7550        8
         5      0.8775      0.8300      0.8100       19
        10      0.9550      0.8050      0.7750       60
      None      1.0000      0.7450      0.7575       87

min_samples_leaf, unlimited depth:
  min_samples_leaf=  1: train 1.0000  test 0.7450  leaves 87
  min_samples_leaf=  5: train 0.8725  test 0.8150  leaves 45
  min_samples_leaf= 20: train 0.8500  test 0.8300  leaves 14
  min_samples_leaf= 50: train 0.8150  test 0.7850  leaves 7

regression stump on the 6-point example:
|--- \mathbf{x} <= 3.50
|   |--- value: [6.00]
|--- \mathbf{x} >  3.50
|   |--- value: [21.00]

predictions: [ 6.  6.  6. 21. 21. 21.]
MSE: 0.6667
$$


**Reading the output, including one important disagreement.**

**sklearn's tree is not the same tree, and the reason is instructive.** Both get 14/14 and both classify the new day as No, but the from-scratch ID3 tree has 5 leaves at depth 2 while sklearn's has 7 leaves at depth 4, and sklearn's uses Temperature (which ID3 discarded). The cause is that **scikit-learn only makes binary numeric splits.** It has no notion of a categorical feature, so `OrdinalEncoder` turns Outlook into `{Overcast: 0, Rain: 1, Sunny: 2}` and the tree can only ask "$Outlook <= 0.5$?", i.e. "is it Overcast?". To isolate Sunny it must ask a *second* Outlook question further down — which is exactly what $Outlook <= 1.50$ on line 5 is doing. The encoding has also silently asserted that Rain lies "between" Overcast and Sunny, which is meaningless.

This is a real and common bug, not a curiosity. **Ordinal-encoding an unordered categorical feature for a tree imposes a false ordering and inflates the tree.** The correct fixes are one-hot encoding (splits become "is it Sunny, yes/no", at the cost of many columns), or an implementation with native categorical support — $HistGradientBoostingClassifier(categorical_{features}=...)$, LightGBM, or CatBoost. On a 14-row toy problem it costs two leaves; on a 50-category feature it can cost you the model.

**$feature_{importances}_$ is likewise distorted** by that encoding: it credits Temperature with 0.1519 even though a correct multi-way tree does not need Temperature at all. This is the concrete version of the warning above — importances reflect what the fitted tree happened to do, not what the data requires.

**The depth sweep is the headline result.** Test accuracy rises to 0.8300 at depth 5 and then *falls* to 0.7450 at unlimited depth, while training accuracy climbs to a perfect 1.0000 and the leaf count explodes from 19 to 87. The 5-fold CV column tracks the test column closely (peaking at the same depth of 5) — this is what makes CV a usable model-selection tool, and note that it would have found depth 5 *without ever looking at the test set*. The $min_{samples}_leaf$ block reaches the same 0.8300 test accuracy from a different direction, with 14 leaves. Either knob works; tune one, not both, at least to begin with.

Finally, the regression stump confirms the hand-worked variance reduction: it splits at $\mathbf{x} <= 3.50$ (the threshold with reduction 56.25, the largest of the five candidates), predicts the leaf means 6.00 and 21.00, and leaves a residual MSE of 0.6667 — exactly the weighted child variance computed in Step 3.

## Exercises

1. **Hand-compute entropy and information gain for a small split.** You have 10 examples: 6 positive, 4 negative. A candidate binary feature $\mathbf{A}$ splits them into $\mathbf{A} = yes$ with 4 examples (4 positive, 0 negative) and $\mathbf{A} = no$ with 6 examples (2 positive, 4 negative). Compute the parent entropy, both child entropies, the weighted average, and the information gain. Then do the same with Gini.

   **Answer.**

   *Step 1 — parent entropy.* $p⁺ = 0.6$, $p⁻ = 0.4$. $log₂(0.6) = -0.736966$, $log₂(0.4) = -1.321928$. So $\mathbf{H} = -(0.6(-0.736966) + 0.4(-1.321928)) = 0.442180 + 0.528771 = 0.970951$, i.e. **0.9710**.

   *Step 2 — child $\mathbf{A} = yes$.* 4 positive, 0 negative. $p⁺ = 1$, so $\mathbf{H} = -1\cdot log₂(1) = 0$. **Pure.**

   *Step 3 — child $\mathbf{A} = no$.* 2 positive, 4 negative: $p⁺ = 1/3 = 0.333333$, $p⁻ = 2/3 = 0.666667$. $log₂(1/3) = -1.584963$, $log₂(2/3) = -0.584963$. $\mathbf{H} = 0.333333(1.584963) + 0.666667(0.584963) = 0.528321 + 0.389975 = 0.918296$, i.e. **0.9183**.

   *Step 4 — weighted average.* $(4/10)(0) + (6/10)(0.918296) = 0.550978$, i.e. **0.5510**.

   *Step 5 — information gain.* $0.970951 - 0.550978 = 0.419973$, i.e. **0.4200 bits**. A strong split: it removes 43% of the parent's entropy.

   *Step 6 — Gini.* Parent: $1 - (0.6² + 0.4²) = 1 - (0.36 + 0.16) = 0.48$. Child yes: $1 - 1² = 0$. Child no: $1 - ((1/3)² + (2/3)²) = 1 - (0.111111 + 0.444444) = 0.444444$. Weighted: $(0.4)(0) + (0.6)(0.444444) = 0.266667$. Gini gain $= 0.48 - 0.266667 = 0.213333$, i.e. **0.2133**.

   Both agree the split is good. The absolute numbers differ (0.4200 bits versus 0.2133) because the measures are on different scales — which is why you never compare an entropy gain against a Gini gain, only gains computed with the same measure at the same node.

2. **Why does the weighting by $|S_v|/|\mathbf{S}|$ matter?** Construct a split on the same 10-example node (6 positive, 4 negative) that produces a pure child but is nearly worthless, and show what the gain would be if you (wrongly) averaged the children's entropies without weighting.

   **Answer.** Consider a feature $\mathbf{B}$ — say, a customer ID — that isolates a single example: $\mathbf{B} = 7$ contains 1 example (1 positive, 0 negative), and $\mathbf{B} = other$ contains the remaining 9 (5 positive, 4 negative).

   *Correct, weighted computation.* Child 1: pure, $H = 0$. Child 2: $p⁺ = 5/9 = 0.555556$, $p⁻ = 4/9 = 0.444444$; $log₂(0.555556) = -0.847997$, $log₂(0.444444) = -1.169925$, so $\mathbf{H} = 0.471109 + 0.519967 = 0.991076$. Weighted: $(1/10)(0) + (9/10)(0.991076) = 0.891968$. Gain $= 0.970951 - 0.891968 = 0.078983$, i.e. **0.0790 bits** — correctly judged as far worse than feature $\mathbf{A}$'s 0.4200.

   *Unweighted (wrong) computation.* Plain average of the child entropies: $(0 + 0.991076)/2 = 0.495538$. "Gain" $= 0.970951 - 0.495538 = 0.475413$ — which would beat feature $\mathbf{A}$'s 0.4200 and be chosen. The tree would split off one example, then repeat, and end up with a leaf per training row: a lookup table with zero generalization.

   The size weighting is what makes information gain measure "impurity removed from the *dataset*" rather than "impurity removed from the average *child*". It is also why plain information gain is still biased toward **high-cardinality** features — a 50-value feature gets 50 small, accidentally-purish children — which is precisely the bias that C4.5's **gain ratio** (dividing by the entropy of the split itself) was invented to correct, and that $max_{depth}$ / $min_{samples}_leaf$ also mitigate.

3. **A tree cannot draw a diagonal.** Your data is two classes separated exactly by the line $x₂ = x₁$: label 1 when $x₂ > x₁$, label 0 otherwise, with points spread over $[0,1]^2$. (a) Explain why no finite decision tree classifies this perfectly. (b) What does a depth-1 tree achieve? (c) Name two fixes.

   **Answer.**

   *(a)* Every split a tree makes has the form "feature $j$ ≤ threshold", which is an axis-aligned cut. Any region a tree produces is therefore an axis-aligned rectangle, and each rectangle receives a single constant prediction. The true boundary $x₂ = x₁$ is diagonal, so **any rectangle that the diagonal passes through contains points of both classes** and must be wrong about some of them. A tree can approximate the diagonal with a staircase of small rectangles, and the error shrinks as the steps get finer, but it never reaches zero with finitely many splits. The rectangles that survive intact are only those entirely above or entirely below the line.

   *(b)* A depth-1 tree makes one cut, say $x₁ \leq  0.5$, and predicts a constant on each side. Because the two classes are symmetric about the diagonal, each half-square is exactly 50/50 in expectation — for instance, among points with $x₁ \leq  0.5$, the fraction with $x₂ > x₁$ is $1 - \mathbf{E}[x₁ | x₁ \leq  0.5] = 1 - 0.25 = 0.75$, so predicting class 1 there is right 75% of the time; symmetrically the other side is 75% right predicting class 0. So a depth-1 tree scores about **0.75**, and getting from there to 0.95 takes a deep staircase and many training points.

   *(c)* Two fixes. (i) **Feature engineering**: add the feature $x₂ - x₁$, and a single split at $x₂ - x₁ \leq  0$ solves the problem exactly with a depth-1 tree. This is the general lesson — trees are only as good as the axes you give them, so give them the right axes. (ii) **Use a model whose boundary can be oblique**: logistic regression or a linear SVM gets this exactly with two weights, and a neural network learns it easily. Ensembles help too — a random forest's averaged staircase is smoother than any single tree's — but they do not remove the axis-alignment limitation, they only blur it.

4. **Coding exercise: implement a CART-style numeric regression tree** that chooses splits by variance reduction, and verify it reproduces the hand-worked example ($\mathbf{x} = [1..6]$, $\mathbf{y} = [5, 7, 6, 20, 22, 21]$, best split at 3.5 with reduction 56.25). Then fit it at depths 1, 2 and 3 and show the staircase and the failure to extrapolate.

   **Answer.**

   ```python
   import numpy as np

   def variance(y):
       return float(np.mean((y - y.mean()) ** 2)) if len(y) else 0.0

   def best_split(x, y):
       """Scan every midpoint between consecutive distinct x values."""
       order = np.argsort(x)
       xs, ys = x[order], y[order]
       parent = variance(ys)
       best = (None, 0.0)
       for i in range(1, len(xs)):
           if xs[i] == xs[i - 1]:
               continue
           thr = (xs[i] + xs[i - 1]) / 2.0
           left, right = ys[xs < thr], ys[xs >= thr]
           weighted = (len(left) * variance(left) +
                       len(right) * variance(right)) / len(ys)
           reduction = parent - weighted
           if reduction > best[1]:
               best = (thr, reduction)
       return best

   def build(x, y, depth, max_depth, min_samples_leaf=1):
       thr, red = best_split(x, y)
       if depth >= max_depth or thr is None or red <= 1e-12:
           return float(y.mean())
       mask = x < thr
       if mask.sum() < min_samples_leaf or (~mask).sum() < min_samples_leaf:
           return float(y.mean())
       return {"thr": thr,
               "left": build(x[mask], y[mask], depth + 1, max_depth, min_samples_leaf),
               "right": build(x[~mask], y[~mask], depth + 1, max_depth, min_samples_leaf)}

   def predict(node, xq):
       out = []
       for v in xq:
           t = node
           while isinstance(t, dict):
               t = t["left"] if v < t["thr"] else t["right"]
           out.append(t)
       return np.array(out)

   x = np.array([1.0, 2, 3, 4, 5, 6])
   y = np.array([5.0, 7, 6, 20, 22, 21])

   print(f"parent variance = {variance(y):.4f}")
   print("threshold   weighted child var   reduction")
   for thr in [1.5, 2.5, 3.5, 4.5, 5.5]:
       left, right = y[x < thr], y[x >= thr]
       w = (len(left) * variance(left) + len(right) * variance(right)) / len(y)
       print(f"   {thr:4.1f}          {w:9.4f}         {variance(y) - w:8.4f}")
   print(f"best_split picks: threshold {best_split(x, y)[0]}, reduction {best_split(x, y)[1]}")

   for d in [1, 2, 3]:
       tree = build(x, y, 0, d)
       p = predict(tree, x)
       print(f"\nmax_depth={d}: predictions {np.round(p, 3)}  "
             f"MSE {np.mean((p - y) ** 2):.4f}")

   tree = build(x, y, 0, 3)
   print(f"\nextrapolation: x = 10 -> {predict(tree, np.array([10.0]))[0]:.2f}, "
         f"x = 1000 -> {predict(tree, np.array([1000.0]))[0]:.2f}")
   ```

   Output:

   
$$
parent variance = 56.9167
   threshold   weighted child var   reduction
       1.5            42.4667          14.4500
       2.5            28.7917          28.1250
       3.5             0.6667          56.2500
       4.5            24.9167          32.0000
       5.5            45.6667          11.2500
   best_{split} picks: threshold 3.5, reduction 56.25

   max_{depth}=1: predictions [ 6.  6.  6. 21. 21. 21.]  MSE 0.6667

   max_{depth}=2: predictions [ 5.   6.5  6.5 20.  21.5 21.5]  MSE 0.1667

   max_{depth}=3: predictions [ 5.  7.  6. 20. 22. 21.]  MSE 0.0000

   extrapolation: \mathbf{x} = 10 -> 21.00, \mathbf{x} = 1000 -> 21.00
$$


   What to read from it. The threshold scan reproduces the five hand-computed reductions exactly — 14.45, 28.125, **56.25**, 32.00, 11.25 — and $best_{split}$ picks 3.5, matching $DecisionTreeRegressor(max_{depth}=1)$ in the library section (predictions 6.0 / 21.0, MSE 0.6667).

   The depth sweep shows the two defining behaviours of regression trees. **Deeper means a finer staircase and lower training error** — MSE 0.6667 at depth 1, 0.1667 at depth 2, and exactly 0.0000 at depth 3, where every point sits in its own leaf and the "model" has become a lookup table. (At depth 2 the left branch splits at 1.5, isolating the 5 and averaging 7 and 6 to 6.5; the right branch splits at 4.5, isolating the 20 and averaging 22 and 21 to 21.5.) On six noiseless points that is harmless; on real noisy data it is the memorization failure measured in the library section, which is why $max_{depth}$ and $min_{samples}_leaf$ exist. And **the tree cannot extrapolate**: at $\mathbf{x} = 10$ and at $\mathbf{x} = 1000$ it returns 21.00, the mean of the rightmost leaf, because there is no leaf beyond it and constants do not have slopes. A linear model would have returned a rising value. Never use a tree-based model on a trending time series without differencing or detrending first.

## Key Takeaways

- **A decision tree is nested if/else, and geometrically a piecewise-constant function on axis-aligned rectangles.** That one description explains why trees need no feature scaling, capture interactions for free, handle mixed data types — and cannot represent a diagonal boundary except as a staircase.
- **Entropy is $\mathbf{H} = -\sum  pᵢ log₂ pᵢ$** (max 1 bit for two classes, 0 when pure). For a 9-Yes/5-No node: $p = 0.6429, 0.3571$ gives $H = 0.9403$.
- **Gini impurity is $\mathbf{G} = 1 - \sum  pᵢ²$** (max 0.5 for two classes) — the probability that two random draws from the node have different classes. The same node gives $G = 0.4592$. Gini needs no logarithms, is sklearn's default, and ranks splits almost identically to entropy. Do not agonize over the choice.
- **Both curves are steep near the pure ends**, so impurity-based split selection strongly prefers splits that isolate a pure subset over splits that merely tilt the class balance.
- **Information gain is parent impurity minus the *size-weighted* average child impurity.** On the tennis data, Outlook gains $0.9403 - 0.6935 = 0.2467$ bits and wins, because it is the only feature producing a pure child (Overcast → 4 Yes). Humidity gains 0.1518, Wind 0.0481, Temperature 0.0292.
- **The size weighting is load-bearing.** Without it, a feature that peels one example into a pure leaf would score 0.4754 instead of its correct 0.0790, and the tree would degenerate into a lookup table. Information gain is still biased toward high-cardinality features, which is why gain ratio (C4.5) and leaf-size limits exist.
- **The algorithm is: pick the highest-gain feature, split, recurse, stop when pure or out of features.** That is ID3, and it produces the tennis tree of five leaves at depth 2 that classifies 14/14 correctly without ever using Temperature.
- **An unconstrained tree overfits by design.** Measured on noisy data: depth 5 gave test 0.8300 with 19 leaves; unlimited depth gave train **1.0000**, test **0.7450**, and 87 leaves. Deeper training accuracy is guaranteed and meaningless.
- **Control it with $max_{depth}$, $min_{samples}_leaf$, $min_{samples}_split$, $max_{leaf}_nodes$, or $ccp_{alpha}$**, chosen by cross-validation. $min_{samples}_leaf=20$ reached the same 0.8300 test accuracy with 14 leaves, from a different direction than depth limiting.
- **Regression trees swap entropy for variance and predict leaf means.** On $\mathbf{y} = [5,7,6,20,22,21]$ the parent variance is 56.9167 and splitting at $\mathbf{x} < 3.5$ leaves weighted child variance 0.6667 — a reduction of 56.25, the best of five candidate thresholds. **Regression trees cannot extrapolate**: past the training range they return the edge leaf's constant forever.
- **Do not ordinal-encode unordered categoricals for a tree.** sklearn's binary-split-only trees then need extra depth to isolate one category (7 leaves at depth 4 instead of 5 at depth 2 on the tennis data) and produce distorted feature importances. Use one-hot encoding, or an implementation with native categorical support.
- **Trees matter mainly as ensemble components.** A single tree is unstable and mediocre; bagged and boosted trees are the strongest general-purpose models for tabular data, and they are the subject of the next chapter.

## Further Reading

- **Gareth James et al., *An Introduction to Statistical Learning*, Chapter 8.1** — trees introduced gently with the same worked style, plus a clear treatment of cost-complexity pruning and why it beats naive depth limits. Free online.
- **Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, Chapter 9.2** — CART in full: binary splits, surrogate splits for missing data, the pruning algorithm and its $\alpha $ path, and a careful discussion of the instability that motivates ensembles. Free online.
- **J. Ross Quinlan, *C4.5: Programs for Machine Learning* (1993)** — the source for ID3's successor. Worth knowing for gain ratio (the correction for information gain's high-cardinality bias), numeric threshold splits, and rule post-pruning. The original ID3 paper ("Induction of Decision Trees", *Machine Learning* 1:81–106, 1986) is short and readable.
- **The scikit-learn User Guide, section 1.10 ("Decision Trees")** — the practical reference: every hyperparameter, the complexity analysis, $plot_{tree}$ and $export_{text}$ for visualization, and the explicit caveat that sklearn does not support categorical variables in `DecisionTreeClassifier`.
- **The scikit-learn documentation on permutation importance (`sklearn.inspection`)** — why $feature_{importances}_$ is misleading for correlated and high-cardinality features, with the worked example that makes it undeniable. Read this before quoting a tree's importances to anyone.
- **Leo Breiman et al., *Classification and Regression Trees* (1984)** — the book that named CART and introduced Gini impurity for this purpose. Dense, but it is the primary source, and Breiman's later work on bagging and random forests (the next chapter) grows directly out of the instability he documents here.
