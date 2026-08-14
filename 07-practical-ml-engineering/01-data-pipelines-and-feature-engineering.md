# Data Pipelines and Feature Engineering

## Intuition

[Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md) covered the mechanics every model needs: encode categories, impute missing values, scale numbers, and — the rule that governs all three — fit every statistic on the training set only. That chapter's running example was eight employees sitting in a single in-memory pandas DataFrame, transformed once, in a notebook, by one person, running the cell in order.

Production is a different animal. The eight employees become millions of rows arriving continuously from a database, a stream of clickstream events, or a nightly batch export. The one person becomes a team, where the code that computes a feature at training time and the code that computes it at prediction time are often written by different people, running on different infrastructure, weeks apart. The single notebook cell becomes a pipeline: a sequence of named, reusable, testable steps that must produce *the same feature values* whether they run once over a year of history or once per incoming request in fifty milliseconds.

Two new problems appear at this scale that a notebook mostly hides.

**Training/serving skew.** If the notebook computes "average purchase amount over the last 30 days" with a pandas `rolling()` call, and the production service computes the "same" feature with a hand-written SQL query against a live database, small differences in rounding, time-zone handling, or window boundaries will make the two computations disagree. The model was trained on one distribution of that feature and is scored on a subtly different one — a silent bug that degrades accuracy without throwing any error. The fix is architectural: define each feature's computation exactly once, in one place, and reuse it for both training and serving. This is the problem **feature stores** exist to solve, and it is why `ColumnTransformer` objects and pipeline classes are saved as artifacts rather than reimplemented at serving time.

**Leakage gets easier to introduce, not harder, as pipelines grow.** The previous chapter's leakage bug — fitting a scaler on the full dataset before splitting — is one line. In a larger pipeline with dozens of engineered features, cached intermediate tables, and multiple joins, leakage hides in join keys that accidentally pull in future information, in engineered aggregates computed over a window that includes the label's own outcome, or in innocuous-looking helper columns nobody remembers are downstream of the target. This chapter extends the leakage vocabulary from one clean example to the general pattern, so it is recognizable wherever it appears.

This chapter also goes past Part 2's basic feature set — one-hot, impute, scale — into the feature-engineering techniques that turn raw columns into features a model can actually exploit: binning continuous values into buckets, building polynomial and interaction terms so a linear model can express curvature and combined effects, and target encoding, the leakage-prone-if-done-wrong technique for turning a high-cardinality category into a single informative number.

## The Math

### The Working Dataset

The same eight employees as the preprocessing chapter, so numbers already computed there ($experience$ has $\mu =5, \sigma =2$; `salary` has $\mu =60, \sigma =10$) can be reused directly.

| id | experience (yrs) | salary (\$k) | bonus (\$k) | city | promoted |
|----|-----------------|-------------|------------|---------|----------|
| 1  | 2  | 46 | 5   | Austin  | 0 |
| 2  | 4  | 50 | 8   | Boston  | 0 |
| 3  | 4  | 50 | —   | Austin  | 1 |
| 4  | 4  | 58 | 10  | Chicago | 0 |
| 5  | 5  | 62 | —   | Boston  | 1 |
| 6  | 5  | 70 | 15  | Austin  | 1 |
| 7  | 7  | 70 | 20  | Chicago | 1 |
| 8  | 9  | 74 | 26  | Boston  | 1 |

For a temporal split later in this section, rows 1-6 (ids 1-6) are treated as the **training rows** and rows 7-8 as the **test rows** — the same six/two split used throughout this chapter's leakage examples.

### Binning (Discretization)

**Binning** replaces a continuous number with the discrete bucket it falls into. It throws away exact magnitude in exchange for two things a raw number cannot give a linear model on its own: **immunity to outliers** (a bucket boundary does not care whether the largest value in a bucket is 45 or 4,500) and the ability to express a **non-monotonic relationship** — a linear model can only ever say "more experience is better" or "more experience is worse," never "experience helps up to a point and then plateaus," unless the feature is first cut into buckets that each get their own independent weight.

**Worked example: binning $experience$ into three buckets.**

**Step 1: Choose bucket boundaries.** Use cut points `4.5` and `6.5` (placed between the observed integer years so that no training value sits exactly on a boundary), giving three buckets: `[0, 4.5)` = `junior`, `[4.5, 6.5)` = `mid`, `[6.5, ∞)` = `senior`. Boundaries should come from domain knowledge or from the training data's quantiles — never from a rule that looks at the test set.

**Step 2: Assign every training value to its bucket.**

| experience | bucket |
|---|---|
| 2 | junior |
| 4 | junior |
| 4 | junior |
| 4 | junior |
| 5 | mid |
| 5 | mid |

**Step 3: One-hot encode the bucket labels** exactly as any nominal category from the previous chapter: $junior \rightarrow  [1,0,0]$, $mid \rightarrow  [0,1,0]$, $senior \rightarrow  [0,0,1]$.

**Step 4: Apply the same boundaries — learned from training data — to the test rows.** Test experience values are 7 and 9, both $> 6$, so both land in `senior`. This is the same fit/transform discipline as scaling: the cut points `4` and `6` are parameters learned from the training set, frozen, and reapplied.

**What is lost and gained.** Two employees with 4 years and one with 4.9 years are now indistinguishable from the model's point of view inside `junior`/`mid` — that is the cost. The gain is that a decision boundary at exactly "5 years" no longer has to be expressed as a single global linear slope; each bucket gets an independent weight, so the model can learn that `mid` is *much* better than `junior` while `senior` is only slightly better than `mid`, a pattern a single linear coefficient on raw $experience$ cannot represent.

### Polynomial and Interaction Features

A linear model computes $\mathbf{w}\cdot \mathbf{x}$, a straight (hyper)plane. It can never fit a curve or model one feature's effect changing depending on another's value — unless the missing curvature and cross-effects are engineered into the input as new columns before the model ever sees the data. This is exactly the point at which linear regression became **polynomial regression** in [Linear Regression](../03-classical-ml/01-linear-regression.md): the model stays linear in its *parameters*, but the *inputs* now include powers and products of the original features.

**Two kinds of new column:**

- A **polynomial term** raises one feature to a power: $\mathbf{x}^2$, $\mathbf{x}^3$, ....
- An **interaction term** multiplies two different features together: $x₁\cdot x₂$. It lets the model express "the effect of `x₁` depends on the value of `x₂`" — something no sum of individual linear terms can do, because $w₁x₁ + w₂x₂$ treats the two features' contributions as strictly additive and independent of each other.

**Worked example.** Take two toy features $x₁ = [1, 2, 3]$, $x₂ = [2, 1, 4]$ (small enough to check every entry by hand).

**Step 1: Square each feature.** $x₁² = [1, 4, 9]$, $x₂² = [4, 1, 16]$.

**Step 2: Compute the interaction term.** $x₁\cdot x₂ = [1\cdot 2, 2\cdot 1, 3\cdot 4] = [2, 2, 12]$.

**Step 3: Assemble the degree-2 polynomial feature matrix.** For each row, the expanded feature vector is $[x₁, x₂, x₁^2, x₁x₂, x₂^2]$:

| row | x₁ | x₂ | x₁² | x₁x₂ | x₂² |
|---|---|---|---|---|---|
| 1 | 1 | 2 | 1 | 2 | 4 |
| 2 | 2 | 1 | 4 | 2 | 1 |
| 3 | 3 | 4 | 9 | 12 | 16 |

**Step 4: Verify against $sklearn.preprocessing.PolynomialFeatures(degree=2)$,** which by construction enumerates exactly these five terms for two input features (see Library Implementation for the executed check) — it reproduces this table exactly.

**The cost.** With $d$ original features, a degree-2 expansion adds $d(d+1)/2$ new columns (all pairwise products including squares); degree 3 grows cubically. With $d = 100$ raw features, degree-2 expansion already produces roughly 5,000 columns, most of them uninformative and some of them collinear with each other — a direct route to overfitting unless paired with regularization (ridge/lasso, [Regularization](../02-ml-foundations/03-bias-variance-overfitting.md#regularization)) or feature selection. In practice, interaction terms are usually added selectively, for pairs of features a domain expert suspects interact, rather than exhaustively.

### Target Encoding

One-hot encoding a nominal category is safe but expensive when the category has many values ([Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md) already flagged 50,000-value user IDs as unworkable). **Target encoding** replaces each category with a single number: the average label value for that category, computed from the training data.

**Step 1: Definition.** For a categorical column with categories $c₁, ..., c_K$ and a binary (or numeric) label $\mathbf{y}$, target encoding maps category $c_k$ to $mean(\mathbf{y} | category = c_k)$, computed over training rows only.

**Worked example, plain (unsmoothed) target encoding.** Using the six training rows (ids 1-6):

| city | rows in train | promoted values | mean |
|---|---|---|---|
| Austin  | 1, 3, 6 | 0, 1, 1 | 2/3 ≈ 0.6667 |
| Boston  | 2, 5    | 0, 1    | 1/2 = 0.5 |
| Chicago | 4       | 0       | 0/1 = 0.0 |

**Step 1: Compute the training-set global mean for reference.** $(0+0+1+0+1+1)/6 = 3/6 = 0.5$.

**Step 2: Verify Austin's mean by hand.** Rows 1, 3, 6 have $promoted = 0, 1, 1$. Sum $= 2$, count $= 3$, mean $= 2/3 \approx  0.6667$. ✓ matches the table.

**Step 3: Apply the frozen training means to the test rows.** Test row 7 is Chicago, test row 8 is Boston. Encoded values: row 7 → `0.0`, row 8 → `0.5`.

**Step 4: Diagnose the problem with the plain version.** Chicago has exactly one training example, and that one example happened to have $promoted = 0$. The encoding therefore asserts "being in Chicago means a 0% promotion rate" from a single data point — pure noise dressed up as a number. This is the central risk of target encoding: **it leaks label information into a feature by construction**, and the leak is most severe for the rarest categories, which is precisely where there is the least data to justify the number.

**Smoothing fixes the sparse-category problem.**

**Step 1: The smoothed formula.** Blend each category's own mean with the global mean, weighted by how much data supports the category:


$$
encoded(c) = (n_c \cdot  mean(\mathbf{y} | c) + m \cdot  global_{mean}) / (n_c + m)
$$


where $n_c$ is the number of training rows in category $c$, and $m$ is a smoothing strength (a hyperparameter — larger $m$ pulls harder toward the global mean).

**Step 2: Apply it with $m = 2$.** Global mean $= 0.5$ (Step 1 above). For each city, $n_c$ and the raw mean are already known from the table.

- Austin: $n_c = 3$, mean $= 2/3$. $(3 \cdot  2/3 + 2 \cdot  0.5) / (3 + 2) = (2 + 1)/5 = 3/5 = 0.6$.
- Boston: $n_c = 2$, mean $= 0.5$. $(2 \cdot  0.5 + 2 \cdot  0.5)/(2+2) = (1+1)/4 = 0.5$.
- Chicago: $n_c = 1$, mean $= 0$. $(1 \cdot  0 + 2 \cdot  0.5)/(1+2) = (0+1)/3 = 1/3 \approx  0.3333$.

**Step 3: Read the result.** Boston, which has decent support, is unchanged at `0.5`. Chicago, which has only one observation, is pulled from the noisy `0.0` up to `0.3333` — most of the way toward the global mean of `0.5`, reflecting that one data point should not be trusted much. This is exactly what `sklearn.preprocessing.TargetEncoder` with $smooth=2.0$ computes (verified in Library Implementation, where it returns `[0.6, 0.5, 0.3333]` for Austin, Boston, Chicago).

**Step 4: A second, independent leak: encoding a row using its own label.** Even with smoothing, if a training row's own label is included when computing its category's mean, the row is "cheating" by seeing a summary of itself. The standard production fix is **out-of-fold (cross-fitted) target encoding**: split the training data into folds, and for each fold, compute the category means using only the *other* folds, exactly the way out-of-fold predictions work in stacking ([Ensemble Methods](../03-classical-ml/05-ensemble-methods.md)). `sklearn`'s `TargetEncoder` does this automatically via its `cv` parameter, which is why its printed training-set transform in Library Implementation does not exactly equal the plain smoothed map applied uniformly.

### Data Leakage: The General Pattern, and a Worked Leaky Pipeline

[Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md) defined leakage as "information available at training time that will not be available at prediction time" and worked one instance: fitting a scaler before splitting. Here is the same bug traced through in full numeric detail, because it is the single most common serious defect in fielded ML pipelines.

**The leaky pipeline.**

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)          # <- fit on ALL 8 rows, before splitting
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25)
model.fit(X_train, y_train)
```

**Step 1: What $fit_{transform}$ computes here.** Called on the full $experience$ column of all 8 rows, `[2,4,4,4,5,5,7,9]`, it learns $\mu  = 5, \sigma  = 2$ (computed in the preprocessing chapter) — statistics that mix in the two rows that will become the test set.

**Step 2: What the correct pipeline computes instead.** Split first, using only training rows (ids 1-6, `[2,4,4,4,5,5]`) to fit: $\mu  = (2+4+4+4+5+5)/6 = 24/6 = 4$, and variance $= ((2-4)²+(4-4)²\cdot 3+(5-4)²\cdot 2)/6 = (4+0+0+0+1+1)/6 = 6/6 = 1$, so $\sigma  = 1$.

**Step 3: Compare the resulting z-scores for the same two test rows** (experience `7` and `9`, ids 7 and 8):

| method | μ used | σ used | z(7) | z(9) |
|---|---|---|---|---|
| leaky (fit on all 8) | 5 | 2 | (7−5)/2 = **1.0** | (9−5)/2 = **2.0** |
| correct (fit on train 1-6) | 4 | 1 | (7−4)/1 = **3.0** | (9−4)/1 = **5.0** |

**Step 4: Read what the leak did.** The leaky version has quietly folded the two test values into the mean and spread it uses to describe "normal," which compresses how extreme those same two test points look ($\mathbf{z}=1,2$ vs. the correct $\mathbf{z}=3,5$) — the model implicitly gets a preview of where the test distribution sits relative to training, information it would never have in production, where a single incoming row has no future test set to be secretly averaged with. The effect on $experience$ here is a difference of degree; for a fitted quantity that is far more sensitive to a handful of extra values — a min-max scaler's range, or a target encoder's category mean on a rare category — the identical mistake can flip a decision boundary or wildly over- or under-state a category's effect.

**Step 5: The fix, as a rule.** Every fitted quantity — mean, standard deviation, min, max, imputation value, category list, target-encoding mean, PCA components (Part 3), vocabulary (Part 6) — must be learned from $X_{train}$ alone, after splitting, then applied unchanged to validation, test, and every future production row. `Pipeline` (Library Implementation) exists to make this the default rather than a rule to remember.

### Batch vs. Streaming Feature Pipelines

Once a feature computation is defined, it has to run somewhere on a schedule, and there are two dominant architectures.

**Batch pipelines** recompute features periodically — hourly, nightly, weekly — over a full table or a large window of history, typically with a tool like a SQL warehouse job or a scheduled Spark/Airflow job. A feature like "average order size over the customer's lifetime" is naturally batch: it changes slowly, and recomputing it exactly at request time would mean scanning a customer's entire order history on every prediction, which is both wasteful and slow.

**Streaming pipelines** update a feature continuously as new events arrive, typically via a message queue (Kafka) and a stream processor (Flink, Spark Streaming) that maintains running aggregates. A feature like "number of failed login attempts in the last 5 minutes" for a fraud model is naturally streaming: by the time a nightly batch job would notice the burst, the fraud has already happened. The feature's value must be current to the second.

**The tradeoff is freshness against complexity and cost.** Batch pipelines are simpler to build, test, and debug — a batch job is a deterministic function of a table snapshot, easy to rerun and reason about. Streaming pipelines are harder to get right (state must be maintained correctly across failures and restarts, and "what does this aggregate mean at this exact millisecond" is a genuinely subtle question) but are the only option when the feature's predictive value decays within minutes.

**Most production systems mix both.** Slow-moving features (customer tenure, historical purchase averages) are computed in batch and refreshed daily; fast-moving features (session click count, last-5-minutes transaction velocity) are computed in a streaming layer; both are joined together at serving time into one feature vector for the model. Keeping the batch and streaming definitions of any overlapping feature consistent — the same aggregation window, the same handling of missing events — is exactly the training/serving-skew problem from the Intuition section, now split across two different pieces of infrastructure instead of two teams.

## Where This Is Used in Machine Learning

**Feature engineering is what separates a mediocre model from a strong one far more often than the choice of algorithm does.** On tabular data, a well-chosen set of binned, interacted, and target-encoded features handed to a plain gradient-boosted tree ([Ensemble Methods](../03-classical-ml/05-ensemble-methods.md)) routinely beats a more sophisticated model fed raw columns — this is the single most repeated lesson from Kaggle-style tabular competitions.

**Target encoding and its high-cardinality cousins are the standard treatment for categorical features in recommendation, ad ranking, and fraud systems**, where user ID, merchant ID, and ZIP code are exactly the 50,000+ value columns [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md) flagged as unsuited to one-hot encoding; the smoothed/cross-fitted target-encoding machinery here is the classical-ML sibling of the learned embeddings used for the same purpose in deep recommenders and in Part 6's token embeddings.

**Data leakage is a top-tier interview probe and a top-tier cause of the gap between an offline metric and a production A/B test result** — a model that looks 10 points better offline than any production system has ever done is evidence of a leak, not of a breakthrough, and this chapter's leaky-pipeline pattern (fit before split, or encode using a row's own label) is the most common concrete mechanism behind that gap.

**Batch/streaming pipeline architecture is the backbone of production feature stores** (Feast, Tecton, and equivalent in-house systems at large companies), which exist specifically to let a data scientist define a feature once and have it served consistently in both a training pipeline and a low-latency online store — the direct engineering answer to the training/serving-skew problem that opened this chapter, and a concept Part 8's system-design chapters assume as known vocabulary.

## Diagrams

**Leaky vs. correct pipeline: where the split happens relative to fitting.**

```mermaid
flowchart TD
    subgraph LEAKY["LEAKY: fit before split"]
        direction TB
        L1["Full dataset (8 rows)"] --> L2["fit_transform on ALL 8 rows<br/>mu=5, sigma=2"]
        L2 --> L3["THEN split 6/2"]
        L3 --> L4["Train (leaked mu, sigma)"]
        L3 --> L5["Test (leaked mu, sigma)<br/>z(7)=1.0, z(9)=2.0"]
    end

    subgraph CORRECT["CORRECT: split before fit"]
        direction TB
        C1["Full dataset (8 rows)"] --> C2["Split FIRST, 6/2"]
        C2 --> C3["Train rows (ids 1-6)"]
        C2 --> C4["Test rows (ids 7-8)"]
        C3 --> C5["fit on TRAIN ONLY<br/>mu=4, sigma=1"]
        C5 --> C6["transform train<br/>with mu=4, sigma=1"]
        C5 -.->|"reuse frozen mu, sigma"| C7["transform test<br/>z(7)=3.0, z(9)=5.0"]
        C4 --> C7
    end

    style L2 fill:#f8cecc
    style L5 fill:#f8cecc
    style C5 fill:#d5e8d4
    style C7 fill:#dae8fc
```

**Feature-engineering transformations applied to one raw column.**

```mermaid
flowchart LR
    RAW["raw: experience = 5<br/>(one numeric column)"]
    RAW --> SC["Scaled<br/>z = (5-5)/2 = 0.0"]
    RAW --> BIN["Binned<br/>5 falls in (4,6] -> 'mid'<br/>-> one-hot [0,1,0]"]
    RAW --> POLY["Polynomial<br/>experience^2 = 25"]
    RAW --> INTER["Interaction<br/>experience * salary_z"]
    CITY["raw: city = 'Chicago'<br/>(one categorical column)"]
    CITY --> OH["One-hot<br/>[0,0,1]"]
    CITY --> TE["Target-encoded<br/>smoothed mean = 0.3333"]

    style RAW fill:#dae8fc
    style CITY fill:#dae8fc
    style TE fill:#fff2cc
```

**Batch vs. streaming feature pipelines converging at serving time.**

```mermaid
flowchart TD
    subgraph BATCH["BATCH (slow-moving features)"]
        DB[("Data warehouse<br/>full history")]
        JOB["Nightly/hourly job<br/>e.g. Airflow + SQL/Spark"]
        DB --> JOB --> BSTORE["Batch feature table<br/>e.g. lifetime avg order size"]
    end

    subgraph STREAM["STREAMING (fast-moving features)"]
        EVENTS["Event stream<br/>e.g. Kafka"]
        FLINK["Stream processor<br/>e.g. Flink"]
        EVENTS --> FLINK --> SSTORE["Online aggregate store<br/>e.g. failed logins, last 5 min"]
    end

    BSTORE --> JOIN["Feature vector assembled<br/>at request time"]
    SSTORE --> JOIN
    JOIN --> MODEL["Model serves a prediction"]

    style JOB fill:#d5e8d4
    style FLINK fill:#dae8fc
    style JOIN fill:#fff2cc
```

## From-Scratch Implementation

Target encoding (plain and smoothed) and a leakage-safe fit/transform split, in pure Python/NumPy — deliberately structured so a caller cannot accidentally fit on test data, since `transform` never recomputes anything.

```python
import numpy as np

# ----------------------------------------------------------------------
# The working dataset: rows 1-6 are TRAIN, rows 7-8 are TEST
# ----------------------------------------------------------------------
train_city = ["Austin", "Boston", "Austin", "Chicago", "Boston", "Austin"]
train_y    = np.array([0, 0, 1, 0, 1, 1], dtype=float)
test_city  = ["Chicago", "Boston"]

train_experience = np.array([2, 4, 4, 4, 5, 5], dtype=float)
test_experience  = np.array([7, 9], dtype=float)


# ----------------------------------------------------------------------
# 1. Target encoding, with optional smoothing. fit() only ever looks at
#    training rows; transform() only ever applies frozen numbers.
# ----------------------------------------------------------------------
def fit_target_encoder(categories, y, smoothing=0.0):
    global_mean = y.mean()
    cats = sorted(set(categories))
    table = {}
    for c in cats:
        mask = [cc == c for cc in categories]
        y_c = y[np.array(mask)]
        n_c, mean_c = len(y_c), y_c.mean()
        table[c] = float((n_c * mean_c + smoothing * global_mean) / (n_c + smoothing))
    return {"table": table, "global_mean": float(global_mean)}


def apply_target_encoder(params, categories):
    table = params["table"]
    return np.array([table.get(c, params["global_mean"]) for c in categories])


# ----------------------------------------------------------------------
# 2. Binning: fixed, training-derived boundaries.
# ----------------------------------------------------------------------
def fit_binner(boundaries, labels):
    return {"boundaries": boundaries, "labels": labels}


def apply_binner(params, values):
    idx = np.digitize(values, params["boundaries"]) - 1
    idx = np.clip(idx, 0, len(params["labels"]) - 1)
    return [params["labels"][i] for i in idx]


# ----------------------------------------------------------------------
# 3. A leakage-safe fit/transform harness: shows the leaky number too,
#    for comparison, but never lets the "correct" path see test rows.
# ----------------------------------------------------------------------
def demo_leakage(train_x, test_x):
    all_x = np.concatenate([train_x, test_x])

    mu_leak, sigma_leak = all_x.mean(), all_x.std()          # fit on ALL rows
    mu_ok, sigma_ok = train_x.mean(), train_x.std()          # fit on TRAIN only

    z_leak_test = (test_x - mu_leak) / sigma_leak
    z_ok_test = (test_x - mu_ok) / sigma_ok
    return {
        "leaky": {"mu": mu_leak, "sigma": sigma_leak, "z_test": z_leak_test},
        "correct": {"mu": mu_ok, "sigma": sigma_ok, "z_test": z_ok_test},
    }


# ======================================================================
# Run it all
# ======================================================================
plain = fit_target_encoder(train_city, train_y, smoothing=0.0)
print("plain target means:", plain["table"])
print("plain test encoding:", apply_target_encoder(plain, test_city))

smoothed = fit_target_encoder(train_city, train_y, smoothing=2.0)
print("\nsmoothed (m=2) target means:", {k: round(v, 4) for k, v in smoothed["table"].items()})
print("smoothed test encoding:", apply_target_encoder(smoothed, test_city))

binner = fit_binner([0, 4.5, 6.5, 100], ["junior", "mid", "senior"])
print("\ntrain buckets:", apply_binner(binner, train_experience))
print("test buckets: ", apply_binner(binner, test_experience))

leak = demo_leakage(train_experience, test_experience)
print("\nleaky   mu=%.1f sigma=%.1f -> z(test)=%s" %
      (leak["leaky"]["mu"], leak["leaky"]["sigma"], leak["leaky"]["z_test"]))
print("correct mu=%.1f sigma=%.1f -> z(test)=%s" %
      (leak["correct"]["mu"], leak["correct"]["sigma"], leak["correct"]["z_test"]))
```

Output:


$$
plain target means: {'Austin': 0.6666666666666666, 'Boston': 0.5, 'Chicago': 0.0}
plain test encoding: [0.  0.5]

smoothed (m=2) target means: {'Austin': 0.6, 'Boston': 0.5, 'Chicago': 0.3333}
smoothed test encoding: [0.33333333 0.5       ]

train buckets: ['junior', 'junior', 'junior', 'junior', 'mid', 'mid']
test buckets:  ['senior', 'senior']

leaky   mu=5.0 sigma=2.0 -> \mathbf{z}(test)=[1. 2.]
correct mu=4.0 sigma=1.0 -> \mathbf{z}(test)=[3. 5.]
$$


Every number matches the hand computation: the plain target means `0.6667, 0.5, 0.0`, the smoothed means `0.6, 0.5, 0.3333`, and the leaky-vs-correct z-scores `[1, 2]` vs. `[3, 5]`.

## Library Implementation

`sklearn.pipeline.Pipeline` and `sklearn.compose.ColumnTransformer` composing scaling, binning, polynomial features, and target encoding — plus a direct check of `PolynomialFeatures` and `TargetEncoder` against the hand-worked numbers above.

```python
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, KBinsDiscretizer, PolynomialFeatures, TargetEncoder
)
from sklearn.model_selection import KFold

# --- 1. PolynomialFeatures vs. the hand-worked table -----------------------
x1 = np.array([1.0, 2.0, 3.0])
x2 = np.array([2.0, 1.0, 4.0])
X = np.column_stack([x1, x2])

pf = PolynomialFeatures(degree=2, include_bias=False)
Xp = pf.fit_transform(X)
print("poly feature names:", list(pf.get_feature_names_out(["x1", "x2"])))
print(Xp)

# --- 2. TargetEncoder vs. the hand-worked smoothed means -------------------
df_train = pd.DataFrame({
    "city": ["Austin", "Boston", "Austin", "Chicago", "Boston", "Austin"],
})
y_train = np.array([0, 0, 1, 0, 1, 1])
df_test = pd.DataFrame({"city": ["Chicago", "Boston"]})

# cv is passed as an explicit, non-shuffling KFold so the cross-fitted
# training transform below is reproducible run to run (the constructor's
# plain integer cv shuffles internally with no fixable seed in this
# sklearn version).
te = TargetEncoder(target_type="binary", smooth=2.0, cv=KFold(n_splits=2, shuffle=False))
Xtr = te.fit_transform(df_train[["city"]], y_train)
print("\nencodings_ (Austin, Boston, Chicago order per categories_):", te.encodings_[0])
print("categories_:", te.categories_)
print("train transform (cross-fitted, out-of-fold):", Xtr.ravel())
print("test transform (uses frozen encodings_):", te.transform(df_test[["city"]]).ravel())

# --- 3. KBinsDiscretizer: an AUTOMATIC discretization strategy -------------
# (contrast with the hand-chosen domain boundaries used earlier in The Math)
train_experience = np.array([[2], [4], [4], [4], [5], [5]], dtype=float)
test_experience = np.array([[7], [9]], dtype=float)

kb = KBinsDiscretizer(n_bins=3, encode="onehot-dense", strategy="uniform")
kb.fit(train_experience)
print("\nbin edges:", kb.bin_edges_)
print("train one-hot bins:\n", kb.transform(train_experience))
print("test one-hot bins:\n", kb.transform(test_experience))

# --- 4. The whole thing as one ColumnTransformer + Pipeline ----------------
full_df = pd.DataFrame({
    "experience": [2, 4, 4, 4, 5, 5, 7, 9],
    "salary":     [46, 50, 50, 58, 62, 70, 70, 74],
    "city":       ["Austin", "Boston", "Austin", "Chicago",
                   "Boston", "Austin", "Chicago", "Boston"],
    "promoted":   [0, 0, 1, 0, 1, 1, 1, 1],
})
X_all, y_all = full_df.drop(columns="promoted"), full_df["promoted"]
X_train, X_test = X_all.iloc[:6], X_all.iloc[6:]
y_train2, y_test2 = y_all.iloc[:6], y_all.iloc[6:]

preprocess = ColumnTransformer([
    ("scale", StandardScaler(), ["experience", "salary"]),
    ("target_enc", TargetEncoder(target_type="binary", smooth=2.0,
                                  cv=KFold(n_splits=2, shuffle=False)), ["city"]),
])
preprocess.fit(X_train, y_train2)          # fit uses TRAIN rows and TRAIN labels only
X_train_p = preprocess.transform(X_train)
X_test_p = preprocess.transform(X_test)    # frozen transform, no refit, no test labels used
print("\ntrain_p:\n", X_train_p)
print("test_p:\n", X_test_p)
```

Output:


$$
poly feature names: ['x1', 'x2', 'x1^2', 'x1 x2', 'x2^2']
[[ 1.  2.  1.  2.  4.]
 [ 2.  1.  4.  2.  1.]
 [ 3.  4.  9. 12. 16.]]

encodings_ (Austin, Boston, Chicago order per categories_): [0.6        0.5        0.33333333]
categories_: [array(['Austin', 'Boston', 'Chicago'], dtype=object)]
train transform (cross-fitted, out-of-fold): [0.77777778 0.77777778 0.77777778 0.33333333 0.22222222 0.41666667]
test transform (uses frozen encodings_): [0.33333333 0.5       ]

bin edges: [array([2., 3., 4., 5.])]
train one-hot bins:
 [[1. 0. 0.]
 [0. 0. 1.]
 [0. 0. 1.]
 [0. 0. 1.]
 [0. 0. 1.]
 [0. 0. 1.]]
test one-hot bins:
 [[0. 0. 1.]
 [0. 0. 1.]]

train_p:
 [[-2.         -1.21267813  0.6       ]
 [ 0.         -0.72760688  0.5       ]
 [ 0.         -0.72760688  0.6       ]
 [ 0.          0.24253563  0.33333333]
 [ 1.          0.72760688  0.5       ]
 [ 1.          1.69774938  0.6       ]]
test_p:
 [[3.         1.69774938 0.33333333]
 [5.         2.18282063 0.5       ]]
$$


`PolynomialFeatures` reproduces the hand-worked degree-2 table exactly. $TargetEncoder.encodings_$ reproduces the hand-computed smoothed means `[0.6, 0.5, 0.3333]`. The training-set transform is *not* a uniform lookup of those numbers (row 1, an Austin row, gets `0.7778`, not $encodings_[Austin]=0.6$) — that gap is cross-fitting in action: with $cv=KFold(n_{splits}=2, shuffle=False)$, rows 0-2 are encoded using only rows 3-5's statistics and vice versa, so no row is ever encoded using a mean computed from its own label. (Working it by hand: rows 3-5 are Chicago/y=0, Boston/y=1, Austin/y=1, with fold mean $2/3$; Austin's smoothed encoding from that fold alone is $(1\cdot 1 + 2\cdot (2/3))/(1+2) = 0.7778$, exactly the value rows 0 and 2 — both Austin — receive.) `KBinsDiscretizer`'s *automatic* equal-width edges `[2, 3, 4, 5]` are a genuinely different discretization from the hand-chosen domain boundaries `[0, 4.5, 6.5, 100]` used earlier: splitting the training range `[2, 5]` into three equal-width bins puts the single value `2` alone in the first bin and every other training value (`4,4,4,5,5`) together in the last bin, leaving the middle bin empty for this particular data — a reminder that an automatic strategy (uniform, quantile, or k-means binning) encodes a different assumption than a boundary chosen from domain knowledge, and the two will generally disagree. The unseen test values `7, 9` fall past the last edge and are clipped into the final bin, same as the from-scratch `np.clip` behavior. The final `ColumnTransformer`'s scaled $experience$ column reproduces the by-hand $\mu =4, \sigma =1$ leakage-fix numbers from The Math ($\mathbf{z}(7)=3.0, \mathbf{z}(9)=5.0$) exactly; the `salary` column uses $\mu =56, \sigma \approx 8.246$ computed the same way from the six training rows, and the `city` column reproduces the smoothed target encodings.

## Exercises

1. **Find the leak.** A colleague submits this pipeline for review:

   ```python
   df["city_encoded"] = df.groupby("city")["converted"].transform("mean")
   X_train, X_test, y_train, y_test = train_test_split(
       df[["age", "city_encoded"]], df["converted"], test_size=0.2)
   model.fit(X_train, y_train)
   ```

   What is wrong, and rewrite it correctly.

   **Answer.** Two independent leaks. First, `groupby(...).transform("mean")` computes each city's average `converted` rate over the *entire* dataframe, before the split — the classic "fit before split" bug from The Math, now applied to target encoding instead of scaling, and worse here because target encoding's leak is a direct function of the label itself (`converted`), not just a distributional statistic. Second, even if the split happened first, computing $city_{encoded}$ from the training set's own `converted` column and using it to predict that same `converted` column lets each row see a summary of its own label; without out-of-fold computation, a category encoded from only a few rows can precisely reveal or nearly reveal its own label, which the model will exploit and which will not generalize. **Fix:**
   ```python
   X_train, X_test, y_train, y_test = train_test_split(
       df[["age", "city"]], df["converted"], test_size=0.2)
   encoder = TargetEncoder(smooth=2.0, cv=5).fit(X_train[["city"]], y_train)
   X_train_enc = encoder.transform(X_train[["city"]])   # cross-fitted internally
   X_test_enc = encoder.transform(X_test[["city"]])     # frozen encodings_, no test labels used
   ```
   Split first; fit the encoder on training rows and training labels only; use cross-fitting ($cv=5$) so no training row's encoded value depends on its own label; apply the frozen $encodings_$ to the test rows without ever touching $y_{test}$.

2. **Binning by hand.** Given $values = [12, 15, 19, 22, 28, 33, 41, 47]$ and boundaries `[10, 20, 30, 50]` with labels `["low", "mid", "high"]`: (a) assign each value to a bucket; (b) one-hot encode the buckets; (c) a new value of `55` arrives at prediction time — what happens, and what would `KBinsDiscretizer`-style behavior do about it versus a naive bucket lookup that only knows three labels?

   **Answer.**
   **(a)** $12,15,19 \rightarrow  low$ (in `[10,20)`); $22,28 \rightarrow  mid$ (in `[20,30)`); $33,41,47 \rightarrow  high$ (in `[30,50)`).
   **(b)** $low=[1,0,0]$, $mid=[0,1,0]$, $high=[0,0,1]$, applied row by row: `[1,0,0],[1,0,0],[1,0,0],[0,1,0],[0,1,0],[0,0,1],[0,0,1],[0,0,1]`.
   **(c)** `55` is above the last boundary (`50`), so it belongs to no defined bucket. A naive lookup that assumes exactly one of the three known labels must apply will either crash or silently mis-bucket it as `high`, understating how extreme it is. The robust choice (what `sklearn`'s discretizer does, and what the from-scratch `np.clip` line in this chapter's code does deliberately) is to clip it into the last bucket while treating that as a known limitation — or, better, to choose boundaries with an explicit open-ended top bucket (`[10, 20, 30, ∞)`) so no future value can fall outside the defined range at all.

3. **Smoothing arithmetic.** A category has 4 training rows with label values `[1, 1, 0, 1]`, and the global training mean (over all categories) is `0.4`. Compute the target-encoded value for this category with smoothing strengths $m = 0$, $m = 4$, and $m = 20$, and explain the trend.

   **Answer.**
   **Step 1: Category mean.** $(1+1+0+1)/4 = 3/4 = 0.75$. $n_c = 4$.
   **Step 2: $m=0$.** $(4\cdot 0.75 + 0\cdot 0.4)/(4+0) = 3/4 = 0.75$ — identical to the raw mean; no smoothing is the $m=0$ special case.
   **Step 3: $m=4$.** $(4\cdot 0.75 + 4\cdot 0.4)/(4+4) = (3+1.6)/8 = 4.6/8 = 0.575$ — pulled halfway toward the global mean, since $m$ equals $n_c$ exactly.
   **Step 4: $m=20$.** $(4\cdot 0.75 + 20\cdot 0.4)/(4+20) = (3+8)/24 = 11/24 \approx  0.4583$ — pulled close to the global mean `0.4`, because $m$ now dominates $n_c$.
   **Trend.** As $m$ grows relative to $n_c$, the encoded value moves monotonically from the raw (possibly noisy) category mean toward the trustworthy global mean; $m$ functions as "how many global-mean-worth pseudo-observations to add," so a category needs roughly $m$ real observations before its own data outweighs the prior.

4. **Interaction terms by hand.** Given $x₁ = [0, 1, 2, 3]$ and $x₂ = [3, 2, 1, 0]$: (a) compute $x₁^2$, $x₂^2$, and $x₁\cdot x₂$ for every row; (b) is there a row where the interaction term is more informative than either squared term alone — explain what "more informative" would mean here; (c) name one real feature pair (outside this toy example) where you would expect the interaction term, not just the two features individually, to matter for a label.

   **Answer.**
   **(a)**

   | row | x₁ | x₂ | x₁² | x₂² | x₁·x₂ |
   |---|---|---|---|---|---|
   | 1 | 0 | 3 | 0 | 9 | 0 |
   | 2 | 1 | 2 | 1 | 4 | 2 |
   | 3 | 2 | 1 | 4 | 1 | 2 |
   | 4 | 3 | 0 | 9 | 0 | 0 |

   **(b)** Rows 2 and 3 both have interaction term `2`, despite having different $x₁^2$/$x₂^2$ values (`1,4` vs. `4,1`) — the interaction term is symmetric in a way the squared terms are not, so it captures "both features are simultaneously moderate" as the same signal regardless of which one is larger. If the true label depends on the *product* of two effects (e.g., it is high exactly when both `x₁` and `x₂` are non-zero, and zero whenever either is zero — true at rows 1 and 4 here, where the product is 0), only the interaction term encodes that; no linear combination of $x₁^2$ and $x₂^2$ alone can reproduce "zero whenever either input is zero" while being positive at rows 2 and 3.
   **(c)** `price` and $advertising_{spend}$ for predicting `sales`: high spend probably only converts to sales when price is also competitive, and a high price with zero advertising sells nothing regardless of price — the effect of each depends on the other, which is exactly what an interaction term $price \cdot  advertising_{spend}$ is built to capture and what two separate linear terms cannot.

5. **Coding exercise.** Using this chapter's $fit_{target}_encoder$/$apply_{target}_encoder$ functions (or your own reimplementation), write a function $leaky_{vs}_safe_{target}_encoding(categories, \mathbf{y}, test_{categories})$ that computes and prints two versions of target encoding for the test categories: (i) a "leaky" version that fits on $categories + test_{categories}$ combined with $\mathbf{y}$ padded by the *global training mean* for the unknown test labels (simulating a common real mistake: including future rows in a groupby before their true labels are known, or accidentally including validation rows in a training-time aggregate), and (ii) the correct version that fits only on `categories` and $\mathbf{y}$. Run it on $categories = ["\mathbf{A}","\mathbf{A}","\mathbf{B}","\mathbf{B}","\mathbf{B}"]$, $\mathbf{y} = [1,0,1,1,0]$, $test_{categories} = ["\mathbf{A}","\mathbf{B}"]$, and explain the printed difference.

   **Answer.**

   ```python
   import numpy as np

   def fit_target_encoder(categories, y, smoothing=0.0):
       global_mean = y.mean()
       table = {}
       for c in sorted(set(categories)):
           mask = np.array([cc == c for cc in categories])
           y_c = y[mask]
           n_c, mean_c = len(y_c), y_c.mean()
           table[c] = float((n_c * mean_c + smoothing * global_mean) / (n_c + smoothing))
       return {"table": table, "global_mean": float(global_mean)}

   def apply_target_encoder(params, categories):
       t = params["table"]
       return np.array([t.get(c, params["global_mean"]) for c in categories])

   def leaky_vs_safe_target_encoding(categories, y, test_categories):
       y = np.asarray(y, dtype=float)

       # (i) LEAKY: pretend we ran the groupby over train+test rows together,
       # using the *global training mean* as a stand-in for "test labels we
       # peeked at" -- this is the shape of the bug, not its most damaging form.
       combined_categories = list(categories) + list(test_categories)
       combined_y = np.concatenate([y, np.full(len(test_categories), y.mean())])
       leaky = fit_target_encoder(combined_categories, combined_y)
       leaky_result = apply_target_encoder(leaky, test_categories)

       # (ii) SAFE: fit on training rows only.
       safe = fit_target_encoder(categories, y)
       safe_result = apply_target_encoder(safe, test_categories)

       print("leaky table:", leaky["table"])
       print("safe table: ", safe["table"])
       print("leaky test encoding:", leaky_result)
       print("safe  test encoding:", safe_result)
       return leaky_result, safe_result

   leaky_vs_safe_target_encoding(["A","A","B","B","B"], [1,0,1,1,0], ["A","B"])
   ```

   Output:

   
$$
leaky table: {'\mathbf{A}': 0.5333333333333333, '\mathbf{B}': 0.65}
   safe table:  {'\mathbf{A}': 0.5, '\mathbf{B}': 0.6666666666666666}
   leaky test encoding: [0.53333333 0.65      ]
   safe  test encoding: [0.5        0.66666667]
$$


   **Explanation.** $\mathbf{y}.mean() = 0.6$ over the five real training rows. For category $\mathbf{A}$, the safe table uses only the two real training rows ($\mathbf{y}=1,0$), giving mean `0.5`. The leaky table adds one extra pseudo-row for the test-set $\mathbf{A}$ with a padded value of `0.6` (the global training mean), so $\mathbf{A}$'s encoded mean becomes $(1+0+0.6)/3 = 0.5333$, measurably different from the safe `0.5` even though no real label was disclosed — merely *counting* a future row in the aggregate shifted the number. The same happens to $\mathbf{B}$: three real rows ($\mathbf{y}=1,1,0$, mean `0.6667`) plus one padded test row (`0.6`) gives $(1+1+0+0.6)/4 = 0.65$, versus the safe `0.6667`. The general lesson: *any* aggregate — a groupby mean, a count, a max — computed over a table that mixes rows destined for different splits is leaking, whether or not the mixed-in rows carry real or padded labels; even a "neutral" padding value moves the statistic and changes what the model sees at training time.

## Key Takeaways

- Production feature pipelines must produce identical values whether run in training or in serving; **training/serving skew** — subtly different code computing the "same" feature in each place — is a silent accuracy bug, which is why fitted transformers are saved and reused rather than reimplemented.
- **Binning** trades exact magnitude for outlier immunity and the ability to express non-monotonic effects, by giving each bucket its own independent weight; bucket boundaries must be learned from training data and frozen.
- **Polynomial and interaction features** let a linear model express curvature ($\mathbf{x}^2$) and combined effects ($x₁\cdot x₂$) that a sum of independent linear terms cannot; degree-2 expansion adds $d(d+1)/2$ columns and needs regularization to avoid overfitting.
- **Target encoding** replaces a category with $mean(\mathbf{y} | category)$ computed on training data; it is powerful for high-cardinality categoricals but leaks label information by construction, especially for rare categories. **Smoothing** ($(n_c\cdot mean_c + m\cdot global_{mean})/(n_c+m)$) and **cross-fitting/out-of-fold encoding** are the two standard fixes, worked numerically above: smoothing pulled Chicago's raw `0.0` to `0.3333` toward the global mean of `0.5` at $m=2$.
- **The general leakage pattern:** any statistic — a mean, a min/max, a category table, a target encoding — that is fit using rows or labels outside the current training set leaks information from the future or from the label into the features. The fix is always the same: split first, fit on train only, apply frozen numbers everywhere else.
- **Batch pipelines** recompute features periodically over history and suit slow-moving signals; **streaming pipelines** update continuously from an event stream and suit fast-decaying signals (fraud velocity, session activity). Most production systems combine both, joined at serving time — the job of a feature store.
- An unexpectedly excellent offline metric, or a feature that seems implausibly predictive, is the standard early symptom of a leak, not evidence of a good pipeline.

## Further Reading

- **Shachar Kaufman et al., "Leakage in Data Mining: Formulation, Detection, and Avoidance" (KDD 2011)** — the paper that named and taxonomized the problem, with case studies of leaked competition datasets; directly extends the leakage examples in this chapter and the previous one.
- **The scikit-learn User Guide, section on `TargetEncoder`** — documents the exact cross-fitting and smoothing scheme verified against by hand in this chapter, including the `cv` and `smooth` parameters.
- **Max Kuhn and Kjell Johnson, *Feature Engineering and Selection*** (free online) — the standard reference for binning, interaction terms, and encoding strategy tradeoffs at book length.
- **Feast documentation ("What is a Feature Store")** — a concrete, open-source illustration of the batch/streaming/serving architecture sketched in this chapter's third diagram, and the production answer to training/serving skew.
- **Chip Huyen, *Designing Machine Learning Systems*, Chapter 5 ("Feature Engineering")** — an industry-practitioner treatment of the same techniques with an emphasis on production pipeline design, feature stores, and common failure modes.
