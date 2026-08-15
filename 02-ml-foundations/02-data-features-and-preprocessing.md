# Data, Features, and Preprocessing

## Intuition

Every model in this book eats the same thing: a matrix of numbers. Rows are examples, columns are features. $\mathbf{X}$ has shape $n \times  d$ — *n* examples, *d* features — exactly the matrix from [Linear Algebra](../01-math-foundations/01-linear-algebra.md), and $\mathbf{y}$ is the vector of labels.

The world does not arrive in that shape. It arrives as a CSV with a `city` column containing the string `"Boston"`, a `bonus` column that is blank for two people, a `salary` column measured in tens of thousands, and an $experience$ column measured in single digits. Turning that into a clean numeric matrix — and doing it in a way that does not silently cheat — is **preprocessing**, and it is where practitioners spend most of their time.

Three problems have to be solved, and each has a standard answer.

**Categories are not numbers.** If you encode Austin = 0, Boston = 1, Chicago = 2, you have told the model that Boston is between Austin and Chicago, and that Chicago is twice Boston. Neither statement is true, and a linear model will believe both. The fix is **one-hot encoding**: give each category its own column.

**Blanks are not zeros.** A missing salary is not a salary of zero. Filling it with 0 tells the model something false and extreme; dropping the row throws away every other feature that row contained. The standard answers are **imputation** — fill with the mean, the median, or the most common value — plus a flag column recording that the value was missing, because *the fact of missingness is often itself predictive*.

**Scale is not meaning.** Salary ranges over tens of thousands; years of experience ranges over single digits. Any model that measures distance (k-NN, k-means, SVMs) or takes gradient steps (linear/logistic regression, every neural network) will be dominated by salary purely because its numbers are bigger. The Chapter 1 exercise where a nearest-mean classifier weighted centimeters against kilograms was this bug in miniature. The fix is **feature scaling**: put every column on a comparable scale before the model sees it.

Then there is a fourth problem, which is not about representation at all but about honesty. Once your matrix is clean you must **split it into three parts before you do anything else**:

- **Training set** — the model fits its parameters on this.
- **Validation set** — you compare candidate models and tune settings on this.
- **Test set** — you touch this exactly once, at the very end, to get an honest number.

The reason for three rather than two is subtle and worth getting right immediately. If you tune fifty different models against the same held-out set, you have used that set fifty times to make choices, and its score is no longer an honest estimate of performance on new data — you have overfit to it by selection. The test set is quarantined so that one honest number survives. Chapter 3 explains why the number would otherwise be optimistic; this chapter is about performing the split correctly.

## The Math

### The Working Dataset

Eight employees. Two numerical features, one categorical feature, one feature with missing values, and a binary label.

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

Vocabulary, precisely:

- A **feature** is one input column — one measured property of an example. Also called an attribute, a predictor, or (in statistics) an independent variable. Here: experience, salary, bonus, city.
- A **label** is the output column you are trying to predict. Also called the target, the response, or the dependent variable. Here: promoted.
- A **feature vector** `xᵢ` is one row's features stacked into a vector. Row 1 is $x_1 = [2, 46, 5, Austin]$ before encoding.
- **Numerical features** are quantities where arithmetic is meaningful. **Continuous** ones can take any value in a range (salary); **discrete** ones are counts (number of children).
- **Categorical features** take one of a fixed set of values. **Nominal** ones have no order (city, browser, country). **Ordinal** ones do have an order but no meaningful spacing (small/medium/large, or a 1-5 star rating) — the gap between "small" and "medium" is not guaranteed to equal the gap between "medium" and "large."

The nominal/ordinal distinction decides the encoding. Nominal → one-hot. Ordinal → integer encoding is defensible, because the order you are imposing is real.

### Missing Data and Imputation

Two values of `bonus` are missing. The options, in the order you should consider them:

1. **Understand why it is missing first.** If bonus is blank because the employee joined mid-year and is ineligible, "missing" means "zero" and you should fill it with 0. If it is blank because of a database glitch, it means "unknown." These require opposite treatments, and no statistical technique can tell them apart — only a conversation with whoever owns the data can.
2. **Drop the rows.** Simple and unbiased *if* the values are missing completely at random. Costly: dropping 2 of 8 rows discards 25% of your data, including all their other perfectly good features. Untenable when many columns have a few missing values each, since the rows with *any* missing value can easily be most of the dataset.
3. **Drop the column.** Reasonable if most of the column is missing.
4. **Impute a constant.** Fill numerical columns with the **mean** or the **median**, categorical columns with the **mode** (most frequent category). The median is safer when the column is skewed or has outliers, for the same reason the median resisted the outlier in Chapter 1's exercise.
5. **Add a missingness indicator.** Create a new binary column $\text{bonus\_was\_missing}$, then impute. This is nearly free and often valuable, because *whether* a value is recorded is frequently informative — patients who skipped a lab test differ systematically from those who took it.
6. **Model-based imputation.** Predict the missing column from the others (k-NN imputation, iterative imputation). More accurate, more expensive, and easier to get wrong.

**Worked example: mean and median imputation.**

**Step 1: Collect the observed values.** `bonus` observed = `5, 8, 10, 15, 20, 26` — six values, two missing.

**Step 2: Mean.** $(5 + 8 + 10 + 15 + 20 + 26)/6 = 84/6 = 14$. So mean imputation fills rows 3 and 5 with **14**.

**Step 3: Median.** Sort: `5, 8, 10, 15, 20, 26`. With an even count, the median is the average of the two middle values: $(10 + 15)/2 = 12.5$. So median imputation fills with **12.5**.

**Step 4: Note what imputation costs you.** Filling with the mean adds values that deviate from the mean by exactly zero, which shrinks the measured variance. There is an exact formula for how much.

**Derivation: mean imputation shrinks the variance by the factor (observed count / total count).**

**Step 1:** Let $k$ be the number of observed values with mean $\mu $ and population variance $\sigma^2 = \frac{1}{k} \sum_{\text{observed}} (x_i - \mu)^2$. Let `n` be the total number of rows, so $n - k$ are missing.

**Step 2:** Fill every missing value with $\mu $. The new sum is $(sum of observed) + (n - k)\mu  = k\mu  + (n - k)\mu  = n\mu $, so the new mean is $n\mu /n = \mu $. **The mean is unchanged** — that is the appeal of mean imputation.

**Step 3:** Compute the new sum of squared deviations. Observed rows contribute the same $\sum (x_i - \mu)^2 = k\sigma^2$ as before. Each imputed row contributes $(\mu - \mu)^2 = 0$. Total: $k\sigma^2 + 0 = k\sigma^2$.

**Step 4:** The new variance divides that by `n` instead of $k$: $\sigma^2_{new} = \frac{k\sigma^2}{n} = \frac{k}{n}\cdot \sigma^2$.

**Step 5: Verify numerically.** Observed bonuses have mean 14, and deviations $-9, -6, -4, 1, 6, 12$, whose squares are `81, 36, 16, 1, 36, 144`, summing to `314`. So $\sigma^2 = \frac{314}{6} \approx 52.333$ and $\sigma \approx 7.234$. After imputing two 14s: $\sigma^2_{new} = \frac{314}{8} = 39.25$, and $\sigma_{new} \approx 6.265$. The predicted ratio is $k/n = 6/8 = 0.75$, and indeed $39.25/52.333 = 0.75$ ✓. The standard deviation shrank by $\sqrt{0.75} \approx 0.866$, about 13%.

The practical reading: mean imputation makes your data look less variable and your feature look more informative than it is, and the distortion grows with the missing fraction. That is the argument for the missingness-indicator column, which lets a model recover the information imputation destroyed.

### Feature Scaling: Standardization

**Standardization** (also called **z-score normalization**) rescales a column to mean 0 and standard deviation 1:


$$
\mathbf{z} = (\mathbf{x} - \mu ) / \sigma
$$


where $\mu $ is the column mean and $\sigma $ its standard deviation, both from [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md).

**Derivation: why this produces mean 0 and standard deviation 1.**

**Step 1:** Take the mean of the transformed column. Expectation is linear (Part 1), so $\mathbf{E}[\mathbf{Z}] = \mathbf{E}[(\mathbf{X} - \mu )/\sigma ] = (\mathbf{E}[\mathbf{X}] - \mu )/\sigma $.

**Step 2:** By definition $\mathbf{E}[\mathbf{X}] = \mu $, so the numerator is $\mu  - \mu  = 0$, giving $\mathbf{E}[\mathbf{Z}] = 0/\sigma  = 0$. Subtracting the mean **centers** the column.

**Step 3:** Now the variance. Variance ignores additive shifts and scales by the square of a multiplicative constant: $Var(aX + b) = a^2 Var(\mathbf{X})$. Here $a = 1/\sigma $ and $b = -\mu /\sigma $.

**Step 4:** So $Var(\mathbf{Z}) = \left(\frac{1}{\sigma}\right)^2 Var(\mathbf{X}) = \frac{Var(\mathbf{X})}{\sigma^2} = \frac{\sigma^2}{\sigma^2} = 1$, and the standard deviation is $\sqrt{1} = 1$. Dividing by the standard deviation **rescales** the column.

**Step 5:** Note what standardization does *not* do. It does not change the shape of the distribution — a skewed column stays skewed, a bimodal column stays bimodal, and outliers stay outliers (a point 6σ away is still at $\mathbf{z} = 6$). It only moves and stretches the axis. If you need to change the shape, that is a different tool: a log transform, a power transform, or quantile binning.

**Worked example on the $experience$ column.**

**Step 1: List the values.** `2, 4, 4, 4, 5, 5, 7, 9`, so $n = 8$.

**Step 2: Mean.** $(2 + 4 + 4 + 4 + 5 + 5 + 7 + 9)/8 = 40/8 = 5$.

**Step 3: Deviations from the mean.** $2-5 = -3$, $4-5 = -1$ (three times), $5-5 = 0$ (twice), $7-5 = 2$, $9-5 = 4$. Sanity check: they must sum to zero. $-3 - 1 - 1 - 1 + 0 + 0 + 2 + 4 = 0$ ✓.

**Step 4: Squared deviations.** `9, 1, 1, 1, 0, 0, 4, 16`. Sum $= 32$.

**Step 5: Variance and standard deviation.** Population variance $\sigma ² = 32/8 = 4$, so $\sigma = \sqrt{4} = 2$.

**Step 6: Apply $\mathbf{z} = (\mathbf{x} - 5)/2$ to every value.**

| x | x − 5 | z = (x−5)/2 |
|---|-------|-------------|
| 2 | −3 | −1.5 |
| 4 | −1 | −0.5 |
| 4 | −1 | −0.5 |
| 4 | −1 | −0.5 |
| 5 |  0 |  0.0 |
| 5 |  0 |  0.0 |
| 7 |  2 |  1.0 |
| 9 |  4 |  2.0 |

**Step 7: Verify the result has mean 0.** $(-1.5 - 0.5 - 0.5 - 0.5 + 0 + 0 + 1 + 2)/8 = 0/8 = 0$ ✓.

**Step 8: Verify it has standard deviation 1.** Squared z-values: `2.25, 0.25, 0.25, 0.25, 0, 0, 1, 4`, summing to `8`. Variance $= 8/8 = 1$, so $\sigma  = 1$ ✓.

**The `salary` column, same procedure.** Values `46, 50, 50, 58, 62, 70, 70, 74`. Sum $= 480$, mean $= 60$. Deviations: $-14, -10, -10, -2, 2, 10, 10, 14$ (summing to 0 ✓). Squares: `196, 100, 100, 4, 4, 100, 100, 196`, summing to `800`. Variance $= 800/8 = 100$, so $\sigma  = 10$. Standardized: $-1.4, -1.0, -1.0, -0.2, 0.2, 1.0, 1.0, 1.4$.

Before scaling, salary spans 46 to 74 while experience spans 2 to 9 — a range roughly four times larger, and values an order of magnitude larger. After scaling, both span roughly $-1.5$ to `2`. A distance computation now weights a one-standard-deviation change in either feature equally, which is what you almost always want when you have no prior reason to prefer one.

**A footnote that causes real bugs: population versus sample standard deviation.** Dividing the sum of squared deviations by `n` gives the **population** standard deviation; dividing by $n - 1$ gives the **sample** standard deviation (Bessel's correction, from Part 1). For $experience$: $32/8 = 4$ gives $\sigma  = 2$, while $32/7 \approx  4.571$ gives $s \approx  2.138$. NumPy's `np.std` and scikit-learn's `StandardScaler` default to `n`; pandas' `.std()` defaults to $n - 1$. Mixing them produces slightly different scalings and hours of confusion. For scaling purposes the choice is immaterial as long as you are consistent, because the model just relearns its weights; it matters only when you compare numbers across tools.

### Feature Scaling: Min-Max Normalization

**Min-max normalization** maps a column onto the interval `[0, 1]`:


$$
\mathbf{x}' = (\mathbf{x} - min) / (max - min)
$$


**Derivation: why the output lands exactly in [0, 1].**

**Step 1:** Let $m = min$ and $\mathbf{M} = max$ over the column, and write $\mathbf{R} = \mathbf{M} - m$ for the range. Assume $R > 0$ (if $R = 0$ the column is constant and carries no information; drop it or the formula divides by zero).

**Step 2:** For every value, $m \leq  \mathbf{x} \leq  \mathbf{M}$. Subtract $m$ throughout: $0 \leq  \mathbf{x} - m \leq  \mathbf{M} - m = \mathbf{R}$.

**Step 3:** Divide throughout by $R$, which is positive so the inequalities keep their direction: $0 \leq  (\mathbf{x} - m)/\mathbf{R} \leq  1$.

**Step 4:** The endpoints are attained: the smallest value maps to $(m - m)/\mathbf{R} = 0$ and the largest to $(\mathbf{M} - m)/\mathbf{R} = 1$. So the output uses the full interval.

**Step 5: General range `[a, b]`.** Stretch and shift: $\mathbf{x}'' = a + (b - a)\cdot (\mathbf{x} - m)/\mathbf{R}$. At $\mathbf{x} = m$ this gives `a`; at $\mathbf{x} = \mathbf{M}$ it gives $a + (b - a) = b$.

**Worked example on $experience$.**

**Step 1:** `min = 2`, $max = 9$, so $\mathbf{R} = 9 - 2 = 7$.

**Step 2:** Apply $\mathbf{x}' = (\mathbf{x} - 2)/7$ to each value:

| x | x − 2 | x' = (x−2)/7 |
|---|-------|--------------|
| 2 | 0 | 0/7 = 0.0000 |
| 4 | 2 | 2/7 ≈ 0.2857 |
| 4 | 2 | 2/7 ≈ 0.2857 |
| 4 | 2 | 2/7 ≈ 0.2857 |
| 5 | 3 | 3/7 ≈ 0.4286 |
| 5 | 3 | 3/7 ≈ 0.4286 |
| 7 | 5 | 5/7 ≈ 0.7143 |
| 9 | 7 | 7/7 = 1.0000 |

**Step 3: On `salary`.** `min = 46`, $max = 74$, $R = 28$. Values become `0`, $4/28 = 1/7 \approx  0.1429$, `0.1429`, $12/28 = 3/7 \approx  0.4286$, $16/28 = 4/7 \approx  0.5714$, $24/28 = 6/7 \approx  0.8571$, `0.8571`, $28/28 = 1$.

**Which to use.** Standardization is the default: it is unbounded, so a single extreme outlier does not compress everything else, and it is what most models implicitly assume. Min-max is preferred when you need a guaranteed bounded range — image pixels scaled to `[0, 1]`, or inputs to a layer that saturates. Min-max is fragile in exactly one way worth remembering: **it is defined by the two most extreme points in the column**, so one erroneous value of 10,000 crushes every real value into a sliver near 0. When outliers are a concern, robust scaling — subtract the median, divide by the interquartile range — beats both.

### One-Hot Encoding

**The problem with integer encoding.** Map Austin → 0, Boston → 1, Chicago → 2. A linear model computes $\mathbf{w} \cdot  \mathbf{x}$, so it will learn a single weight $w_{city}$ and predict $w_{city} \cdot  0$, $w_{city} \cdot  1$, $w_{city} \cdot  2$ for the three cities. You have forced the model to believe that Boston's effect is exactly halfway between Austin's and Chicago's, and that Chicago's is exactly twice Boston's. Those constraints are pure fiction introduced by the arbitrary alphabetical order in which you happened to assign the integers. Distance-based models suffer the same way: `|Austin − Chicago| = 2` but `|Austin − Boston| = 1`, so the encoding claims Austin is more similar to Boston than to Chicago.

**The fix.** Replace one column holding $\mathbf{C}$ categories with $\mathbf{C}$ binary columns, exactly one of which is 1 per row. Formally, category $k$ maps to the standard basis vector $e_k \in \mathbb{R}^\mathbf{C}$ from Part 1 — a vector of zeros with a single 1 in position $k$.

**Derivation: why one-hot removes the false structure.**

**Step 1:** Under one-hot the model has one weight per category, $w_{Austin}$, $w_{Boston}$, $w_{Chicago}$, rather than one weight for the whole column.

**Step 2:** For a row in city $k$, the contribution to $\mathbf{w} \cdot  \mathbf{x}$ is $\sum _j w_j\cdot x_j = w_k\cdot 1 + (others)\cdot 0 = w_k$. Each category contributes its own weight and nothing else.

**Step 3:** Those weights are free to take any values independently. No arithmetic relationship among them is imposed, so no false ordering or spacing exists.

**Step 4:** The distances also become symmetric. Any two distinct categories are at squared Euclidean distance $1^2 + 1^2 = 2$ from each other, and every category is at distance 0 from itself. All distinct categories are equidistant, which is exactly the right statement for a nominal variable.

**Worked example on `city`.**

**Step 1: List the distinct categories in a fixed order.** Alphabetical: `Austin`, `Boston`, `Chicago`. Fixing the order matters — the same order must be used at prediction time or the columns will not line up.

**Step 2: Create one column per category** and set the matching one to 1:

| id | city | city_Austin | city_Boston | city_Chicago |
|----|---------|---|---|---|
| 1 | Austin  | 1 | 0 | 0 |
| 2 | Boston  | 0 | 1 | 0 |
| 3 | Austin  | 1 | 0 | 0 |
| 4 | Chicago | 0 | 0 | 1 |
| 5 | Boston  | 0 | 1 | 0 |
| 6 | Austin  | 1 | 0 | 0 |
| 7 | Chicago | 0 | 0 | 1 |
| 8 | Boston  | 0 | 1 | 0 |

**Step 3: Check the row sums.** Every row sums to exactly 1 — that is what "one-hot" means. Column sums are `3, 3, 2`, matching the counts of Austin, Boston, and Chicago in the table ✓ (and totalling 8, the number of rows ✓).

**Step 4: Note the redundancy.** Because the row sums are always 1, any one column is determined by the other two: `city_Chicago = 1 − city_Austin − city_Boston`. The three columns are linearly dependent, and if the model also has an intercept term, the design matrix is singular — the "dummy variable trap." For linear regression with an intercept you therefore **drop one column** ($drop_{first}=True$), leaving $\mathbf{C} - 1$ columns with the dropped category absorbed into the intercept as the reference level. For regularized models, trees, and neural networks, keeping all $\mathbf{C}$ is fine and usually preferred, since the redundancy is harmless and the encoding stays symmetric.

**Step 5: Know the failure mode.** One-hot encoding a column with 50,000 distinct values (user IDs, product SKUs, ZIP codes) produces 50,000 mostly-zero columns. That is **high cardinality**, and the alternatives are target encoding (replace each category with the mean label for that category, computed on training folds only), hashing, grouping rare categories into an `"other"` bucket, or — the modern answer — a learned **embedding**, a dense low-dimensional vector per category trained along with the model. Embeddings are covered extensively in Part 6 (Large Language Models), and reappear in Part 8's treatment of recommendation systems.

**Also decide now what happens to unseen categories.** If a `Denver` row appears at prediction time and your encoder only knows three cities, it must not crash and must not silently shift the columns. $handle_{unknown}="ignore"$ (all-zero row) is the usual choice.

### Train / Validation / Test Splits

**The three sets and their jobs.**

| Set | Typical share | Who uses it | How many times |
|-----|--------------|-------------|----------------|
| Train | 60-80% | the optimizer, to fit parameters | every epoch |
| Validation | 10-20% | you, to choose models and hyperparameters | many times |
| Test | 10-20% | you, to report the final number | **once** |

**Why validation and test must be different sets.** Suppose you try 50 model configurations and pick the one that scores best on a single held-out set. Even if all 50 are equally good in truth, the best of 50 noisy scores is above average by chance — you have selected for luck as well as quality. Reporting that score as your expected performance is optimistic, sometimes badly so. The test set exists because it participated in zero decisions, so its score carries no selection bias. The discipline is absolute: **look at the test set once, and if you then change the model because of what you saw, the number is spent.**

**Worked example: an 800/100/100 split of 1000 rows.**

**Step 1: Choose the proportions.** 80% train, 10% validation, 10% test.

**Step 2: Convert to counts.** $0.80 \times  1000 = 800$, $0.10 \times  1000 = 100$, $0.10 \times  1000 = 100$. Check: $800 + 100 + 100 = 1000$ ✓, every row used exactly once.

**Step 3: Shuffle the row indices with a fixed random seed.** Take `[0, 1, 2, ..., 999]` and permute it. Fixing the seed makes the split reproducible, which matters because comparing two models across two different splits compares the splits as much as the models.

**Step 4: Slice the shuffled index list.** Positions `0..799` of the permutation → train. Positions `800..899` → validation. Positions `900..999` → test. Concretely, if the permutation starts `[684, 559, 629, 192, 835, ...]`, then original rows 684, 559, 629, 192, and 835 are the first five training rows.

**Step 5: Verify disjointness.** The three index sets must be pairwise disjoint and cover all 1000. Slicing a permutation guarantees this; sampling with replacement three times does not, and would leak training rows into the test set.

**Step 6: A common variant — stratify.** If only 5% of rows are positive, a random 100-row test set contains about 5 positives, and could easily contain 1 or 11. **Stratified splitting** samples within each class so the class proportions match the full dataset — 40 positives in train, 5 in validation, 5 in test if the overall rate is 5%. Use it whenever a class is rare.

**What goes wrong with a non-random split.**

**Case 1 — the data is sorted.** Many exported datasets are sorted by the label or by a key correlated with it. Taking the first 800 rows of a file sorted by `promoted` gives a training set that is almost all zeros and a test set that is almost all ones. The model learns "always predict 0", scores 100% on training data, and scores 0% on test. The symptom — catastrophic test performance with excellent training performance — looks exactly like overfitting, which is why people spend days on regularization before checking the split.

**Case 2 — time-ordered data, split randomly.** This is the more insidious one, and it goes the opposite direction. Suppose you are predicting whether a customer churns next month, with three years of monthly data. A random split scatters each customer's January-2024, February-2024, and March-2024 rows across train, validation, and test. Now the model can see a customer's February and April behavior during training and is asked to predict their March — **it is interpolating between known points rather than forecasting**. Held-out accuracy comes back at 94%. In production, where the future genuinely is unknown, it collapses to 71%, and nobody can reproduce the offline number.

The general name is **data leakage**: information available at training time that will not be available at prediction time. The rule for temporal data is to split **by time**, not at random: train on everything before 2024-01-01, validate on Q1 2024, test on Q2 2024. That mirrors how the model will actually be used. Related traps in the same family: splitting at the row level when rows are grouped (multiple photos of the same patient, several sessions from the same user) — split by *group* instead; and computing scaling statistics before splitting, which brings us to the last rule.

**Fit preprocessing on the training set only.**

**Step 1:** If you compute $\mu $ and $\sigma $ over the whole dataset and then split, the training-time scaling has absorbed information about the test rows — their contribution to the mean and standard deviation.

**Step 2:** That contribution is small when the test set is small, so the leak is mild for standardization. But the same mistake with target encoding, or with a min-max scaler whose maximum comes from a test row, can be severe.

**Step 3:** The correct order is: split → compute $\mu , \sigma $ (or `min, max`, or the imputation constant, or the category list) on the training rows only → apply those *same fixed numbers* to the validation and test rows.

**Step 4:** Consequence: standardized validation and test columns will *not* have mean exactly 0 and standard deviation exactly 1, and that is correct — anything else means you leaked. At prediction time in production you have exactly one row and no statistics at all, so the numbers must come from training.

## Where This Is Used in Machine Learning

**Scaling is a hard requirement for whole families of models.** Anything computing distances (k-NN, k-means, SVMs with RBF kernels) is meaningless on unscaled data — the largest-magnitude feature simply wins. Anything trained by gradient descent (linear and logistic regression, all neural networks) converges far faster on scaled data: unscaled features make the loss surface an elongated valley, which is exactly the ill-conditioning described at the end of [Optimization Basics](../01-math-foundations/04-optimization-basics.md), where one learning rate cannot suit all directions. Regularized models (ridge, lasso — Part 3) *require* scaling for correctness, because an L1 or L2 penalty on the weights penalizes a feature measured in dollars differently from the same feature measured in thousands of dollars. The notable exceptions are **decision trees and their ensembles** (random forests, gradient boosting, Part 3), which only ever compare a feature to a threshold and are therefore invariant to any monotone rescaling.

**One-hot encoding is everywhere in tabular ML**, and its high-cardinality successor — the learned embedding — is the foundation of recommender systems, and of Part 6's language models, where every token is a category in a vocabulary of 50,000+ and is represented by a learned vector rather than a one-hot column.

**Batch normalization and layer normalization** (Parts 4-5) are this chapter's standardization formula applied *inside* a network, to the activations of a hidden layer rather than to the input columns, and recomputed every batch. When you meet $(\mathbf{x} - \mu )/\sigma $ there, it is the identical operation for the identical reason.

**The split discipline is the entire foundation of Chapter 3 and Chapter 4.** Overfitting is defined as a gap between training and held-out performance; you cannot measure it without a held-out set. Cross-validation is a more efficient way of producing held-out sets. Every metric in Chapter 4 is meaningless on training data.

**Leakage is the most common serious bug in industrial ML**, and it is a standard interview probe. The classic examples: including a $total_{charges}$ column when predicting whether a customer churned (it is only finalized after they leave), including $\text{days\_until\_discharge}$ when predicting hospital readmission, or scaling before splitting. The diagnostic instinct to develop is that **an unexpectedly excellent offline score is evidence of a bug, not of success**.

## Diagrams

**The raw-data-to-feature-matrix pipeline.** Note that everything below the split line is fit on training data only.

```mermaid
flowchart TD
    RAW["Raw data<br/>CSV / database / logs<br/>strings, blanks, mixed scales"]
    EDA["Inspect<br/>dtypes, ranges, missing counts,<br/>class balance, duplicates"]
    SPLIT{"SPLIT FIRST<br/>train / validation / test"}

    RAW --> EDA --> SPLIT

    SPLIT -->|"train rows"| FIT["FIT preprocessing on train only<br/>learn mu, sigma, min, max,<br/>imputation values, category lists"]
    SPLIT -->|"val + test rows"| APPLY

    FIT --> NUM["Numerical columns<br/>impute missing -> scale"]
    FIT --> CAT["Categorical columns<br/>impute mode -> one-hot encode"]
    NUM --> XTR["X_train<br/>n x d numeric matrix"]
    CAT --> XTR

    APPLY["APPLY the SAME<br/>fitted numbers<br/>(never refit)"] --> XVT["X_val, X_test"]
    FIT -.->|"the learned constants"| APPLY

    XTR --> MODEL["Model"]
    XVT --> MODEL

    style SPLIT fill:#f8cecc
    style FIT fill:#d5e8d4
    style APPLY fill:#dae8fc
```

**Standardization, before and after.** The two features are incomparable before and comparable after; note that the *shape* of each distribution is unchanged, only its location and spread.

```mermaid
flowchart LR
    subgraph BEFORE["BEFORE: raw units"]
        direction TB
        B1["experience (yrs)<br/>2 . 4 4 4 . 5 5 . 7 . 9<br/>range 2 to 9<br/>mean 5, sd 2"]
        B2["salary ($k)<br/>46 . 50 50 . 58 . 62 . 70 70 . 74<br/>range 46 to 74<br/>mean 60, sd 10"]
        B3["a 1-unit step means<br/>very different things<br/>in the two columns"]
        B1 --- B3
        B2 --- B3
    end

    subgraph AFTER["AFTER: z = (x - mu) / sigma"]
        direction TB
        A1["experience_z<br/>-1.5 . -0.5 x3 . 0.0 x2 . 1.0 . 2.0<br/>mean 0, sd 1"]
        A2["salary_z<br/>-1.4 . -1.0 x2 . -0.2 . 0.2 . 1.0 x2 . 1.4<br/>mean 0, sd 1"]
        A3["a 1-unit step now means<br/>'one standard deviation'<br/>in BOTH columns"]
        A1 --- A3
        A2 --- A3
    end

    BEFORE -->|"subtract mu, divide by sigma<br/>(mu, sigma from TRAIN only)"| AFTER

    style BEFORE fill:#f8cecc
    style AFTER fill:#d5e8d4
```

**The train / validation / test split, and who is allowed to touch what.**

```mermaid
flowchart TD
    ALL["Full dataset<br/>1000 rows"]
    ALL --> SH["Shuffle indices<br/>(fixed seed; stratify if classes are rare;<br/>split by TIME instead if data is temporal)"]
    SH --> TR["TRAIN<br/>800 rows<br/>indices 0-799 of the permutation"]
    SH --> VA["VALIDATION<br/>100 rows<br/>indices 800-899"]
    SH --> TE["TEST<br/>100 rows<br/>indices 900-999"]

    TR --> FIT["Fit model parameters<br/>gradient descent runs here"]
    FIT --> M1["Candidate model A"]
    FIT --> M2["Candidate model B"]
    FIT --> M3["Candidate model C"]

    M1 --> VS["Score on VALIDATION"]
    M2 --> VS
    M3 --> VS
    VA --> VS
    VS -->|"pick the winner;<br/>tune; repeat MANY times"| FIT

    VS --> BEST["Chosen model"]
    BEST --> FINAL["Score on TEST<br/>EXACTLY ONCE"]
    TE --> FINAL
    FINAL --> REPORT["The number you report"]

    style TE fill:#f8cecc
    style FINAL fill:#f8cecc
    style VA fill:#fff2cc
    style TR fill:#d5e8d4
```

## From-Scratch Implementation

Standardization, min-max, mean imputation, and one-hot encoding in pure Python/NumPy — written with the `fit`/`transform` split that makes leakage impossible to commit by accident.

```python
import numpy as np

# ----------------------------------------------------------------------
# The working dataset from The Math (bonus has two missing values)
# ----------------------------------------------------------------------
experience = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
salary     = np.array([46, 50, 50, 58, 62, 70, 70, 74], dtype=float)
bonus      = np.array([5, 8, np.nan, 10, np.nan, 15, 20, 26], dtype=float)
city       = ["Austin", "Boston", "Austin", "Chicago",
              "Boston", "Austin", "Chicago", "Boston"]


# ----------------------------------------------------------------------
# 1. Standardization  z = (x - mu) / sigma
# ----------------------------------------------------------------------
def fit_standardizer(col):
    """Learn the two constants. This is the ONLY step that sees training data."""
    mu = col.sum() / len(col)
    var = ((col - mu) ** 2).sum() / len(col)     # population variance (ddof=0)
    sigma = var ** 0.5
    if sigma == 0:                                # constant column carries no signal
        sigma = 1.0
    return {"mu": mu, "sigma": sigma}


def apply_standardizer(params, col):
    """Apply the ALREADY-LEARNED constants. Never recomputes anything."""
    return (col - params["mu"]) / params["sigma"]


# ----------------------------------------------------------------------
# 2. Min-max normalization  x' = (x - min) / (max - min)
# ----------------------------------------------------------------------
def fit_minmax(col):
    lo, hi = col.min(), col.max()
    rng = hi - lo
    return {"min": lo, "range": rng if rng != 0 else 1.0}


def apply_minmax(params, col):
    return (col - params["min"]) / params["range"]


# ----------------------------------------------------------------------
# 3. Mean imputation, with a missingness-indicator column
# ----------------------------------------------------------------------
def fit_mean_imputer(col):
    observed = col[~np.isnan(col)]
    return {"fill": observed.sum() / len(observed)}


def apply_mean_imputer(params, col):
    missing = np.isnan(col)
    filled = np.where(missing, params["fill"], col)
    return filled, missing.astype(float)          # value column + indicator column


# ----------------------------------------------------------------------
# 4. One-hot encoding
# ----------------------------------------------------------------------
def fit_one_hot(values):
    """Learn the category list, in a FIXED (sorted) order."""
    return {"categories": sorted(set(values))}


def apply_one_hot(params, values):
    cats = params["categories"]
    index = {c: j for j, c in enumerate(cats)}
    M = np.zeros((len(values), len(cats)))
    for i, v in enumerate(values):
        j = index.get(v)
        if j is not None:
            M[i, j] = 1.0
        # unseen category -> all-zero row, which is the 'handle_unknown=ignore'
        # behaviour: no crash, no silent column shift
    names = [f"city_{c}" for c in cats]
    return M, names


# ======================================================================
# Run it all
# ======================================================================
p_exp = fit_standardizer(experience)
p_sal = fit_standardizer(salary)
print(f"experience: mu={p_exp['mu']}, sigma={p_exp['sigma']}")
print(f"salary:     mu={p_sal['mu']}, sigma={p_sal['sigma']}")

exp_z = apply_standardizer(p_exp, experience)
sal_z = apply_standardizer(p_sal, salary)
print("experience_z:", exp_z)
print("salary_z:    ", sal_z)
print(f"check -> mean {exp_z.mean():.10f}, sd {exp_z.std():.10f}")

exp_mm = apply_minmax(fit_minmax(experience), experience)
print("experience minmax:", np.round(exp_mm, 4))

p_imp = fit_mean_imputer(bonus)
bonus_filled, bonus_missing = apply_mean_imputer(p_imp, bonus)
print(f"\nbonus fill value: {p_imp['fill']}")
print("bonus filled:   ", bonus_filled)
print("bonus_missing:  ", bonus_missing)

observed = bonus[~np.isnan(bonus)]
print(f"variance before imputing: {observed.var():.4f}  (over {len(observed)} values)")
print(f"variance after  imputing: {bonus_filled.var():.4f}  (over {len(bonus_filled)})")
print(f"shrink factor: {bonus_filled.var() / observed.var():.4f}"
      f"   predicted k/n = {len(observed)}/{len(bonus_filled)} = "
      f"{len(observed) / len(bonus_filled):.4f}")

p_city = fit_one_hot(city)
city_M, city_names = apply_one_hot(p_city, city)
print("\n" + "  ".join(city_names))
print(city_M)
print("column sums (category counts):", city_M.sum(axis=0))
print("row sums (must all be 1):     ", city_M.sum(axis=1))

# Unseen category at prediction time
unseen_M, _ = apply_one_hot(p_city, ["Denver"])
print("unseen 'Denver' ->", unseen_M)

# Assemble the final numeric design matrix
X = np.column_stack([exp_z, sal_z, bonus_filled, bonus_missing, city_M])
print("\nfinal design matrix shape:", X.shape)
```

Output:


$$
experience: mu=5.0, sigma=2.0
salary:     mu=60.0, sigma=10.0
experience_z: [-1.5 -0.5 -0.5 -0.5  0.   0.   1.   2. ]
salary_z:     [-1.4 -1.  -1.  -0.2  0.2  1.   1.   1.4]
check -> mean 0.0000000000, sd 1.0000000000
experience minmax: [0.     0.2857 0.2857 0.2857 0.4286 0.4286 0.7143 1.    ]

bonus fill value: 14.0
bonus filled:    [ 5.  8. 14. 10. 14. 15. 20. 26.]
bonus_{missing}:   [0. 0. 1. 0. 1. 0. 0. 0.]
variance before imputing: 52.3333  (over 6 values)
variance after  imputing: 39.2500  (over 8)
shrink factor: 0.7500   predicted k/n = 6/8 = 0.7500

city_{Austin}  city_{Boston}  city_{Chicago}
[[1. 0. 0.]
 [0. 1. 0.]
 [1. 0. 0.]
 [0. 0. 1.]
 [0. 1. 0.]
 [1. 0. 0.]
 [0. 0. 1.]
 [0. 1. 0.]]
column sums (category counts): [3. 3. 2.]
row sums (must all be 1):      [1. 1. 1. 1. 1. 1. 1. 1.]
unseen 'Denver' -> [[0. 0. 0.]]

final design matrix shape: (8, 7)
$$


Every number matches the hand computation: $\mu  = 5, \sigma  = 2$ for experience, $\mu  = 60, \sigma  = 10$ for salary, the fill value 14, and the variance shrink factor of exactly $6/8 = 0.75$ predicted by the derivation.

## Library Implementation

The same pipeline with pandas and scikit-learn. The important structural point is `ColumnTransformer` inside a `Pipeline`: it makes "fit on train, apply to test" the default behavior rather than something you have to remember.

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

df = pd.DataFrame({
    "experience": [2, 4, 4, 4, 5, 5, 7, 9],
    "salary":     [46, 50, 50, 58, 62, 70, 70, 74],
    "bonus":      [5, 8, np.nan, 10, np.nan, 15, 20, 26],
    "city":       ["Austin", "Boston", "Austin", "Chicago",
                   "Boston", "Austin", "Chicago", "Boston"],
    "promoted":   [0, 0, 1, 0, 1, 1, 1, 1],
})

# --- 1. Standardization --------------------------------------------------
scaler = StandardScaler().fit(df[["experience", "salary"]])
print("means_ :", scaler.mean_)      # [ 5. 60.]
print("scale_ :", scaler.scale_)     # [ 2. 10.]   <- uses ddof=0, like our code
print(scaler.transform(df[["experience", "salary"]]))

# CAREFUL: pandas defaults to the SAMPLE sd (ddof=1), sklearn to POPULATION.
print("\npandas .std() (ddof=1):", df["experience"].std())         # 2.1380...
print("pandas .std(ddof=0):   ", df["experience"].std(ddof=0))     # 2.0

# --- 2. Min-max ----------------------------------------------------------
print("\nminmax:", MinMaxScaler().fit_transform(df[["experience"]]).ravel().round(4))

# --- 3. Imputation -------------------------------------------------------
print("\nmean fill  :", SimpleImputer(strategy="mean").fit(df[["bonus"]]).statistics_)
print("median fill:", SimpleImputer(strategy="median").fit(df[["bonus"]]).statistics_)

# --- 4. One-hot: two equivalent routes -----------------------------------
print("\npandas.get_dummies:")
print(pd.get_dummies(df["city"], prefix="city").astype(int))

enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(df[["city"]])
print("\nsklearn categories:", enc.categories_)
print(enc.transform(pd.DataFrame({"city": ["Denver"]})))   # unseen -> all zeros

# --- 5. The whole thing as one leak-proof Pipeline -----------------------
numeric = ["experience", "salary", "bonus"]
categorical = ["city"]

preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="mean")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(sparse_output=False,
                                               handle_unknown="ignore"))]), categorical),
])

X, y = df.drop(columns="promoted"), df["promoted"]

# --- 6. Split FIRST, then fit the preprocessing on the training rows only
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)

preprocess.fit(X_train)                      # learns mu/sigma/fill/categories from TRAIN
X_train_p = preprocess.transform(X_train)
X_test_p = preprocess.transform(X_test)      # applies the SAME numbers -- no refit

print("\nfeature names:", list(preprocess.get_feature_names_out()))
print("train shape", X_train_p.shape, " test shape", X_test_p.shape)
print("train column means (should be ~0):", X_train_p[:, :3].mean(axis=0).round(10))
print("test  column means (NOT 0 -- correct!):", X_test_p[:, :3].mean(axis=0).round(4))
```

Key output:


$$
means_ : [ 5. 60.]
scale_ : [ 2. 10.]
[[-1.5 -1.4]
 [-0.5 -1. ]
 [-0.5 -1. ]
 [-0.5 -0.2]
 [ 0.   0.2]
 [ 0.   1. ]
 [ 1.   1. ]
 [ 2.   1.4]]

pandas .std() (ddof=1): 2.138089935299395
pandas .std(ddof=0):    2.0

mean fill  : [14.]
median fill: [12.5]
$$


$scaler.mean_$ and $scaler.scale_$ are the hand-computed $\mu  = 5, 60$ and $\sigma  = 2, 10$; the transformed matrix is the z-score table from The Math, column for column. `SimpleImputer` reproduces the fill values 14 and 12.5.

Two habits worth adopting from this code. First, **always use a `Pipeline`**: the leakage bug is not a knowledge problem — everyone knows you should fit on train only — it is a discipline problem, and a pipeline removes the opportunity to slip. Second, note the last two printed lines: the *training* columns have mean 0 by construction, while the *test* columns do not. If your test columns also came out at exactly 0, you refit the scaler on the test set and you are leaking.

## Exercises

1. **Standardize a column by hand.** Given $\mathbf{x} = [10, 12, 14, 16, 18]$: (a) compute the mean; (b) compute the population standard deviation; (c) compute all five z-scores; (d) verify the z-scores have mean 0 and standard deviation 1; (e) a new sixth value of 30 arrives at prediction time — what is its z-score, and what would have been wrong with recomputing μ and σ to include it?

   **Answer.**
   **Step 1: Mean.** $(10 + 12 + 14 + 16 + 18)/5 = 70/5$ = **14**.
   **Step 2: Deviations.** $-4, -2, 0, 2, 4$. They sum to 0 ✓.
   **Step 3: Squared deviations.** `16, 4, 0, 4, 16`, summing to `40`.
   **Step 4: Variance and standard deviation.** $\sigma ² = 40/5 = 8$, so $\sigma = \sqrt{8} = 2\sqrt{2}$ ≈ **2.8284**.
   **Step 5: z-scores.** Divide each deviation by 2.8284: $-4/2.8284$ = **−1.4142**, $-2/2.8284$ = **−0.7071**, $0/2.8284$ = **0**, `0.7071`, `1.4142`. (Exactly $-\sqrt{2}, -\sqrt{2}/2, 0, \sqrt{2}/2, \sqrt{2}$.)
   **Step 6: Check the mean.** $(-1.4142 - 0.7071 + 0 + 0.7071 + 1.4142)/5 = 0/5$ = **0** ✓ — the symmetry makes them cancel in pairs.
   **Step 7: Check the standard deviation.** Squares: `2, 0.5, 0, 0.5, 2`, summing to `5`. Variance $= 5/5 = 1$, so $\sigma $ = **1** ✓.
   **(e) Step 8:** Use the *frozen* training constants: $\mathbf{z} = (30 - 14)/2.8284 = 16/2.8284$ = **5.657**. A z-score of 5.66 is a legitimate output — it correctly says "this value is wildly outside anything seen in training," which is useful information a downstream monitor should act on. Recomputing $\mu $ and $\sigma $ to include it would (i) change the meaning of every previously produced z-score, so the model's learned weights would no longer correspond to the same feature; (ii) leak information from prediction-time data into the transform; and (iii) be impossible in production anyway, where predictions arrive one row at a time and there is no batch to compute statistics over.

2. **Encoding decisions.** For each feature, say whether it is numerical (continuous or discrete), nominal categorical, or ordinal categorical, and give the encoding you would use and why.
   (a) $\text{t\_shirt\_size} \in \{XS, S, M, L, XL\}$. (b) `country` (195 values). (c) $\text{num\_prior\_purchases}$ (0-400). (d) $payment_{method}$ ∈ {credit, debit, paypal, crypto}. (e) $star_{rating}$ ∈ {1,2,3,4,5}. (f) $user_{id}$ (2 million values). (g) $\text{hour\_of\_day} \in \{0,...,23\}$.

   **Answer.**
   (a) **Ordinal categorical.** The order is real, so integer-encode $XS=0 ... XL=4$. This asserts equal spacing, which is a mild and usually harmless approximation; if you doubt it, one-hot instead and let the model learn five free weights.
   (b) **Nominal categorical, high cardinality.** 195 one-hot columns is workable but wasteful and gives rare countries almost no data. Better: keep the top ~20 by frequency and bucket the rest as `"other"`, or use target encoding computed within training folds, or a learned embedding.
   (c) **Numerical, discrete (a count).** Use it as a number. Because counts are typically heavily right-skewed, consider $\log (1 + \mathbf{x})$ first — that compresses the long tail so a customer with 400 purchases does not dominate the loss — then scale.
   (d) **Nominal categorical, low cardinality.** Plain one-hot, four columns. Drop one only if you are fitting an unregularized linear model with an intercept.
   (e) **Ordinal categorical**, but so commonly treated as numerical that both are defensible. Treating it as a number assumes the 1→2 gap equals the 4→5 gap, which is empirically false for star ratings (they cluster at 1 and 5). One-hot is the safer choice; it costs four extra columns and lets the model learn the real shape.
   (f) **Nominal categorical, extreme cardinality — do not one-hot.** Two million columns is a non-starter. Either drop it (an ID with no repeats carries no generalizable signal and is a pure memorization hazard) or, if users recur and you want per-user personalization, use a learned embedding, which is exactly how recommender systems work.
   (g) **Numerical-looking but cyclic**, and the trap is that raw integers put hour 23 and hour 0 at distance 23 when they are one hour apart. Encode as two features, $\sin (2\pi h/24)$ and $\cos (2\pi h/24)$, which places consecutive hours adjacent on a circle. Alternatively bucket into $night/morning/afternoon/evening$ and one-hot.

3. **Diagnose the split.** Each team reports a problem. Name the cause and the fix.
   (a) Predicting equipment failure from sensor logs, random 80/20 split, validation AUC 0.97, production performance barely better than chance.
   (b) A rare-disease classifier (2% positive) reports 98% test accuracy; the team celebrates.
   (c) Test accuracy 12% while training accuracy is 99%, on a 10-class problem with a balanced dataset.
   (d) Validation accuracy fluctuates by ±6% between runs; the team keeps picking whichever model won this time.

   **Answer.**
   (a) **Temporal leakage.** Sensor readings from the same machine minutes apart end up in both train and validation, so the model is interpolating within known episodes, not forecasting unseen failures. It has also likely seen post-failure readings for a machine whose pre-failure readings it must score. **Fix:** split by time (train on months 1-9, validate on 10-11, test on 12) *and* by machine, so no machine appears in two splits. Expect the honest number to be dramatically lower — that is the point.
   (b) **Not a split problem; a metric problem.** With 2% positives, "always predict negative" scores 98%. The reported number is consistent with a model that has learned nothing. **Fix:** report precision, recall, F1, and PR-AUC instead of accuracy, and stratify the split so the test set actually contains a representative number of positives. Chapter 4 covers this in full.
   (c) **The split is not random.** 12% on a balanced 10-class problem is barely above the 10% chance rate, while training is at 99% — the signature of a train and test set that contain different classes. Almost certainly the file was sorted by label and sliced positionally. **Fix:** shuffle before splitting, use a fixed seed, stratify, and verify by printing the class distribution of each split — a two-line check that would have caught this immediately.
   (d) **The validation set is too small**, so its score is dominated by sampling noise, and picking the per-run winner is selecting for luck. **Fix:** use k-fold cross-validation (Chapter 4) to average over several validation sets, enlarge the validation set, and fix the random seed so run-to-run variation reflects model differences rather than split differences. The deeper problem is that repeatedly choosing the validation winner overfits the validation set, which is why the test set must stay untouched.

4. **Imputation arithmetic.** A column has values `[4, 8, NaN, 12, NaN, NaN, 16, 20]`. (a) What does mean imputation fill? (b) What does median imputation fill? (c) Compute the population variance before and after mean imputation and confirm the $k/n$ shrink formula. (d) What does the missingness-indicator column look like, and give a concrete situation where it is more predictive than the imputed values themselves?

   **Answer.**
   **Step 1: Observed values.** `4, 8, 12, 16, 20` — $k = 5$ observed, $n = 8$ total, 3 missing.
   **Step 2: (a) Mean.** $(4 + 8 + 12 + 16 + 20)/5 = 60/5$ = **12**.
   **Step 3: (b) Median.** Sorted: `4, 8, 12, 16, 20`. Odd count, so the middle value: **12**. (Mean and median coincide here because the observed values are perfectly symmetric.)
   **Step 4: (c) Variance before.** Deviations from 12: $-8, -4, 0, 4, 8$; squares `64, 16, 0, 16, 64` summing to `160`. $\sigma ² = 160/5$ = **32**, $\sigma  \approx  5.657$.
   **Step 5: Variance after.** The filled column is `[4, 8, 12, 12, 12, 12, 16, 20]`. Its mean is $(4+8+12+12+12+12+16+20)/8 = 96/8 = 12$ — unchanged ✓. The three imputed values deviate by 0, so the sum of squared deviations is still `160`. $\sigma ²_new = 160/8$ = **20**, $\sigma _new \approx  4.472$.
   **Step 6: Confirm the formula.** $k/n = 5/8 = 0.625$, and $20/32 = 0.625$ ✓. The variance lost 37.5% of its magnitude and the standard deviation shrank by $\sqrt{0.625} \approx 0.79$, about 21%. With 3 of 8 missing this is severe — a warning that heavy mean imputation makes a feature look artificially tight and can make a model overconfident about it.
   **Step 7: (d) Indicator column.** `[0, 0, 1, 0, 1, 1, 0, 0]` — 1 exactly where the original was `NaN`.
   **When it beats the values:** if the column is $income_{reported}$ on a loan application, people who decline to state their income default at a systematically different rate than people who state it, regardless of what the imputed number is. The indicator captures a real behavioral signal; the imputed 12 captures nothing but the column average. Same story for a skipped medical test, an unanswered survey item, or a null timestamp meaning "never happened." The general principle: **missingness is data**, and if you impute without an indicator you delete it.

5. **Coding exercise.** Implement a `Preprocessor` class in pure Python/NumPy with $fit(X_{num}, X_{cat})$ and $transform(X_{num}, X_{cat})$ methods that mean-imputes and standardizes numerical columns and one-hot encodes categorical ones. Then write $check_{no}_leakage(train_{num}, train_{cat}, test_{num}, test_{cat})$ that demonstrates the difference between the correct order (fit on train, transform both) and the buggy order (fit on everything), by printing the resulting scaling constants.

   **Answer.**

   ```python
   import numpy as np

   class Preprocessor:
       """Mean-impute + standardize numerical columns; one-hot categorical ones.
       All learned constants live in self.* and are set ONLY by fit()."""

       def fit(self, X_num, X_cat):
           X_num = np.asarray(X_num, dtype=float)
           self.fill_ = np.array([
               np.nanmean(X_num[:, j]) for j in range(X_num.shape[1])
           ])
           filled = self._impute(X_num)
           self.mu_ = filled.mean(axis=0)
           self.sigma_ = filled.std(axis=0)            # ddof=0
           self.sigma_[self.sigma_ == 0] = 1.0         # guard constant columns
           self.categories_ = [
               sorted(set(col)) for col in np.asarray(X_cat, dtype=object).T
           ]
           return self

       def _impute(self, X_num):
           out = X_num.copy()
           idx = np.where(np.isnan(out))
           out[idx] = np.take(self.fill_, idx[1])
           return out

       def transform(self, X_num, X_cat):
           X_num = np.asarray(X_num, dtype=float)
           num = (self._impute(X_num) - self.mu_) / self.sigma_

           blocks, names = [], []
           X_cat = np.asarray(X_cat, dtype=object)
           for j, cats in enumerate(self.categories_):
               index = {c: i for i, c in enumerate(cats)}
               M = np.zeros((X_cat.shape[0], len(cats)))
               for r, v in enumerate(X_cat[:, j]):
                   if v in index:                      # unseen -> all-zero row
                       M[r, index[v]] = 1.0
               blocks.append(M)
               names += [f"cat{j}_{c}" for c in cats]
           self.feature_names_ = [f"num{j}" for j in range(num.shape[1])] + names
           return np.hstack([num] + blocks)


   def check_no_leakage(train_num, train_cat, test_num, test_cat):
       correct = Preprocessor().fit(train_num, train_cat)
       print("CORRECT  (fit on train only): mu =", correct.mu_.round(4),
             " sigma =", correct.sigma_.round(4))

       all_num = np.vstack([train_num, test_num])
       all_cat = np.vstack([train_cat, test_cat])
       leaky = Preprocessor().fit(all_num, all_cat)
       print("LEAKY    (fit on train+test): mu =", leaky.mu_.round(4),
             " sigma =", leaky.sigma_.round(4))

       Xtr = correct.transform(train_num, train_cat)
       Xte = correct.transform(test_num, test_cat)
       print("train col means (should be ~0):", Xtr[:, :2].mean(axis=0).round(10))
       print("test  col means (should NOT be 0):", Xte[:, :2].mean(axis=0).round(4))
       print("features:", correct.feature_names_)
       return Xtr, Xte


   train_num = np.array([[2., 46.], [4., 50.], [4., 50.], [4., 58.],
                         [5., 62.], [5., 70.]])
   train_cat = np.array([["Austin"], ["Boston"], ["Austin"],
                         ["Chicago"], ["Boston"], ["Austin"]], dtype=object)
   test_num = np.array([[7., 70.], [9., np.nan]])
   test_cat = np.array([["Chicago"], ["Denver"]], dtype=object)

   check_no_leakage(train_num, train_cat, test_num, test_cat)
   ```

   Output:

   
$$
CORRECT  (fit on train only): mu = [ 4. 56.]  sigma = [1.     8.2462]
   LEAKY    (fit on train+test): mu = [ 5. 58.]  sigma = [2.     8.4853]
   train col means (should be ~0): [0. 0.]
   test  col means (should NOT be 0): [4.     0.8489]
   features: ['num0', 'num1', 'cat0_Austin', 'cat0_Boston', 'cat0_Chicago']
$$


   **What to read from this.** The correct fit gives $\mu  = [4, 56]$: experience $(2+4+4+4+5+5)/6 = 24/6 = 4$ and salary $(46+50+50+58+62+70)/6 = 336/6 = 56$, computed from the six training rows only. The leaky fit gives $\mu  = [5, 58]$ — different numbers, because the test rows influenced them ($(24+7+9)/8 = 40/8 = 5$). The test rows then come out with column means of `4.0` and `0.85` rather than `0`, which is exactly right: unseen data has no reason to be centered, and if it were, that would be the symptom of the bug. Two further details the code handles deliberately: the `Denver` test row hits a category the encoder never saw and produces an all-zero one-hot block rather than crashing or shifting columns, and the `NaN` in the test row is filled with the *training* mean (56.0), never a test-set statistic.

## Key Takeaways

- Every model consumes an $n \times  d$ numeric matrix $\mathbf{X}$ plus a label vector $\mathbf{y}$. Preprocessing is the work of getting real data into that shape without cheating.
- **Categorical features** must be encoded. Nominal → **one-hot** (one binary column per category, row sums always 1), because integer encoding invents a false ordering and false distances. Ordinal → integer encoding is legitimate. High cardinality → bucketing, target encoding, or a learned embedding, never 50,000 one-hot columns.
- **Missing values** need a decision, and the first step is finding out *why* they are missing. Mean/median/mode imputation is the default; always consider adding a **missingness-indicator column**, because whether a value was recorded is often predictive on its own.
- Mean imputation preserves the mean exactly but multiplies the variance by $k/n$ (observed count over total). With 6 of 8 observed the variance shrinks by 25%; with 5 of 8, by 37.5%.
- **Standardization** $\mathbf{z} = (\mathbf{x} - \mu )/\sigma $ gives mean 0 and standard deviation 1 and is the default scaler. **Min-max** $(\mathbf{x} - min)/(max - min)$ gives a guaranteed `[0, 1]` range but is defined by the two most extreme values, so one outlier ruins it. Neither changes the *shape* of a distribution.
- Worked numbers to hold onto: $experience = [2,4,4,4,5,5,7,9]$ has $\mu  = 5$, $\sigma  = 2$, and z-scores $[-1.5, -0.5, -0.5, -0.5, 0, 0, 1, 2]$; $salary = [46,50,50,58,62,70,70,74]$ has $\mu  = 60$, $\sigma  = 10$.
- Scaling is **required** for distance-based models (k-NN, k-means, SVM), for regularized linear models, and for anything trained by gradient descent. It is **irrelevant** for decision trees and their ensembles, which only compare features to thresholds.
- **Split before you do anything else**, into train (fit parameters), validation (choose models, used many times), and test (report the final number, used exactly once). A validation score you optimized against is no longer an honest estimate.
- **Fit every preprocessing step on the training set only** and apply the frozen constants to validation and test. If your test columns come out with mean exactly 0, you leaked. Use a `Pipeline` so this is automatic rather than remembered.
- **Non-random splits break in both directions.** A sorted file gives catastrophically bad test scores that masquerade as overfitting. A random split of time-ordered or grouped data gives inflated held-out scores that collapse in production. Temporal data → split by time. Grouped data → split by group. Rare classes → stratify.
- An offline score that is surprisingly good is evidence of leakage, not of success.

## Further Reading

- **Aurélien Géron, *Hands-On Machine Learning*, Chapter 2 ("End-to-End Machine Learning Project")** — the single best practical walkthrough of this chapter's material on a real dataset, including stratified sampling, custom transformers, and `Pipeline`/`ColumnTransformer` in depth.
- **The scikit-learn User Guide, sections 6.3 (Preprocessing) and 3.1 (Cross-validation)** — the authoritative reference for every transformer named here, with the exact conventions ($ddof=0$, $handle_{unknown}$, $drop='first'$) that cause cross-tool discrepancies.
- **Shachar Kaufman et al., "Leakage in Data Mining: Formulation, Detection, and Avoidance" (KDD 2011)** — the paper that named the problem, with case studies of leaked competition datasets. Readable and unsettling; the best cure for optimism about a suspiciously high score.
- **Max Kuhn and Kjell Johnson, *Feature Engineering and Selection*** (free online) — book-length treatment of encodings, transformations, and missing data, with clear guidance on when each technique helps and when it does not.
- **Roderick Little and Donald Rubin, *Statistical Analysis with Missing Data*** — the rigorous source for the missing-completely-at-random / missing-at-random / missing-not-at-random taxonomy that determines whether dropping rows is safe. Consult when imputation choices actually matter for a decision.
