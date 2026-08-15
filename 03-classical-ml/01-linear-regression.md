# Linear Regression

## Intuition

Linear regression is the first real machine learning algorithm in this book, and it is worth pausing on how little it asks of you. There is no architecture to choose, no layers, no attention heads. There is a straight line, and the question of where to put it.

Suppose you run a small bakery and you have five days of data: how many kilograms of flour you used, and how many loaves came out.

| Flour (kg) | Loaves |
|---|---|
| 1 | 2 |
| 2 | 4 |
| 3 | 5 |
| 4 | 4 |
| 5 | 5 |

Plot those five points and you can see the shape of the answer immediately: more flour, more loaves, roughly proportionally, but not perfectly — day 4 underperformed, day 3 overperformed. No straight line passes through all five points. So the question is not "which line is correct" (none is) but **"which line is least wrong?"**

That question only has an answer once you say what "wrong" means. Linear regression's answer: for each point, measure the vertical gap between the actual value and what the line predicted — the **residual** — square it, and add up the squares. The best line is the one making that total as small as possible. This is **ordinary least squares**, and it is roughly two hundred years old.

**Why squared, and not absolute value?** Three reasons, in ascending order of importance.

1. **Squaring removes the sign.** A residual of $+2$ and one of $-2$ are both errors of size $2$; if you added raw residuals they would cancel and a wildly wrong line could score zero. Absolute value fixes this too, so this is the weakest reason.
2. **Squaring punishes big misses disproportionately.** Two errors of size 1 cost $1 + 1 = 2$. One error of size 2 costs `4`. Squared loss therefore prefers a line that is a bit wrong everywhere over one that is right almost everywhere and catastrophically wrong once. Whether you *want* that depends on the problem — it is exactly why squared loss is sensitive to outliers — but it is often the right instinct for a model that should describe the bulk of the data.
3. **Squaring makes the math work out.** The sum of squared residuals is a smooth, bowl-shaped function of the line's parameters. It has a derivative everywhere, exactly one flat point, and that flat point is the minimum — which is why the answer can be written down in closed form as a single matrix expression. Absolute error has a kink at zero, no derivative there, and no closed-form solution. This is the reason that actually decided history.

The mental picture to carry forward is a **bowl**. Every possible line — every choice of slope and intercept — is a point on the floor plan, and the height above that point is how badly that line fits. The surface is a bowl because the loss is quadratic in the parameters. Fitting the model means finding the bottom of the bowl. You can find it two ways: solve for it algebraically in one shot (the **normal equation**), or walk downhill from wherever you started (**gradient descent**, from [Optimization Basics](../01-math-foundations/04-optimization-basics.md)). Both are covered below, and the fact that they land on the same point is a useful sanity check you will use constantly.

Linear regression matters far beyond bakeries. It is the model every other model is compared against, the baseline you must beat before anyone believes your neural network. Its loss function (MSE) reappears in every regression head of every deep network. And a single neuron in a neural network, before its activation function is applied, *is* a linear regression — Part 4 builds directly on this chapter.

## The Math

### Simple Linear Regression

For a single input feature, the model learns a straight line. The family of functions the model is allowed to choose from — the **hypothesis** — is:


$$
\hat{y} = w_1x + b
$$


Read: the prediction $\hat{y}$ ("y-hat") equals the input $\mathbf{x}$ scaled by the **weight** $w_1$ and shifted by the **bias** or **intercept** $b$. This is simple linear regression.

### Multiple Linear (Multilinear) Regression

When the dataset contains multiple input features (such as flour, oven temperature, humidity, etc.), the model generalizes to a multi-dimensional plane or hyperplane. For $d$ input features, the hypothesis is:


$$
\hat{y} = w_1x_1 + w_2x_2 + \dots + w_d x_d + b
$$


Each weight $w_j$ answers one question: *holding everything else fixed, how much does the prediction change when feature $j$ goes up by one unit?* This is **multiple linear regression** (sometimes called **multilinear regression**).

**The bias trick.** Carrying $b$ separately clutters every formula. The standard fix is to invent a fake feature $x_0$ that is always `1`, and call its weight $w_0 = b$. Then


$$
\hat{y} = w_0\cdot 1 + w_1x_1 + \dots + w_d x_d = w^Tx
$$


and the whole model is one dot product (see [Linear Algebra](../01-math-foundations/01-linear-algebra.md)). Stack `n` examples as rows of a matrix $\mathbf{X}$ of shape $(n, d+1)$ whose first column is all ones — the **design matrix** — and all `n` predictions at once are one matrix-vector product:


$$
\hat{y} = Xw
$$


**Worked example: the design matrix for the bakery.** With $\mathbf{x} = [1, 2, 3, 4, 5]$ the design matrix is


$$
\mathbf{X} = [[1, 1],      \mathbf{y} = [2,
     [1, 2],           4,
     [1, 3],           5,
     [1, 4],           4,
     [1, 5]]           5]
$$


The first column is the ones we invented; the second is the flour. If $\mathbf{w} = [2.2, 0.6]$ then `Xw` gives all five predictions in one shot: row 1 is $1(2.2) + 1(0.6) = 2.8$, row 2 is $2.2 + 2(0.6) = 3.4$, and so on down to $2.2 + 5(0.6) = 5.2$.

### The Loss: Mean Squared Error

The **residual** for example `i` is $\hat{y}_i - y_i$, the signed gap between prediction and truth. The **mean squared error** averages the squares:


$$
MSE(\mathbf{w}) = (1/n) \sum _i (\hat{y}_i - y_i)^2 = (1/n) \sum _i (w^Tx_i - y_i)^2
$$


In matrix form, with $e = Xw - \mathbf{y}$ the vector of residuals, $MSE = (1/n)\|Xw - \mathbf{y}\|^2$.

Two notes on conventions you will meet. Some texts write the **sum** of squared errors (SSE) with no $1/n$; some write $1/(2n)$ because the 2 cancels the exponent when differentiating. None of these change *where* the minimum is — scaling a function by a positive constant moves its value, not its location — so pick one and stay consistent. This book uses $1/n$.

**Worked example: computing MSE by hand.** Take the bakery data and the candidate line $\hat{y} = 0.6x + 2.2$.

**Step 1:** Compute a prediction for each of the five inputs.

| x | \hat{y} = 0.6x + 2.2 |
|---|---|
| 1 | 0.6(1) + 2.2 = 2.8 |
| 2 | 0.6(2) + 2.2 = 3.4 |
| 3 | 0.6(3) + 2.2 = 4.0 |
| 4 | 0.6(4) + 2.2 = 4.6 |
| 5 | 0.6(5) + 2.2 = 5.2 |

**Step 2:** Subtract the truth from each prediction to get residuals $\hat{y} - \mathbf{y}$.

$2.8 - 2 = 0.8$, $3.4 - 4 = -0.6$, $4.0 - 5 = -1.0$, $4.6 - 4 = 0.6$, $5.2 - 5 = 0.2$.

Notice they sum to $0.8 - 0.6 - 1.0 + 0.6 + 0.2 = 0$. That is not luck; it is a property of the least-squares solution, proved below by the derivation of the normal equation. If your residuals do not sum to zero and your model has an intercept, you have not found the optimum.

**Step 3:** Square each residual.

`0.64`, `0.36`, `1.00`, `0.36`, `0.04`.

**Step 4:** Average them. $(0.64 + 0.36 + 1.00 + 0.36 + 0.04)/5 = 2.40/5 = 0.48$.

So MSE = 0.48 for this line. The **root mean squared error**, $RMSE = \sqrt{0.48} \approx 0.693$, is more interpretable: this line is typically off by about 0.7 loaves. RMSE is in the units of the target; MSE is in units squared, which is why you report RMSE to a stakeholder ([Evaluating Models](../02-ml-foundations/04-evaluating-models.md) covers the full metric family).

**A contrast, to show the loss is doing real work.** Try the worse line $\hat{y} = \mathbf{x} + 1$: predictions `2, 3, 4, 5, 6`; residuals $0, -1, -1, 1, 1$; squares `0, 1, 1, 1, 1`; MSE $= 4/5 = 0.8$. Higher than 0.48, so least squares prefers the first line — as it should.

### Deriving the Normal Equation

Because the loss is a smooth bowl, its minimum is the point where the gradient is zero. Setting that gradient to zero and solving gives the **normal equation** — a formula for the best weights with no iteration at all.

**Step 1: write the loss in matrix form.** Drop the $1/n$ (it scales the loss, not the location of its minimum) and expand:


$$
L(\mathbf{w}) = (Xw - \mathbf{y})^T(Xw - \mathbf{y})
$$


**Step 2: multiply it out.** Treating this like $(a - b)^2 = a^2 - 2ab + b^2$:


$$
L(\mathbf{w}) = w^TX^TXw - 2w^TX^Ty + y^Ty
$$


The middle term collapses from two cross terms into one because $w^TX^Ty$ and $y^TXw$ are both $1\times 1$ — plain numbers — and a number equals its own transpose, so the two are identical and add to $2w^TX^Ty$.

**Step 3: differentiate with respect to $\mathbf{w}$.** Using the two matrix-calculus rules from [Calculus](../01-math-foundations/02-calculus.md) — $\partial (w^TAw)/\partial \mathbf{w} = 2Aw$ for symmetric $\mathbf{A}$, and $\partial (w^Tc)/\partial \mathbf{w} = c$ — and noting $X^TX$ is symmetric:


$$
\nabla L(\mathbf{w}) = 2X^TXw - 2X^Ty
$$


The last term $y^Ty$ does not contain $\mathbf{w}$, so it differentiates to zero.

**Step 4: set the gradient to zero.** At the bottom of the bowl the surface is flat in every direction:


$$
2X^TXw - 2X^Ty = 0   \implies   X^TXw = X^Ty
$$


This equation, $X^TXw = X^Ty$, is **the normal equation**.

**Step 5: solve for $\mathbf{w}$.** If $X^TX$ is invertible, multiply both sides by its inverse:


$$
\mathbf{w} = (X^TX)^{-1}X^Ty
$$


**Step 6: sanity-check the shapes.** $\mathbf{X}$ is $(n, d+1)$, so $X^TX$ is $(d+1, d+1)$ — a small square matrix whose size depends on the number of *features*, not the number of examples. $X^Ty$ is $(d+1, 1)$. The product is $(d+1, 1)$: exactly one number per weight. Good.

Two things worth carrying away from this derivation. First, $X^TXw = X^Ty$ rearranges to $X^T(Xw - \mathbf{y}) = 0$, i.e. $X^Te = 0$: **every column of $\mathbf{X}$ is orthogonal to the residual vector.** The first column is all ones, so $\sum e_i = 0$ — that is why the residuals in the worked example summed to zero. Second, in practice nobody computes $(X^TX)^{-1}$ explicitly; you solve the linear system directly (`np.linalg.solve`, or a QR/SVD-based routine as scikit-learn does), which is faster and far more numerically stable.

**Worked example A: the normal equation on a 2-point dataset.** Take just two points, `(1, 3)` and `(3, 7)`.

**Step 1:** Build the design matrix and target vector.


$$
\mathbf{X} = [[1, 1],     \mathbf{y} = [3,
     [1, 3]]          7]
$$


**Step 2:** Compute $X^TX$. The top-left entry is the number of rows, `2`. The off-diagonals are $\sum x_i = 1 + 3 = 4$. The bottom-right is $\sum x_i^2 = 1 + 9 = 10$.


$$
X^TX = [[2, 4],
       [4, 10]]
$$


**Step 3:** Compute $X^Ty$. First entry is $\sum y_i = 3 + 7 = 10$; second is $\sum x_iy_i = 1(3) + 3(7) = 24$.


$$
X^Ty = [10, 24]
$$


**Step 4:** Invert $X^TX$. For a 2 \times 2 matrix `[[a,b],[c,d]]` the inverse is $(1/(ad-bc))\cdot [[d,-b],[-c,a]]$. Here $ad - bc = 2(10) - 4(4) = 20 - 16 = 4$.


$$
(X^TX)^{-1} = (1/4)[[10, -4],
                 [-4,  2]]
$$


**Step 5:** Multiply. $\mathbf{w} = (1/4)[[10,-4],[-4,2]] \cdot  [10, 24]$.

- First component: $(1/4)(10(10) + (-4)(24)) = (1/4)(100 - 96) = 1$
- Second component: $(1/4)((-4)(10) + 2(24)) = (1/4)(-40 + 48) = 2$

So $\mathbf{w} = [1, 2]$, meaning $\hat{y} = 2x + 1$. Check: at $\mathbf{x} = 1$, $\hat{y} = 3$ ✓; at $\mathbf{x} = 3$, $\hat{y} = 7$ ✓. With two points and two parameters the line passes exactly through both and the loss is zero — which is the point of the example. The machinery is right, but two points cannot tell you whether a line is a *good* description of anything. That takes more data than parameters.

**Worked example B: the normal equation on the 5-point bakery data.**

**Step 1:** $\mathbf{X}$ is the 5 \times 2 matrix from earlier, $\mathbf{y} = [2, 4, 5, 4, 5]$.

**Step 2:** Compute $X^TX$. Top-left is $n = 5$. Off-diagonals are $\sum x_i = 1+2+3+4+5 = 15$. Bottom-right is $\sum x_i^2 = 1+4+9+16+25 = 55$.


$$
X^TX = [[ 5, 15],
       [15, 55]]
$$


**Step 3:** Compute $X^Ty$. First entry $\sum y_i = 2+4+5+4+5 = 20$. Second entry $\sum x_iy_i = 1(2)+2(4)+3(5)+4(4)+5(5) = 2+8+15+16+25 = 66$.


$$
X^Ty = [20, 66]
$$


**Step 4:** Determinant: $5(55) - 15(15) = 275 - 225 = 50$. So


$$
(X^TX)^{-1} = (1/50)[[ 55, -15],
                  [-15,   5]]
$$


**Step 5:** Multiply out.

- Intercept: $(1/50)(55(20) + (-15)(66)) = (1/50)(1100 - 990) = 110/50 = 2.2$
- Slope: $(1/50)((-15)(20) + 5(66)) = (1/50)(-300 + 330) = 30/50 = 0.6$

So $\mathbf{w} = [2.2, 0.6]$ — precisely the line whose MSE of 0.48 we computed earlier, now confirmed to be the *best possible* line rather than a lucky guess. Every other line on this dataset has MSE greater than 0.48.

**When the normal equation is the wrong tool.** It requires inverting a $(d+1)\times (d+1)$ matrix, which costs roughly $O(d^3)$ time. At $d = 20$ features that is instant; at $d = 100,000$ (typical for text features) it is hopeless, and if two features are perfectly correlated $X^TX$ is singular and has no inverse at all. Both problems are why gradient descent, the slower-looking method, is what actually runs at scale.

### Gradient Descent for Linear Regression

The alternative to solving is walking. Start with arbitrary weights, compute which way is downhill, take a small step, repeat. The general algorithm is in [Optimization Basics](../01-math-foundations/04-optimization-basics.md); here is its specialization to MSE.

**Step 1: write the loss for a single parameter vector.**


$$
L(\mathbf{w}) = (1/n) \sum _i (w^Tx_i - y_i)^2
$$


**Step 2: differentiate with respect to one weight $w_j$.** By the chain rule, the derivative of $(w^Tx_i - y_i)^2$ is $2(w^Tx_i - y_i)$ times the derivative of the inside. The inside is $w_0x_i_0 + w_1x_i_1 + ... - y_i$, and only the $w_j$ term survives differentiation by $w_j$, leaving $x_{ij}$. So


$$
\partial L/\partial w_j = (2/n) \sum _i (\hat{y}_i - y_i)\cdot x_{ij}
$$


**Step 3: read what that formula says in words.** *The gradient for feature $j$ is the average residual, weighted by how large feature $j$ was on each example.* If the model over-predicts (positive residual) on examples where $x_j$ is large, the gradient is positive, and the update will decrease $w_j$. That is exactly the correction you would make by hand.

**Step 4: stack all $d+1$ partial derivatives into one vector.**


$$
\nabla L(\mathbf{w}) = (2/n) X^T(Xw - \mathbf{y})
$$


**Step 5: write the update rule**, with learning rate $\alpha $:


$$
\mathbf{w} \leftarrow  \mathbf{w} - \alpha \nabla L(\mathbf{w}) = \mathbf{w} - \alpha (2/n)X^T(Xw - \mathbf{y})
$$


**Step 6: note the connection to the normal equation.** Gradient descent stops moving when $\nabla \mathbf{L} = 0$, which is $X^T(Xw - \mathbf{y}) = 0$ — the normal equation again. The two methods are not different answers; they are different routes to the same point.

**Worked example: two full gradient descent steps on the bakery data.** Start at $\mathbf{w} = [0, 0]$ (predicting zero loaves regardless of flour) with $\alpha  = 0.05$.

**Step 1: initial loss.** All predictions are 0, so residuals are $-\mathbf{y} = [-2, -4, -5, -4, -5]$, squares are `4, 16, 25, 16, 25`, and $MSE = 86/5 = 17.2$.

**Step 2: gradient of the intercept.** $\partial \mathbf{L}/\partial w_0 = (2/5) \sum  e_i \cdot  1 = (2/5)(-2 -4 -5 -4 -5) = (2/5)(-20) = -8$.

**Step 3: gradient of the slope.** $\partial \mathbf{L}/\partial w_1 = (2/5) \sum  e_ix_i = (2/5)((-2)(1) + (-4)(2) + (-5)(3) + (-4)(4) + (-5)(5)) = (2/5)(-2 -8 -15 -16 -25) = (2/5)(-66) = -26.4$.

**Step 4: update.** Both gradients are negative — the loss decreases if we increase both parameters, which makes sense since we are under-predicting everywhere.

- $w_0 = 0 - 0.05(-8) = 0.4$
- $w_1 = 0 - 0.05(-26.4) = 1.32$

**Step 5: check the loss went down.** New predictions $0.4 + 1.32x$ are `1.72, 3.04, 4.36, 5.68, 7.00`. Residuals $\hat{y} - \mathbf{y}$ are $-0.28, -0.96, -0.64, 1.68, 2.00$. Squares: `0.0784, 0.9216, 0.4096, 2.8224, 4.0000`, summing to `8.232`. $MSE = 8.232/5 = 1.6464$. Down from 17.2 — a huge first step, because we started far away.

**Step 6: one more iteration**, to see the overshoot correct itself. Now $\sum e_i = -0.28 - 0.96 - 0.64 + 1.68 + 2.00 = 1.80$, so $\partial \mathbf{L}/\partial w_0 = (2/5)(1.80) = 0.72$. And $\sum e_ix_i = (-0.28)(1) + (-0.96)(2) + (-0.64)(3) + (1.68)(4) + (2.00)(5) = -0.28 - 1.92 - 1.92 + 6.72 + 10.00 = 12.60$, so $\partial \mathbf{L}/\partial w_1 = (2/5)(12.60) = 5.04$. The slope gradient is now *positive*: step 1 overshot the slope past 0.6, and the algorithm is pulling it back.

- $w_0 = 0.4 - 0.05(0.72) = 0.364$
- $w_1 = 1.32 - 0.05(5.04) = 1.068$

Loss check: predictions `1.432, 2.500, 3.568, 4.636, 5.704`; residuals $-0.568, -1.500, -1.432, 0.636, 0.704$; squares `0.322624, 2.250000, 2.050624, 0.404496, 0.495616`, sum `5.52336`, $MSE = 1.104672$. Down again, from 1.6464 to 1.1047. Continue for a few hundred iterations and $\mathbf{w}$ creeps to `[2.2, 0.6]` — the normal-equation answer. (This dataset converges slowly because the feature is not standardized; the from-scratch section below shows why scaling matters.)

### Assumptions of Linear Regression

Linear regression will happily fit any numbers you hand it. Whether the fit *means* anything depends on assumptions that are rarely all true and are worth stating plainly.

- **Linearity.** The true relationship between features and target is (approximately) a straight line / flat plane. If the truth is a curve, the model is biased no matter how much data you collect — the underfitting case from [Bias, Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md). The standard fix is to add transformed features ($\mathbf{x}^2$, $\log  \mathbf{x}$, interaction terms $x_1x_2$); the model stays *linear in the weights*, which is all the math requires, while the fitted curve bends.
- **Independence of errors.** Knowing one example's residual tells you nothing about the next one's. Time series violate this constantly (today's error looks like yesterday's), which is why plain linear regression on stock prices produces confident nonsense.
- **Homoscedasticity** — constant error variance. The spread of residuals should not grow with the prediction. If predicting house prices is accurate to ±$5k for cheap houses and ±$200k for mansions, the model has been talked into caring far more about mansions than you intended. Regressing on $\log (price)$ is the usual repair.
- **No perfect multicollinearity.** No feature is an exact linear combination of others. Include both "height in cm" and "height in inches" and $X^TX$ is singular, the inverse does not exist, and the individual weights become meaningless (predictions may still be fine). Ridge regression, which adds $\lambda \mathbf{I}$ to $X^TX$, fixes this by construction.
- **Normally distributed errors** — only needed for the *inference* machinery (p-values, confidence intervals), not for the point predictions. If you only want predictions and evaluate them on held-out data, you can ignore this one.

The pragmatic reading: assumptions 1 and 2 affect whether your predictions are any good; 3, 4 and 5 affect whether the *coefficients* can be interpreted and trusted. Know which you actually need.

## Where This Is Used in Machine Learning

**As the baseline that must be beaten.** Before any team ships a gradient-boosted model or a neural network for a regression problem, someone fits a linear regression. If the fancy model does not clearly beat it on held-out data, the fancy model does not ship. A surprising fraction of "the deep model isn't working" investigations end with the discovery that it never beat the linear baseline.

**As the building block of neural networks.** A single neuron computes $activation(w^Tx + b)$. Strip the activation and you have exactly this chapter's hypothesis. A dense layer is a stack of linear regressions sharing an input; Part 4's [Perceptron and MLP](../04-neural-networks/01-perceptron-and-mlp.md) starts here and adds a nonlinearity. Everything in this chapter — the MSE loss, the gradient $(2/n)X^Te$, the update rule — reappears unchanged as the last layer of a deep regression model.

**Where interpretability is mandatory.** Clinical risk scores, credit models, insurance pricing, and econometrics use linear models because a regulator can be shown the coefficients. "Each additional year of age raises the predicted premium by $34" is auditable in a way that a forest of 500 trees is not.

**In feature engineering and diagnostics.** Fitting a linear model and inspecting which coefficients are large (after standardizing features so the scales are comparable — see [Data, Features and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md)) is a fast, cheap way to learn which features carry signal before investing in a heavier model.

**Regularized variants everywhere.** Plain OLS is rarely used unmodified in production. **Ridge** adds $\lambda \|\mathbf{w}\|^2$ to the loss, shrinking weights and curing multicollinearity; its normal equation becomes $\mathbf{w} = (X^TX + \lambda \mathbf{I})^{-1}X^Ty$, which is always invertible. **Lasso** adds $\lambda \|\mathbf{w}\|_1$, which drives some weights exactly to zero and thereby *selects* features. Both are one keyword away in scikit-learn and both are standard interview material.

**As the mathematical ancestor of nearly everything.** Logistic regression (next chapter) is this model with a squashing function on top. Softmax regression is that repeated per class. Linear layers, embedding lookups, and the value projections in a transformer are all $Wx + b$. Understanding what $X^T(Xw - \mathbf{y}) = 0$ means geometrically pays dividends for the rest of the book.

## Diagrams

**Diagram 1: the data, the fitted line, and the residuals.** This is the geometry of the bakery example. The line is $\hat{y} = 0.6x + 2.2$, and each point's residual is the vertical gap that least squares squares and sums.

```mermaid
flowchart TD
    subgraph DATA["The five observations"]
        P1["x=1, y=2<br/>predicted 2.8"]
        P2["x=2, y=4<br/>predicted 3.4"]
        P3["x=3, y=5<br/>predicted 4.0"]
        P4["x=4, y=4<br/>predicted 4.6"]
        P5["x=5, y=5<br/>predicted 5.2"]
    end
    LINE["FITTED LINE<br/>y-hat = 0.6x + 2.2<br/>slope 0.6 loaves per kg,<br/>intercept 2.2 loaves"]
    LINE --> P1
    LINE --> P2
    LINE --> P3
    LINE --> P4
    LINE --> P5
    P1 --> R1["residual +0.8<br/>line sits ABOVE the point<br/>squared: 0.64"]
    P2 --> R2["residual -0.6<br/>line sits BELOW the point<br/>squared: 0.36"]
    P3 --> R3["residual -1.0<br/>worst miss<br/>squared: 1.00"]
    P4 --> R4["residual +0.6<br/>squared: 0.36"]
    P5 --> R5["residual +0.2<br/>best fit<br/>squared: 0.04"]
    R1 --> SUM["Sum of residuals = 0<br/>always true when an intercept is fitted<br/><br/>Sum of SQUARED residuals = 2.40<br/>MSE = 2.40 / 5 = 0.48<br/>RMSE = 0.693 loaves"]
    R2 --> SUM
    R3 --> SUM
    R4 --> SUM
    R5 --> SUM
    SUM --> OPT["No other slope-intercept pair<br/>produces a smaller number.<br/>That is what least squares means."]
```

**Diagram 2: the loss surface is a bowl.** Every candidate line is a point in the $(b, w_1)$ plane; the height is its MSE. This traces a cross-section through the bowl by fixing $b = 2.2$ and varying the slope, showing that the loss rises quadratically on both sides of the optimum.

```mermaid
flowchart TD
    TOP["LOSS SURFACE L(b, w1) = MSE<br/>a 2-parameter quadratic, so the surface<br/>is a convex BOWL with exactly one bottom"]
    TOP --> S1["slope 0.0, b = 2.2<br/>predictions all 2.2<br/>MSE = 4.44"]
    TOP --> S2["slope 0.3, b = 2.2<br/>MSE = 1.47"]
    TOP --> S3["slope 0.6, b = 2.2<br/>MSE = 0.48  &lt;-- BOTTOM"]
    TOP --> S4["slope 0.9, b = 2.2<br/>MSE = 1.47"]
    TOP --> S5["slope 1.2, b = 2.2<br/>MSE = 4.44"]
    S1 --> WALL_L["climbing the LEFT wall:<br/>line too flat, under-predicts<br/>the high-flour days"]
    S2 --> WALL_L
    S3 --> FLOOR["THE MINIMUM<br/>gradient is zero in every direction<br/>X-transpose times residuals = 0"]
    S4 --> WALL_R["climbing the RIGHT wall:<br/>line too steep, over-predicts<br/>the high-flour days"]
    S5 --> WALL_R
    S3 --> SYM["The wall values are symmetric<br/>about the minimum -- 1.47 at both<br/>0.3 and 0.9, 4.44 at both 0.0 and 1.2 --<br/>because the loss is exactly quadratic in w1"]
    FLOOR --> WHY["Because the bowl is CONVEX there is<br/>exactly one flat point and it is the global<br/>minimum. No local minima to get stuck in --<br/>unlike the neural networks of Part 4."]
    WALL_L --> WHY
    WALL_R --> WHY
```

**Diagram 3: gradient descent walking down the bowl.** These are the actual iterates computed by hand above, starting from the origin with $\alpha  = 0.05$.

```mermaid
flowchart TD
    I0["ITERATION 0<br/>b = 0.000, w1 = 0.000<br/>MSE = 17.200<br/>model predicts 0 loaves for everything"]
    I0 --> G0["gradient = (-8.00, -26.40)<br/>both negative: raise both parameters"]
    G0 --> I1["ITERATION 1<br/>b = 0.400, w1 = 1.320<br/>MSE = 1.6464<br/>huge drop -- we started far away"]
    I1 --> G1["gradient = (+0.72, +5.04)<br/>slope gradient FLIPPED SIGN:<br/>step 1 overshot past 0.6, pull back"]
    G1 --> I2["ITERATION 2<br/>b = 0.364, w1 = 1.068<br/>MSE = 1.1047"]
    I2 --> DOTS["... a few hundred more iterations,<br/>each one smaller than the last because<br/>the gradient shrinks near the bottom ..."]
    DOTS --> IEND["CONVERGED<br/>b = 2.200, w1 = 0.600<br/>MSE = 0.4800"]
    IEND --> CHECK["Identical to the normal equation answer.<br/>Two different algorithms, one bowl,<br/>one bottom."]
    G0 -.->|"alpha too LARGE, say 0.2"| DIV["steps overshoot by more each time,<br/>MSE grows to inf, weights become NaN"]
    G0 -.->|"alpha too SMALL, say 0.0001"| SLOW["correct direction, thousands of<br/>iterations to arrive"]
```

## From-Scratch Implementation

Linear regression by gradient descent in pure NumPy — no scikit-learn, no autodiff. Every line of this maps onto a step derived above.

```python
import numpy as np

rng = np.random.default_rng(0)

# --- synthetic data: the true rule is y = 3 + 2x, plus noise -----------
n = 100
x = rng.uniform(0, 5, size=n)
y = 3.0 + 2.0 * x + rng.normal(0, 0.5, size=n)

X = np.column_stack([np.ones(n), x])       # design matrix, shape (100, 2)


def mse(X, y, w):
    """Mean squared error of the linear model X @ w against targets y."""
    residuals = X @ w - y
    return float(np.mean(residuals ** 2))


def gradient(X, y, w):
    """Gradient of the MSE with respect to w:  (2/n) X^T (Xw - y)."""
    n = X.shape[0]
    return (2.0 / n) * (X.T @ (X @ w - y))


def fit_gradient_descent(X, y, lr=0.05, epochs=200):
    w = np.zeros(X.shape[1])               # start at the origin
    history = []
    for _ in range(epochs):
        history.append((mse(X, y, w), w.copy()))
        w = w - lr * gradient(X, y, w)     # the whole algorithm, one line
    return w, history


w_gd, history = fit_gradient_descent(X, y, lr=0.05, epochs=200)

print("epoch      loss        b       w1")
for epoch in [0, 1, 2, 5, 10, 50, 100, 199]:
    loss, w_at = history[epoch]
    print(f"{epoch:5d}  {loss:9.4f}  {w_at[0]:7.4f}  {w_at[1]:7.4f}")

print()
print(f"gradient descent: b = {w_gd[0]:.4f}, w1 = {w_gd[1]:.4f}, MSE = {mse(X, y, w_gd):.4f}")

# --- closed form, for comparison ---------------------------------------
w_exact = np.linalg.solve(X.T @ X, X.T @ y)
print(f"normal equation : b = {w_exact[0]:.4f}, w1 = {w_exact[1]:.4f}, MSE = {mse(X, y, w_exact):.4f}")

# --- the five-point example worked by hand earlier in the chapter -------
xs = np.array([1.0, 2, 3, 4, 5])
ys = np.array([2.0, 4, 5, 4, 5])
Xs = np.column_stack([np.ones(5), xs])
w_small = np.linalg.solve(Xs.T @ Xs, Xs.T @ ys)
print(f"\n5-point example : b = {w_small[0]:.4f}, w1 = {w_small[1]:.4f}, MSE = {mse(Xs, ys, w_small):.4f}")
```

Output:


$$
epoch      loss        b       w1
    0    80.5922   0.0000   0.0000
    1     1.6471   0.8443   2.7710
    2     1.3188   0.8446   2.5916
    5     1.1844   0.9840   2.5618
   10     0.9976   1.1928   2.5022
   50     0.3671   2.2457   2.2014
  100     0.2498   2.7453   2.0586
  199     0.2352   2.9676   1.9951

gradient descent: b = 2.9682, w1 = 1.9949, MSE = 0.2352
normal equation : b = 2.9963, w1 = 1.9869, MSE = 0.2350

5-point example : b = 2.2000, w1 = 0.6000, MSE = 0.4800
$$


**Reading the output.** Three things are worth noticing, and they are the practical lessons of the whole chapter.

1. **The first step does almost all the work.** Loss falls from 80.59 to 1.65 in one iteration, because starting at $\mathbf{w} = [0, 0]$ is very far from the answer and the gradient there is enormous. The remaining 199 iterations grind out the last 1.4 units of loss. This shape — a cliff then a long tail — is what every real training curve looks like, and it is why loss plots are usually drawn on a log scale.
2. **The slope converges fast, the intercept slowly.** By epoch 1, `w1` is already 2.77 (true value 2.0); the intercept is still at 0.84 and does not reach 3.0 even after 200 epochs. The cause is scale: the intercept's feature is always `1`, while $\mathbf{x}$ ranges over `[0, 5]`, so the loss surface is a long narrow valley rather than a round bowl, and gradient descent zig-zags along it. Standardizing $\mathbf{x}$ to mean 0 and standard deviation 1 makes the valley round and both parameters converge at the same rate. **This is the single most common cause of "my model trains too slowly."**
3. **Gradient descent has not fully converged, and it does not matter.** Its final MSE is 0.2352 versus the closed form's 0.2350 — a difference in the fourth decimal, invisible in any prediction you would make. Chasing the exact optimum of the *training* loss is rarely worth it; the gap to the true parameters (3.0 and 2.0) is dominated by the noise in the data, not by the optimizer.

And the 5-point block confirms the by-hand arithmetic: $b = 2.2$, $w_1 = 0.6$, $MSE = 0.48$, exactly as derived.

## Library Implementation

The same problem in scikit-learn. Note that `LinearRegression` fits the intercept itself, so you do **not** prepend a column of ones — a classic source of a silently duplicated intercept.

```python
import numpy as np
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score

rng = np.random.default_rng(0)                    # same seed, same data
n = 100
x = rng.uniform(0, 5, size=n)
y = 3.0 + 2.0 * x + rng.normal(0, 0.5, size=n)
X = x.reshape(-1, 1)          # sklearn wants a 2D array of shape (n, features)

model = LinearRegression()    # fit_intercept=True by default: no ones column
model.fit(X, y)

print(f"intercept b  = {model.intercept_:.4f}   (true value 3.0)")
print(f"slope    w1  = {model.coef_[0]:.4f}   (true value 2.0)")

pred = model.predict(X)
print(f"MSE          = {mean_squared_error(y, pred):.4f}")
print(f"R^2          = {r2_score(y, pred):.4f}")

# predicting a new point
print(f"prediction at x = 2.5: {model.predict([[2.5]])[0]:.4f}")

# --- the same fit done by iteration, to show they agree ----------------
sgd = SGDRegressor(loss="squared_error", penalty=None,
                   learning_rate="constant", eta0=0.01,
                   max_iter=5000, tol=1e-6, random_state=0)
sgd.fit(X, y)
print(f"\nSGDRegressor : b = {sgd.intercept_[0]:.4f}, w1 = {sgd.coef_[0]:.4f}")

# --- the five-point example ------------------------------------------
xs = np.array([1.0, 2, 3, 4, 5]).reshape(-1, 1)
ys = np.array([2.0, 4, 5, 4, 5])
small = LinearRegression().fit(xs, ys)
print(f"5-point fit  : b = {small.intercept_:.4f}, w1 = {small.coef_[0]:.4f}")
```

Output:


$$
intercept b  = 2.9963   (true value 3.0)
slope    w1  = 1.9869   (true value 2.0)
MSE          = 0.2350
R^2          = 0.9747
prediction at \mathbf{x} = 2.5: 7.9636

SGDRegressor : b = 2.9548, w1 = 1.9761
5-point fit  : b = 2.2000, w1 = 0.6000
$$


**Reading the output.** `LinearRegression` reproduces the from-scratch normal equation to every printed digit (2.9963 / 1.9869), which is the point: the library is not doing anything you have not just implemented. It uses an SVD-based least-squares solver rather than forming $(X^TX)^{-1}$, so it degrades gracefully when features are collinear instead of crashing. $R^2 = 0.9747$ says the model explains 97.5% of the variance in $\mathbf{y}$; the missing 2.5% is the noise we injected and no model could recover it.

`SGDRegressor` is the library's iterative solver — the same algorithm as the from-scratch code — and it lands at $2.9548 / 1.9761$, close but not identical, for exactly the reason discussed above: unstandardized features. In practice you would wrap it in a `Pipeline` with `StandardScaler`, which is the only way `SGDRegressor` is meant to be used. Reach for it when the data does not fit in memory ($partial_{fit}$ streams mini-batches) and for `LinearRegression` in essentially every other case.

Three variants you should know by name, each a one-line substitution:

- $Ridge(alpha=1.0)$ — L2 penalty, shrinks weights, cures collinearity.
- $Lasso(alpha=0.1)$ — L1 penalty, zeroes out weights, performs feature selection.
- $ElasticNet(alpha=0.1, l1_ratio=0.5)$ — a blend of both.

All three require standardized features, since the penalty is applied to the raw coefficient magnitudes and a feature measured in millimetres would otherwise be penalized a thousand times less than the same feature in metres.

## Exercises

1. **Hand-derive the normal-equation solution for a 3-point dataset.** The points are `(1, 1)`, `(2, 2)`, `(3, 6)`. Fit $\hat{y} = w_1x + w_0$ by computing $\mathbf{X}$, $X^TX$, $X^Ty$, $(X^TX)^{-1}$, and finally $\mathbf{w}$. Then compute the residuals, verify they sum to zero, and compute the MSE.

   **Answer.**

   *Step 1 — design matrix.* Prepend a column of ones:
   
$$
\mathbf{X} = [[1, 1],      \mathbf{y} = [1,
        [1, 2],           2,
        [1, 3]]           6]
$$


   *Step 2 — $X^TX$.* Top-left is $n = 3$. Off-diagonals are $\sum \mathbf{x} = 1 + 2 + 3 = 6$. Bottom-right is $\sum x^2 = 1 + 4 + 9 = 14$.
   
$$
X^TX = [[3, 6],
          [6, 14]]
$$


   *Step 3 — $X^Ty$.* First entry $\sum \mathbf{y} = 1 + 2 + 6 = 9$. Second entry $\sum xy = 1(1) + 2(2) + 3(6) = 1 + 4 + 18 = 23$.
   
$$
X^Ty = [9, 23]
$$


   *Step 4 — invert.* Determinant $= 3(14) - 6(6) = 42 - 36 = 6$. So
   
$$
(X^TX)^{-1} = (1/6)[[14, -6],
                    [-6,  3]]
$$


   *Step 5 — multiply.*
   - $w_0 = (1/6)(14(9) + (-6)(23)) = (1/6)(126 - 138) = -12/6 = -2$
   - $w_1 = (1/6)((-6)(9) + 3(23)) = (1/6)(-54 + 69) = 15/6 = 2.5$

   The fitted line is $\hat{y} = 2.5x - 2$.

   *Step 6 — residuals.* Predictions are `0.5, 3.0, 5.5`. Residuals $\hat{y} - \mathbf{y}$ are $-0.5, +1.0, -0.5$. They sum to `0` ✓, and $\sum  e_ix_i = -0.5(1) + 1.0(2) - 0.5(3) = -0.5 + 2.0 - 1.5 = 0$ ✓ — both orthogonality conditions hold, confirming the solution.

   *Step 7 — MSE.* $(0.25 + 1.00 + 0.25)/3 = 1.5/3 = 0.5$.

   Note the negative intercept: at zero flour the model predicts $-2$ loaves, which is physically nonsense. Extrapolating a linear model outside the range of its training data is where most linear-regression disasters come from.

2. **Why does the sum of residuals equal zero whenever an intercept is fitted, and what happens if you drop the intercept?** Answer in terms of the normal equation, then verify numerically on the dataset from Exercise 1 fitted *without* an intercept.

   **Answer.** The normal equation $X^TXw = X^Ty$ rearranges to $X^T(Xw - \mathbf{y}) = 0$, i.e. $X^Te = 0$ where $e$ is the residual vector. This says each *column* of $\mathbf{X}$ has zero dot product with $e$. When an intercept is fitted, the first column is all ones, so that condition reads $\sum _i e_i \cdot  1 = 0$ — the residuals must sum to zero. It is not a property of the data; it is a consequence of having a parameter whose only job is to shift everything up or down. If the residuals summed to +3, shifting the intercept down would reduce the loss, so you would not be at the optimum.

   Drop the intercept and the guarantee vanishes. Fitting $\hat{y} = w_1x$ on `(1,1), (2,2), (3,6)` means minimizing $\sum (w_1x_i - y_i)^2$, whose single normal equation is $w_1\sum x^2 = \sum xy$, giving $w_1 = 23/14 \approx  1.642857$. Predictions: `1.642857, 3.285714, 4.928571`. Residuals: $+0.642857, +1.285714, -1.071429$, which sum to $+0.857143$, not zero. The remaining orthogonality condition still holds: $\sum e_ix_i = 0.642857 + 2.571429 - 3.214286 = 0$ ✓. MSE is $(0.413265 + 1.653061 + 1.147959)/3 = 3.214286/3 \approx  1.0714$, more than double the with-intercept fit of 0.5 — as it must be, since the intercept-free model is a strictly smaller hypothesis class.

3. **Squared versus absolute loss under an outlier.** You have four points: `(1, 1)`, `(2, 2)`, `(3, 3)`, `(4, 20)`. The fourth is a data-entry error (someone typed 20 instead of 4). (a) Fit the least-squares line and report its slope. (b) Explain, without computing it exactly, what a model minimizing *absolute* error would do differently. (c) Name two practical fixes.

   **Answer.**

   *(a)* $n = 4$, $\sum \mathbf{x} = 10$, $\sum x^2 = 30$, $\sum \mathbf{y} = 26$, $\sum xy = 1(1) + 2(2) + 3(3) + 4(20) = 1 + 4 + 9 + 80 = 94$. Using the two-parameter formulas: $slope = (n\sum xy - \sum \mathbf{x}\sum \mathbf{y})/(n\sum x^2 - (\sum \mathbf{x})^2) = (4(94) - 10(26))/(4(30) - 100) = (376 - 260)/20 = 116/20 = 5.8$. Intercept $= (\sum \mathbf{y} - slope\cdot \sum \mathbf{x})/n = (26 - 58)/4 = -8$. So $\hat{y} = 5.8x - 8$. Without the outlier the first three points give a perfect $\hat{y} = \mathbf{x}$, slope 1. **One bad point in four multiplied the slope by nearly six.**

   *(b)* Absolute (L1) loss grows linearly with the residual instead of quadratically, so the outlier's influence does not compound. The L1-optimal line would stay close to $\hat{y} = \mathbf{x}$, accept a residual of roughly 16 on the outlier, and fit the three good points nearly exactly — because moving the line one unit toward the outlier costs three units of error on the good points and saves only one on the bad one. Least squares makes the opposite trade because it is comparing *squared* quantities, where the single large residual dominates the sum.

   *(c)* Either (i) detect and remove or cap the outlier during preprocessing — see [Data, Features and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md) — or (ii) use a robust loss: `HuberRegressor` (quadratic near zero, linear in the tails) or `QuantileRegressor` (pure L1) in scikit-learn. Transforming the target with $\log $ also compresses large values and often helps.

4. **Coding exercise: implement ridge regression from scratch and observe the shrinkage.** Write a function $ridge_{fit}(\mathbf{X}, \mathbf{y}, lam)$ that returns $\mathbf{w} = (X^TX + \lambda \mathbf{I})^{-1}X^Ty$ using the closed form, apply it to two nearly identical (collinear) features, and print the coefficients for $\lambda  = 0, 0.01, 0.1, 1, 10$. Explain what you see.

   **Answer.**

   ```python
   import numpy as np

   rng = np.random.default_rng(7)
   n = 50
   x1 = rng.normal(0, 1, n)
   x2 = x1 + rng.normal(0, 0.005, n)    # nearly a duplicate of x1
   y = 3 * x1 + 2.0 + rng.normal(0, 0.1, n)
   X = np.column_stack([np.ones(n), x1, x2])

   def ridge_fit(X, y, lam):
       """Closed-form ridge: w = (X^T X + lam*I)^-1 X^T y, intercept unpenalized."""
       d = X.shape[1]
       penalty = lam * np.eye(d)
       penalty[0, 0] = 0.0              # do NOT shrink the intercept
       return np.linalg.solve(X.T @ X + penalty, X.T @ y)

   print(f"{'lambda':>8}  {'b':>8}  {'w1':>8}  {'w2':>8}  {'w1+w2':>8}  {'train MSE':>9}")
   for lam in [0.0, 0.01, 0.1, 1.0, 10.0]:
       w = ridge_fit(X, y, lam)
       resid = X @ w - y
       print(f"{lam:8.2f}  {w[0]:8.4f}  {w[1]:8.4f}  {w[2]:8.4f}  "
             f"{w[1] + w[2]:8.4f}  {np.mean(resid ** 2):9.5f}")
   ```

   Output:

   
$$
lambda         b        w1        w2     w1+w2  train MSE
       0.00    1.9891    6.0055   -2.9969    3.0086    0.00799
       0.01    1.9905    1.6982    1.3111    3.0093    0.00832
       0.10    1.9895    1.5233    1.4827    3.0059    0.00836
       1.00    1.9795    1.4881    1.4837    2.9718    0.00948
      10.00    1.8909    1.3349    1.3341    2.6689    0.09931
$$


   What to read from it. At $\lambda  = 0$ (plain OLS) the two coefficients are wild — $+6.01$ and $-3.00$ — even though their *sum* is a sensible 3.01 and the fit itself is excellent (MSE 0.008). With $x1 \approx  x2$, the loss depends almost entirely on $w1 + w2$, so the individual values are nearly unconstrained and get set by whatever microscopic noise distinguishes the two columns. Any attempt to interpret them ("feature 2 hurts the prediction!") would be nonsense, and re-running with different noise would produce completely different coefficients. The moment $\lambda $ becomes nonzero the penalty $w1^2 + w2^2$ breaks the tie, preferring the split that minimizes the squared norm — which, for a fixed sum, is the equal split. By $\lambda  = 0.1$ the two coefficients are $1.52 / 1.48$, stable and interpretable, at a cost of 0.0004 in training MSE. Push $\lambda $ higher and the *sum* itself starts shrinking below its true value of 3 (2.97 at $\lambda  = 1$, 2.67 at $\lambda  = 10$, with training MSE up more than tenfold): that is deliberate **shrinkage**, trading bias for variance exactly as described in [Bias, Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md). Note that training MSE rises monotonically with $\lambda $ and so is *not* the number to select on — choose $\lambda $ by cross-validation on held-out data (`RidgeCV` does this for you). Note also that the intercept is deliberately left unpenalized: shrinking it toward zero would bias every prediction toward zero for no benefit.

## Key Takeaways

- **Linear regression predicts $\hat{y} = w^Tx$** after the bias trick (prepend a constant-1 feature). All `n` predictions at once are the single matrix product `Xw`, where $\mathbf{X}$ is the $(n, d+1)$ design matrix.
- **Least squares minimizes $MSE = (1/n)\|Xw - \mathbf{y}\|^2$.** Squaring removes signs, punishes large errors disproportionately, and — decisively — makes the loss a smooth convex bowl with a closed-form minimum. Absolute error has none of the third property.
- **The normal equation is $X^TXw = X^Ty$, solved as $\mathbf{w} = (X^TX)^{-1}X^Ty$.** It comes from expanding the loss, differentiating to $\nabla \mathbf{L} = 2X^TXw - 2X^Ty$, and setting that to zero. On the bakery data $X^TX = [[5,15],[15,55]]$ and $X^Ty = [20,66]$ give $\mathbf{w} = [2.2, 0.6]$ with MSE 0.48.
- **$X^T(Xw - \mathbf{y}) = 0$ is the geometric content of the solution:** every feature column is orthogonal to the residuals. Since the intercept's column is all ones, **fitted residuals always sum to zero** — a free correctness check on any implementation.
- **Gradient descent gives the same answer by walking.** The gradient is $(2/n)X^T(Xw - \mathbf{y})$ — the average residual weighted by each feature — and the update is $\mathbf{w} \leftarrow  \mathbf{w} - \alpha \nabla \mathbf{L}$. On the bakery data from `[0,0]` with $\alpha  = 0.05$: MSE falls 17.2 → 1.6464 → 1.1047, and the slope's gradient flips sign at step 2 as it corrects an overshoot.
- **Use the normal equation for small $d$, gradient descent for large $d$ or large `n`.** Inverting $X^TX$ costs $O(d^3)$ and fails outright on perfectly collinear features; gradient descent costs $O(nd)$ per step and does not care.
- **Standardize your features.** Unstandardized inputs make the loss surface a long narrow valley, and gradient descent crawls along it — visible in the from-scratch output where the slope converges in one epoch and the intercept has not arrived after 200.
- **The assumptions that affect predictions are linearity and independence of errors.** Homoscedasticity, no-perfect-multicollinearity, and normal errors matter for interpreting *coefficients* and computing confidence intervals, not for point prediction accuracy.
- **Least squares is fragile to outliers** by construction — one point in four moved the fitted slope from 1 to 5.8 in Exercise 3. Use Huber or quantile regression, or clean the data.
- **Ridge ($+\lambda \|\mathbf{w}\|^2$) and Lasso ($+\lambda \|\mathbf{w}\|_1$) are the versions you actually deploy.** Ridge makes $X^TX + \lambda \mathbf{I}$ always invertible and splits weight sensibly among correlated features; Lasso zeroes weights and selects features. Both need standardized inputs and a cross-validated $\lambda $.
- **This chapter is the base case for the rest of the book.** Add a sigmoid and you get logistic regression; add a nonlinearity and stack it and you get a neural network. The MSE loss and the gradient $(2/n)X^Te$ reappear verbatim in the regression head of every deep model.

## Further Reading

- **Gareth James et al., *An Introduction to Statistical Learning*, Chapter 3** — the best first treatment of linear regression anywhere: simple and multiple regression, interpreting coefficients, interaction terms, and a careful discussion of what the assumptions buy you. Free online.
- **Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, Chapter 3** — the same material at research level, including the geometry of least squares as an orthogonal projection onto the column space of $\mathbf{X}$, and the full development of ridge, lasso and subset selection. Free online.
- **Gilbert Strang, *Introduction to Linear Algebra*, chapter on projections and least squares** — where the normal equation comes from if you approach it geometrically rather than by calculus: `Xw` is the projection of $\mathbf{y}$ onto the column space, and the residual is what is left over, necessarily orthogonal to that space. Strang's MIT 18.06 lectures cover this in one memorable hour.
- **The scikit-learn User Guide, section 1.1 ("Linear Models")** — the practical catalogue: OLS, ridge, lasso, elastic net, least-angle regression, Huber and quantile regression, plus notes on which solver is used for each and when it matters.
- **The Gauss-Markov theorem** — the named result stating that among all *unbiased* estimators that are linear in $\mathbf{y}$, least squares has the smallest variance. Worth knowing by name for interviews; the important nuance is the word "unbiased", since ridge is biased and frequently beats OLS on held-out error anyway. Any graduate econometrics text (Wooldridge, *Introductory Econometrics*, Chapter 3) states and proves it.
- **Frank Anscombe, "Graphs in Statistical Analysis" (1973)** — the source of Anscombe's quartet: four datasets with identical means, variances, correlations and fitted regression lines that look completely different when plotted. Fifteen minutes with it will permanently cure any temptation to trust summary statistics without a scatter plot.
