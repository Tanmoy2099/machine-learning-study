# Formula Cheatsheet

A lookup reference for every named formula introduced in this book. Each entry gives the formula in the notation the chapter itself uses, a one-line description, and a link back to the exact chapter section where it was derived and worked step by step. This appendix does not re-derive anything — for the derivation, worked numeric example, and code, follow the link.

## Part 1: Math Foundations

### Linear Algebra
- **Transpose** — `A^T` — flips a matrix's rows into columns; used to write dot products as `x^T y` — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#scalars-vectors-matrices-and-tensors)
- **Summation Notation** — `Σ_{i=1}^{n} v_i` — compact notation for a running total — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#summation-notation)
- **Vector Addition** — `w_i = u_i + v_i` for `i = 1, ..., n` — adds two same-dimension vectors component-wise — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#vector-addition)
- **Scalar Multiplication** — `(c v)_i = c · v_i` — multiplies every component of a vector by a scalar — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#scalar-multiplication)
- **Dot Product** — `u · v = Σ_{i=1}^{n} u_i v_i = u^T v = ||u|| ||v|| cos θ` — collapses two vectors into one scalar measuring alignment — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#the-dot-product)
- **Matrix Multiplication** — `C_ij = Σ_{k=1}^{n} A_ik B_kj`, shape rule `(m×n)(n×p) → (m×p)` — a grid of dot products representing composition of linear transformations — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#matrix-multiplication)
- **Identity Matrix** — `A I = I A = A` — the matrix equivalent of the number 1 — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#the-identity-matrix)
- **Matrix Inverse (2×2)** — `A A^{-1} = I`, `det(A) = ad − bc`, `A^{-1} = (1/(ad−bc)) [[d, −b], [−c, a]]` — the transformation that undoes A — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#the-matrix-inverse)
- **L2 Norm (Euclidean)** — `||v||_2 = sqrt(Σ_{i=1}^{n} v_i^2)` — straight-line length of a vector; basis of Ridge regularization — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#norms-measuring-the-size-of-a-vector)
- **L1 Norm (Manhattan)** — `||v||_1 = Σ_{i=1}^{n} |v_i|` — grid-walk length of a vector; basis of Lasso regularization — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#norms-measuring-the-size-of-a-vector)
- **Eigenvalue Equation** — `A v = λ v` (`v ≠ 0`), via `det(A − λI) = 0` — the directions a matrix stretches without rotating, and the stretch factor — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#eigenvalues-and-eigenvectors)

### Calculus
- **Slope** — `slope = (y_2 − y_1) / (x_2 − x_1)` — steepness of a straight line — [Calculus](../01-math-foundations/02-calculus.md#slope-the-idea-behind-the-derivative)
- **Limit Definition of the Derivative** — `f'(x) = lim_{h → 0} (f(x + h) − f(x)) / h` — instantaneous rate of change / slope of the tangent line — [Calculus](../01-math-foundations/02-calculus.md#the-limit-definition-of-the-derivative)
- **Power Rule** — `if f(x) = x^n then f'(x) = n · x^(n−1)` — shortcut for differentiating polynomials — [Calculus](../01-math-foundations/02-calculus.md#the-power-rule)
- **Product Rule** — `if f(x) = u(x) v(x) then f'(x) = u'(x)v(x) + u(x)v'(x)` — differentiates a product of two functions — [Calculus](../01-math-foundations/02-calculus.md#the-product-rule)
- **Chain Rule** — `if y = f(g(x)) then dy/dx = f'(g(x)) · g'(x)` — differentiates composed functions; the basis of backpropagation — [Calculus](../01-math-foundations/02-calculus.md#the-chain-rule)
- **Sigmoid Derivative** — `σ'(x) = σ(x)(1 − σ(x))`, `σ(x) = 1/(1+e^{−x})` — derivative of sigmoid via the chain rule; source of vanishing gradients — [Calculus](../01-math-foundations/02-calculus.md#the-chain-rule)
- **Partial Derivative** — `∂f/∂x = lim_{h→0} (f(x + h, y) − f(x, y)) / h` — derivative w.r.t. one input, holding others fixed — [Calculus](../01-math-foundations/02-calculus.md#partial-derivatives)
- **Gradient** — `∇f = [∂f/∂x_1, ..., ∂f/∂x_n]` — the vector of all partial derivatives — [Calculus](../01-math-foundations/02-calculus.md#the-gradient)
- **Directional Derivative / Steepest Ascent** — `∇f · d = ||∇f|| ||d|| cos θ` — proves the gradient points in the direction of steepest increase — [Calculus](../01-math-foundations/02-calculus.md#why-the-gradient-points-uphill-steepest-ascent)

### Probability and Statistics
- **Probability Axioms** — `0 ≤ P(A) ≤ 1`, `P(S) = 1`, `P(A or B) = P(A) + P(B)` (mutually exclusive) — the defining rules of probability — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#basic-vocabulary)
- **Bernoulli PMF** — `P(X = x) = p^x (1 − p)^(1−x)` — probability of a single yes/no trial; underlies binary cross-entropy — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#the-bernoulli-distribution)
- **Binomial PMF** — `P(X = k) = C(n, k) p^k (1 − p)^(n−k)` — probability of exactly k successes in n independent trials — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#the-binomial-distribution)
- **Gaussian (Normal) PDF** — `p(x) = (1 / (σ√(2π))) e^(−(x−μ)²/(2σ²))` — the bell-curve density parameterized by mean μ and standard deviation σ — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#the-gaussian-normal-distribution)
- **Expectation** — `E[X] = Σ_x x · P(X = x)` — the long-run average value of a random variable — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#expectation)
- **Variance** — `Var(X) = E[(X − μ)²] = E[X²] − (E[X])²` — average squared distance from the mean — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#variance-and-standard-deviation)
- **Conditional Probability** — `P(A | B) = P(A and B) / P(B)` — probability of A given B has occurred — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#conditional-probability)
- **Bayes' Theorem** — `P(A | B) = (P(B | A) · P(A)) / P(B)` — converts prior and likelihood into a posterior — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#bayes-theorem)
- **Sample Mean** — `x̄ = (1/n) Σ_{i=1}^{n} x_i` — the ordinary average of a finite sample — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#population-versus-sample-statistics)
- **Sample Variance (Bessel's Correction)** — `s² = (1/(n−1)) Σ_{i=1}^{n} (x_i − x̄)²` — variance estimate correcting for sample bias via `n−1` — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#population-versus-sample-statistics)
- **Covariance** — `Cov(X, Y) = (1/(n−1)) Σ_{i=1}^{n} (x_i − x̄)(y_i − ȳ)` — measures how two variables move together — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#covariance-and-correlation)
- **Pearson Correlation Coefficient** — `r = Cov(X, Y) / (s_X s_Y)` — unitless measure of linear association, in [-1, 1] — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#covariance-and-correlation)

### Optimization Basics
- **Mean Squared Error** — `L(w) = (1/n) Σ_{i=1}^{n} (y_i − ŷ_i)²` — example loss function measuring average squared prediction error — [Optimization Basics](../01-math-foundations/04-optimization-basics.md#objective-functions-and-loss-functions)
- **Gradient Descent Update Rule** — `w ← w − α · ∇L(w)` — move parameters opposite the gradient, scaled by the learning rate α — [Optimization Basics](../01-math-foundations/04-optimization-basics.md#deriving-gradient-descent)
- **Contraction Factor for Quadratic Loss** — `w_t − w* = (1 − 2α)^t · (w_0 − w*)` — shows how distance to the minimum shrinks or grows per iteration — [Optimization Basics](../01-math-foundations/04-optimization-basics.md#a-fully-worked-numeric-example)
- **Convexity Guarantee (named result)** — "for a convex function, any local minimum is also the global minimum" — determines whether gradient descent is guaranteed to find the best answer — [Optimization Basics](../01-math-foundations/04-optimization-basics.md#convex-and-non-convex-functions)

## Part 2: ML Foundations

### What Is Machine Learning
- **Risk (Generalization Error)** — `R(f) = E_{(x,y)~P}[loss(f(x), y)]` — expected loss on unseen data drawn from the true distribution — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#the-learning-problem-stated-precisely)
- **Empirical Risk** — `R̂(f) = (1/n) Σ_{i=1}^{n} loss(f(x_i), y_i)` — average loss on the training data, a computable substitute for the risk — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#the-learning-problem-stated-precisely)
- **Empirical Risk Minimization (ERM)** — `f* = argmin_{f ∈ H} R̂(f)` — search over a hypothesis space H for the empirical-risk minimizer — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#the-learning-problem-stated-precisely)
- **Centroid (Class Mean)** — `c = (1/m) Σ_i x_i` — the point minimizing total squared distance to a class's training points — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#a-complete-learned-model-the-nearest-mean-classifier)
- **Linear Classifier Decision Rule** — `predict class 1 ⟺ w·x + b > 0` — nearest-mean distance comparison rewritten as a linear threshold test — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#a-complete-learned-model-the-nearest-mean-classifier)

### Data, Features, and Preprocessing
- **Mean Imputation Variance Shrinkage** — `σ²_new = (k/n)·σ²` — filling missing values with the mean shrinks observed variance by the observed fraction — [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md#missing-data-and-imputation)
- **Standardization (Z-Score)** — `z = (x − μ) / σ` — rescales a column to mean 0 and standard deviation 1 — [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md#feature-scaling-standardization)
- **Min-Max Normalization** — `x' = (x − min) / (max − min)` — maps a column onto [0, 1] — [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md#feature-scaling-min-max-normalization)
- **One-Hot Encoding** — category k maps to basis vector `e_k ∈ ℝ^C` — replaces a C-category column with C binary columns — [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md#one-hot-encoding)

### Bias, Variance, and Overfitting
- **Training/Test Error and Generalization Gap** — `E_train`, `E_test`, `gap = E_test − E_train` — diagnostic quantities for under/overfitting — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#training-error-test-error-and-the-generalization-gap)
- **Bias-Variance Decomposition** — `E[(y_0 − f̂(x_0))²] = Bias[f̂(x_0)]² + Var[f̂(x_0)] + σ²` — splits expected squared error into systematic error, sampling sensitivity, and irreducible noise — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#the-bias-variance-decomposition-named-not-proved)
- **Polynomial Regression Model** — `f̂(x) = w_0 + w_1 x + w_2 x² + ... + w_d x^d` — a degree-d polynomial used as a complexity dial — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#making-it-concrete-polynomial-regression)
- **Regularized Loss** — `L_reg(w) = L_data(w) + λ · penalty(w)` — adds a penalty on weight magnitude, controlled by strength λ — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#regularization)
- **L2/Ridge Penalty** — `penalty = ||w||_2² = Σ w_j²` — shrinks all weights smoothly toward zero — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#regularization)
- **L1/Lasso Penalty** — `penalty = ||w||_1 = Σ |w_j|` — drives some weights to exactly zero, performing feature selection — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#regularization)
- **Ridge Regression Closed-Form Solution** — `w_ridge = w_OLS · (Σx_i² / (Σx_i² + λ))` — the OLS weight multiplied by a shrinkage factor — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#regularization)

### Evaluating Models
- **Confusion Matrix** — TP, FP, FN, TN counts — the four-way outcome table underlying every classification metric — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#the-confusion-matrix)
- **Accuracy** — `Accuracy = (TP + TN) / (TP + TN + FP + FN)` — fraction of correct predictions — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#accuracy)
- **Precision** — `Precision = TP / (TP + FP)` — of predicted positives, the fraction that were real — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#precision-and-recall)
- **Recall** — `Recall = TP / (TP + FN)` — of actual positives, the fraction caught — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#precision-and-recall)
- **F1 Score** — `F1 = 2 (Precision · Recall) / (Precision + Recall)` — harmonic mean of precision and recall — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#f1-score)
- **ROC Curve / AUC** — TPR vs. FPR swept across thresholds; AUC = P(random positive scores higher than random negative) — threshold-independent ranking-quality measure — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#roc-curves-and-auc)
- **MSE / RMSE / MAE** — `MSE = (1/n)Σe_i²`, `RMSE=√MSE`, `MAE=(1/n)Σ|e_i|` — standard regression error metrics — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#regression-metrics-mse-rmse-mae)
- **Coefficient of Determination (R²)** — `R² = 1 − SS_res/SS_tot` — compares squared error against a constant-prediction baseline — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#regression-metrics-mse-rmse-mae)
- **k-Fold Cross-Validation** — train k models on k−1 folds, validate on the held-out fold, average the k scores — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#k-fold-cross-validation)

## Part 3: Classical ML

### Linear Regression
- **Simple Linear Regression Hypothesis** — `ŷ = w₁x + b` — predictions on a single input feature — [Linear Regression](../03-classical-ml/01-linear-regression.md#simple-linear-regression)
- **Multiple Linear (Multilinear) Regression Hypothesis** — `ŷ = w₁x₁ + ... + w_d x_d + b = wᵀx` (bias folded in via design matrix) — predictions on multiple input features — [Linear Regression](../03-classical-ml/01-linear-regression.md#multiple-linear-multilinear-regression)
- **Mean Squared Error** — `MSE(w) = (1/n) Σ_i (wᵀx_i − y_i)²` — the least-squares loss — [Linear Regression](../03-classical-ml/01-linear-regression.md#the-loss-mean-squared-error)
- **Normal Equation** — `XᵀXw = Xᵀy`, i.e. `w = (XᵀX)⁻¹Xᵀy` — closed-form least-squares solution — [Linear Regression](../03-classical-ml/01-linear-regression.md#deriving-the-normal-equation)
- **Gradient of MSE / GD Update** — `∇L(w) = (2/n)Xᵀ(Xw − y)`, `w ← w − α∇L(w)` — iterative alternative to the normal equation — [Linear Regression](../03-classical-ml/01-linear-regression.md#gradient-descent-for-linear-regression)

### Logistic Regression
- **Sigmoid Function** — `σ(z) = 1/(1 + e^{−z})` — squashes a real score into a (0,1) probability — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#the-sigmoid-function)
- **Logistic Hypothesis / Decision Rule** — `P(y=1|x) = σ(wᵀx)`, predict 1 iff `wᵀx ≥ 0` — model's predicted probability and its linear decision boundary — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#the-hypothesis-and-the-decision-boundary)
- **Binary Cross-Entropy** — `BCE(w) = −(1/n) Σ_i [y_i log p_i + (1−y_i) log(1−p_i)]` — negative log-probability assigned to the truth — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#binary-cross-entropy-loss)
- **Logistic Gradient** — `∇BCE(w) = (1/n) Xᵀ(p − y)` — prediction-minus-truth residual weighted by features — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#the-gradient)
- **Softmax** — `softmax(z)_k = e^{z_k} / Σ_j e^{z_j}` — converts K class scores into a probability distribution — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#multi-class-softmax)

### K-Nearest Neighbors
- **Euclidean / Manhattan / Minkowski Distance** — `√(Σ(a_j−b_j)²)`, `Σ|a_j−b_j|`, `(Σ|a_j−b_j|^p)^{1/p}` — the standard distance metrics KNN ranks by — [K-Nearest Neighbors](../03-classical-ml/03-k-nearest-neighbors.md#distance-metrics)
- **KNN Algorithm** — compute distances to all training points, take the k nearest, majority vote (or mean) — the entire prediction procedure — [K-Nearest Neighbors](../03-classical-ml/03-k-nearest-neighbors.md#the-algorithm)
- **Curse of Dimensionality (Edge Length)** — `e = 0.1^{1/d}` — edge length of a cube needed to capture a fixed data fraction in d dimensions — [K-Nearest Neighbors](../03-classical-ml/03-k-nearest-neighbors.md#the-curse-of-dimensionality)

### Decision Trees
- **Entropy** — `H(S) = −Σ_i p_i log_2(p_i)` — impurity measure in bits — [Decision Trees](../03-classical-ml/04-decision-trees.md#entropy)
- **Gini Impurity** — `G(S) = 1 − Σ_i p_i²` — probability two random draws differ in class — [Decision Trees](../03-classical-ml/04-decision-trees.md#gini-impurity)
- **Information Gain** — `IG(S,A) = H(S) − Σ_v (|S_v|/|S|) H(S_v)` — parent impurity minus weighted average child impurity — [Decision Trees](../03-classical-ml/04-decision-trees.md#information-gain)
- **Regression Tree Variance Reduction** — `Var(S) − Σ_v (|S_v|/|S|) Var(S_v)` — regression-tree analogue of information gain — [Decision Trees](../03-classical-ml/04-decision-trees.md#regression-trees)

### Ensemble Methods
- **Bootstrap Coverage** — `1 − (1 − 1/n)^n → 1/e ≈ 0.3679` — fraction of distinct examples in a bootstrap sample — [Ensemble Methods](../03-classical-ml/05-ensemble-methods.md#bagging-bootstrap-aggregating)
- **Variance of a Correlated Ensemble Average** — `ρσ² + (1−ρ)σ²/B` — variance floor that random forests reduce by decorrelating trees — [Ensemble Methods](../03-classical-ml/05-ensemble-methods.md#bagging-bootstrap-aggregating)
- **AdaBoost Weighted Error, Learner Weight, Update** — `ε_m = Σ w_i [h≠y]`, `α_m = ½ln((1−ε_m)/ε_m)`, `w_i ← w_i·exp(−α_m y_i h_m(x_i))` — the boosting reweighting scheme — [Ensemble Methods](../03-classical-ml/05-ensemble-methods.md#boosting-adaboost)
- **Gradient Boosting Update** — `F_m(x) = F_{m−1}(x) + ν·h_m(x)`, fit to residuals `r_i = y_i − F_{m−1}(x_i)` — additive fitting of residuals with shrinkage ν — [Ensemble Methods](../03-classical-ml/05-ensemble-methods.md#gradient-boosting-fitting-the-residuals)

### Support Vector Machines
- **Margin Width** — `margin = 2 / ||w||` — full width of the separating street under canonical form — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#deriving-the-margin)
- **Hard-Margin SVM Objective** — `minimize ½||w||² subject to y_i(w·x_i+b) ≥ 1` — maximum-margin optimization problem — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#deriving-the-margin)
- **Dual Prediction Rule** — `f(x) = Σ_i α_i y_i (x_i·x) + b` — prediction via dot products with support vectors; the basis of the kernel trick — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#the-dual-and-why-only-support-vectors-matter)
- **Hinge Loss / Soft-Margin Objective** — `J(w,b) = ½||w||² + C·Σ_i max(0, 1−y_i f(x_i))` — regularizer plus hinge loss, tuned by C — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#hinge-loss-and-the-soft-margin)
- **Kernel Trick / RBF Kernel** — `K(a,b) = φ(a)·φ(b)`, e.g. `K(a,b) = exp(−γ||a−b||²)` — computes a dot product in a mapped feature space without evaluating φ — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#the-kernel-trick)

### Naive Bayes
- **Bayes' Theorem for Classification / MAP Rule** — `ĉ = argmax_c P(x|c)P(c)` — maximum a posteriori classification rule — [Naive Bayes](../03-classical-ml/07-naive-bayes.md#bayes-theorem-applied-to-classification)
- **Naive Conditional Independence / Classifier** — `P(x|c) = Π_j P(x_j|c)`, `ĉ = argmax_c P(c)·Π_j P(x_j|c)` — the "naive" assumption and resulting classification rule — [Naive Bayes](../03-classical-ml/07-naive-bayes.md#the-naive-conditional-independence-assumption)
- **Laplace / Lidstone Smoothing** — `θ_{c,w} = (count(w,c) + α) / (N_c + α·V)` — additive smoothing avoiding zero probabilities — [Naive Bayes](../03-classical-ml/07-naive-bayes.md#the-fully-worked-example)
- **Gaussian Likelihood** — `P(x_j|c) = (1/√(2πσ²_{j,c}))·exp(−(x_j−μ_{j,c})²/(2σ²_{j,c}))` — per-feature-per-class Gaussian density for continuous features — [Naive Bayes](../03-classical-ml/07-naive-bayes.md#gaussian-naive-bayes-for-continuous-features)

### Clustering
- **k-Means Objective (WCSS)** — `J(c,μ) = Σ_i ||x_i − μ_{c(i)}||²` — within-cluster sum of squares to minimize — [Clustering](../03-classical-ml/08-clustering.md#k-means-the-objective)
- **k-Means++ Seeding Probability** — `P(x) = D(x)² / Σ D(x')²` — probability of choosing the next centroid, biased away from existing ones — [Clustering](../03-classical-ml/08-clustering.md#fixing-initialization-n_init-and-k-means)
- **Silhouette Score** — `s = (b − a) / max(a, b)` — per-point measure of clustering quality, in [-1, 1] — [Clustering](../03-classical-ml/08-clustering.md#choosing-k-the-elbow-method)
- **DBSCAN Core-Point Rule** — `|N_ε(x)| ≥ minPts` — a point is core if its ε-neighborhood has at least minPts members — [Clustering](../03-classical-ml/08-clustering.md#dbscan-clustering-by-density)

### Dimensionality Reduction
- **PCA Eigenvector Equation** — `C v = λ v`, `C = (1/(n−1)) X̃ᵀX̃` — directions of extremal variance are eigenvectors of the covariance matrix — [Dimensionality Reduction](../03-classical-ml/09-dimensionality-reduction.md#the-objective-what-should-a-projection-preserve)
- **Explained Variance Ratio** — `λ_j / Σ_k λ_k` — fraction of total variance carried by a principal component — [Dimensionality Reduction](../03-classical-ml/09-dimensionality-reduction.md#the-objective-what-should-a-projection-preserve)
- **PCA via SVD** — `X̃ = U Σ Vᵀ` — the numerically preferred computation route, avoiding explicit covariance-matrix formation — [Dimensionality Reduction](../03-classical-ml/09-dimensionality-reduction.md#three-things-that-trip-people-up)

## Part 4: Neural Networks

### The Perceptron and the Multilayer Perceptron
- **Pre-activation and Step Activation** — `z = w·x + b`, `ŷ = 1 if z ≥ 0 else 0` — the perceptron's linear combination and hard threshold — [The Perceptron and the Multilayer Perceptron](../04-neural-networks/01-perceptron-and-mlp.md#the-perceptron-model)
- **Perceptron Learning Rule** — `w ← w + η(y−ŷ)x`, `b ← b + η(y−ŷ)` — mistake-driven weight update — [The Perceptron and the Multilayer Perceptron](../04-neural-networks/01-perceptron-and-mlp.md#the-perceptron-learning-rule)

### Backpropagation
- **Output Error Signal** — `δ_o = (o−y)·o(1−o)` — the seed value from which every earlier gradient is built via the chain rule — [Backpropagation](../04-neural-networks/02-backpropagation.md#backward-pass-derived-step-by-step)
- **General Backward Recursion** — `δ^(l) = (W^(l+1))ᵀ δ^(l+1) ⊙ f'(z^(l))` — propagates the error signal backward through arbitrary layers — [Backpropagation](../04-neural-networks/02-backpropagation.md#the-general-backpropagation-algorithm)
- **General Weight/Bias Gradients** — `∂L/∂W^(l) = δ^(l)(a^(l−1))ᵀ`, `∂L/∂b^(l) = δ^(l)` — the vectorized gradient of every weight — [Backpropagation](../04-neural-networks/02-backpropagation.md#the-general-backpropagation-algorithm)

### Activation Functions
- **Sigmoid and Derivative** — `σ(z) = 1/(1+e^{-z})`, `σ'(z)=σ(z)(1-σ(z))` — smooth, saturating activation — [Activation Functions](../04-neural-networks/03-activation-functions.md#sigmoid)
- **Tanh and Derivative** — `tanh(z)`, `tanh'(z) = 1 - tanh²(z)` — zero-centered sigmoid variant — [Activation Functions](../04-neural-networks/03-activation-functions.md#tanh)
- **ReLU and Derivative** — `ReLU(z) = max(0,z)`, `ReLU'(z) = 1 if z>0 else 0` — piecewise-linear activation with non-shrinking gradient when active — [Activation Functions](../04-neural-networks/03-activation-functions.md#relu-rectified-linear-unit)
- **Leaky ReLU** — `LeakyReLU(z) = z if z>0 else αz` — ReLU variant preventing dead neurons — [Activation Functions](../04-neural-networks/03-activation-functions.md#leaky-relu)

### Loss Functions
- **Categorical Cross-Entropy** — `−(1/n) Σ_i Σ_k y_{ik} log(p_{ik})` — generalization of binary cross-entropy to K-class softmax outputs — [Loss Functions](../04-neural-networks/04-loss-functions.md#categorical-cross-entropy)
- **Huber Loss** — `0.5r² if |r|≤δ; δ(|r|−0.5δ) if |r|>δ` — quadratic near zero, linear for large residuals, capping outlier influence — [Loss Functions](../04-neural-networks/04-loss-functions.md#huber-loss)

### Optimizers
- **Momentum** — `v ← βv + ∇f(w)`, `w ← w − αv` — accumulates velocity from past gradients — [Optimizers](../04-neural-networks/05-optimizers.md#momentum)
- **RMSProp** — `s ← β_2 s + (1−β_2)(∇f(w))²`, `w ← w − α∇f(w)/(√s+ε)` — per-parameter adaptive step size — [Optimizers](../04-neural-networks/05-optimizers.md#rmsprop)
- **Adam** — bias-corrected momentum `m̂` and RMSProp-style `v̂`, `w ← w − α m̂/(√v̂+ε)` — combines both mechanisms — [Optimizers](../04-neural-networks/05-optimizers.md#adam)

### Regularization and Training Dynamics
- **L2 / L1 Regularization** — `L_reg = L + (λ/2)Σw_j²` (L2) or `L + λΣ|w_j|` (L1) — weight decay vs. sparsity-inducing penalties — [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md#l1-and-l2-regularization)
- **Dropout (Inverted)** — `h_dropped = h ⊙ mask × 1/(1−p)` — randomly zeroes neurons and rescales survivors — [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md#dropout)
- **Batch Normalization** — `x̂ = (x−μ)/√(σ²+ε)`, `y = γx̂+β` — normalizes activations then applies a learned scale/shift — [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md#batch-normalization)
- **Gradient Clipping** — `if ||g||>c: g ← g×(c/||g||)` — caps gradient magnitude while preserving direction — [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md#exploding-gradients-and-gradient-clipping)

## Part 5: Deep Learning Architectures

### Convolutional Networks
- **Conv Layer Parameter Count** — `(kh×kw×in_ch×out_ch) + out_ch` — parameter count independent of image size — [Convolutional Networks](../05-deep-learning-architectures/01-convolutional-networks.md#step-1-why-fully-connected-layers-dont-scale-to-images)
- **Output Size Formula** — `output_size = floor((n − f + 2p)/s) + 1` — convolution output spatial size from input size, kernel, stride, padding — [Convolutional Networks](../05-deep-learning-architectures/01-convolutional-networks.md#step-3-stride-and-padding)
- **Max / Average Pooling** — `max(patch)` / `mean(patch)` — downsamples a feature map — [Convolutional Networks](../05-deep-learning-architectures/01-convolutional-networks.md#step-4-pooling-derived-and-worked-by-hand)

### Recurrent Networks (RNN, LSTM, GRU)
- **Vanilla RNN Cell** — `h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h)` — new hidden state from input and previous hidden state — [Recurrent Networks (RNN, LSTM, GRU)](../05-deep-learning-architectures/02-recurrent-networks.md#step-1-the-vanilla-rnn-cell-derived)
- **LSTM Gates and Cell Update** — `f_t, i_t, o_t = σ(...)`, `c̃_t = tanh(...)`, `c_t = f_t⊙c_{t-1} + i_t⊙c̃_t`, `h_t = o_t⊙tanh(c_t)` — forget/input/output gates controlling what the cell state keeps, writes, and exposes — [Recurrent Networks (RNN, LSTM, GRU)](../05-deep-learning-architectures/02-recurrent-networks.md#step-3-the-lstm-cell-derived-and-worked-step-by-step)
- **GRU Gates and Update** — `z_t, r_t = σ(...)`, `h̃_t = tanh(...)`, `h_t = (1−z_t)⊙h_{t-1} + z_t⊙h̃_t` — merges LSTM's gates into update/reset gates — [Recurrent Networks (RNN, LSTM, GRU)](../05-deep-learning-architectures/02-recurrent-networks.md#step-4-gru-briefly-compared)

### The Attention Mechanism
- **Scaled Dot-Product Attention** — `Attention(Q,K,V) = softmax(QKᵀ/√d_k) V` — weighted blend of values based on query-key compatibility — [The Attention Mechanism](../05-deep-learning-architectures/03-attention-mechanism.md#step-2-query-key-value--derived)
- **Multi-Head Attention** — `MultiHead(Q,K,V) = Concat(head_1,...,head_h) W_O` — runs several attention computations in parallel and recombines them — [The Attention Mechanism](../05-deep-learning-architectures/03-attention-mechanism.md#step-4-multi-head-attention-explained-and-sketched-numerically)

### Transformers
- **Sinusoidal Positional Encoding** — `PE(pos,2k)=sin(pos/10000^(2k/d_model))`, `PE(pos,2k+1)=cos(...)` — injects position information via fixed sine/cosine waves — [Transformers](../05-deep-learning-architectures/04-transformers.md#step-1-positional-encoding-derived-and-worked-by-hand)
- **Residual Connection** — `x + f(x)` — sub-layer only needs to learn the residual change — [Transformers](../05-deep-learning-architectures/04-transformers.md#step-2-residual-connections-and-layer-normalization)
- **Layer Normalization** — `LayerNorm(x)_j = γ_j·(x_j−μ)/√(σ²+ε) + β_j` — rescales each token's vector independently — [Transformers](../05-deep-learning-architectures/04-transformers.md#step-2-residual-connections-and-layer-normalization)
- **Position-Wise Feedforward Network** — `FFN(x) = ReLU(xW_1+b_1)W_2+b_2` — nonlinear transformation applied independently to each token — [Transformers](../05-deep-learning-architectures/04-transformers.md#step-3-the-feedforward-sub-layer)

### Autoencoders
- **Reconstruction Loss** — `L(x,x̂) = (1/d)Σ_i(x̂_i−x_i)²` — MSE between input and reconstruction — [Autoencoders](../05-deep-learning-architectures/05-autoencoders.md#step-1-the-bottleneck-and-the-reconstruction-loss)
- **Reparameterization Trick** — `z = μ + σ⊙ε`, `ε~N(0,I)` — makes sampling the VAE's latent variable differentiable — [Autoencoders](../05-deep-learning-architectures/05-autoencoders.md#step-3-variational-autoencoders-and-the-reparameterization-trick)
- **VAE KL-Divergence Loss** — `L_KL = −½Σ_j(1+log σ_j²−μ_j²−σ_j²)` — pulls the encoder's output distribution toward the standard normal prior — [Autoencoders](../05-deep-learning-architectures/05-autoencoders.md#step-3-variational-autoencoders-and-the-reparameterization-trick)

### Generative Models (GANs and Diffusion)
- **GAN Minimax Objective** — `min_G max_D E_{x~p_data}[log D(x)] + E_{z~p_z}[log(1−D(G(z)))]` — the adversarial objective jointly optimized by generator and discriminator — [Generative Models (GANs and Diffusion)](../05-deep-learning-architectures/06-generative-models.md#step-2-gans--the-adversarial-game)
- **Diffusion Forward Process (Closed-Form)** — `x_t = √(ᾱ_t)·x_0 + √(1−ᾱ_t)·ε̄` — direct single-step formula from x_0 to any x_t — [Generative Models (GANs and Diffusion)](../05-deep-learning-architectures/06-generative-models.md#step-4-diffusion-models--the-forward-noising-process)

## Part 6: Large Language Models

### Tokenization
- **Byte-Pair Encoding Merge Rule** — greedily merge the most frequent adjacent symbol pair across the corpus — builds a subword vocabulary from characters upward — [Tokenization](../06-large-language-models/01-tokenization.md#step-1-byte-pair-encoding-derived)

### Pretraining Objectives
- **Causal (Next-Token) LM Loss** — `L_t = −log P(x_t | x_{<t})`, `L = (1/T)Σ_t L_t` — cross-entropy predicting the next token from preceding context only — [Pretraining Objectives](../06-large-language-models/02-pretraining-objectives.md#step-1-causal-language-modeling--the-loss-derived)
- **Masked Language Modeling Loss** — `L_i = −log P(x_i | context)`, averaged over masked positions — cross-entropy computed only where tokens were masked, using bidirectional context — [Pretraining Objectives](../06-large-language-models/02-pretraining-objectives.md#step-2-masked-language-modeling--derived-and-worked)

### GPT Architecture Deep Dive
- **Causal Masking Rule** — `scores[i,j] = −∞ for j > i, before softmax` — forces position i to attend only to positions 1..i — [GPT Architecture Deep Dive](../06-large-language-models/03-gpt-architecture-deep-dive.md#step-2-causal-masking-derived-and-worked-by-hand)
- **Parameter Counting (per block)** — attention `4(d_model²+d_model)`, feedforward `(d_model·d_ff+d_ff)+(d_ff·d_model+d_model)`, embeddings `V×d_model` — builds up total GPT parameter count block by block — [GPT Architecture Deep Dive](../06-large-language-models/03-gpt-architecture-deep-dive.md#step-4-parameter-counting-worked-step-by-step)

### Scaling Laws
- **Power-Law Loss Formula (Stated, Not Derived)** — `L(N,D) = E + A/N^α + B/D^β` — expected test loss as a power law in parameter count N and token count D — [Scaling Laws](../06-large-language-models/04-scaling-laws.md#step-1-the-power-law-formula-stated-not-derived)
- **Compute-Optimal Tradeoff** — `C ≈ 6ND`, `D_opt ≈ 20 × N_opt` — the Chinchilla-style token-to-parameter ratio minimizing loss for fixed compute — [Scaling Laws](../06-large-language-models/04-scaling-laws.md#step-2-the-compute-optimal-tradeoff)

### Fine-Tuning and PEFT (LoRA)
- **LoRA Low-Rank Update** — `ΔW = B@A`, `B∈R^{d_out×r}`, `A∈R^{r×d_in}`, `r≪min(d_in,d_out)` — factors the fine-tuning update into two small low-rank matrices — [Fine-Tuning and PEFT (LoRA)](../06-large-language-models/05-fine-tuning-and-peft.md#step-2-lora-derived-step-by-step)
- **LoRA-Modified Forward Pass** — `h = x@Wᵀ + (α/r)(x@Aᵀ@Bᵀ)` — frozen base path plus scaled low-rank adapter path — [Fine-Tuning and PEFT (LoRA)](../06-large-language-models/05-fine-tuning-and-peft.md#step-2-lora-derived-step-by-step)

### RLHF and Alignment
- **Bradley-Terry Preference Model / Reward Loss** — `P(chosen≻rejected) = σ(r_θ(y_c)−r_θ(y_r))`, `L = −log σ(r_θ(y_c)−r_θ(y_r))` — trains the reward model to separate chosen from rejected responses — [RLHF and Alignment](../06-large-language-models/06-rlhf-and-alignment.md#step-2-the-reward-models-training-objective-derived)
- **PPO Objective (Named Result, Explained Intuitively)** — KL-constrained policy update nudging toward higher reward — RL algorithm adapted to LM policy optimization in RLHF Stage 3 — [RLHF and Alignment](../06-large-language-models/06-rlhf-and-alignment.md#step-3-ppo-based-policy-optimization-explained-intuitively)
- **DPO Loss (Summarized, Not Re-Derived)** — substitutes the implicit reward into the Bradley-Terry loss to train directly on preference triples — replaces the reward-model-plus-RL pipeline with a single supervised-style loss — [RLHF and Alignment](../06-large-language-models/06-rlhf-and-alignment.md#step-4-dpo--a-simpler-alternative)

### Prompting and In-Context Learning
- **Zero-Shot / Few-Shot Context** — `c_0 = instruction+query`, `c_k = (x_1,y_1),...,(x_k,y_k),x_query` — formalizes what's in the context before generation — [Prompting and In-Context Learning](../06-large-language-models/07-prompting-and-in-context-learning.md#step-1-zero-shot-vs-few-shot-formalized)

### Evaluating LLMs
- **Perplexity** — `PPL = exp(L)`, `L = (1/T)Σ L_i` — reparameterizes average cross-entropy loss as an effective branching factor — [Evaluating LLMs](../06-large-language-models/08-evaluating-llms.md#step-1-perplexity-derived-from-cross-entropy-loss)
- **BLEU Score** — `BLEU = BP × exp((1/N)Σ log p_n)` — geometric mean of modified n-gram precisions scaled by a brevity penalty — [Evaluating LLMs](../06-large-language-models/08-evaluating-llms.md#step-2-bleu-derived-and-worked-by-hand)
- **ROUGE-N** — recall/precision/F1 over n-gram overlap with the reference — recall-oriented metric for summarization — [Evaluating LLMs](../06-large-language-models/08-evaluating-llms.md#step-3-rouge-explained-and-worked-by-hand)

### Inference Optimization
- **KV Cache** — cache `K_cache, V_cache`; at step t+1 compute only `k_{t+1}, v_{t+1}, q_{t+1}` — reuses cached keys/values instead of recomputing them every step, `O(T²)→O(T)` — [Inference Optimization](../06-large-language-models/09-inference-optimization.md#step-1-the-kv-cache-derived)
- **INT8 Quantize / Dequantize** — `s = max(|w|)/127`, `q = round(w/s)`, `ŵ = q·s` — converts FP32 weights to INT8 and back with bounded error — [Inference Optimization](../06-large-language-models/09-inference-optimization.md#step-3-quantization-worked-numerically)

## Part 7: Practical ML Engineering

### Data Pipelines and Feature Engineering
- **Smoothed Target Encoding** — `encoded(c) = (n_c·mean(y|c) + m·global_mean) / (n_c + m)` — blends a category's mean with the global mean, weighted by data support — [Data Pipelines and Feature Engineering](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md#target-encoding)
- **Degree-2 Polynomial Expansion Column Count** — `d(d+1)/2` — number of new columns a degree-2 interaction expansion adds — [Data Pipelines and Feature Engineering](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md#polynomial-and-interaction-features)

### Experiment Tracking and Debugging
- **Grid Search Evaluation Count** — `m^k` — total evaluations for k hyperparameters each with m grid values — [Experiment Tracking and Debugging](../07-practical-ml-engineering/02-experiment-tracking-and-debugging.md#hyperparameter-search-grid-random-and-bayesian)

### Deployment Basics
- **Standardized Mean Shift** — `(μ_prod − μ_train)/σ_train` — drift signal measuring how far apart production and training means are — [Deployment Basics](../07-practical-ml-engineering/03-deployment-basics.md#monitoring-for-drift-a-worked-numeric-comparison)
- **Kolmogorov-Smirnov Statistic** — `D = max_x |F_train(x) − F_prod(x)|` — largest gap between two empirical CDFs, detecting distribution-shape drift — [Deployment Basics](../07-practical-ml-engineering/03-deployment-basics.md#monitoring-for-drift-a-worked-numeric-comparison)

## Part 8: ML Interviews and Systems

### Recommendation Systems
- **User-Based CF Similarity and Prediction** — `sim(u,v) = (r_u·r_v)/(||r_u|| ||r_v||)`, `pred = Σ sim·rating / Σ|sim|` — cosine-similarity-weighted average of other users' ratings — [Recommendation Systems](../08-ml-interviews-and-systems/02-recommendation-systems.md#user-based-collaborative-filtering-worked-by-hand)
- **Matrix Factorization Prediction and Update** — `r̂_{u,i} = p_u·q_i`, `L = e² + λ(||p||²+||q||²)`, gradient update on `p, q` — predicts a rating as a dot product of latent vectors, trained by regularized SGD — [Recommendation Systems](../08-ml-interviews-and-systems/02-recommendation-systems.md#matrix-factorization-worked-gradient-update)

### Ranking and Search Systems
- **RankNet-Style Pairwise Loss** — `P_ij = σ(s_i−s_j)`, `L = −[P̄_ij log P_ij + (1−P̄_ij) log(1−P_ij)]` — cross-entropy loss penalizing mis-ordered document pairs — [Ranking and Search Systems](../08-ml-interviews-and-systems/03-ranking-and-search-systems.md#a-simplified-ranknet-style-pairwise-loss-worked-step-by-step)
- **NDCG** — `DCG = Σ_k rel_k/log_2(k+1)`, `NDCG = DCG/IDCG` — position-discounted ranking quality, normalized against the ideal ordering — [Ranking and Search Systems](../08-ml-interviews-and-systems/03-ranking-and-search-systems.md#ndcg-derived-and-worked-step-by-step)

### Feature Stores and Data at Scale
- **Training/Serving Skew Quantification** — `online_avg − offline_avg` — numeric gap between two implementations of "the same" feature — [Feature Stores and Data at Scale](../08-ml-interviews-and-systems/04-feature-stores-and-data-at-scale.md#trainingserving-skew-worked-with-real-numbers)
- **Point-in-Time Correct Join Rule** — for each label, use the latest feature value with `event_time ≤ label_time` — the rule that prevents a label from being joined to future information — [Feature Stores and Data at Scale](../08-ml-interviews-and-systems/04-feature-stores-and-data-at-scale.md#point-in-time-correctness-worked-with-a-small-join)

### Distributed and Large-Scale Training
- **Adam-Style Optimizer Memory Budget** — `16 bytes/parameter` (params + gradients + 2 Adam moments, FP32) — static memory per parameter before activations — [Distributed and Large-Scale Training](../08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md#why-single-gpu-training-stops-scaling-a-memory-budget-worked-numerically)
- **Data-Parallel Gradient Averaging** — `(1/K)Σ_k ∇L_k(θ) = ∇L(θ)` — proves averaging K workers' shard gradients equals the full-batch gradient exactly — [Distributed and Large-Scale Training](../08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md#data-parallelism-gradient-averaging-across-workers)
- **Mixed-Precision Memory Ratio** — FP32 `4 bytes/element` vs. FP16 `2 bytes/element` — a 2x memory halving from switching precision — [Distributed and Large-Scale Training](../08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md#mixed-precision-training-an-fp16-vs-fp32-memory-comparison)

### ML Coding Interview Patterns
- **Vectorized Squared Euclidean Distance Identity** — `||a−b||² = ||a||² + ||b||² − 2a·b` — turns an O(n·m) pairwise-distance loop into matrix operations — [ML Coding Interview Patterns](../08-ml-interviews-and-systems/06-ml-coding-interview-patterns.md#category-2-vectorizing-a-naive-nested-loop-distance-computation)
