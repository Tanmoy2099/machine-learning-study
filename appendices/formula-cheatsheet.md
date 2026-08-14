# Formula Cheatsheet

A lookup reference for every named formula introduced in this book. Each entry gives the formula in the notation the chapter itself uses, a one-line description, and a link back to the exact chapter section where it was derived and worked step by step. This appendix does not re-derive anything — for the derivation, worked numeric example, and code, follow the link.

## Part 1: Math Foundations

### Linear Algebra
- **Transpose** — $\mathbf{A}^\mathbf{T}$ — flips a matrix's rows into columns; used to write dot products as $\mathbf{x}^\mathbf{T} \mathbf{y}$ — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#scalars-vectors-matrices-and-tensors)
- **Summation Notation** — $\sum _{i=1}^{n} v_i$ — compact notation for a running total — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#summation-notation)
- **Vector Addition** — $w_i = u_i + v_i$ for $i = 1, ..., n$ — adds two same-dimension vectors component-wise — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#vector-addition)
- **Scalar Multiplication** — $(c \mathbf{v})_i = c \cdot  v_i$ — multiplies every component of a vector by a scalar — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#scalar-multiplication)
- **Dot Product** — $\mathbf{u} \cdot  \mathbf{v} = \sum _{i=1}^{n} u_i v_i = \mathbf{u}^\mathbf{T} \mathbf{v} = ||\mathbf{u}|| ||\mathbf{v}|| cos \theta $ — collapses two vectors into one scalar measuring alignment — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#the-dot-product)
- **Matrix Multiplication** — $C_{ij} = \sum _{k=1}^{n} A_{ik} B_{kj}$, shape rule $(m\times n)(n\times p) \rightarrow  (m\times p)$ — a grid of dot products representing composition of linear transformations — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#matrix-multiplication)
- **Identity Matrix** — $\mathbf{A} \mathbf{I} = \mathbf{I} \mathbf{A} = \mathbf{A}$ — the matrix equivalent of the number 1 — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#the-identity-matrix)
- **Matrix Inverse (2×2)** — $\mathbf{A} \mathbf{A}^{-1} = \mathbf{I}$, $det(\mathbf{A}) = ad - bc$, $\mathbf{A}^{-1} = (1/(ad-bc)) [[d, -b], [-c, a]]$ — the transformation that undoes A — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#the-matrix-inverse)
- **L2 Norm (Euclidean)** — $||\mathbf{v}||_2 = \sqrt (\sum _{i=1}^{n} v_i^2)$ — straight-line length of a vector; basis of Ridge regularization — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#norms-measuring-the-size-of-a-vector)
- **L1 Norm (Manhattan)** — $||\mathbf{v}||_1 = \sum _{i=1}^{n} |v_i|$ — grid-walk length of a vector; basis of Lasso regularization — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#norms-measuring-the-size-of-a-vector)
- **Eigenvalue Equation** — $\mathbf{A} \mathbf{v} = \lambda  \mathbf{v}$ ($\mathbf{v} \neq  0$), via $det(\mathbf{A} - \lambda \mathbf{I}) = 0$ — the directions a matrix stretches without rotating, and the stretch factor — [Linear Algebra](../01-math-foundations/01-linear-algebra.md#eigenvalues-and-eigenvectors)

### Calculus
- **Slope** — $slope = (y_2 - y_1) / (x_2 - x_1)$ — steepness of a straight line — [Calculus](../01-math-foundations/02-calculus.md#slope-the-idea-behind-the-derivative)
- **Limit Definition of the Derivative** — $f'(\mathbf{x}) = lim_{h \rightarrow  0} (f(\mathbf{x} + h) - f(\mathbf{x})) / h$ — instantaneous rate of change / slope of the tangent line — [Calculus](../01-math-foundations/02-calculus.md#the-limit-definition-of-the-derivative)
- **Power Rule** — $if f(\mathbf{x}) = \mathbf{x}^n then f'(\mathbf{x}) = n \cdot  \mathbf{x}^(n-1)$ — shortcut for differentiating polynomials — [Calculus](../01-math-foundations/02-calculus.md#the-power-rule)
- **Product Rule** — $if f(\mathbf{x}) = \mathbf{u}(\mathbf{x}) \mathbf{v}(\mathbf{x}) then f'(\mathbf{x}) = \mathbf{u}'(\mathbf{x})\mathbf{v}(\mathbf{x}) + \mathbf{u}(\mathbf{x})\mathbf{v}'(\mathbf{x})$ — differentiates a product of two functions — [Calculus](../01-math-foundations/02-calculus.md#the-product-rule)
- **Chain Rule** — $if \mathbf{y} = f(g(\mathbf{x})) then dy/dx = f'(g(\mathbf{x})) \cdot  g'(\mathbf{x})$ — differentiates composed functions; the basis of backpropagation — [Calculus](../01-math-foundations/02-calculus.md#the-chain-rule)
- **Sigmoid Derivative** — $\sigma '(\mathbf{x}) = \sigma (\mathbf{x})(1 - \sigma (\mathbf{x}))$, $\sigma (\mathbf{x}) = 1/(1+e^{-\mathbf{x}})$ — derivative of sigmoid via the chain rule; source of vanishing gradients — [Calculus](../01-math-foundations/02-calculus.md#the-chain-rule)
- **Partial Derivative** — $\partial f/\partial \mathbf{x} = lim_{h\rightarrow 0} (f(\mathbf{x} + h, \mathbf{y}) - f(\mathbf{x}, \mathbf{y})) / h$ — derivative w.r.t. one input, holding others fixed — [Calculus](../01-math-foundations/02-calculus.md#partial-derivatives)
- **Gradient** — $\nabla f = [\partial f/\partial x_1, ..., \partial f/\partial x_n]$ — the vector of all partial derivatives — [Calculus](../01-math-foundations/02-calculus.md#the-gradient)
- **Directional Derivative / Steepest Ascent** — $\nabla f \cdot  d = ||\nabla f|| ||d|| cos \theta $ — proves the gradient points in the direction of steepest increase — [Calculus](../01-math-foundations/02-calculus.md#why-the-gradient-points-uphill-steepest-ascent)

### Probability and Statistics
- **Probability Axioms** — $0 \leq  \mathbf{P}(\mathbf{A}) \leq  1$, $\mathbf{P}(\mathbf{S}) = 1$, $\mathbf{P}(\mathbf{A} or \mathbf{B}) = \mathbf{P}(\mathbf{A}) + \mathbf{P}(\mathbf{B})$ (mutually exclusive) — the defining rules of probability — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#basic-vocabulary)
- **Bernoulli PMF** — $\mathbf{P}(\mathbf{X} = \mathbf{x}) = p^\mathbf{x} (1 - p)^(1-\mathbf{x})$ — probability of a single yes/no trial; underlies binary cross-entropy — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#the-bernoulli-distribution)
- **Binomial PMF** — $\mathbf{P}(\mathbf{X} = k) = \mathbf{C}(n, k) p^k (1 - p)^(n-k)$ — probability of exactly k successes in n independent trials — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#the-binomial-distribution)
- **Gaussian (Normal) PDF** — $p(\mathbf{x}) = (1 / (\sigma \\sqrt {2\pi } )) e^(-(\mathbf{x}-\mu )²/(2\sigma ²))$ — the bell-curve density parameterized by mean μ and standard deviation σ — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#the-gaussian-normal-distribution)
- **Expectation** — $\mathbf{E}[\mathbf{X}] = \sum _x \mathbf{x} \cdot  \mathbf{P}(\mathbf{X} = \mathbf{x})$ — the long-run average value of a random variable — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#expectation)
- **Variance** — $Var(\mathbf{X}) = \mathbf{E}[(\mathbf{X} - \mu )²] = \mathbf{E}[X²] - (\mathbf{E}[\mathbf{X}])²$ — average squared distance from the mean — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#variance-and-standard-deviation)
- **Conditional Probability** — $\mathbf{P}(\mathbf{A} | \mathbf{B}) = \mathbf{P}(\mathbf{A} and \mathbf{B}) / \mathbf{P}(\mathbf{B})$ — probability of A given B has occurred — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#conditional-probability)
- **Bayes' Theorem** — $\mathbf{P}(\mathbf{A} | \mathbf{B}) = (\mathbf{P}(\mathbf{B} | \mathbf{A}) \cdot  \mathbf{P}(\mathbf{A})) / \mathbf{P}(\mathbf{B})$ — converts prior and likelihood into a posterior — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#bayes-theorem)
- **Sample Mean** — $\mathbf{x}̄ = (1/n) \sum _{i=1}^{n} x_i$ — the ordinary average of a finite sample — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#population-versus-sample-statistics)
- **Sample Variance (Bessel's Correction)** — $s² = (1/(n-1)) \sum _{i=1}^{n} (x_i - \mathbf{x}̄)²$ — variance estimate correcting for sample bias via $n-1$ — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#population-versus-sample-statistics)
- **Covariance** — $Cov(\mathbf{X}, \mathbf{Y}) = (1/(n-1)) \sum _{i=1}^{n} (x_i - \mathbf{x}̄)(y_i - ȳ)$ — measures how two variables move together — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#covariance-and-correlation)
- **Pearson Correlation Coefficient** — $r = Cov(\mathbf{X}, \mathbf{Y}) / (s_X s_Y)$ — unitless measure of linear association, in [-1, 1] — [Probability and Statistics](../01-math-foundations/03-probability-and-statistics.md#covariance-and-correlation)

### Optimization Basics
- **Mean Squared Error** — $\mathbf{L}(\mathbf{w}) = (1/n) \sum _{i=1}^{n} (y_i - ŷ_i)²$ — example loss function measuring average squared prediction error — [Optimization Basics](../01-math-foundations/04-optimization-basics.md#objective-functions-and-loss-functions)
- **Gradient Descent Update Rule** — $\mathbf{w} ← \mathbf{w} - \alpha  \cdot  \nabla \mathbf{L}(\mathbf{w})$ — move parameters opposite the gradient, scaled by the learning rate α — [Optimization Basics](../01-math-foundations/04-optimization-basics.md#deriving-gradient-descent)
- **Contraction Factor for Quadratic Loss** — $w_t - \mathbf{w}* = (1 - 2\alpha )^t \cdot  (w_0 - \mathbf{w}*)$ — shows how distance to the minimum shrinks or grows per iteration — [Optimization Basics](../01-math-foundations/04-optimization-basics.md#a-fully-worked-numeric-example)
- **Convexity Guarantee (named result)** — "for a convex function, any local minimum is also the global minimum" — determines whether gradient descent is guaranteed to find the best answer — [Optimization Basics](../01-math-foundations/04-optimization-basics.md#convex-and-non-convex-functions)

## Part 2: ML Foundations

### What Is Machine Learning
- **Risk (Generalization Error)** — $\mathbf{R}(f) = E_{(\mathbf{x},\mathbf{y})~\mathbf{P}}[loss(f(\mathbf{x}), \mathbf{y})]$ — expected loss on unseen data drawn from the true distribution — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#the-learning-problem-stated-precisely)
- **Empirical Risk** — $\mathbf{R}̂(f) = (1/n) \sum _{i=1}^{n} loss(f(x_i), y_i)$ — average loss on the training data, a computable substitute for the risk — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#the-learning-problem-stated-precisely)
- **Empirical Risk Minimization (ERM)** — $f* = argmin_{f ∈ \mathbf{H}} \mathbf{R}̂(f)$ — search over a hypothesis space H for the empirical-risk minimizer — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#the-learning-problem-stated-precisely)
- **Centroid (Class Mean)** — $c = (1/m) \sum _i x_i$ — the point minimizing total squared distance to a class's training points — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#a-complete-learned-model-the-nearest-mean-classifier)
- **Linear Classifier Decision Rule** — `predict class 1 ⟺ w·x + b > 0` — nearest-mean distance comparison rewritten as a linear threshold test — [What Is Machine Learning](../02-ml-foundations/01-what-is-machine-learning.md#a-complete-learned-model-the-nearest-mean-classifier)

### Data, Features, and Preprocessing
- **Mean Imputation Variance Shrinkage** — $\sigma ²_new = (k/n)\cdot \sigma ²$ — filling missing values with the mean shrinks observed variance by the observed fraction — [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md#missing-data-and-imputation)
- **Standardization (Z-Score)** — $\mathbf{z} = (\mathbf{x} - \mu ) / \sigma $ — rescales a column to mean 0 and standard deviation 1 — [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md#feature-scaling-standardization)
- **Min-Max Normalization** — $\mathbf{x}' = (\mathbf{x} - min) / (max - min)$ — maps a column onto [0, 1] — [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md#feature-scaling-min-max-normalization)
- **One-Hot Encoding** — category k maps to basis vector $e_k ∈ ℝ^\mathbf{C}$ — replaces a C-category column with C binary columns — [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md#one-hot-encoding)

### Bias, Variance, and Overfitting
- **Training/Test Error and Generalization Gap** — $E_{train}$, $E_{test}$, $gap = E_{test} - E_{train}$ — diagnostic quantities for under/overfitting — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#training-error-test-error-and-the-generalization-gap)
- **Bias-Variance Decomposition** — $\mathbf{E}[(y_0 - f̂(x_0))²] = Bias[f̂(x_0)]² + Var[f̂(x_0)] + \sigma ²$ — splits expected squared error into systematic error, sampling sensitivity, and irreducible noise — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#the-bias-variance-decomposition-named-not-proved)
- **Polynomial Regression Model** — $f̂(\mathbf{x}) = w_0 + w_1 \mathbf{x} + w_2 x² + ... + w_d \mathbf{x}^d$ — a degree-d polynomial used as a complexity dial — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#making-it-concrete-polynomial-regression)
- **Regularized Loss** — $L_{reg}(\mathbf{w}) = L_{data}(\mathbf{w}) + \lambda  \cdot  penalty(\mathbf{w})$ — adds a penalty on weight magnitude, controlled by strength λ — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#regularization)
- **L2/Ridge Penalty** — $penalty = ||\mathbf{w}||_2² = \sum  w_j²$ — shrinks all weights smoothly toward zero — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#regularization)
- **L1/Lasso Penalty** — $penalty = ||\mathbf{w}||_1 = \sum  |w_j|$ — drives some weights to exactly zero, performing feature selection — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#regularization)
- **Ridge Regression Closed-Form Solution** — $w_{ridge} = w_{OLS} \cdot  (\sum x_i² / (\sum x_i² + \lambda ))$ — the OLS weight multiplied by a shrinkage factor — [Bias, Variance, and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md#regularization)

### Evaluating Models
- **Confusion Matrix** — TP, FP, FN, TN counts — the four-way outcome table underlying every classification metric — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#the-confusion-matrix)
- **Accuracy** — $Accuracy = (TP + TN) / (TP + TN + FP + FN)$ — fraction of correct predictions — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#accuracy)
- **Precision** — $Precision = TP / (TP + FP)$ — of predicted positives, the fraction that were real — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#precision-and-recall)
- **Recall** — $Recall = TP / (TP + FN)$ — of actual positives, the fraction caught — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#precision-and-recall)
- **F1 Score** — $F1 = 2 (Precision \cdot  Recall) / (Precision + Recall)$ — harmonic mean of precision and recall — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#f1-score)
- **ROC Curve / AUC** — TPR vs. FPR swept across thresholds; AUC = P(random positive scores higher than random negative) — threshold-independent ranking-quality measure — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#roc-curves-and-auc)
- **MSE / RMSE / MAE** — $MSE = (1/n)\sum e_i²$, $RMSE=\\sqrt {MSE} $, $MAE=(1/n)\sum |e_i|$ — standard regression error metrics — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#regression-metrics-mse-rmse-mae)
- **Coefficient of Determination (R²)** — $R² = 1 - SS_{res}/SS_{tot}$ — compares squared error against a constant-prediction baseline — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#regression-metrics-mse-rmse-mae)
- **k-Fold Cross-Validation** — train k models on k−1 folds, validate on the held-out fold, average the k scores — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md#k-fold-cross-validation)

## Part 3: Classical ML

### Linear Regression
- **Simple Linear Regression Hypothesis** — $ŷ = w₁x + b$ — predictions on a single input feature — [Linear Regression](../03-classical-ml/01-linear-regression.md#simple-linear-regression)
- **Multiple Linear (Multilinear) Regression Hypothesis** — $ŷ = w₁x₁ + ... + w_d x_d + b = wᵀx$ (bias folded in via design matrix) — predictions on multiple input features — [Linear Regression](../03-classical-ml/01-linear-regression.md#multiple-linear-multilinear-regression)
- **Mean Squared Error** — $MSE(\mathbf{w}) = (1/n) \sum _i (wᵀx_i - y_i)²$ — the least-squares loss — [Linear Regression](../03-classical-ml/01-linear-regression.md#the-loss-mean-squared-error)
- **Normal Equation** — $XᵀXw = Xᵀy$, i.e. $\mathbf{w} = (XᵀX)⁻¹Xᵀy$ — closed-form least-squares solution — [Linear Regression](../03-classical-ml/01-linear-regression.md#deriving-the-normal-equation)
- **Gradient of MSE / GD Update** — $\nabla \mathbf{L}(\mathbf{w}) = (2/n)Xᵀ(Xw - \mathbf{y})$, $\mathbf{w} ← \mathbf{w} - \alpha \nabla \mathbf{L}(\mathbf{w})$ — iterative alternative to the normal equation — [Linear Regression](../03-classical-ml/01-linear-regression.md#gradient-descent-for-linear-regression)

### Logistic Regression
- **Sigmoid Function** — $\sigma (\mathbf{z}) = 1/(1 + e^{-\mathbf{z}})$ — squashes a real score into a (0,1) probability — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#the-sigmoid-function)
- **Logistic Hypothesis / Decision Rule** — $\mathbf{P}(\mathbf{y}=1|\mathbf{x}) = \sigma (wᵀx)$, predict 1 iff $wᵀx \geq  0$ — model's predicted probability and its linear decision boundary — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#the-hypothesis-and-the-decision-boundary)
- **Binary Cross-Entropy** — $BCE(\mathbf{w}) = -(1/n) \sum _i [y_i \log  p_i + (1-y_i) \log (1-p_i)]$ — negative log-probability assigned to the truth — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#binary-cross-entropy-loss)
- **Logistic Gradient** — $\nabla BCE(\mathbf{w}) = (1/n) Xᵀ(p - \mathbf{y})$ — prediction-minus-truth residual weighted by features — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#the-gradient)
- **Softmax** — $\text{softmax} (\mathbf{z})_k = e^{z_k} / \sum _j e^{z_j}$ — converts K class scores into a probability distribution — [Logistic Regression](../03-classical-ml/02-logistic-regression.md#multi-class-softmax)

### K-Nearest Neighbors
- **Euclidean / Manhattan / Minkowski Distance** — $\\sqrt {\sum (a_j-b_j} ²)$, $\sum |a_j-b_j|$, $(\sum |a_j-b_j|^p)^{1/p}$ — the standard distance metrics KNN ranks by — [K-Nearest Neighbors](../03-classical-ml/03-k-nearest-neighbors.md#distance-metrics)
- **KNN Algorithm** — compute distances to all training points, take the k nearest, majority vote (or mean) — the entire prediction procedure — [K-Nearest Neighbors](../03-classical-ml/03-k-nearest-neighbors.md#the-algorithm)
- **Curse of Dimensionality (Edge Length)** — $e = 0.1^{1/d}$ — edge length of a cube needed to capture a fixed data fraction in d dimensions — [K-Nearest Neighbors](../03-classical-ml/03-k-nearest-neighbors.md#the-curse-of-dimensionality)

### Decision Trees
- **Entropy** — $\mathbf{H}(\mathbf{S}) = -\sum _i p_i log_2(p_i)$ — impurity measure in bits — [Decision Trees](../03-classical-ml/04-decision-trees.md#entropy)
- **Gini Impurity** — $\mathbf{G}(\mathbf{S}) = 1 - \sum _i p_i²$ — probability two random draws differ in class — [Decision Trees](../03-classical-ml/04-decision-trees.md#gini-impurity)
- **Information Gain** — $IG(\mathbf{S},\mathbf{A}) = \mathbf{H}(\mathbf{S}) - \sum _v (|S_v|/|\mathbf{S}|) \mathbf{H}(S_v)$ — parent impurity minus weighted average child impurity — [Decision Trees](../03-classical-ml/04-decision-trees.md#information-gain)
- **Regression Tree Variance Reduction** — $Var(\mathbf{S}) - \sum _v (|S_v|/|\mathbf{S}|) Var(S_v)$ — regression-tree analogue of information gain — [Decision Trees](../03-classical-ml/04-decision-trees.md#regression-trees)

### Ensemble Methods
- **Bootstrap Coverage** — $1 - (1 - 1/n)^n \rightarrow  1/e \approx  0.3679$ — fraction of distinct examples in a bootstrap sample — [Ensemble Methods](../03-classical-ml/05-ensemble-methods.md#bagging-bootstrap-aggregating)
- **Variance of a Correlated Ensemble Average** — $\rho \sigma ² + (1-\rho )\sigma ²/\mathbf{B}$ — variance floor that random forests reduce by decorrelating trees — [Ensemble Methods](../03-classical-ml/05-ensemble-methods.md#bagging-bootstrap-aggregating)
- **AdaBoost Weighted Error, Learner Weight, Update** — $\epsilon _m = \sum  w_i [h\neq \mathbf{y}]$, $\alpha _m = ½ln((1-\epsilon _m)/\epsilon _m)$, $w_i ← w_i\cdot \exp (-\alpha _m y_i h_m(x_i))$ — the boosting reweighting scheme — [Ensemble Methods](../03-classical-ml/05-ensemble-methods.md#boosting-adaboost)
- **Gradient Boosting Update** — $F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot h_m(\mathbf{x})$, fit to residuals $r_i = y_i - F_{m-1}(x_i)$ — additive fitting of residuals with shrinkage ν — [Ensemble Methods](../03-classical-ml/05-ensemble-methods.md#gradient-boosting-fitting-the-residuals)

### Support Vector Machines
- **Margin Width** — `margin = 2 / ||w||` — full width of the separating street under canonical form — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#deriving-the-margin)
- **Hard-Margin SVM Objective** — $minimize ½||\mathbf{w}||² subject to y_i(\mathbf{w}\cdot x_i+b) \geq  1$ — maximum-margin optimization problem — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#deriving-the-margin)
- **Dual Prediction Rule** — $f(\mathbf{x}) = \sum _i \alpha _i y_i (x_i\cdot \mathbf{x}) + b$ — prediction via dot products with support vectors; the basis of the kernel trick — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#the-dual-and-why-only-support-vectors-matter)
- **Hinge Loss / Soft-Margin Objective** — $\mathbf{J}(\mathbf{w},b) = ½||\mathbf{w}||² + \mathbf{C}\cdot \sum _i max(0, 1-y_i f(x_i))$ — regularizer plus hinge loss, tuned by C — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#hinge-loss-and-the-soft-margin)
- **Kernel Trick / RBF Kernel** — $\mathbf{K}(a,b) = \phi (a)\cdot \phi (b)$, e.g. $\mathbf{K}(a,b) = \exp (-\gamma ||a-b||²)$ — computes a dot product in a mapped feature space without evaluating φ — [Support Vector Machines](../03-classical-ml/06-support-vector-machines.md#the-kernel-trick)

### Naive Bayes
- **Bayes' Theorem for Classification / MAP Rule** — $ĉ = argmax_c \mathbf{P}(\mathbf{x}|c)\mathbf{P}(c)$ — maximum a posteriori classification rule — [Naive Bayes](../03-classical-ml/07-naive-bayes.md#bayes-theorem-applied-to-classification)
- **Naive Conditional Independence / Classifier** — $\mathbf{P}(\mathbf{x}|c) = Π_j \mathbf{P}(x_j|c)$, $ĉ = argmax_c \mathbf{P}(c)\cdot Π_j \mathbf{P}(x_j|c)$ — the "naive" assumption and resulting classification rule — [Naive Bayes](../03-classical-ml/07-naive-bayes.md#the-naive-conditional-independence-assumption)
- **Laplace / Lidstone Smoothing** — $\theta _{c,\mathbf{w}} = (count(\mathbf{w},c) + \alpha ) / (N_c + \alpha \cdot \mathbf{V})$ — additive smoothing avoiding zero probabilities — [Naive Bayes](../03-classical-ml/07-naive-bayes.md#the-fully-worked-example)
- **Gaussian Likelihood** — $\mathbf{P}(x_j|c) = (1/\\sqrt {2\pi \sigma ²_{j,c}} )\cdot \exp (-(x_j-\mu _{j,c})²/(2\sigma ²_{j,c}))$ — per-feature-per-class Gaussian density for continuous features — [Naive Bayes](../03-classical-ml/07-naive-bayes.md#gaussian-naive-bayes-for-continuous-features)

### Clustering
- **k-Means Objective (WCSS)** — $\mathbf{J}(c,\mu ) = \sum _i ||x_i - \mu _{c(i)}||²$ — within-cluster sum of squares to minimize — [Clustering](../03-classical-ml/08-clustering.md#k-means-the-objective)
- **k-Means++ Seeding Probability** — $\mathbf{P}(\mathbf{x}) = \mathbf{D}(\mathbf{x})² / \sum  \mathbf{D}(\mathbf{x}')²$ — probability of choosing the next centroid, biased away from existing ones — [Clustering](../03-classical-ml/08-clustering.md#fixing-initialization-n_init-and-k-means)
- **Silhouette Score** — $s = (b - a) / max(a, b)$ — per-point measure of clustering quality, in [-1, 1] — [Clustering](../03-classical-ml/08-clustering.md#choosing-k-the-elbow-method)
- **DBSCAN Core-Point Rule** — $|N_\epsilon (\mathbf{x})| \geq  minPts$ — a point is core if its ε-neighborhood has at least minPts members — [Clustering](../03-classical-ml/08-clustering.md#dbscan-clustering-by-density)

### Dimensionality Reduction
- **PCA Eigenvector Equation** — $\mathbf{C} \mathbf{v} = \lambda  \mathbf{v}$, $\mathbf{C} = (1/(n-1)) \mathbf{X}̃ᵀX̃$ — directions of extremal variance are eigenvectors of the covariance matrix — [Dimensionality Reduction](../03-classical-ml/09-dimensionality-reduction.md#the-objective-what-should-a-projection-preserve)
- **Explained Variance Ratio** — $\lambda _j / \sum _k \lambda _k$ — fraction of total variance carried by a principal component — [Dimensionality Reduction](../03-classical-ml/09-dimensionality-reduction.md#the-objective-what-should-a-projection-preserve)
- **PCA via SVD** — $\mathbf{X}̃ = \mathbf{U} \sum  Vᵀ$ — the numerically preferred computation route, avoiding explicit covariance-matrix formation — [Dimensionality Reduction](../03-classical-ml/09-dimensionality-reduction.md#three-things-that-trip-people-up)

## Part 4: Neural Networks

### The Perceptron and the Multilayer Perceptron
- **Pre-activation and Step Activation** — $\mathbf{z} = \mathbf{w}\cdot \mathbf{x} + b$, $ŷ = 1 if \mathbf{z} \geq  0 else 0$ — the perceptron's linear combination and hard threshold — [The Perceptron and the Multilayer Perceptron](../04-neural-networks/01-perceptron-and-mlp.md#the-perceptron-model)
- **Perceptron Learning Rule** — $\mathbf{w} ← \mathbf{w} + \eta (\mathbf{y}-ŷ)\mathbf{x}$, $b ← b + \eta (\mathbf{y}-ŷ)$ — mistake-driven weight update — [The Perceptron and the Multilayer Perceptron](../04-neural-networks/01-perceptron-and-mlp.md#the-perceptron-learning-rule)

### Backpropagation
- **Output Error Signal** — $\delta _o = (o-\mathbf{y})\cdot o(1-o)$ — the seed value from which every earlier gradient is built via the chain rule — [Backpropagation](../04-neural-networks/02-backpropagation.md#backward-pass-derived-step-by-step)
- **General Backward Recursion** — $\delta ^(l) = (\mathbf{W}^(l+1))ᵀ \delta ^(l+1) ⊙ f'(\mathbf{z}^(l))$ — propagates the error signal backward through arbitrary layers — [Backpropagation](../04-neural-networks/02-backpropagation.md#the-general-backpropagation-algorithm)
- **General Weight/Bias Gradients** — $\partial \mathbf{L}/\partial \mathbf{W}^(l) = \delta ^(l)(a^(l-1))ᵀ$, $\partial \mathbf{L}/\partial b^(l) = \delta ^(l)$ — the vectorized gradient of every weight — [Backpropagation](../04-neural-networks/02-backpropagation.md#the-general-backpropagation-algorithm)

### Activation Functions
- **Sigmoid and Derivative** — $\sigma (\mathbf{z}) = 1/(1+e^{-\mathbf{z}})$, $\sigma '(\mathbf{z})=\sigma (\mathbf{z})(1-\sigma (\mathbf{z}))$ — smooth, saturating activation — [Activation Functions](../04-neural-networks/03-activation-functions.md#sigmoid)
- **Tanh and Derivative** — $\tanh (\mathbf{z})$, $\tanh '(\mathbf{z}) = 1 - tanh²(\mathbf{z})$ — zero-centered sigmoid variant — [Activation Functions](../04-neural-networks/03-activation-functions.md#tanh)
- **ReLU and Derivative** — $\text{ReLU} (\mathbf{z}) = max(0,\mathbf{z})$, $\text{ReLU} '(\mathbf{z}) = 1 if \mathbf{z}>0 else 0$ — piecewise-linear activation with non-shrinking gradient when active — [Activation Functions](../04-neural-networks/03-activation-functions.md#relu-rectified-linear-unit)
- **Leaky ReLU** — $LeakyReLU(\mathbf{z}) = \mathbf{z} if \mathbf{z}>0 else \alpha \mathbf{z}$ — ReLU variant preventing dead neurons — [Activation Functions](../04-neural-networks/03-activation-functions.md#leaky-relu)

### Loss Functions
- **Categorical Cross-Entropy** — $-(1/n) \sum _i \sum _k y_{ik} \log (p_{ik})$ — generalization of binary cross-entropy to K-class softmax outputs — [Loss Functions](../04-neural-networks/04-loss-functions.md#categorical-cross-entropy)
- **Huber Loss** — $0.5r² if |r|\leq \delta ; \delta (|r|-0.5\delta ) if |r|>\delta $ — quadratic near zero, linear for large residuals, capping outlier influence — [Loss Functions](../04-neural-networks/04-loss-functions.md#huber-loss)

### Optimizers
- **Momentum** — $\mathbf{v} ← \beta \mathbf{v} + \nabla f(\mathbf{w})$, $\mathbf{w} ← \mathbf{w} - \alpha \mathbf{v}$ — accumulates velocity from past gradients — [Optimizers](../04-neural-networks/05-optimizers.md#momentum)
- **RMSProp** — $s ← \beta _2 s + (1-\beta _2)(\nabla f(\mathbf{w}))²$, $\mathbf{w} ← \mathbf{w} - \alpha \nabla f(\mathbf{w})/(\\sqrt {s} +\epsilon )$ — per-parameter adaptive step size — [Optimizers](../04-neural-networks/05-optimizers.md#rmsprop)
- **Adam** — bias-corrected momentum `m̂` and RMSProp-style `v̂`, $\mathbf{w} ← \mathbf{w} - \alpha  m̂/(\\sqrt {\mathbf{v}} ̂+\epsilon )$ — combines both mechanisms — [Optimizers](../04-neural-networks/05-optimizers.md#adam)

### Regularization and Training Dynamics
- **L2 / L1 Regularization** — $L_{reg} = \mathbf{L} + (\lambda /2)\sum w_j²$ (L2) or $\mathbf{L} + \lambda \sum |w_j|$ (L1) — weight decay vs. sparsity-inducing penalties — [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md#l1-and-l2-regularization)
- **Dropout (Inverted)** — $h_{dropped} = h ⊙ mask \times  1/(1-p)$ — randomly zeroes neurons and rescales survivors — [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md#dropout)
- **Batch Normalization** — $\mathbf{x}̂ = (\mathbf{x}-\mu )/\\sqrt {\sigma ²+\epsilon } $, $\mathbf{y} = \gamma \mathbf{x}̂+\beta $ — normalizes activations then applies a learned scale/shift — [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md#batch-normalization)
- **Gradient Clipping** — $if ||g||>c: g ← g\times (c/||g||)$ — caps gradient magnitude while preserving direction — [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md#exploding-gradients-and-gradient-clipping)

## Part 5: Deep Learning Architectures

### Convolutional Networks
- **Conv Layer Parameter Count** — $(kh\times kw\times in_{ch}\times out_{ch}) + out_{ch}$ — parameter count independent of image size — [Convolutional Networks](../05-deep-learning-architectures/01-convolutional-networks.md#step-1-why-fully-connected-layers-dont-scale-to-images)
- **Output Size Formula** — $output_{size} = floor((n - f + 2p)/s) + 1$ — convolution output spatial size from input size, kernel, stride, padding — [Convolutional Networks](../05-deep-learning-architectures/01-convolutional-networks.md#step-3-stride-and-padding)
- **Max / Average Pooling** — `max(patch)` / `mean(patch)` — downsamples a feature map — [Convolutional Networks](../05-deep-learning-architectures/01-convolutional-networks.md#step-4-pooling-derived-and-worked-by-hand)

### Recurrent Networks (RNN, LSTM, GRU)
- **Vanilla RNN Cell** — $h_t = \tanh (x_t \mathbf{\mathbf{W}}_{xh} + h_{t-1} \mathbf{\mathbf{W}}_{hh} + \mathbf{b}_h)$ — new hidden state from input and previous hidden state — [Recurrent Networks (RNN, LSTM, GRU)](../05-deep-learning-architectures/02-recurrent-networks.md#step-1-the-vanilla-rnn-cell-derived)
- **LSTM Gates and Cell Update** — $f_t, i_t, o_t = \sigma (...)$, $c̃_t = \tanh (...)$, $c_t = f_t⊙c_{t-1} + i_t⊙c̃_t$, $h_t = o_t⊙\tanh (c_t)$ — forget/input/output gates controlling what the cell state keeps, writes, and exposes — [Recurrent Networks (RNN, LSTM, GRU)](../05-deep-learning-architectures/02-recurrent-networks.md#step-3-the-lstm-cell-derived-and-worked-step-by-step)
- **GRU Gates and Update** — $z_t, r_t = \sigma (...)$, $h̃_t = \tanh (...)$, $h_t = (1-z_t)⊙h_{t-1} + z_t⊙h̃_t$ — merges LSTM's gates into update/reset gates — [Recurrent Networks (RNN, LSTM, GRU)](../05-deep-learning-architectures/02-recurrent-networks.md#step-4-gru-briefly-compared)

### The Attention Mechanism
- **Scaled Dot-Product Attention** — $Attention(\mathbf{Q},\mathbf{K},\mathbf{V}) = \text{softmax} (\mathbf{\mathbf{Q}}\mathbf{\mathbf{K}}^\mathbf{T}/\\sqrt {d_k} ) \mathbf{V}$ — weighted blend of values based on query-key compatibility — [The Attention Mechanism](../05-deep-learning-architectures/03-attention-mechanism.md#step-2-query-key-value--derived)
- **Multi-Head Attention** — $MultiHead(\mathbf{Q},\mathbf{K},\mathbf{V}) = Concat(head_1,...,head_h) W_O$ — runs several attention computations in parallel and recombines them — [The Attention Mechanism](../05-deep-learning-architectures/03-attention-mechanism.md#step-4-multi-head-attention-explained-and-sketched-numerically)

### Transformers
- **Sinusoidal Positional Encoding** — $PE(pos,2k)=sin(pos/10000^(2k/d_{\text{model}}))$, $PE(pos,2k+1)=cos(...)$ — injects position information via fixed sine/cosine waves — [Transformers](../05-deep-learning-architectures/04-transformers.md#step-1-positional-encoding-derived-and-worked-by-hand)
- **Residual Connection** — $\mathbf{x} + f(\mathbf{x})$ — sub-layer only needs to learn the residual change — [Transformers](../05-deep-learning-architectures/04-transformers.md#step-2-residual-connections-and-layer-normalization)
- **Layer Normalization** — $LayerNorm(\mathbf{x})_j = \gamma _j\cdot (x_j-\mu )/\\sqrt {\sigma ²+\epsilon }  + \beta _j$ — rescales each token's vector independently — [Transformers](../05-deep-learning-architectures/04-transformers.md#step-2-residual-connections-and-layer-normalization)
- **Position-Wise Feedforward Network** — $\text{FFN}(\mathbf{\mathbf{x}}) = \text{ReLU} (\mathbf{x}\mathbf{\mathbf{W}}_1+\mathbf{b}_1)\mathbf{\mathbf{W}}_2+\mathbf{b}_2$ — nonlinear transformation applied independently to each token — [Transformers](../05-deep-learning-architectures/04-transformers.md#step-3-the-feedforward-sub-layer)

### Autoencoders
- **Reconstruction Loss** — $\mathbf{L}(\mathbf{x},\mathbf{x}̂) = (1/d)\sum _i(\mathbf{x}̂_i-x_i)²$ — MSE between input and reconstruction — [Autoencoders](../05-deep-learning-architectures/05-autoencoders.md#step-1-the-bottleneck-and-the-reconstruction-loss)
- **Reparameterization Trick** — $\mathbf{z} = \mu  + \sigma ⊙\epsilon $, $\epsilon ~\mathbf{N}(0,\mathbf{I})$ — makes sampling the VAE's latent variable differentiable — [Autoencoders](../05-deep-learning-architectures/05-autoencoders.md#step-3-variational-autoencoders-and-the-reparameterization-trick)
- **VAE KL-Divergence Loss** — $L_{KL} = -½\sum _j(1+\log  \sigma _j²-\mu _j²-\sigma _j²)$ — pulls the encoder's output distribution toward the standard normal prior — [Autoencoders](../05-deep-learning-architectures/05-autoencoders.md#step-3-variational-autoencoders-and-the-reparameterization-trick)

### Generative Models (GANs and Diffusion)
- **GAN Minimax Objective** — $min_G max_D E_{\mathbf{x}~p_{data}}[\log  \mathbf{D}(\mathbf{x})] + E_{\mathbf{z}~p_z}[\log (1-\mathbf{D}(\mathbf{G}(\mathbf{z})))]$ — the adversarial objective jointly optimized by generator and discriminator — [Generative Models (GANs and Diffusion)](../05-deep-learning-architectures/06-generative-models.md#step-2-gans--the-adversarial-game)
- **Diffusion Forward Process (Closed-Form)** — $x_t = \\sqrt {\bar{\alpha} _t} \cdot x_0 + \\sqrt {1-\bar{\alpha} _t} \cdot \epsilon ̄$ — direct single-step formula from $x_0$ to any x_t — [Generative Models (GANs and Diffusion)](../05-deep-learning-architectures/06-generative-models.md#step-4-diffusion-models--the-forward-noising-process)

## Part 6: Large Language Models

### Tokenization
- **Byte-Pair Encoding Merge Rule** — greedily merge the most frequent adjacent symbol pair across the corpus — builds a subword vocabulary from characters upward — [Tokenization](../06-large-language-models/01-tokenization.md#step-1-byte-pair-encoding-derived)

### Pretraining Objectives
- **Causal (Next-Token) LM Loss** — $L_t = -\log  \mathbf{P}(x_t | x_{<t})$, $\mathbf{L} = (1/\mathbf{T})\sum _t L_t$ — cross-entropy predicting the next token from preceding context only — [Pretraining Objectives](../06-large-language-models/02-pretraining-objectives.md#step-1-causal-language-modeling--the-loss-derived)
- **Masked Language Modeling Loss** — $L_i = -\log  \mathbf{P}(x_i | context)$, averaged over masked positions — cross-entropy computed only where tokens were masked, using bidirectional context — [Pretraining Objectives](../06-large-language-models/02-pretraining-objectives.md#step-2-masked-language-modeling--derived-and-worked)

### GPT Architecture Deep Dive
- **Causal Masking Rule** — `scores[i,j] = −∞ for j > i, before softmax` — forces position i to attend only to positions 1..i — [GPT Architecture Deep Dive](../06-large-language-models/03-gpt-architecture-deep-dive.md#step-2-causal-masking-derived-and-worked-by-hand)
- **Parameter Counting (per block)** — attention $4(d_{\text{model}}²+d_{\text{model}})$, feedforward $(d_{\text{model}}\cdot d_{\text{ff}}+d_{\text{ff}})+(d_{\text{ff}}\cdot d_{\text{model}}+d_{\text{model}})$, embeddings $\mathbf{V}\times d_{\text{model}}$ — builds up total GPT parameter count block by block — [GPT Architecture Deep Dive](../06-large-language-models/03-gpt-architecture-deep-dive.md#step-4-parameter-counting-worked-step-by-step)

### Scaling Laws
- **Power-Law Loss Formula (Stated, Not Derived)** — $\mathbf{L}(\mathbf{N},\mathbf{D}) = \mathbf{E} + \mathbf{A}/\mathbf{N}^\alpha  + \mathbf{B}/\mathbf{D}^\beta $ — expected test loss as a power law in parameter count N and token count D — [Scaling Laws](../06-large-language-models/04-scaling-laws.md#step-1-the-power-law-formula-stated-not-derived)
- **Compute-Optimal Tradeoff** — $\mathbf{C} \approx  6ND$, $D_{opt} \approx  20 \times  N_{opt}$ — the Chinchilla-style token-to-parameter ratio minimizing loss for fixed compute — [Scaling Laws](../06-large-language-models/04-scaling-laws.md#step-2-the-compute-optimal-tradeoff)

### Fine-Tuning and PEFT (LoRA)
- **LoRA Low-Rank Update** — $ΔW = \mathbf{B}@\mathbf{A}$, $\mathbf{B}∈\mathbf{R}^{d_{out}\times r}$, $\mathbf{A}∈\mathbf{R}^{r\times d_{in}}$, $r≪min(d_{in},d_{out})$ — factors the fine-tuning update into two small low-rank matrices — [Fine-Tuning and PEFT (LoRA)](../06-large-language-models/05-fine-tuning-and-peft.md#step-2-lora-derived-step-by-step)
- **LoRA-Modified Forward Pass** — $h = \mathbf{x}@Wᵀ + (\alpha /r)(\mathbf{x}@Aᵀ@Bᵀ)$ — frozen base path plus scaled low-rank adapter path — [Fine-Tuning and PEFT (LoRA)](../06-large-language-models/05-fine-tuning-and-peft.md#step-2-lora-derived-step-by-step)

### RLHF and Alignment
- **Bradley-Terry Preference Model / Reward Loss** — $\mathbf{P}(chosen≻rejected) = \sigma (r_\theta (y_c)-r_\theta (y_r))$, $\mathbf{L} = -\log  \sigma (r_\theta (y_c)-r_\theta (y_r))$ — trains the reward model to separate chosen from rejected responses — [RLHF and Alignment](../06-large-language-models/06-rlhf-and-alignment.md#step-2-the-reward-models-training-objective-derived)
- **PPO Objective (Named Result, Explained Intuitively)** — KL-constrained policy update nudging toward higher reward — RL algorithm adapted to LM policy optimization in RLHF Stage 3 — [RLHF and Alignment](../06-large-language-models/06-rlhf-and-alignment.md#step-3-ppo-based-policy-optimization-explained-intuitively)
- **DPO Loss (Summarized, Not Re-Derived)** — substitutes the implicit reward into the Bradley-Terry loss to train directly on preference triples — replaces the reward-model-plus-RL pipeline with a single supervised-style loss — [RLHF and Alignment](../06-large-language-models/06-rlhf-and-alignment.md#step-4-dpo--a-simpler-alternative)

### Prompting and In-Context Learning
- **Zero-Shot / Few-Shot Context** — $c_0 = instruction+query$, $c_k = (x_1,y_1),...,(x_k,y_k),x_{query}$ — formalizes what's in the context before generation — [Prompting and In-Context Learning](../06-large-language-models/07-prompting-and-in-context-learning.md#step-1-zero-shot-vs-few-shot-formalized)

### Evaluating LLMs
- **Perplexity** — $PPL = \exp (\mathbf{L})$, $\mathbf{L} = (1/\mathbf{T})\sum  L_i$ — reparameterizes average cross-entropy loss as an effective branching factor — [Evaluating LLMs](../06-large-language-models/08-evaluating-llms.md#step-1-perplexity-derived-from-cross-entropy-loss)
- **BLEU Score** — $BLEU = BP \times  \exp ((1/\mathbf{N})\sum  \log  p_n)$ — geometric mean of modified n-gram precisions scaled by a brevity penalty — [Evaluating LLMs](../06-large-language-models/08-evaluating-llms.md#step-2-bleu-derived-and-worked-by-hand)
- **ROUGE-N** — recall/precision/F1 over n-gram overlap with the reference — recall-oriented metric for summarization — [Evaluating LLMs](../06-large-language-models/08-evaluating-llms.md#step-3-rouge-explained-and-worked-by-hand)

### Inference Optimization
- **KV Cache** — cache $K_{cache}, V_{cache}$; at step t+1 compute only $k_{t+1}, v_{t+1}, q_{t+1}$ — reuses cached keys/values instead of recomputing them every step, $\mathbf{O}(T²)\rightarrow \mathbf{O}(\mathbf{T})$ — [Inference Optimization](../06-large-language-models/09-inference-optimization.md#step-1-the-kv-cache-derived)
- **INT8 Quantize / Dequantize** — $s = max(|\mathbf{w}|)/127$, $q = round(\mathbf{w}/s)$, $ŵ = q\cdot s$ — converts FP32 weights to INT8 and back with bounded error — [Inference Optimization](../06-large-language-models/09-inference-optimization.md#step-3-quantization-worked-numerically)

## Part 7: Practical ML Engineering

### Data Pipelines and Feature Engineering
- **Smoothed Target Encoding** — $encoded(c) = (n_c\cdot mean(\mathbf{y}|c) + m\cdot global_{mean}) / (n_c + m)$ — blends a category's mean with the global mean, weighted by data support — [Data Pipelines and Feature Engineering](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md#target-encoding)
- **Degree-2 Polynomial Expansion Column Count** — $d(d+1)/2$ — number of new columns a degree-2 interaction expansion adds — [Data Pipelines and Feature Engineering](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md#polynomial-and-interaction-features)

### Experiment Tracking and Debugging
- **Grid Search Evaluation Count** — $m^k$ — total evaluations for k hyperparameters each with m grid values — [Experiment Tracking and Debugging](../07-practical-ml-engineering/02-experiment-tracking-and-debugging.md#hyperparameter-search-grid-random-and-bayesian)

### Deployment Basics
- **Standardized Mean Shift** — $(\mu _prod - \mu _train)/\sigma _train$ — drift signal measuring how far apart production and training means are — [Deployment Basics](../07-practical-ml-engineering/03-deployment-basics.md#monitoring-for-drift-a-worked-numeric-comparison)
- **Kolmogorov-Smirnov Statistic** — $\mathbf{D} = max_x |F_{train}(\mathbf{x}) - F_{prod}(\mathbf{x})|$ — largest gap between two empirical CDFs, detecting distribution-shape drift — [Deployment Basics](../07-practical-ml-engineering/03-deployment-basics.md#monitoring-for-drift-a-worked-numeric-comparison)

## Part 8: ML Interviews and Systems

### Recommendation Systems
- **User-Based CF Similarity and Prediction** — $sim(\mathbf{u},\mathbf{v}) = (r_u\cdot r_v)/(||r_u|| ||r_v||)$, $pred = \sum  sim\cdot rating / \sum |sim|$ — cosine-similarity-weighted average of other users' ratings — [Recommendation Systems](../08-ml-interviews-and-systems/02-recommendation-systems.md#user-based-collaborative-filtering-worked-by-hand)
- **Matrix Factorization Prediction and Update** — $r̂_{\mathbf{u},i} = p_u\cdot q_i$, $\mathbf{L} = e² + \lambda (||p||²+||q||²)$, gradient update on `p, q` — predicts a rating as a dot product of latent vectors, trained by regularized SGD — [Recommendation Systems](../08-ml-interviews-and-systems/02-recommendation-systems.md#matrix-factorization-worked-gradient-update)

### Ranking and Search Systems
- **RankNet-Style Pairwise Loss** — $P_{ij} = \sigma (s_i-s_j)$, $\mathbf{L} = -[\mathbf{P}̄_ij \log  P_{ij} + (1-\mathbf{P}̄_ij) \log (1-P_{ij})]$ — cross-entropy loss penalizing mis-ordered document pairs — [Ranking and Search Systems](../08-ml-interviews-and-systems/03-ranking-and-search-systems.md#a-simplified-ranknet-style-pairwise-loss-worked-step-by-step)
- **NDCG** — $DCG = \sum _k rel_k/log_2(k+1)$, $NDCG = DCG/IDCG$ — position-discounted ranking quality, normalized against the ideal ordering — [Ranking and Search Systems](../08-ml-interviews-and-systems/03-ranking-and-search-systems.md#ndcg-derived-and-worked-step-by-step)

### Feature Stores and Data at Scale
- **Training/Serving Skew Quantification** — $online_{avg} - offline_{avg}$ — numeric gap between two implementations of "the same" feature — [Feature Stores and Data at Scale](../08-ml-interviews-and-systems/04-feature-stores-and-data-at-scale.md#trainingserving-skew-worked-with-real-numbers)
- **Point-in-Time Correct Join Rule** — for each label, use the latest feature value with $event_{time} \leq  label_{time}$ — the rule that prevents a label from being joined to future information — [Feature Stores and Data at Scale](../08-ml-interviews-and-systems/04-feature-stores-and-data-at-scale.md#point-in-time-correctness-worked-with-a-small-join)

### Distributed and Large-Scale Training
- **Adam-Style Optimizer Memory Budget** — `16 bytes/parameter` (params + gradients + 2 Adam moments, FP32) — static memory per parameter before activations — [Distributed and Large-Scale Training](../08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md#why-single-gpu-training-stops-scaling-a-memory-budget-worked-numerically)
- **Data-Parallel Gradient Averaging** — $(1/\mathbf{K})\sum _k \nabla L_k(\theta ) = \nabla \mathbf{L}(\theta )$ — proves averaging K workers' shard gradients equals the full-batch gradient exactly — [Distributed and Large-Scale Training](../08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md#data-parallelism-gradient-averaging-across-workers)
- **Mixed-Precision Memory Ratio** — FP32 `4 bytes/element` vs. FP16 `2 bytes/element` — a 2x memory halving from switching precision — [Distributed and Large-Scale Training](../08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md#mixed-precision-training-an-fp16-vs-fp32-memory-comparison)

### ML Coding Interview Patterns
- **Vectorized Squared Euclidean Distance Identity** — $||a-b||² = ||a||² + ||b||² - 2a\cdot b$ — turns an O(n·m) pairwise-distance loop into matrix operations — [ML Coding Interview Patterns](../08-ml-interviews-and-systems/06-ml-coding-interview-patterns.md#category-2-vectorizing-a-naive-nested-loop-distance-computation)
