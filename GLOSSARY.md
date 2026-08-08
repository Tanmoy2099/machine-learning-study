# Glossary

Every technical term used in this book is defined here, in alphabetical order, the first time it appears in a chapter. Each entry links back to the chapter that introduces it.

_This glossary is populated incrementally as each part of the book is written._

## A

**Accuracy** — the fraction of all predictions that were correct, `(TP + TN)/n`; it is misleading whenever the classes are imbalanced, because the true-negative count dominates it. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**AUC** — the area under the ROC curve, equal to the probability that a randomly chosen positive example is scored above a randomly chosen negative one; 0.5 is random guessing and 1.0 is a perfect ranker. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

## B

**Bayes' Theorem** — the rule `P(A|B) = P(B|A)P(A)/P(B)` for updating a prior belief into a posterior belief after seeing evidence. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Bernoulli Distribution** — the distribution of a single yes/no trial, taking the value 1 with probability *p* and 0 with probability `1 − p`. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Bias-Variance Tradeoff** — the observation that expected test error splits into `Bias² + Variance + σ²`, and that raising model complexity lowers bias while raising variance, so the best model is generally neither the lowest-bias nor the lowest-variance one. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Binomial Distribution** — the distribution of the number of successes in *n* independent Bernoulli trials, each with success probability *p*. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## C

**Chain Rule** — the differentiation rule `dy/dx = (dy/du)(du/dx)` for a composed function, stating that rates of change multiply along a chain; it is the basis of backpropagation. See [Calculus](01-math-foundations/02-calculus.md).

**Classification** — the supervised learning task in which the label is one of a finite set of categories, so the model predicts *which one* rather than *how much*. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Clustering** — the unsupervised task of grouping unlabeled examples so that members of a group resemble one another more than they resemble members of other groups. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Conditional Probability** — `P(A|B) = P(A and B)/P(B)`, the probability of *A* given that *B* is known to have happened. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Confusion Matrix** — the 2×2 table of true positives, false positives, false negatives, and true negatives from which every binary classification metric is derived. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Convex Function** — a function shaped like a single bowl, so that any local minimum is also its global minimum. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Correlation** — the unit-free measure `r = Cov(X,Y)/(s_X s_Y)`, between −1 and 1, of how strongly two variables are *linearly* associated; it never establishes causation. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Covariance** — the average product of two variables' deviations from their means, measuring whether they tend to move together. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Cross-Validation** — the procedure of splitting the data into *k* folds, training *k* fresh models each holding out a different fold, and averaging the *k* scores to get a less noisy performance estimate. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

## D

**Data Leakage** — the presence in training of information that will not be available at prediction time, such as scaling before splitting or randomly splitting time-ordered rows; it produces offline scores that collapse in production. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Derivative** — the instantaneous rate of change of a function at a point, defined as `f'(x) = lim_{h→0} (f(x+h) − f(x))/h` and equal to the slope of the tangent line there. See [Calculus](01-math-foundations/02-calculus.md).

**Determinant** — a single number computed from a square matrix (`ad − bc` for a 2×2) that measures how much the matrix scales area; a determinant of zero means the matrix is singular and has no inverse. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Dot Product** — the operation `u · v = Σ u_i v_i` that collapses two equal-length vectors into a single number representing a weighted total; geometrically it equals `||u|| ||v|| cos θ` and so measures similarity. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## E

**Early Stopping** — halting training at the point where validation error stops falling and begins to rise, the cheapest form of regularization. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Eigenvalue** — the scalar *λ* by which a matrix stretches one of its eigenvectors, satisfying `Av = λv`. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Eigenvector** — a nonzero vector whose direction a matrix leaves unchanged, being only stretched or shrunk by the corresponding eigenvalue. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Empirical Risk Minimization** — the core substitution of supervised learning: because the true expected loss on unseen data cannot be computed, you instead minimize the average loss on the training data and hope the two track each other. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Expectation** — the long-run average value of a random variable, `E[X] = Σ x·P(X = x)` for a discrete variable. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## F

**F1 Score** — the harmonic mean of precision and recall, `2TP/(2TP + FP + FN)`; it is dominated by whichever of the two is smaller and ignores true negatives entirely, which is why it survives class imbalance. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Feature** — one input column of a dataset, that is, one measured property of an example; also called an attribute, a predictor, or an independent variable. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

## G

**Gaussian Distribution** — the bell-shaped continuous distribution determined entirely by its mean *μ* and standard deviation *σ*, also called the normal distribution. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Gradient** — the vector of partial derivatives of a function, `∇f = [∂f/∂x₁, ..., ∂f/∂xₙ]`; it points in the direction of steepest ascent and its length is that steepest rate. See [Calculus](01-math-foundations/02-calculus.md).

**Gradient Descent** — the iterative optimization procedure `w ← w − α∇L(w)`, which repeatedly steps against the gradient to reduce a loss function. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

## H

**Hypothesis Space** — the family of candidate functions a learning algorithm is allowed to search over; choosing it is what "choosing a model type" means. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

## I

**Identity Matrix** — the square matrix with 1s on its main diagonal and 0s elsewhere, which leaves any matrix unchanged when multiplied by it. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Imputation** — filling in missing values with a substitute such as the column mean, median, or mode; mean imputation preserves the mean but shrinks the variance by the factor `k/n`. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Independence** — the property that two events carry no information about each other, equivalent to `P(A and B) = P(A)·P(B)`. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Irreducible Error** — the noise variance `σ²` in the labels themselves, a floor on test error that no amount of data or model capacity can beat; a model that appears to beat it is leaking. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

## J
## K
## L

**Label** — the output column a supervised model is trained to predict; also called the target, the response, or the dependent variable. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Learning Curve** — a plot of training and validation error against the *number of training examples*, read to decide whether collecting more data would help. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Learning Rate** — the positive scalar *α* in gradient descent that scales each step; too small converges impractically slowly and too large causes oscillation or divergence. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Local Minimum** — a point lower than everything immediately around it but not necessarily the lowest point overall; gradient descent halts there because the gradient is zero. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Loss Function** — a single number, computed as a function of a model's parameters, that measures how wrong the model's predictions are; training means minimizing it. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

## M

**MAE** — mean absolute error, `(1/n) Σ |yᵢ − ŷᵢ|`; it is in the same units as `y`, treats every error proportionally, and is robust to outliers. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Matrix** — a rectangular grid of numbers arranged in rows and columns, written *m*×*n* for *m* rows and *n* columns, and used to represent datasets and linear transformations. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Matrix Inverse** — the matrix `A^{-1}` that undoes **A**, satisfying `AA^{-1} = I`; it exists only when the determinant is nonzero. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Matrix Multiplication** — the operation `C_ij = Σ_k A_ik B_kj`, a grid of dot products representing the composition of two linear transformations, defined only when the inner dimensions match. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Min-Max Normalization** — the rescaling `x' = (x − min)/(max − min)` that maps a column onto `[0, 1]`; it is defined entirely by the two most extreme values, so a single outlier ruins it. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**MSE** — mean squared error, `(1/n) Σ (yᵢ − ŷᵢ)²`; it penalizes large errors disproportionately and is in squared units, so RMSE (its square root) is what you report. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

## N

**Non-Convex Function** — a function with multiple valleys, saddle points, and plateaus, so that gradient descent may settle in a local rather than global minimum depending on where it starts. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Norm (L1/L2)** — a measure of a vector's size: the L2 (Euclidean) norm is straight-line length `sqrt(Σ v_i²)` and the L1 (Manhattan) norm is `Σ |v_i|`; they later become L2 and L1 regularization. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## O

**One-Hot Encoding** — replacing a nominal categorical column of `C` categories with `C` binary columns, exactly one of which is 1 per row, so no false ordering or spacing is imposed. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Overfitting** — the failure mode in which a model achieves low training error by fitting the noise as well as the signal, and therefore generalizes badly; it is invisible without a held-out set. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

## P

**Partial Derivative** — the derivative `∂f/∂x` of a multi-input function with respect to one variable while all others are held fixed. See [Calculus](01-math-foundations/02-calculus.md).

**Precision** — `TP/(TP + FP)`, the fraction of the examples a model flagged as positive that really were positive; it divides by the *column* of the confusion matrix, which the model controls. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Probability Distribution** — the complete specification of how probability is spread across a random variable's possible values, given by a probability mass function for discrete variables and a probability density function for continuous ones. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## Q
## R

**R² (Coefficient of Determination)** — `1 − SS_res/SS_tot`, the fraction of the variance in `y` a regression model explains relative to always predicting the mean; 0 matches that baseline and negative values are worse than it. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Random Variable** — a rule that assigns a number to each outcome of an uncertain experiment, allowing outcomes to be averaged and analyzed arithmetically. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Recall** — `TP/(TP + FN)`, the fraction of the genuinely positive examples that the model found; it divides by the *row* of the confusion matrix, which is fixed by the data. Also called sensitivity or the true positive rate. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Regression** — the supervised learning task in which the label is a continuous number, so the model predicts *how much* rather than *which category*. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Regularization** — adding a penalty term `λ · penalty(w)` to the loss so the optimizer only pays for large weights when the data demands it; L2/ridge shrinks weights smoothly, L1/lasso drives some to exactly zero. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Reinforcement Learning** — learning without a fixed dataset, where an agent takes actions in an environment that returns rewards, and must find a policy maximizing total reward. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**RMSE** — root mean squared error, `√MSE`; it is in the same units as `y` and is always at least as large as MAE, with the gap measuring how uneven the errors are. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**ROC Curve** — the plot of true positive rate against false positive rate across every possible classification threshold; it is invariant to class balance and its area is the AUC. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

## S

**Saddle Point** — a flat point that is a minimum along some directions and a maximum along others; the gradient is zero there, but unlike a local minimum it can be escaped. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Sample Statistic** — a quantity such as the sample mean or sample variance computed from collected data, used to estimate the corresponding unknown population parameter. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Scalar** — a single number, as opposed to a vector, matrix, or tensor. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Specificity** — `TN/(TN + FP)`, the fraction of the genuinely negative examples correctly cleared; `1 − specificity` is the false positive rate that forms the x-axis of the ROC curve. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Standard Deviation** — the square root of the variance, expressing a distribution's spread in the same units as the original data. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Standardization** — the rescaling `z = (x − μ)/σ` that gives a column mean 0 and standard deviation 1 without changing the shape of its distribution; also called z-score normalization. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Supervised Learning** — learning from examples that each carry a known label, so the model fits a mapping from inputs to answers; it splits into classification and regression. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

## T

**Tensor** — an array of numbers with any number of indices, generalizing scalars (0), vectors (1), and matrices (2) to higher dimensions such as batches of images. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Train/Validation/Test Split** — partitioning the data before any other step into a set used to fit parameters, a set used many times to choose models and hyperparameters, and a set touched exactly once to report an honest final number. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Transpose** — the operation `A^T` that flips a matrix across its diagonal, turning rows into columns and an *m*×*n* matrix into an *n*×*m* one. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## U

**Underfitting** — the failure mode in which a model is too simple to represent the pattern, giving high training error *and* high test error that sit close together. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Unsupervised Learning** — learning from unlabeled data by finding structure in it, as in clustering, dimensionality reduction, and anomaly detection. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

## V

**Variance** — the average squared distance of a random variable from its mean, `Var(X) = E[X²] − (E[X])²`, measuring how spread out its values are. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Vector** — an ordered list of numbers, written in bold as **v**, representing either a data point or a set of model parameters, and picturable as an arrow in space. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## W
## X
## Y
## Z
