# Glossary

Every technical term used in this book is defined here, in alphabetical order, the first time it appears in a chapter. Each entry links back to the chapter that introduces it.

_This glossary is populated incrementally as each part of the book is written._

## A
## B

**Bayes' Theorem** — the rule `P(A|B) = P(B|A)P(A)/P(B)` for updating a prior belief into a posterior belief after seeing evidence. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Bernoulli Distribution** — the distribution of a single yes/no trial, taking the value 1 with probability *p* and 0 with probability `1 − p`. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Binomial Distribution** — the distribution of the number of successes in *n* independent Bernoulli trials, each with success probability *p*. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## C

**Chain Rule** — the differentiation rule `dy/dx = (dy/du)(du/dx)` for a composed function, stating that rates of change multiply along a chain; it is the basis of backpropagation. See [Calculus](01-math-foundations/02-calculus.md).

**Conditional Probability** — `P(A|B) = P(A and B)/P(B)`, the probability of *A* given that *B* is known to have happened. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Convex Function** — a function shaped like a single bowl, so that any local minimum is also its global minimum. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Correlation** — the unit-free measure `r = Cov(X,Y)/(s_X s_Y)`, between −1 and 1, of how strongly two variables are *linearly* associated; it never establishes causation. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Covariance** — the average product of two variables' deviations from their means, measuring whether they tend to move together. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## D

**Derivative** — the instantaneous rate of change of a function at a point, defined as `f'(x) = lim_{h→0} (f(x+h) − f(x))/h` and equal to the slope of the tangent line there. See [Calculus](01-math-foundations/02-calculus.md).

**Determinant** — a single number computed from a square matrix (`ad − bc` for a 2×2) that measures how much the matrix scales area; a determinant of zero means the matrix is singular and has no inverse. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Dot Product** — the operation `u · v = Σ u_i v_i` that collapses two equal-length vectors into a single number representing a weighted total; geometrically it equals `||u|| ||v|| cos θ` and so measures similarity. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## E

**Eigenvalue** — the scalar *λ* by which a matrix stretches one of its eigenvectors, satisfying `Av = λv`. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Eigenvector** — a nonzero vector whose direction a matrix leaves unchanged, being only stretched or shrunk by the corresponding eigenvalue. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Expectation** — the long-run average value of a random variable, `E[X] = Σ x·P(X = x)` for a discrete variable. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## F
## G

**Gaussian Distribution** — the bell-shaped continuous distribution determined entirely by its mean *μ* and standard deviation *σ*, also called the normal distribution. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Gradient** — the vector of partial derivatives of a function, `∇f = [∂f/∂x₁, ..., ∂f/∂xₙ]`; it points in the direction of steepest ascent and its length is that steepest rate. See [Calculus](01-math-foundations/02-calculus.md).

**Gradient Descent** — the iterative optimization procedure `w ← w − α∇L(w)`, which repeatedly steps against the gradient to reduce a loss function. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

## H
## I

**Identity Matrix** — the square matrix with 1s on its main diagonal and 0s elsewhere, which leaves any matrix unchanged when multiplied by it. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Independence** — the property that two events carry no information about each other, equivalent to `P(A and B) = P(A)·P(B)`. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## J
## K
## L

**Learning Rate** — the positive scalar *α* in gradient descent that scales each step; too small converges impractically slowly and too large causes oscillation or divergence. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Local Minimum** — a point lower than everything immediately around it but not necessarily the lowest point overall; gradient descent halts there because the gradient is zero. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Loss Function** — a single number, computed as a function of a model's parameters, that measures how wrong the model's predictions are; training means minimizing it. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

## M

**Matrix** — a rectangular grid of numbers arranged in rows and columns, written *m*×*n* for *m* rows and *n* columns, and used to represent datasets and linear transformations. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Matrix Inverse** — the matrix `A^{-1}` that undoes **A**, satisfying `AA^{-1} = I`; it exists only when the determinant is nonzero. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Matrix Multiplication** — the operation `C_ij = Σ_k A_ik B_kj`, a grid of dot products representing the composition of two linear transformations, defined only when the inner dimensions match. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## N

**Norm (L1/L2)** — a measure of a vector's size: the L2 (Euclidean) norm is straight-line length `sqrt(Σ v_i²)` and the L1 (Manhattan) norm is `Σ |v_i|`; they later become L2 and L1 regularization. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Non-Convex Function** — a function with multiple valleys, saddle points, and plateaus, so that gradient descent may settle in a local rather than global minimum depending on where it starts. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

## O
## P

**Partial Derivative** — the derivative `∂f/∂x` of a multi-input function with respect to one variable while all others are held fixed. See [Calculus](01-math-foundations/02-calculus.md).

**Probability Distribution** — the complete specification of how probability is spread across a random variable's possible values, given by a probability mass function for discrete variables and a probability density function for continuous ones. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## Q
## R

**Random Variable** — a rule that assigns a number to each outcome of an uncertain experiment, allowing outcomes to be averaged and analyzed arithmetically. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## S

**Saddle Point** — a flat point that is a minimum along some directions and a maximum along others; the gradient is zero there, but unlike a local minimum it can be escaped. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Sample Statistic** — a quantity such as the sample mean or sample variance computed from collected data, used to estimate the corresponding unknown population parameter. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Scalar** — a single number, as opposed to a vector, matrix, or tensor. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Standard Deviation** — the square root of the variance, expressing a distribution's spread in the same units as the original data. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## T

**Tensor** — an array of numbers with any number of indices, generalizing scalars (0), vectors (1), and matrices (2) to higher dimensions such as batches of images. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Transpose** — the operation `A^T` that flips a matrix across its diagonal, turning rows into columns and an *m*×*n* matrix into an *n*×*m* one. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## U
## V

**Variance** — the average squared distance of a random variable from its mean, `Var(X) = E[X²] − (E[X])²`, measuring how spread out its values are. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Vector** — an ordered list of numbers, written in bold as **v**, representing either a data point or a set of model parameters, and picturable as an arrow in space. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## W
## X
## Y
## Z
