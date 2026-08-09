# Glossary

Every technical term used in this book is defined here, in alphabetical order, the first time it appears in a chapter. Each entry links back to the chapter that introduces it.

_This glossary is populated incrementally as each part of the book is written._

## A

**Accuracy** — the fraction of all predictions that were correct, `(TP + TN)/n`; it is misleading whenever the classes are imbalanced, because the true-negative count dominates it. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**AdaBoost** — the original boosting algorithm, which trains weak learners sequentially, reweighting examples after each round to emphasize the ones just misclassified, then combines all rounds into a weighted vote. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Adam** — an optimizer that combines momentum's running mean of gradients with RMSProp's running mean of squared gradients, bias-corrects both, and updates `w ← w − α·m̂/(√v̂ + ε)`; the default first-choice optimizer for most neural networks. See [Optimizers](04-neural-networks/05-optimizers.md).

**Adjusted Rand Index (ARI)** — a metric comparing two clusterings (typically a predicted one against known ground-truth labels) that corrects the raw agreement rate for the agreement expected by chance; 1.0 is a perfect match and 0.0 is chance-level agreement. See [Clustering](03-classical-ml/08-clustering.md).

**Agglomerative Clustering** — a hierarchical clustering method that starts with every point as its own cluster and repeatedly merges the closest pair, producing a dendrogram of nested groupings. See [Clustering](03-classical-ml/08-clustering.md).

**Attention** — a mechanism that lets a model look at every position in an input sequence and dynamically weight how much each position contributes to the current output, computed as `softmax(QKᵀ/√d_k)V` over learned query, key, and value projections; it removes the fixed-size bottleneck of sequence-to-sequence RNNs. See [The Attention Mechanism](05-deep-learning-architectures/03-attention-mechanism.md).

**AUC** — the area under the ROC curve, equal to the probability that a randomly chosen positive example is scored above a randomly chosen negative one; 0.5 is random guessing and 1.0 is a perfect ranker. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Autoencoder** — a network trained to reconstruct its own input after passing it through a narrow bottleneck layer, forcing it to learn a compact latent code that captures the data's essential structure; a nonlinear generalization of PCA. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

## B

**Backpropagation** — the algorithm that computes the exact gradient of the loss with respect to every weight in a network via one forward pass and one backward pass, by applying the chain rule systematically from the output layer back to the input, reusing intermediate results. See [Backpropagation](04-neural-networks/02-backpropagation.md).

**Bagging (Bootstrap Aggregating)** — an ensemble technique that trains many models in parallel on random bootstrap samples of the data and averages their predictions, cancelling out variance without changing bias. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Batch Normalization** — a technique that normalizes a layer's pre-activations to zero mean and unit variance within each mini-batch, then applies a learned scale `γ` and shift `β`; it counters vanishing/exploding gradients and lets networks train at much greater depth. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

**Bayes' Theorem** — the rule `P(A|B) = P(B|A)P(A)/P(B)` for updating a prior belief into a posterior belief after seeing evidence. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Bernoulli Distribution** — the distribution of a single yes/no trial, taking the value 1 with probability *p* and 0 with probability `1 − p`. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Bias-Variance Tradeoff** — the observation that expected test error splits into `Bias² + Variance + σ²`, and that raising model complexity lowers bias while raising variance, so the best model is generally neither the lowest-bias nor the lowest-variance one. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Binomial Distribution** — the distribution of the number of successes in *n* independent Bernoulli trials, each with success probability *p*. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Boosting** — an ensemble technique that trains weak models sequentially, each one focused on correcting the mistakes of its predecessors, and sums them into a strong model; it attacks bias rather than variance. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Border Point** — in DBSCAN, a point that is within distance `ε` of a core point but does not itself have enough neighbors to be a core point. See [Clustering](03-classical-ml/08-clustering.md).

**Bottleneck (Latent Space)** — the narrow layer at the center of an autoencoder, of dimension smaller than the input, through which data must pass before reconstruction; the resulting compressed representation is the latent code, and the space of all possible codes is the latent space. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

## C

**Centroid** — the mean position of all points assigned to a cluster; k-means alternates between assigning points to their nearest centroid and recomputing centroids from the new assignments. See [Clustering](03-classical-ml/08-clustering.md).

**Chain Rule** — the differentiation rule `dy/dx = (dy/du)(du/dx)` for a composed function, stating that rates of change multiply along a chain; it is the basis of backpropagation. See [Calculus](01-math-foundations/02-calculus.md) and [Backpropagation](04-neural-networks/02-backpropagation.md).

**Classification** — the supervised learning task in which the label is one of a finite set of categories, so the model predicts *which one* rather than *how much*. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Clustering** — the unsupervised task of grouping unlabeled examples so that members of a group resemble one another more than they resemble members of other groups. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Computational Graph** — a representation of a sequence of operations as nodes and edges, where each node's inputs are the outputs of earlier nodes; backpropagation traverses this graph backward, applying the chain rule at each node. See [Backpropagation](04-neural-networks/02-backpropagation.md).

**Conditional Probability** — `P(A|B) = P(A and B)/P(B)`, the probability of *A* given that *B* is known to have happened. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Confusion Matrix** — the 2×2 table of true positives, false positives, false negatives, and true negatives from which every binary classification metric is derived. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Convex Function** — a function shaped like a single bowl, so that any local minimum is also its global minimum. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Convolution** — the sliding-window operation that produces a feature map by overlaying a small kernel at every position of an input and summing the elementwise products, reusing the same weights (weight sharing) everywhere the kernel is applied. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**Core Point** — in DBSCAN, a point that has at least `minPts` other points within distance `ε` of it; clusters grow outward from core points. See [Clustering](03-classical-ml/08-clustering.md).

**Correlation** — the unit-free measure `r = Cov(X,Y)/(s_X s_Y)`, between −1 and 1, of how strongly two variables are *linearly* associated; it never establishes causation. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Covariance** — the average product of two variables' deviations from their means, measuring whether they tend to move together. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Cross-Validation** — the procedure of splitting the data into *k* folds, training *k* fresh models each holding out a different fold, and averaging the *k* scores to get a less noisy performance estimate. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

## D

**Data Leakage** — the presence in training of information that will not be available at prediction time, such as scaling before splitting or randomly splitting time-ordered rows; it produces offline scores that collapse in production. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**DBSCAN** — a density-based clustering algorithm that groups points reachable from each other through chains of dense neighborhoods, classifying every point as a core, border, or noise point, and naturally discovers non-convex clusters without being told the number of clusters. See [Clustering](03-classical-ml/08-clustering.md).

**Decision Boundary** — the surface in feature space where a classifier's predicted class changes; for logistic regression and linear SVMs it is a straight line or hyperplane, `wᵀx = 0`. See [Logistic Regression](03-classical-ml/02-logistic-regression.md).

**Decision Tree** — a model that predicts by asking a sequence of if/else questions about feature values, splitting the data at each node to make the resulting groups as pure as possible, and predicting from the leaf an example lands in. See [Decision Trees](03-classical-ml/04-decision-trees.md).

**Decoder** — the half of an encoder-decoder architecture (an autoencoder, a VAE, or a sequence-to-sequence model) that maps a compressed latent representation back to the original data space, e.g. reconstructing `x̂` from a latent code `z`. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**Dendrogram** — a tree diagram recording the order and distance at which agglomerative clustering merged points and clusters, which can be cut at any height to produce a chosen number of clusters. See [Clustering](03-classical-ml/08-clustering.md).

**Derivative** — the instantaneous rate of change of a function at a point, defined as `f'(x) = lim_{h→0} (f(x+h) − f(x))/h` and equal to the slope of the tangent line there. See [Calculus](01-math-foundations/02-calculus.md).

**Determinant** — a single number computed from a square matrix (`ad − bc` for a 2×2) that measures how much the matrix scales area; a determinant of zero means the matrix is singular and has no inverse. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Diffusion Model** — a generative model that learns to reverse a fixed forward process which gradually corrupts real data into pure Gaussian noise over many small steps, then generates new samples by starting from noise and repeatedly applying the trained denoising step. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**Discriminator** — in a GAN, the network trained to distinguish real data from the generator's fakes, outputting a probability that a given input is real; its improving judgment is what drives the generator to improve. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**Dot Product** — the operation `u · v = Σ u_i v_i` that collapses two equal-length vectors into a single number representing a weighted total; geometrically it equals `||u|| ||v|| cos θ` and so measures similarity. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Dropout** — a regularization technique that randomly zeroes each neuron's output with probability `p` on every training forward pass, rescaling survivors by `1/(1−p)` so the expected signal stays constant; dropout is simply turned off at evaluation time. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

## E

**Early Stopping** — halting training at the point where validation error stops falling and begins to rise, the cheapest form of regularization; typically implemented by checkpointing the model with the best validation metric seen so far. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md) and [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

**Eigenvalue** — the scalar *λ* by which a matrix stretches one of its eigenvectors, satisfying `Av = λv`. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Eigenvector** — a nonzero vector whose direction a matrix leaves unchanged, being only stretched or shrunk by the corresponding eigenvalue. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Elbow Method** — a heuristic for choosing the number of clusters `k` in k-means: plot within-cluster sum of squares (WCSS) against `k` and pick the point where the drop-off sharply flattens. See [Clustering](03-classical-ml/08-clustering.md).

**Empirical Risk Minimization** — the core substitution of supervised learning: because the true expected loss on unseen data cannot be computed, you instead minimize the average loss on the training data and hope the two track each other. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Encoder** — the half of an encoder-decoder architecture that maps raw input down to a compressed representation (a latent code, or a sequence of hidden states), which the decoder then consumes. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**Entropy** — a measure, in bits, of how mixed a node's class labels are, `H = −Σ pᵢ log₂(pᵢ)`; it is zero for a pure node and maximal when classes are balanced, and decision trees split to reduce it. See [Decision Trees](03-classical-ml/04-decision-trees.md).

**Expectation** — the long-run average value of a random variable, `E[X] = Σ x·P(X = x)` for a discrete variable. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Exploding Gradient** — the growth of gradients toward very large values as they are multiplied backward through many layers each with a per-layer factor greater than 1, causing unstable or divergent training; the mirror-image failure of the vanishing gradient. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

## F

**F1 Score** — the harmonic mean of precision and recall, `2TP/(2TP + FP + FN)`; it is dominated by whichever of the two is smaller and ignores true negatives entirely, which is why it survives class imbalance. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Feature** — one input column of a dataset, that is, one measured property of an example; also called an attribute, a predictor, or an independent variable. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

## G

**GAN (Generative Adversarial Network)** — a generative model consisting of a generator and a discriminator trained simultaneously in opposition, the generator trying to fool the discriminator and the discriminator trying to catch it, with `min_G max_D E[log D(x)] + E[log(1-D(G(z)))]` as the classic objective. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**Gaussian Distribution** — the bell-shaped continuous distribution determined entirely by its mean *μ* and standard deviation *σ*, also called the normal distribution. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Generator** — in a GAN, the network that maps random noise to a fake data point, trained only via how well it fools the discriminator. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**Gini Impurity** — an alternative to entropy for measuring how mixed a node's class labels are, `Gini = 1 − Σ pᵢ²`, cheaper to compute (no logarithm) and used as the default splitting criterion in many decision tree implementations. See [Decision Trees](03-classical-ml/04-decision-trees.md).

**Gradient** — the vector of partial derivatives of a function, `∇f = [∂f/∂x₁, ..., ∂f/∂xₙ]`; it points in the direction of steepest ascent and its length is that steepest rate. See [Calculus](01-math-foundations/02-calculus.md).

**Gradient Boosting** — a boosting variant that fits each new weak model to the residual errors (more generally, the negative gradient of the loss) of the current ensemble, allowing it to optimize any differentiable loss function. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Gradient Clipping** — capping the magnitude of a computed gradient before it updates weights, most commonly by rescaling the whole gradient vector down to a fixed L2 norm when it exceeds a threshold, preserving direction while preventing exploding gradients from destabilizing training. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

**Gradient Descent** — the iterative optimization procedure `w ← w − α∇L(w)`, which repeatedly steps against the gradient to reduce a loss function. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**GRU (Gated Recurrent Unit)** — a simplified alternative to the LSTM that merges the cell and hidden states into one vector and uses only two gates (update and reset) instead of three, with roughly 25% fewer parameters and comparable performance on many tasks. See [Recurrent Networks](05-deep-learning-architectures/02-recurrent-networks.md).

## H

**Hinge Loss** — the loss `max(0, 1 − y·f(x))` used by soft-margin SVMs; it is exactly zero once a point is correctly classified with margin at least 1, which is what makes only a handful of support vectors matter. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

**Hypothesis Space** — the family of candidate functions a learning algorithm is allowed to search over; choosing it is what "choosing a model type" means. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

## I

**Identity Matrix** — the square matrix with 1s on its main diagonal and 0s elsewhere, which leaves any matrix unchanged when multiplied by it. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Imputation** — filling in missing values with a substitute such as the column mean, median, or mode; mean imputation preserves the mean but shrinks the variance by the factor `k/n`. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Independence** — the property that two events carry no information about each other, equivalent to `P(A and B) = P(A)·P(B)`. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Information Gain** — the reduction in impurity (entropy or Gini) achieved by splitting a node on a given feature; a decision tree greedily picks the split with the highest information gain at each step. See [Decision Trees](03-classical-ml/04-decision-trees.md).

**Irreducible Error** — the noise variance `σ²` in the labels themselves, a floor on test error that no amount of data or model capacity can beat; a model that appears to beat it is leaking. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

## J

## K

**K-Means** — an unsupervised clustering algorithm that alternates between assigning each point to its nearest centroid and recomputing centroids as the mean of their assigned points, converging to a local minimum of within-cluster sum of squares. See [Clustering](03-classical-ml/08-clustering.md).

**k-means++** — an initialization scheme for k-means that picks each starting centroid with probability proportional to its squared distance from the centroids already chosen, spreading initial centroids out and making a bad local minimum much less likely than random initialization. See [Clustering](03-classical-ml/08-clustering.md).

**Kernel (Filter)** — the small weight matrix (typically 3×3 or 5×5) that a convolutional layer slides across an input, applying the same weights at every position to detect a specific local pattern regardless of where it appears. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**Kernel Trick** — the technique of computing the effect of mapping data into a much higher-dimensional feature space, via a kernel function that returns the dot product in that space directly, without ever constructing the mapping explicitly; it lets SVMs fit nonlinear boundaries at linear-model cost. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

**KNN (K-Nearest Neighbors)** — a lazy learner that makes no training pass at all, instead storing the training data and, at prediction time, finding the `k` closest stored points to a query and voting (classification) or averaging (regression) their labels. See [K-Nearest Neighbors](03-classical-ml/03-k-nearest-neighbors.md).

## L

**L1/L2 Regularization** — adding a penalty term to the loss proportional to the sum of absolute weights (L1/lasso) or squared weights (L2/ridge), scaled by `λ`; L2's gradient contribution `λw` makes it equivalent to weight decay, while L1's `λ·sign(w)` can drive weights to exactly zero. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

**Label** — the output column a supervised model is trained to predict; also called the target, the response, or the dependent variable. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Layer Normalization** — normalizing each token's (or example's) own vector to mean 0 and variance 1 across its features, then applying a learned scale and shift; unlike batch normalization it normalizes across features rather than across a batch, which is what makes it well suited to transformers. See [Transformers](05-deep-learning-architectures/04-transformers.md).

**Leaky ReLU** — the activation `LeakyReLU(z) = z` for `z > 0` and `αz` otherwise, with a small constant `α` (commonly `0.01`), fixing plain ReLU's zero gradient for negative inputs by giving it a small nonzero slope instead. See [Activation Functions](04-neural-networks/03-activation-functions.md).

**Learning Curve** — a plot of training and validation error against the *number of training examples*, read to decide whether collecting more data would help. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Learning Rate** — the positive scalar *α* in gradient descent that scales each step; too small converges impractically slowly and too large causes oscillation or divergence. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Linkage** — the rule that turns a distance between individual points into a distance between whole clusters in agglomerative clustering — single (nearest pair), complete (farthest pair), average, or Ward (smallest increase in total WCSS) — and which one you choose largely determines the resulting dendrogram. See [Clustering](03-classical-ml/08-clustering.md).

**Lloyd's Algorithm** — the standard k-means training loop: alternate assigning each point to its nearest centroid and recomputing centroids from the current assignments until nothing changes. See [Clustering](03-classical-ml/08-clustering.md).

**Local Minimum** — a point lower than everything immediately around it but not necessarily the lowest point overall; gradient descent halts there because the gradient is zero. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Loss Function** — a single number, computed as a function of a model's parameters, that measures how wrong the model's predictions are; training means minimizing it. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**LSTM (Long Short-Term Memory)** — a recurrent cell that adds a separately-maintained cell state updated mostly additively, controlled by forget, input, and output gates (sigmoid vectors deciding what to discard, write, and expose), giving gradients a much shorter path than a vanilla RNN's repeated tanh chain. See [Recurrent Networks](05-deep-learning-architectures/02-recurrent-networks.md).

## M

**MAE** — mean absolute error, `(1/n) Σ |yᵢ − ŷᵢ|`; it is in the same units as `y`, treats every error proportionally, and is robust to outliers. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Margin** — the width of the empty "street" a support vector machine maximizes between the decision boundary and the closest points of each class, equal to `2/‖w‖`; a wider margin generally means better generalization. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

**Matrix** — a rectangular grid of numbers arranged in rows and columns, written *m*×*n* for *m* rows and *n* columns, and used to represent datasets and linear transformations. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Matrix Inverse** — the matrix `A^{-1}` that undoes **A**, satisfying `AA^{-1} = I`; it exists only when the determinant is nonzero. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Matrix Multiplication** — the operation `C_ij = Σ_k A_ik B_kj`, a grid of dot products representing the composition of two linear transformations, defined only when the inner dimensions match. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Min-Max Normalization** — the rescaling `x' = (x − min)/(max − min)` that maps a column onto `[0, 1]`; it is defined entirely by the two most extreme values, so a single outlier ruins it. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**MLP (Multilayer Perceptron)** — a network of stacked layers of perceptron-like units — an input layer, one or more hidden layers, and an output layer — where each hidden unit draws its own decision boundary and later layers combine them; the ancestor architecture of every neural network in this book. See [The Perceptron and the Multilayer Perceptron](04-neural-networks/01-perceptron-and-mlp.md).

**Mode Collapse** — a GAN failure mode in which the generator discovers that producing only a narrow slice of the real data distribution already fools the discriminator, and stops exploring the rest, yielding realistic but low-diversity output. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**Momentum** — an optimizer enhancement that accumulates a running "velocity" from past gradients, weighted so recent gradients count more, and steps by the velocity rather than the raw gradient, letting consistent directions build up speed. See [Optimizers](04-neural-networks/05-optimizers.md).

**MSE** — mean squared error, `(1/n) Σ (yᵢ − ŷᵢ)²`; it penalizes large errors disproportionately and is in squared units, so RMSE (its square root) is what you report. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Multi-Head Attention** — running several independent scaled dot-product attention computations in parallel, each on its own lower-dimensional slice of the query/key/value space, then concatenating their outputs, so different heads can specialize in different kinds of relationships. See [The Attention Mechanism](05-deep-learning-architectures/03-attention-mechanism.md).

## N

**Naive Bayes** — a probabilistic classifier that applies Bayes' theorem while "naively" assuming every feature is conditionally independent given the class, which lets it estimate a joint distribution from per-feature statistics alone and remains effective even when the independence assumption is violated. See [Naive Bayes](03-classical-ml/07-naive-bayes.md).

**Noise Point** — in DBSCAN, a point that is neither a core point nor within reach of one, and is therefore assigned no cluster (label `-1`) rather than being forced into the nearest group. See [Clustering](03-classical-ml/08-clustering.md).

**Non-Convex Function** — a function with multiple valleys, saddle points, and plateaus, so that gradient descent may settle in a local rather than global minimum depending on where it starts. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Norm (L1/L2)** — a measure of a vector's size: the L2 (Euclidean) norm is straight-line length `sqrt(Σ v_i²)` and the L1 (Manhattan) norm is `Σ |v_i|`; they later become L2 and L1 regularization. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## O

**One-Hot Encoding** — replacing a nominal categorical column of `C` categories with `C` binary columns, exactly one of which is 1 per row, so no false ordering or spacing is imposed. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Overfitting** — the failure mode in which a model achieves low training error by fitting the noise as well as the signal, and therefore generalizes badly; it is invisible without a held-out set. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

## P

**Padding** — a border of zeros added around a convolution's input before sliding the kernel, most often to control the output size (e.g., "same" padding keeps it equal to the input size) or let the kernel see near the image's edges as fully as its interior. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**Partial Derivative** — the derivative `∂f/∂x` of a multi-input function with respect to one variable while all others are held fixed. See [Calculus](01-math-foundations/02-calculus.md).

**PCA (Principal Component Analysis)** — a linear dimensionality-reduction technique that rotates the data onto a new orthogonal set of axes, ordered by how much variance they capture, so that keeping only the first few retains most of the information while discarding the rest. See [Dimensionality Reduction](03-classical-ml/09-dimensionality-reduction.md).

**Perceptron** — a simplified model of a neuron that computes a weighted sum of its inputs and fires (outputs 1) if the sum clears a threshold, else stays silent (outputs 0); Rosenblatt's 1958 learning algorithm updates its weights from misclassified examples but can only separate linearly separable data. See [The Perceptron and the Multilayer Perceptron](04-neural-networks/01-perceptron-and-mlp.md).

**Pooling** — a fixed (unlearned) downsampling operation, most commonly max or average, that shrinks a feature map's spatial size over small windows while keeping its most important information and adding mild translation invariance. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**Positional Encoding** — a fixed vector added to each token's embedding, computed from sine and cosine waves at different frequencies of the token's position, that injects order information into an otherwise permutation-equivariant attention operation. See [Transformers](05-deep-learning-architectures/04-transformers.md).

**Precision** — `TP/(TP + FP)`, the fraction of the examples a model flagged as positive that really were positive; it divides by the *column* of the confusion matrix, which the model controls. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Probability Distribution** — the complete specification of how probability is spread across a random variable's possible values, given by a probability mass function for discrete variables and a probability density function for continuous ones. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

## Q

**Query/Key/Value** — the three learned roles attention assigns to each sequence element: a query (what information is needed), a key (what a candidate offers for matching), and a value (what a candidate actually contributes once selected); attention compares a query against every key to weight a combination of values. See [The Attention Mechanism](05-deep-learning-architectures/03-attention-mechanism.md).

## R

**R² (Coefficient of Determination)** — `1 − SS_res/SS_tot`, the fraction of the variance in `y` a regression model explains relative to always predicting the mean; 0 matches that baseline and negative values are worse than it. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Random Forest** — a bagging ensemble of decision trees that also randomizes the subset of features considered at each split, decorrelating the trees so that averaging them removes more variance than bagging alone. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Random Variable** — a rule that assigns a number to each outcome of an uncertain experiment, allowing outcomes to be averaged and analyzed arithmetically. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Recall** — `TP/(TP + FN)`, the fraction of the genuinely positive examples that the model found; it divides by the *row* of the confusion matrix, which is fixed by the data. Also called sensitivity or the true positive rate. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Regression** — the supervised learning task in which the label is a continuous number, so the model predicts *how much* rather than *which category*. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Regularization** — adding a penalty term `λ · penalty(w)` to the loss so the optimizer only pays for large weights when the data demands it; L2/ridge shrinks weights smoothly, L1/lasso drives some to exactly zero. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Reinforcement Learning** — learning without a fixed dataset, where an agent takes actions in an environment that returns rewards, and must find a policy maximizing total reward. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**ReLU (Rectified Linear Unit)** — the activation `ReLU(z) = max(0, z)`, with derivative exactly `1` for positive inputs and `0` for negative ones; its non-shrinking derivative largely sidesteps the vanishing gradient problem, making it the default activation for modern deep networks. See [Activation Functions](04-neural-networks/03-activation-functions.md).

**Reparameterization Trick** — rewriting a VAE's random sampling step `z ~ N(μ, σ²)` as `z = μ + σ ⊙ ε` with `ε ~ N(0, I)` drawn independently of the network's parameters, isolating all randomness in `ε` so gradients can backpropagate through `μ` and `σ` via ordinary arithmetic. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**Residual Connection** — a sub-layer computed as `x + f(x)` rather than just `f(x)`, so `f` only has to learn the change needed on top of its input; it gives gradients a direct path through deep stacks of layers and is a standard component of transformer blocks. See [Transformers](05-deep-learning-architectures/04-transformers.md).

**RMSE** — root mean squared error, `√MSE`; it is in the same units as `y` and is always at least as large as MAE, with the gap measuring how uneven the errors are. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**RMSProp** — an optimizer that keeps a running average of squared gradients per parameter and divides that parameter's step by the square root of the average, automatically shrinking steps for parameters with a history of large gradients. See [Optimizers](04-neural-networks/05-optimizers.md).

**RNN (Recurrent Neural Network)** — a network that processes a sequence one element at a time, maintaining a hidden state that summarizes everything relevant seen so far and reusing the same weights at every time step; trained via backpropagation through time, and prone to vanishing gradients over long sequences. See [Recurrent Networks](05-deep-learning-architectures/02-recurrent-networks.md).

**ROC Curve** — the plot of true positive rate against false positive rate across every possible classification threshold; it is invariant to class balance and its area is the AUC. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

## S

**Saddle Point** — a flat point that is a minimum along some directions and a maximum along others; the gradient is zero there, but unlike a local minimum it can be escaped. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Sample Statistic** — a quantity such as the sample mean or sample variance computed from collected data, used to estimate the corresponding unknown population parameter. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Scalar** — a single number, as opposed to a vector, matrix, or tensor. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Sigmoid** — the S-shaped function `σ(z) = 1/(1 + e^{−z})` that squashes any real number into `(0, 1)`, turning a linear score into a probability; logistic regression's output layer. See [Logistic Regression](03-classical-ml/02-logistic-regression.md) and [Activation Functions](04-neural-networks/03-activation-functions.md).

**Silhouette Score** — a cluster-quality measure for each point, `s = (b − a)/max(a, b)`, where `a` is mean distance to its own cluster and `b` is mean distance to the nearest other cluster; averaged over all points, it helps choose the number of clusters `k` without knowing the true labels. See [Clustering](03-classical-ml/08-clustering.md).

**Softmax** — the generalization of sigmoid to `K` classes, `softmax(z)_k = e^{z_k} / Σⱼ e^{z_j}`, which turns a vector of raw scores (logits) into a probability distribution over classes. See [Logistic Regression](03-classical-ml/02-logistic-regression.md).

**Specificity** — `TN/(TN + FP)`, the fraction of the genuinely negative examples correctly cleared; `1 − specificity` is the false positive rate that forms the x-axis of the ROC curve. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Standard Deviation** — the square root of the variance, expressing a distribution's spread in the same units as the original data. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Standardization** — the rescaling `z = (x − μ)/σ` that gives a column mean 0 and standard deviation 1 without changing the shape of its distribution; also called z-score normalization. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Stride** — the number of positions a convolution's kernel (or a pooling window) moves between computations; larger strides shrink the output faster and reduce computation at the cost of coarser spatial resolution. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**Supervised Learning** — learning from examples that each carry a known label, so the model fits a mapping from inputs to answers; it splits into classification and regression. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Support Vector** — one of the (typically few) training points that lie exactly on the margin of a support vector machine; deleting or moving any non-support-vector point leaves the fitted model unchanged. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

**SVM (Support Vector Machine)** — a classifier that finds the linear boundary maximizing the margin between classes, made robust to non-separable data by the soft margin and made nonlinear by the kernel trick. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

## T

**Tanh** — the activation `tanh(z) = (e^z − e^{-z})/(e^z + e^{-z})`, a rescaling of sigmoid to the range `(−1, 1)` with derivative `1 − tanh²(z)`. See [Activation Functions](04-neural-networks/03-activation-functions.md).

**Tensor** — an array of numbers with any number of indices, generalizing scalars (0), vectors (1), and matrices (2) to higher dimensions such as batches of images. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Train/Validation/Test Split** — partitioning the data before any other step into a set used to fit parameters, a set used many times to choose models and hyperparameters, and a set touched exactly once to report an honest final number. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Transformer** — the architecture built around multi-head self-attention, stacking it with a feedforward network inside residual connections and layer normalization, plus positional encoding to restore order information; it parallelizes across the sequence dimension in ways recurrent networks cannot. See [Transformers](05-deep-learning-architectures/04-transformers.md).

**Transpose** — the operation `A^T` that flips a matrix across its diagonal, turning rows into columns and an *m*×*n* matrix into an *n*×*m* one. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

## U

**Underfitting** — the failure mode in which a model is too simple to represent the pattern, giving high training error *and* high test error that sit close together. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Unsupervised Learning** — learning from unlabeled data by finding structure in it, as in clustering, dimensionality reduction, and anomaly detection. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

## V

**VAE (Variational Autoencoder)** — an autoencoder whose encoder outputs the parameters of a distribution (mean and variance) over the latent code rather than a single point, trained with an added KL-divergence term that packs the latent space densely around the origin, making it possible to sample new, plausible outputs. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**Vanishing Gradient** — the shrinkage of gradients toward zero as they are multiplied backward through many layers each with a per-layer derivative factor less than 1 (e.g., sigmoid's derivative is bounded by `0.25`), which for decades made deep networks nearly untrainable; ReLU-family activations largely avoid it. See [Activation Functions](04-neural-networks/03-activation-functions.md).

**Variance** — the average squared distance of a random variable from its mean, `Var(X) = E[X²] − (E[X])²`, measuring how spread out its values are. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Vector** — an ordered list of numbers, written in bold as **v**, representing either a data point or a set of model parameters, and picturable as an arrow in space. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Vector Quantization** — compressing high-dimensional vectors by running k-means on them and storing only each vector's centroid index, the technique behind product quantization in billion-scale vector search and behind palette-based image compression. See [Clustering](03-classical-ml/08-clustering.md).

## W

**WCSS (Within-Cluster Sum of Squares)** — the k-means objective, the total squared distance from every point to its assigned centroid, `Σᵢ ‖xᵢ − μ_{c(i)}‖²`; also called inertia in scikit-learn. It always decreases as `k` grows, which is why choosing `k` needs the elbow method or silhouette score rather than raw WCSS. See [Clustering](03-classical-ml/08-clustering.md).

**Weight Decay** — the effect of L2 regularization rewritten as `w ← w(1−αλ) − α·∂L/∂w`: every update first multiplicatively shrinks each weight toward zero by a constant factor, before the usual gradient step is applied. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

## X
## Y
## Z
