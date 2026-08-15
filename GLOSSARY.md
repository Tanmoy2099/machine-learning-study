# Glossary

Every technical term used in this book is defined here, in alphabetical order, the first time it appears in a chapter. Each entry links back to the chapter that introduces it.

_This glossary is populated incrementally as each part of the book is written._

## A

**Accuracy** — the fraction of all predictions that were correct, $(TP + TN)/n$; it is misleading whenever the classes are imbalanced, because the true-negative count dominates it. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**AdaBoost** — the original boosting algorithm, which trains weak learners sequentially, reweighting examples after each round to emphasize the ones just misclassified, then combines all rounds into a weighted vote. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Adam** — an optimizer that combines momentum's running mean of gradients with RMSProp's running mean of squared gradients, bias-corrects both, and updates $\mathbf{w} \leftarrow \mathbf{w} - \alpha \cdot \hat{m}/(\sqrt{\hat{v}} + \epsilon)$; the default first-choice optimizer for most neural networks. See [Optimizers](04-neural-networks/05-optimizers.md).

**Adapters** — a parameter-efficient fine-tuning method that inserts small trainable bottleneck layers between a pretrained model's existing (frozen) layers, updating only the adapters' parameters during fine-tuning. See [Fine-Tuning and PEFT](06-large-language-models/05-fine-tuning-and-peft.md).

**Adjusted Rand Index (ARI)** — a metric comparing two clusterings (typically a predicted one against known ground-truth labels) that corrects the raw agreement rate for the agreement expected by chance; 1.0 is a perfect match and 0.0 is chance-level agreement. See [Clustering](03-classical-ml/08-clustering.md).

**Agglomerative Clustering** — a hierarchical clustering method that starts with every point as its own cluster and repeatedly merges the closest pair, producing a dendrogram of nested groupings. See [Clustering](03-classical-ml/08-clustering.md).

**Attention** — a mechanism that lets a model look at every position in an input sequence and dynamically weight how much each position contributes to the current output, computed as $\text{softmax}(\mathbf{Q}\mathbf{K}^\mathbf{T}/\sqrt{d_k})\mathbf{V}$ over learned query, key, and value projections; it removes the fixed-size bottleneck of sequence-to-sequence RNNs. See [The Attention Mechanism](05-deep-learning-architectures/03-attention-mechanism.md).

**AUC** — the area under the ROC curve, equal to the probability that a randomly chosen positive example is scored above a randomly chosen negative one; 0.5 is random guessing and 1.0 is a perfect ranker. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Autoencoder** — a network trained to reconstruct its own input after passing it through a narrow bottleneck layer, forcing it to learn a compact latent code that captures the data's essential structure; a nonlinear generalization of PCA. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**All-Reduce** — a collective communication operation in which every worker in a distributed training job contributes a value (typically a gradient) and every worker receives the aggregated (usually averaged) result, with no central coordinator required; the mechanism `DistributedDataParallel` uses to synchronize gradients across data-parallel workers. See [Distributed and Large-Scale Training](08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md).

**Approximate Nearest Neighbor (ANN) Search** — a family of algorithms that find items whose embeddings are *close enough* to a query embedding without exhaustively comparing against every item in the catalog, trading a small, tunable amount of retrieval accuracy for retrieval speed at a scale where an exact search would be too slow; the standard way large-scale retrieval stages narrow billions of candidates down to a shortlist. See [Ranking and Search Systems](08-ml-interviews-and-systems/03-ranking-and-search-systems.md).

## B

**Backpropagation** — the algorithm that computes the exact gradient of the loss with respect to every weight in a network via one forward pass and one backward pass, by applying the chain rule systematically from the output layer back to the input, reusing intermediate results. See [Backpropagation](04-neural-networks/02-backpropagation.md).

**Bagging (Bootstrap Aggregating)** — an ensemble technique that trains many models in parallel on random bootstrap samples of the data and averages their predictions, cancelling out variance without changing bias. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Batch Normalization** — a technique that normalizes a layer's pre-activations to zero mean and unit variance within each mini-batch, then applies a learned scale $\gamma$ and shift $\beta $; it counters vanishing/exploding gradients and lets networks train at much greater depth. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

**Batch Inference** — scoring a large population of examples together on a schedule (hourly, nightly, weekly) by reading an input table and writing an output table, optimizing for throughput rather than the latency of any single prediction. See [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md).

**Bayes' Theorem** — the rule $\mathbf{P}(\mathbf{A}|\mathbf{B}) = \mathbf{P}(\mathbf{B}|\mathbf{A})\mathbf{P}(\mathbf{A})/\mathbf{P}(\mathbf{B})$ for updating a prior belief into a posterior belief after seeing evidence. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Bayesian Optimization** — a hyperparameter search strategy that fits a probabilistic model (commonly a Gaussian process) of "hyperparameters → validation loss" from every trial run so far, and uses it to choose the next combination expected to be most informative, typically reaching a strong result in fewer trials than random search at the cost of running sequentially rather than in parallel. See [Experiment Tracking and Debugging](07-practical-ml-engineering/02-experiment-tracking-and-debugging.md).

**Bernoulli Distribution** — the distribution of a single yes/no trial, taking the value 1 with probability *p* and 0 with probability $1 - p$. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Bias-Variance Tradeoff** — the observation that expected test error splits into $Bias^2 + Variance + \sigma^2$, and that raising model complexity lowers bias while raising variance, so the best model is generally neither the lowest-bias nor the lowest-variance one. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Binomial Distribution** — the distribution of the number of successes in *n* independent Bernoulli trials, each with success probability *p*. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Batching** — serving multiple independent inference requests together in a single forward pass so their matrix multiplications share fixed per-operation overhead, sharply increasing throughput at the cost of making every request in the batch wait for the whole batch to finish. See [Inference Optimization](06-large-language-models/09-inference-optimization.md).

**BLEU** — a precision-oriented n-gram overlap metric between a candidate and one or more reference texts, combining modified n-gram precisions (typically up to 4-grams) via their geometric mean and multiplying by a brevity penalty that punishes candidates shorter than the reference; the standard machine-translation metric. See [Evaluating LLMs](06-large-language-models/08-evaluating-llms.md).

**Boosting** — an ensemble technique that trains weak models sequentially, each one focused on correcting the mistakes of its predecessors, and sums them into a strong model; it attacks bias rather than variance. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Border Point** — in DBSCAN, a point that is within distance $\epsilon $ of a core point but does not itself have enough neighbors to be a core point. See [Clustering](03-classical-ml/08-clustering.md).

**Bottleneck (Latent Space)** — the narrow layer at the center of an autoencoder, of dimension smaller than the input, through which data must pass before reconstruction; the resulting compressed representation is the latent code, and the space of all possible codes is the latent space. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**BPE (Byte-Pair Encoding)** — a subword tokenization algorithm that starts from individual characters and iteratively merges the most frequent adjacent pair of symbols, recording merges in order, until a target vocabulary size is reached; the dominant way modern LLM tokenizers are trained. See [Tokenization](06-large-language-models/01-tokenization.md).

**Bradley-Terry Model** — a probabilistic model of pairwise comparisons in which the probability that item A is preferred over item B is a logistic function of the difference between their underlying scores; the statistical basis for reward-model training in RLHF. See [RLHF and Alignment](06-large-language-models/06-rlhf-and-alignment.md).

## C

**Canary Release** — a gradual rollout technique that shifts a small, increasing fraction of live traffic to a new model version while closely monitoring its metrics, so a regression is caught and can be rolled back before it reaches most users. See [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md).

**Causal Language Modeling** — the self-supervised pretraining objective of predicting the next token given only the tokens before it, trained with cross-entropy loss against the true next token at every position; the objective behind GPT-style decoder-only models. See [Pretraining Objectives](06-large-language-models/02-pretraining-objectives.md).

**Causal Masking** — the technique of zeroing out (setting to $-∞$ before softmax) every attention score from a query position to any key position that comes after it, so a decoder-only model's prediction at position `i` can never see positions $> i$; what makes autoregressive generation well-defined. See [GPT Architecture Deep Dive](06-large-language-models/03-gpt-architecture-deep-dive.md).

**Centroid** — the mean position of all points assigned to a cluster; k-means alternates between assigning points to their nearest centroid and recomputing centroids from the new assignments. See [Clustering](03-classical-ml/08-clustering.md).

**Chain Rule** — the differentiation rule $dy/dx = (dy/du)(du/dx)$ for a composed function, stating that rates of change multiply along a chain; it is the basis of backpropagation. See [Calculus](01-math-foundations/02-calculus.md) and [Backpropagation](04-neural-networks/02-backpropagation.md).

**Chain-of-Thought Prompting** — prompting a model to produce intermediate reasoning steps before its final answer, so the final answer is conditioned on that intermediate computation already sitting in context rather than requiring a correct multi-step answer in a single next-token guess. See [Prompting and In-Context Learning](06-large-language-models/07-prompting-and-in-context-learning.md).

**Classification** — the supervised learning task in which the label is one of a finite set of categories, so the model predicts *which one* rather than *how much*. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Clustering** — the unsupervised task of grouping unlabeled examples so that members of a group resemble one another more than they resemble members of other groups. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Compute-Optimal** — the model-size/dataset-size combination that minimizes a language model's loss for a fixed training compute budget, as predicted by a scaling law; training a model much larger than compute-optimal on too little data wastes compute relative to training a smaller model longer. See [Scaling Laws](06-large-language-models/04-scaling-laws.md).

**Computational Graph** — a representation of a sequence of operations as nodes and edges, where each node's inputs are the outputs of earlier nodes; backpropagation traverses this graph backward, applying the chain rule at each node. See [Backpropagation](04-neural-networks/02-backpropagation.md).

**Concept Drift** — a change, after deployment, in the relationship between a model's features and its label — as opposed to a change in the features' own distribution (data drift) — e.g. a spam filter's word features stay similarly distributed while spammers' tactics change what those same words now indicate. See [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md).

**Context Window** — the maximum number of tokens a model can attend over at once (as input plus generated output); it bounds how many few-shot examples, retrieved documents, or how much conversation history can be included in a single prompt. See [Prompting and In-Context Learning](06-large-language-models/07-prompting-and-in-context-learning.md).

**Conditional Probability** — $\mathbf{P}(\mathbf{A}|\mathbf{B}) = \mathbf{P}(\mathbf{A} and \mathbf{B})/\mathbf{P}(\mathbf{B})$, the probability of *A* given that *B* is known to have happened. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Confusion Matrix** — the 2×2 table of true positives, false positives, false negatives, and true negatives from which every binary classification metric is derived. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Convex Function** — a function shaped like a single bowl, so that any local minimum is also its global minimum. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Convolution** — the sliding-window operation that produces a feature map by overlaying a small kernel at every position of an input and summing the elementwise products, reusing the same weights (weight sharing) everywhere the kernel is applied. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**Core Point** — in DBSCAN, a point that has at least `minPts` other points within distance $\epsilon $ of it; clusters grow outward from core points. See [Clustering](03-classical-ml/08-clustering.md).

**Correlation** — the unit-free measure $r = Cov(\mathbf{X},\mathbf{Y})/(s_X s_Y)$, between −1 and 1, of how strongly two variables are *linearly* associated; it never establishes causation. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Covariance** — the average product of two variables' deviations from their means, measuring whether they tend to move together. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Cross-Entropy** — a loss function measuring the difference between two probability distributions, the true label distribution and the model's predicted distribution, $\mathbf{L} = -\sum  y_i \log (ŷ_i)$; minimizing it is equivalent to maximizing the likelihood of the true labels under the model, and it is the standard loss for classification and for language-model pretraining alike. See [Loss Functions](04-neural-networks/04-loss-functions.md).

**Cross-Fitting (Out-of-Fold Encoding)** — computing a statistic (most often a target encoding) for each row using only the *other* folds of the training data, never the row's own fold, so no row's encoded feature is derived from its own label. See [Data Pipelines and Feature Engineering](07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md).

**Cross-Validation** — the procedure of splitting the data into *k* folds, training *k* fresh models each holding out a different fold, and averaging the *k* scores to get a less noisy performance estimate. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Cold-Start Problem** — the difficulty a recommendation or personalization system faces when it has little or no interaction history for a new user, a new item, or an entirely new product, since collaborative-filtering-style methods have no signal to work from; common mitigations include content-based filtering (using item/user attributes instead of interaction history), popularity-based defaults, and asking new users to state preferences explicitly. See [Recommendation Systems](08-ml-interviews-and-systems/02-recommendation-systems.md).

**Collaborative Filtering** — a recommendation approach that predicts a user's preference for an item using only the interaction patterns of many users and items (e.g., "users similar to you also liked this"), with no need for content/attribute features on either side; user-based collaborative filtering compares users by their rating vectors' cosine similarity, while matrix factorization learns compact latent-factor representations for the same purpose. See [Recommendation Systems](08-ml-interviews-and-systems/02-recommendation-systems.md).

**Content Moderation** — the task of detecting and acting on user-generated content that violates a platform's policies (e.g., spam, harassment, graphic violence), typically framed as an imbalanced binary or multi-label classification problem with an explicit, asymmetric precision/recall tradeoff between wrongly removing legitimate content and letting harmful content through. See [Applied ML Case Studies](08-ml-interviews-and-systems/07-applied-ml-case-studies.md).

## D

**DPO (Direct Preference Optimization)** — an alternative to full RLHF that fine-tunes a model directly on preference pairs using a closed-form loss derived from the same Bradley-Terry preference model as a reward model, skipping the separate reward-model-training and reinforcement-learning stages entirely. See [RLHF and Alignment](06-large-language-models/06-rlhf-and-alignment.md).

**Data Drift (Covariate Shift)** — a change, after deployment, in the distribution of an input feature even though the relationship between features and label has not changed — e.g. average order size grows as a customer base matures, but a given order size still predicts the same outcome probability. See [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md).

**Data Leakage** — the presence in training of information that will not be available at prediction time, such as scaling before splitting or randomly splitting time-ordered rows; it produces offline scores that collapse in production. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**DBSCAN** — a density-based clustering algorithm that groups points reachable from each other through chains of dense neighborhoods, classifying every point as a core, border, or noise point, and naturally discovers non-convex clusters without being told the number of clusters. See [Clustering](03-classical-ml/08-clustering.md).

**Decision Boundary** — the surface in feature space where a classifier's predicted class changes; for logistic regression and linear SVMs it is a straight line or hyperplane, $wᵀx = 0$. See [Logistic Regression](03-classical-ml/02-logistic-regression.md).

**Decision Tree** — a model that predicts by asking a sequence of if/else questions about feature values, splitting the data at each node to make the resulting groups as pure as possible, and predicting from the leaf an example lands in. See [Decision Trees](03-classical-ml/04-decision-trees.md).

**Decoder** — the half of an encoder-decoder architecture (an autoencoder, a VAE, or a sequence-to-sequence model) that maps a compressed latent representation back to the original data space, e.g. reconstructing `x̂` from a latent code $\mathbf{z}$. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**Dendrogram** — a tree diagram recording the order and distance at which agglomerative clustering merged points and clusters, which can be cut at any height to produce a chosen number of clusters. See [Clustering](03-classical-ml/08-clustering.md).

**Derivative** — the instantaneous rate of change of a function at a point, defined as $f'(\mathbf{x}) = lim_{h\rightarrow 0} (f(\mathbf{x}+h) - f(\mathbf{x}))/h$ and equal to the slope of the tangent line there. See [Calculus](01-math-foundations/02-calculus.md).

**Determinant** — a single number computed from a square matrix ($ad - bc$ for a 2×2) that measures how much the matrix scales area; a determinant of zero means the matrix is singular and has no inverse. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Diffusion Model** — a generative model that learns to reverse a fixed forward process which gradually corrupts real data into pure Gaussian noise over many small steps, then generates new samples by starting from noise and repeatedly applying the trained denoising step. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**Discriminator** — in a GAN, the network trained to distinguish real data from the generator's fakes, outputting a probability that a given input is real; its improving judgment is what drives the generator to improve. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**Dot Product** — the operation $\mathbf{u} \cdot  \mathbf{v} = \sum  u_i v_i$ that collapses two equal-length vectors into a single number representing a weighted total; geometrically it equals $||\mathbf{u}|| ||\mathbf{v}|| cos \theta $ and so measures similarity. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Dropout** — a regularization technique that randomly zeroes each neuron's output with probability $p$ on every training forward pass, rescaling survivors by $1/(1-p)$ so the expected signal stays constant; dropout is simply turned off at evaluation time. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

**Data Parallelism** — a distributed-training strategy that replicates the entire model on every worker (GPU), splits the training data into disjoint shards, and has each worker compute a gradient on its own shard before averaging (all-reducing) the gradients across workers; because the full-batch gradient is exactly the mean of equal-sized shards' gradients, this recovers the identical full-batch gradient rather than approximating it. See [Distributed and Large-Scale Training](08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md).

## E

**Early Stopping** — halting training at the point where validation error stops falling and begins to rise, the cheapest form of regularization; typically implemented by checkpointing the model with the best validation metric seen so far. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md) and [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

**Eigenvalue** — the scalar *λ* by which a matrix stretches one of its eigenvectors, satisfying $Av = \lambda \mathbf{v}$. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Eigenvector** — a nonzero vector whose direction a matrix leaves unchanged, being only stretched or shrunk by the corresponding eigenvalue. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Elbow Method** — a heuristic for choosing the number of clusters $k$ in k-means: plot within-cluster sum of squares (WCSS) against $k$ and pick the point where the drop-off sharply flattens. See [Clustering](03-classical-ml/08-clustering.md).

**Embedding** — a dense, low-dimensional vector representation of a discrete object (a word, token, category, or item) learned so that objects with similar meaning or usage end up close together in the vector space; the modern replacement for one-hot encoding a high-cardinality category, and the mechanism by which raw token IDs enter every Transformer-based model. See [Tokenization](06-large-language-models/01-tokenization.md).

**Empirical Risk Minimization** — the core substitution of supervised learning: because the true expected loss on unseen data cannot be computed, you instead minimize the average loss on the training data and hope the two track each other. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Encoder** — the half of an encoder-decoder architecture that maps raw input down to a compressed representation (a latent code, or a sequence of hidden states), which the decoder then consumes. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**Entropy** — a measure, in bits, of how mixed a node's class labels are, $\mathbf{H} = -\sum  pᵢ log₂(pᵢ)$; it is zero for a pure node and maximal when classes are balanced, and decision trees split to reduce it. See [Decision Trees](03-classical-ml/04-decision-trees.md).

**Expectation** — the long-run average value of a random variable, $\mathbf{E}[\mathbf{X}] = \sum  \mathbf{x}\cdot \mathbf{P}(\mathbf{X} = \mathbf{x})$ for a discrete variable. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Experiment Tracking** — the discipline of recording, for every training run, everything needed to reproduce and compare it: hyperparameters, resulting metrics, the code version (a git commit), and the data version (a dataset snapshot identifier), typically via a tool like MLflow. See [Experiment Tracking and Debugging](07-practical-ml-engineering/02-experiment-tracking-and-debugging.md).

**Emergent Abilities** — capabilities of a language model (such as reliably benefiting from chain-of-thought prompting) that appear only once model scale crosses some threshold, rather than improving smoothly and predictably with scale the way loss does. See [Prompting and In-Context Learning](06-large-language-models/07-prompting-and-in-context-learning.md).

**Exploding Gradient** — the growth of gradients toward very large values as they are multiplied backward through many layers each with a per-layer factor greater than 1, causing unstable or divergent training; the mirror-image failure of the vanishing gradient. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

## F

**F1 Score** — the harmonic mean of precision and recall, $2TP/(2TP + FP + FN)$; it is dominated by whichever of the two is smaller and ignores true negatives entirely, which is why it survives class imbalance. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Feature** — one input column of a dataset, that is, one measured property of an example; also called an attribute, a predictor, or an independent variable. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Feature Engineering** — transforming raw columns into inputs a model can better exploit, via techniques such as binning, polynomial and interaction terms, and target encoding, going beyond basic imputation, encoding, and scaling. See [Data Pipelines and Feature Engineering](07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md).

**Few-Shot Prompting** — providing a handful of worked input/output examples in a prompt before the actual query, so the model's next-token predictions are conditioned on having just seen the desired pattern repeated, without any change to its weights. See [Prompting and In-Context Learning](06-large-language-models/07-prompting-and-in-context-learning.md).

**Full Fine-Tuning** — updating every weight of a pretrained model via gradient descent on a task-specific dataset; it can reach the highest achievable quality for a given dataset but costs as much memory and compute as pretraining a model of that size. See [Fine-Tuning and PEFT](06-large-language-models/05-fine-tuning-and-peft.md).

**Feature Store** — a system that computes, stores, and serves feature values for both offline model training and online (real-time) inference from a shared definition, so a feature is guaranteed to be computed the same way in both places; the standard fix for training/serving skew, typically split into an offline store (batch-computed, used for training) and an online store (low-latency, used for serving). See [Feature Stores and Data at Scale](08-ml-interviews-and-systems/04-feature-stores-and-data-at-scale.md).

## G

**GAN (Generative Adversarial Network)** — a generative model consisting of a generator and a discriminator trained simultaneously in opposition, the generator trying to fool the discriminator and the discriminator trying to catch it, with $min_G max_D \mathbf{E}[\log  \mathbf{D}(\mathbf{x})] + \mathbf{E}[\log (1-\mathbf{D}(\mathbf{G}(\mathbf{z})))]$ as the classic objective. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**Gaussian Distribution** — the bell-shaped continuous distribution determined entirely by its mean *μ* and standard deviation *σ*, also called the normal distribution. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Generator** — in a GAN, the network that maps random noise to a fake data point, trained only via how well it fools the discriminator. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**GPT (Decoder-Only Transformer)** — a Transformer variant that keeps only the decoder stack (self-attention plus a feedforward network per block, with causal masking) and removes the encoder and cross-attention entirely, trained with the causal language modeling objective; the architecture behind the GPT model family. See [GPT Architecture Deep Dive](06-large-language-models/03-gpt-architecture-deep-dive.md).

**Gini Impurity** — an alternative to entropy for measuring how mixed a node's class labels are, $Gini = 1 - \sum pᵢ^2$, cheaper to compute (no logarithm) and used as the default splitting criterion in many decision tree implementations. See [Decision Trees](03-classical-ml/04-decision-trees.md).

**Gradient** — the vector of partial derivatives of a function, $\nabla f = [\partial f/\partial x₁, ..., \partial f/\partial xₙ]$; it points in the direction of steepest ascent and its length is that steepest rate. See [Calculus](01-math-foundations/02-calculus.md).

**Gradient Boosting** — a boosting variant that fits each new weak model to the residual errors (more generally, the negative gradient of the loss) of the current ensemble, allowing it to optimize any differentiable loss function. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Gradient Clipping** — capping the magnitude of a computed gradient before it updates weights, most commonly by rescaling the whole gradient vector down to a fixed L2 norm when it exceeds a threshold, preserving direction while preventing exploding gradients from destabilizing training. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

**Gradient Descent** — the iterative optimization procedure $\mathbf{w} ← \mathbf{w} - \alpha \nabla \mathbf{L}(\mathbf{w})$, which repeatedly steps against the gradient to reduce a loss function. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Grid Search** — a hyperparameter search strategy that evaluates every combination in a fixed, explicit grid of values per hyperparameter; exhaustive but its resolution is fixed in advance, so it can never test a value between two grid points. See [Experiment Tracking and Debugging](07-practical-ml-engineering/02-experiment-tracking-and-debugging.md).

**GRU (Gated Recurrent Unit)** — a simplified alternative to the LSTM that merges the cell and hidden states into one vector and uses only two gates (update and reset) instead of three, with roughly 25% fewer parameters and comparable performance on many tasks. See [Recurrent Networks](05-deep-learning-architectures/02-recurrent-networks.md).

**Gradient Accumulation** — summing gradients over several mini-batches (by calling `backward()` repeatedly without resetting `.grad`, then stepping the optimizer once) to simulate a larger effective batch size than fits in memory at once; the intentional, controlled version of the mechanism that silently breaks training when $optimizer.zero_{grad}()$ is forgotten. See [ML Coding Interview Patterns](08-ml-interviews-and-systems/06-ml-coding-interview-patterns.md).

## H

**HumanEval** — a benchmark of 164 hand-written Python programming problems, each with hidden unit tests, scoring a model's generated code by executing it (`pass@k`); measures code-generation correctness directly rather than via text overlap. See [Evaluating LLMs](06-large-language-models/08-evaluating-llms.md).

**Hinge Loss** — the loss $max(0, 1 - \mathbf{y}\cdot f(\mathbf{x}))$ used by soft-margin SVMs; it is exactly zero once a point is correctly classified with margin at least 1, which is what makes only a handful of support vectors matter. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

**Hyperparameter Search** — the systematic process of trying different combinations of settings chosen before training (learning rate, regularization strength, number of trees) and comparing validation performance to pick the best; grid search, random search, and Bayesian optimization are the three standard strategies for deciding which combinations to try. See [Experiment Tracking and Debugging](07-practical-ml-engineering/02-experiment-tracking-and-debugging.md).

**Hypothesis Space** — the family of candidate functions a learning algorithm is allowed to search over; choosing it is what "choosing a model type" means. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

## I

**Identity Matrix** — the square matrix with 1s on its main diagonal and 0s elsewhere, which leaves any matrix unchanged when multiplied by it. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Imputation** — filling in missing values with a substitute such as the column mean, median, or mode; mean imputation preserves the mean but shrinks the variance by the factor $k/n$. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**In-Context Learning** — a pretrained language model's ability to perform a new task purely by conditioning on prompt text (instructions and/or examples), with no gradient update to any weight; the pretrained weights themselves are unchanged, only the context fed into the same fixed model changes. See [Prompting and In-Context Learning](06-large-language-models/07-prompting-and-in-context-learning.md).

**Independence** — the property that two events carry no information about each other, equivalent to $\mathbf{P}(\mathbf{A} and \mathbf{B}) = \mathbf{P}(\mathbf{A})\cdot \mathbf{P}(\mathbf{B})$. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Information Gain** — the reduction in impurity (entropy or Gini) achieved by splitting a node on a given feature; a decision tree greedily picks the split with the highest information gain at each step. See [Decision Trees](03-classical-ml/04-decision-trees.md).

**Irreducible Error** — the noise variance $\sigma^2$ in the labels themselves, a floor on test error that no amount of data or model capacity can beat; a model that appears to beat it is leaking. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

## J

## K

**K-Means** — an unsupervised clustering algorithm that alternates between assigning each point to its nearest centroid and recomputing centroids as the mean of their assigned points, converging to a local minimum of within-cluster sum of squares. See [Clustering](03-classical-ml/08-clustering.md).

**k-means++** — an initialization scheme for k-means that picks each starting centroid with probability proportional to its squared distance from the centroids already chosen, spreading initial centroids out and making a bad local minimum much less likely than random initialization. See [Clustering](03-classical-ml/08-clustering.md).

**Kernel (Filter)** — the small weight matrix (typically 3×3 or 5×5) that a convolutional layer slides across an input, applying the same weights at every position to detect a specific local pattern regardless of where it appears. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**KS Statistic (Kolmogorov-Smirnov Statistic)** — a drift-detection measure equal to the largest vertical gap between two samples' empirical cumulative distribution functions, $\mathbf{D} = max_x |F_{train}(\mathbf{x}) - F_{prod}(\mathbf{x})|$; it catches shape differences between distributions that a simple mean/variance comparison can miss. See [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md).

**Kernel Trick** — the technique of computing the effect of mapping data into a much higher-dimensional feature space, via a kernel function that returns the dot product in that space directly, without ever constructing the mapping explicitly; it lets SVMs fit nonlinear boundaries at linear-model cost. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

**KV Cache** — a store of the Key and Value projections computed for every token already generated, reused at each new generation step instead of being recomputed, since a token's key/value never changes once computed; reduces the total key/value computation of generating $T$ tokens from $O(T^2)$ to $O(T)$. See [Inference Optimization](06-large-language-models/09-inference-optimization.md).

**KNN (K-Nearest Neighbors)** — a lazy learner that makes no training pass at all, instead storing the training data and, at prediction time, finding the $k$ closest stored points to a query and voting (classification) or averaging (regression) their labels. See [K-Nearest Neighbors](03-classical-ml/03-k-nearest-neighbors.md).

## L

**L1/L2 Regularization** — adding a penalty term to the loss proportional to the sum of absolute weights (L1/lasso) or squared weights (L2/ridge), scaled by $\lambda $; L2's gradient contribution $\lambda \mathbf{w}$ makes it equivalent to weight decay, while L1's $\lambda \cdot sign(\mathbf{w})$ can drive weights to exactly zero. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

**Linear Regression** — a supervised learning model that fits a linear relationship between input features and a continuous target by minimizing the sum of squared differences (mean squared error) between predictions and actual values. See [Linear Regression](03-classical-ml/01-linear-regression.md).

**Label** — the output column a supervised model is trained to predict; also called the target, the response, or the dependent variable. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Layer Normalization** — normalizing each token's (or example's) own vector to mean 0 and variance 1 across its features, then applying a learned scale and shift; unlike batch normalization it normalizes across features rather than across a batch, which is what makes it well suited to transformers. See [Transformers](05-deep-learning-architectures/04-transformers.md).

**Leaky ReLU** — the activation $LeakyReLU(\mathbf{z}) = \mathbf{z}$ for $\mathbf{z} > 0$ and $\alpha \mathbf{z}$ otherwise, with a small constant $\alpha $ (commonly `0.01`), fixing plain ReLU's zero gradient for negative inputs by giving it a small nonzero slope instead. See [Activation Functions](04-neural-networks/03-activation-functions.md).

**LLM-as-Judge** — using a separate (often more capable) language model to score or compare open-ended outputs in place of a fixed automatic metric or human annotator; flexible enough to judge qualities like helpfulness, but inherits the judge model's own biases and costs real inference compute per evaluation. See [Evaluating LLMs](06-large-language-models/08-evaluating-llms.md).

**LoRA (Low-Rank Adaptation)** — a parameter-efficient fine-tuning method that freezes a pretrained weight matrix and learns a low-rank update `BA` (two small matrices) added to it, training far fewer parameters than full fine-tuning while approximating the same effect. See [Fine-Tuning and PEFT](06-large-language-models/05-fine-tuning-and-peft.md).

**Learning Curve** — a plot of training and validation error against the *number of training examples*, read to decide whether collecting more data would help. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Learning Rate** — the positive scalar *α* in gradient descent that scales each step; too small converges impractically slowly and too large causes oscillation or divergence. Also commonly written *η* (eta), especially in Part 4 and Part 8 chapters — both symbols denote the same quantity. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Linkage** — the rule that turns a distance between individual points into a distance between whole clusters in agglomerative clustering — single (nearest pair), complete (farthest pair), average, or Ward (smallest increase in total WCSS) — and which one you choose largely determines the resulting dendrogram. See [Clustering](03-classical-ml/08-clustering.md).

**Lloyd's Algorithm** — the standard k-means training loop: alternate assigning each point to its nearest centroid and recomputing centroids from the current assignments until nothing changes. See [Clustering](03-classical-ml/08-clustering.md).

**Local Minimum** — a point lower than everything immediately around it but not necessarily the lowest point overall; gradient descent halts there because the gradient is zero. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Loss Function** — a single number, computed as a function of a model's parameters, that measures how wrong the model's predictions are; training means minimizing it. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**LSTM (Long Short-Term Memory)** — a recurrent cell that adds a separately-maintained cell state updated mostly additively, controlled by forget, input, and output gates (sigmoid vectors deciding what to discard, write, and expose), giving gradients a much shorter path than a vanilla RNN's repeated tanh chain. See [Recurrent Networks](05-deep-learning-architectures/02-recurrent-networks.md).

**Listwise Loss** — a learning-to-rank loss that considers an entire ranked list of candidates at once and optimizes a list-level ordering metric directly, in contrast to a pointwise loss (independent per-item regression/classification) or a pairwise loss (comparing one pair of items at a time). See [Ranking and Search Systems](08-ml-interviews-and-systems/03-ranking-and-search-systems.md).

**Loss Scaling** — multiplying the loss by a large constant before backpropagation in mixed-precision training, which scales every computed gradient up by the same constant (via the chain rule) so that small gradient values do not underflow to zero in FP16, then dividing by the same constant before the optimizer step so the final update is unchanged. See [Distributed and Large-Scale Training](08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md).

## M

**Masked Language Modeling** — the self-supervised pretraining objective (used by BERT-style encoders) of hiding a subset of input tokens and training the model to predict them from the surrounding (both-directions) context, giving the model a bidirectional rather than left-to-right view of text. See [Pretraining Objectives](06-large-language-models/02-pretraining-objectives.md).

**MMLU (Massive Multitask Language Understanding)** — a benchmark of thousands of multiple-choice questions across 57 academic and professional subjects, scored by accuracy; measures broad factual and reasoning knowledge recognition rather than free-form generation ability. See [Evaluating LLMs](06-large-language-models/08-evaluating-llms.md).

**MAE** — mean absolute error, $(1/n) \sum  |yᵢ - ŷᵢ|$; it is in the same units as $\mathbf{y}$, treats every error proportionally, and is robust to outliers. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Margin** — the width of the empty "street" a support vector machine maximizes between the decision boundary and the closest points of each class, equal to $2/‖\mathbf{w}‖$; a wider margin generally means better generalization. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

**Matrix** — a rectangular grid of numbers arranged in rows and columns, written *m*×*n* for *m* rows and *n* columns, and used to represent datasets and linear transformations. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Matrix Inverse** — the matrix $\mathbf{A}^{-1}$ that undoes **A**, satisfying $AA^{-1} = \mathbf{I}$; it exists only when the determinant is nonzero. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Matrix Multiplication** — the operation $C_{ij} = \sum _k A_{ik} B_{kj}$, a grid of dot products representing the composition of two linear transformations, defined only when the inner dimensions match. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Min-Max Normalization** — the rescaling $\mathbf{x}' = (\mathbf{x} - min)/(max - min)$ that maps a column onto `[0, 1]`; it is defined entirely by the two most extreme values, so a single outlier ruins it. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**MLP (Multilayer Perceptron)** — a network of stacked layers of perceptron-like units — an input layer, one or more hidden layers, and an output layer — where each hidden unit draws its own decision boundary and later layers combine them; the ancestor architecture of every neural network in this book. See [The Perceptron and the Multilayer Perceptron](04-neural-networks/01-perceptron-and-mlp.md).

**Mode Collapse** — a GAN failure mode in which the generator discovers that producing only a narrow slice of the real data distribution already fools the discriminator, and stops exploring the rest, yielding realistic but low-diversity output. See [Generative Models](05-deep-learning-architectures/06-generative-models.md).

**Model Serialization** — writing a trained model's learned parameters (and, for some formats, its architecture) to a file that can be reloaded into a running process without repeating training, e.g. `joblib.dump`/`joblib.load` for scikit-learn or a $state_{dict}$ saved with `torch.save` for PyTorch. See [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md).

**Model Serving** — wrapping a loaded model behind a callable interface, typically an API endpoint, so other software can request predictions repeatedly and reliably at the latency and scale a product needs. See [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md).

**Momentum** — an optimizer enhancement that accumulates a running "velocity" from past gradients, weighted so recent gradients count more, and steps by the velocity rather than the raw gradient, letting consistent directions build up speed. See [Optimizers](04-neural-networks/05-optimizers.md).

**MSE** — mean squared error, $(1/n) \sum (yᵢ - ŷᵢ)^2$; it penalizes large errors disproportionately and is in squared units, so RMSE (its square root) is what you report. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Multiple Linear Regression (Multilinear Regression)** — a linear regression model that maps multiple input features to a continuous target using a multi-dimensional hyperplane $ŷ = w₁x₁ + ... + w_d x_d + b$. See [Linear Regression](03-classical-ml/01-linear-regression.md).

**Multi-Head Attention** — running several independent scaled dot-product attention computations in parallel, each on its own lower-dimensional slice of the query/key/value space, then concatenating their outputs, so different heads can specialize in different kinds of relationships. See [The Attention Mechanism](05-deep-learning-architectures/03-attention-mechanism.md).

**Matrix Factorization** — a recommendation technique that represents each user and each item as a compact $k$-dimensional latent vector and predicts a rating as their dot product, learned by gradient descent to minimize squared error between predicted and observed ratings; more memory-efficient at scale than a full user-user similarity matrix. See [Recommendation Systems](08-ml-interviews-and-systems/02-recommendation-systems.md).

**Mixed-Precision Training** — training with the bulk of the forward and backward pass (especially matrix multiplications) computed in 16-bit floating point (FP16/BF16) instead of 32-bit (FP32), halving memory for those tensors and running faster on GPU tensor cores, while keeping a master weight copy in FP32 and using loss scaling to avoid FP16's narrower dynamic range causing small gradients to underflow to zero. See [Distributed and Large-Scale Training](08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md).

**Model Parallelism** — a distributed-training strategy that splits individual layers (most often a large matrix multiplication's weight matrix) across multiple devices, so the model's memory footprint per device shrinks; requires a communication step between devices on every forward and backward pass, which is why it is typically used only within a single, high-bandwidth-connected machine rather than across machines. See [Distributed and Large-Scale Training](08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md).

## N

**Naive Bayes** — a probabilistic classifier that applies Bayes' theorem while "naively" assuming every feature is conditionally independent given the class, which lets it estimate a joint distribution from per-feature statistics alone and remains effective even when the independence assumption is violated. See [Naive Bayes](03-classical-ml/07-naive-bayes.md).

**Noise Point** — in DBSCAN, a point that is neither a core point nor within reach of one, and is therefore assigned no cluster (label $-1$) rather than being forced into the nearest group. See [Clustering](03-classical-ml/08-clustering.md).

**Non-Convex Function** — a function with multiple valleys, saddle points, and plateaus, so that gradient descent may settle in a local rather than global minimum depending on where it starts. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Norm (L1/L2)** — a measure of a vector's size: the L2 (Euclidean) norm is straight-line length $\sqrt{\sum v_i^2}$ and the L1 (Manhattan) norm is $\sum  |v_i|$; they later become L2 and L1 regularization. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**NDCG (Normalized Discounted Cumulative Gain)** — the standard metric for judging a ranked list against graded relevance labels, computed as $DCG / IDCG$ where $DCG = \sum  relᵢ / log₂(i+1)$ discounts a relevant item's contribution by how late it appears in the ranking, and `IDCG` is the DCG of the ideal (sorted-by-relevance) ordering, so $NDCG = 1.0$ exactly when the produced ranking is already ideal. See [Ranking and Search Systems](08-ml-interviews-and-systems/03-ranking-and-search-systems.md).

## O

**Online (Real-Time) Inference** — a persistently running service that accepts one request and returns one prediction within a tight latency budget (milliseconds to low seconds), required whenever a decision blocks a user-facing action. See [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md).

**One-Hot Encoding** — replacing a nominal categorical column of $\mathbf{C}$ categories with $\mathbf{C}$ binary columns, exactly one of which is 1 per row, so no false ordering or spacing is imposed. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Overfitting** — the failure mode in which a model achieves low training error by fitting the noise as well as the signal, and therefore generalizes badly; it is invisible without a held-out set. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

## P

**Padding** — a border of zeros added around a convolution's input before sliding the kernel, most often to control the output size (e.g., "same" padding keeps it equal to the input size) or let the kernel see near the image's edges as fully as its interior. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**Partial Derivative** — the derivative $\frac{\partial f}{\partial x}$ of a multi-input function with respect to one variable while all others are held fixed. See [Calculus](01-math-foundations/02-calculus.md).

**PEFT (Parameter-Efficient Fine-Tuning)** — any fine-tuning approach that freezes the pretrained weights and trains only a small number of new or added parameters (e.g., LoRA, adapters, prefix tuning), reaching much of full fine-tuning's benefit at a fraction of the memory and compute cost. See [Fine-Tuning and PEFT](06-large-language-models/05-fine-tuning-and-peft.md).

**PCA (Principal Component Analysis)** — a linear dimensionality-reduction technique that rotates the data onto a new orthogonal set of axes, ordered by how much variance they capture, so that keeping only the first few retains most of the information while discarding the rest. See [Dimensionality Reduction](03-classical-ml/09-dimensionality-reduction.md).

**Perceptron** — a simplified model of a neuron that computes a weighted sum of its inputs and fires (outputs 1) if the sum clears a threshold, else stays silent (outputs 0); Rosenblatt's 1958 learning algorithm updates its weights from misclassified examples but can only separate linearly separable data. See [The Perceptron and the Multilayer Perceptron](04-neural-networks/01-perceptron-and-mlp.md).

**Perplexity** — $\exp $ of a language model's average cross-entropy loss on a sequence, interpretable as the "effective number of equally likely next-token choices" the model faced on average; the standard metric for comparing base language models on held-out text. See [Evaluating LLMs](06-large-language-models/08-evaluating-llms.md).

**Pooling** — a fixed (unlearned) downsampling operation, most commonly max or average, that shrinks a feature map's spatial size over small windows while keeping its most important information and adding mild translation invariance. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**Positional Encoding** — a fixed vector added to each token's embedding, computed from sine and cosine waves at different frequencies of the token's position, that injects order information into an otherwise permutation-equivariant attention operation. See [Transformers](05-deep-learning-architectures/04-transformers.md).

**PPO (Proximal Policy Optimization)** — the reinforcement learning algorithm classically used in RLHF's final stage to update a language model's policy toward higher-reward outputs while constraining how far it moves from the reference policy in a single update, keeping training stable. See [RLHF and Alignment](06-large-language-models/06-rlhf-and-alignment.md).

**Precision** — $TP/(TP + FP)$, the fraction of the examples a model flagged as positive that really were positive; it divides by the *column* of the confusion matrix, which the model controls. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Prefix Tuning** — a parameter-efficient fine-tuning method that prepends a sequence of trainable "virtual token" vectors to a frozen pretrained model's input (or to each layer's keys/values), learning only those prepended vectors instead of any of the model's original weights. See [Fine-Tuning and PEFT](06-large-language-models/05-fine-tuning-and-peft.md).

**Pretraining** — training a model on a large, unlabeled corpus with a self-supervised objective (causal or masked language modeling) that requires no human-annotated labels, producing general-purpose representations later adapted via fine-tuning or prompting. See [Pretraining Objectives](06-large-language-models/02-pretraining-objectives.md).

**Probability Distribution** — the complete specification of how probability is spread across a random variable's possible values, given by a probability mass function for discrete variables and a probability density function for continuous ones. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Pairwise Loss** — a learning-to-rank loss that compares two candidate items at a time and penalizes the model for scoring the less-relevant one higher, typically via a logistic (RankNet-style) function of the score difference between the pair; the gradient direction always pushes the more-relevant item's score up and the less-relevant item's down, with magnitude scaled by how wrong the current ordering is. See [Ranking and Search Systems](08-ml-interviews-and-systems/03-ranking-and-search-systems.md).

**Pipeline Parallelism** — a distributed-training strategy that splits a model depth-wise into sequential stages placed on different devices, then streams micro-batches through the stages like an assembly line so multiple devices stay busy concurrently; incurs a "bubble" of idle time at the start and end of each batch that shrinks as a fraction of total time with more micro-batches. See [Distributed and Large-Scale Training](08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md).

**Point-in-Time Correctness** — the property that a training example's feature values reflect only information that was actually available at the example's label timestamp, not values computed later; joining "current" feature values onto historical labels violates this and leaks future information into training, producing offline metrics that will not hold up in production. See [Feature Stores and Data at Scale](08-ml-interviews-and-systems/04-feature-stores-and-data-at-scale.md).

**Pointwise Loss** — a learning-to-rank loss that treats ranking as independent per-item regression or classification (predict this item's relevance score in isolation), ignoring how it compares to any other candidate in the same list; simpler than pairwise or listwise losses but does not directly optimize for correct relative ordering. See [Ranking and Search Systems](08-ml-interviews-and-systems/03-ranking-and-search-systems.md).

## Q

**Quantization** — reducing the numeric precision used to store a model's weights (e.g., FP32 to INT8), representing each weight as an integer plus a shared scale factor, cutting memory by the byte-width ratio at the cost of small, bounded reconstruction error. See [Inference Optimization](06-large-language-models/09-inference-optimization.md).

**Query/Key/Value** — the three learned roles attention assigns to each sequence element: a query (what information is needed), a key (what a candidate offers for matching), and a value (what a candidate actually contributes once selected); attention compares a query against every key to weight a combination of values. See [The Attention Mechanism](05-deep-learning-architectures/03-attention-mechanism.md).

## R

**R² (Coefficient of Determination)** — $1 - SS_{res}/SS_{tot}$, the fraction of the variance in $\mathbf{y}$ a regression model explains relative to always predicting the mean; 0 matches that baseline and negative values are worse than it. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Random Forest** — a bagging ensemble of decision trees that also randomizes the subset of features considered at each split, decorrelating the trees so that averaging them removes more variance than bagging alone. See [Ensemble Methods](03-classical-ml/05-ensemble-methods.md).

**Random Search** — a hyperparameter search strategy that samples combinations at random from a specified distribution over each hyperparameter for a fixed budget of trials, instead of enumerating a grid; for a given budget it tests more distinct values along every hyperparameter dimension than grid search, and is the standard default beyond one or two hyperparameters. See [Experiment Tracking and Debugging](07-practical-ml-engineering/02-experiment-tracking-and-debugging.md).

**Random Variable** — a rule that assigns a number to each outcome of an uncertain experiment, allowing outcomes to be averaged and analyzed arithmetically. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Recall** — $TP/(TP + FN)$, the fraction of the genuinely positive examples that the model found; it divides by the *row* of the confusion matrix, which is fixed by the data. Also called sensitivity or the true positive rate. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Regression** — the supervised learning task in which the label is a continuous number, so the model predicts *how much* rather than *which category*. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Regularization** — adding a penalty term $\lambda  \cdot  penalty(\mathbf{w})$ to the loss so the optimizer only pays for large weights when the data demands it; L2/ridge shrinks weights smoothly, L1/lasso drives some to exactly zero. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Reinforcement Learning** — learning without a fixed dataset, where an agent takes actions in an environment that returns rewards, and must find a policy maximizing total reward. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Reward Model** — a model trained on human (or AI) preference judgments between pairs of candidate responses, via a pairwise preference (Bradley-Terry-style) loss, to output a scalar score predicting how much a human would prefer a given response; the second stage of the RLHF pipeline. See [RLHF and Alignment](06-large-language-models/06-rlhf-and-alignment.md).

**RLHF (Reinforcement Learning from Human Feedback)** — a three-stage alignment pipeline — supervised fine-tuning, reward model training, then reinforcement-learning policy optimization against the reward model — used to make a pretrained language model more helpful and harmless than raw next-token prediction alone produces. See [RLHF and Alignment](06-large-language-models/06-rlhf-and-alignment.md).

**ReLU (Rectified Linear Unit)** — the activation $\text{ReLU} (\mathbf{z}) = max(0, \mathbf{z})$, with derivative exactly `1` for positive inputs and `0` for negative ones; its non-shrinking derivative largely sidesteps the vanishing gradient problem, making it the default activation for modern deep networks. See [Activation Functions](04-neural-networks/03-activation-functions.md).

**Reparameterization Trick** — rewriting a VAE's random sampling step $\mathbf{z} ~ \mathbf{N}(\mu , \sigma^2)$ as $\mathbf{z} = \mu  + \sigma  ⊙ \epsilon $ with $\epsilon  ~ \mathbf{N}(0, \mathbf{I})$ drawn independently of the network's parameters, isolating all randomness in $\epsilon $ so gradients can backpropagate through $\mu $ and $\sigma $ via ordinary arithmetic. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**Residual Connection** — a sub-layer computed as $\mathbf{x} + f(\mathbf{x})$ rather than just $f(\mathbf{x})$, so $f$ only has to learn the change needed on top of its input; it gives gradients a direct path through deep stacks of layers and is a standard component of transformer blocks. See [Transformers](05-deep-learning-architectures/04-transformers.md).

**RMSE** — root mean squared error, $\sqrt{MSE}$; it is in the same units as $\mathbf{y}$ and is always at least as large as MAE, with the gap measuring how uneven the errors are. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**RMSProp** — an optimizer that keeps a running average of squared gradients per parameter and divides that parameter's step by the square root of the average, automatically shrinking steps for parameters with a history of large gradients. See [Optimizers](04-neural-networks/05-optimizers.md).

**RNN (Recurrent Neural Network)** — a network that processes a sequence one element at a time, maintaining a hidden state that summarizes everything relevant seen so far and reusing the same weights at every time step; trained via backpropagation through time, and prone to vanishing gradients over long sequences. See [Recurrent Networks](05-deep-learning-architectures/02-recurrent-networks.md).

**ROUGE** — a recall-oriented n-gram overlap metric between a candidate and a reference text, normalizing overlap by the reference's n-gram count (rather than the candidate's, as BLEU does); the standard automatic metric for summarization. See [Evaluating LLMs](06-large-language-models/08-evaluating-llms.md).

**ROC Curve** — the plot of true positive rate against false positive rate across every possible classification threshold; it is invariant to class balance and its area is the AUC. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Ranking** — the stage of a search, feed, or recommendation system that orders a shortlist of candidates by predicted relevance, typically trained with a pointwise, pairwise, or listwise loss and evaluated with a position-aware metric like NDCG; usually the second stage of a retrieval-then-ranking pipeline, applied only to the much smaller candidate set retrieval already narrowed down. See [Ranking and Search Systems](08-ml-interviews-and-systems/03-ranking-and-search-systems.md).

**Retrieval** — the first stage of a large-scale search, feed, or recommendation pipeline, which cheaply narrows an enormous catalog (millions to billions of items) down to a manageable shortlist (hundreds to thousands) using a simple scoring function (often an embedding dot product) combined with approximate nearest neighbor search, so the more expensive ranking stage only has to run on a small candidate set. See [Ranking and Search Systems](08-ml-interviews-and-systems/03-ranking-and-search-systems.md).

## S

**Scaling Law** — the empirical, power-law relationship between a language model's loss and its parameter count, dataset size, and training compute, used to predict how much loss will improve from a given increase in scale and to choose a compute-optimal model size for a fixed training budget. See [Scaling Laws](06-large-language-models/04-scaling-laws.md).

**Saddle Point** — a flat point that is a minimum along some directions and a maximum along others; the gradient is zero there, but unlike a local minimum it can be escaped. See [Optimization Basics](01-math-foundations/04-optimization-basics.md).

**Sample Statistic** — a quantity such as the sample mean or sample variance computed from collected data, used to estimate the corresponding unknown population parameter. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Scalar** — a single number, as opposed to a vector, matrix, or tensor. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Shadow Deployment** — running a new model version on live traffic without letting its predictions affect any real decision, purely to compare its behavior against the current production model risk-free before any rollout. See [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md).

**Sigmoid** — the S-shaped function $\sigma (\mathbf{z}) = 1/(1 + e^{-\mathbf{z}})$ that squashes any real number into `(0, 1)`, turning a linear score into a probability; logistic regression's output layer. See [Logistic Regression](03-classical-ml/02-logistic-regression.md) and [Activation Functions](04-neural-networks/03-activation-functions.md).

**Silhouette Score** — a cluster-quality measure for each point, $s = (b - a)/max(a, b)$, where `a` is mean distance to its own cluster and $b$ is mean distance to the nearest other cluster; averaged over all points, it helps choose the number of clusters $k$ without knowing the true labels. See [Clustering](03-classical-ml/08-clustering.md).

**Softmax** — the generalization of sigmoid to $\mathbf{K}$ classes, $\text{softmax} (\mathbf{z})_k = e^{z_k} / \sum ⱼ e^{z_j}$, which turns a vector of raw scores (logits) into a probability distribution over classes. See [Logistic Regression](03-classical-ml/02-logistic-regression.md).

**Special Tokens (BOS/EOS/PAD/UNK)** — reserved token IDs with fixed structural roles rather than ones learned from corpus frequency: `BOS`/`EOS` mark the start/end of a sequence (teaching a causal model when to stop generating), `PAD` fills sequences out to a common batch length, and `UNK` is a fallback for symbols the vocabulary cannot represent. See [Tokenization](06-large-language-models/01-tokenization.md).

**Specificity** — $TN/(TN + FP)$, the fraction of the genuinely negative examples correctly cleared; $1 - specificity$ is the false positive rate that forms the x-axis of the ROC curve. See [Evaluating Models](02-ml-foundations/04-evaluating-models.md).

**Standard Deviation** — the square root of the variance, expressing a distribution's spread in the same units as the original data. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Standardization** — the rescaling $\mathbf{z} = (\mathbf{x} - \mu )/\sigma $ that gives a column mean 0 and standard deviation 1 without changing the shape of its distribution; also called z-score normalization. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Stride** — the number of positions a convolution's kernel (or a pooling window) moves between computations; larger strides shrink the output faster and reduce computation at the cost of coarser spatial resolution. See [Convolutional Networks](05-deep-learning-architectures/01-convolutional-networks.md).

**Supervised Learning** — learning from examples that each carry a known label, so the model fits a mapping from inputs to answers; it splits into classification and regression. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

**Support Vector** — one of the (typically few) training points that lie exactly on the margin of a support vector machine; deleting or moving any non-support-vector point leaves the fitted model unchanged. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

**SVM (Support Vector Machine)** — a classifier that finds the linear boundary maximizing the margin between classes, made robust to non-separable data by the soft margin and made nonlinear by the kernel trick. See [Support Vector Machines](03-classical-ml/06-support-vector-machines.md).

## T

**Tanh** — the activation $\tanh (\mathbf{z}) = (e^\mathbf{z} - e^{-\mathbf{z}})/(e^\mathbf{z} + e^{-\mathbf{z}})$, a rescaling of sigmoid to the range $(-1, 1)$ with derivative $1 - \tanh^2(\mathbf{z})$. See [Activation Functions](04-neural-networks/03-activation-functions.md).

**Target Encoding** — replacing a categorical value with a single number, $mean(\mathbf{y} | category)$ computed on training data, optionally smoothed toward the global mean and cross-fitted to avoid leaking a row's own label; the standard treatment for high-cardinality categoricals. See [Data Pipelines and Feature Engineering](07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md).

**Tensor** — an array of numbers with any number of indices, generalizing scalars (0), vectors (1), and matrices (2) to higher dimensions such as batches of images. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Tokenization** — the process of converting raw text into a sequence of integer token IDs (and back), the mandatory first step of every text-based model; modern LLMs use subword tokenization (typically BPE), which balances vocabulary size against sequence length. See [Tokenization](06-large-language-models/01-tokenization.md).

**Train/Validation/Test Split** — partitioning the data before any other step into a set used to fit parameters, a set used many times to choose models and hyperparameters, and a set touched exactly once to report an honest final number. See [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md).

**Transformer** — the architecture built around multi-head self-attention, stacking it with a feedforward network inside residual connections and layer normalization, plus positional encoding to restore order information; it parallelizes across the sequence dimension in ways recurrent networks cannot. See [Transformers](05-deep-learning-architectures/04-transformers.md).

**Transpose** — the operation $\mathbf{A}^\mathbf{T}$ that flips a matrix across its diagonal, turning rows into columns and an *m*×*n* matrix into an *n*×*m* one. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Training/Serving Skew** — a bug in which a feature is computed differently in the offline training pipeline than in the online serving path (a different time window, timezone, or code path), so the model sees a subtly different distribution of that feature at inference time than it was trained on, silently degrading production performance without any obvious crash; the primary motivation for feature stores. See [Feature Stores and Data at Scale](08-ml-interviews-and-systems/04-feature-stores-and-data-at-scale.md).

**Trie (Prefix Tree)** — a tree data structure in which each path from the root spells out a prefix, letting all strings sharing a prefix be found in time proportional to the prefix's length rather than the number of stored strings; the classical retrieval structure behind search-autocomplete systems. See [Applied ML Case Studies](08-ml-interviews-and-systems/07-applied-ml-case-studies.md).

## U

**Underfitting** — the failure mode in which a model is too simple to represent the pattern, giving high training error *and* high test error that sit close together. See [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md).

**Unsupervised Learning** — learning from unlabeled data by finding structure in it, as in clustering, dimensionality reduction, and anomaly detection. See [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md).

## V

**VAE (Variational Autoencoder)** — an autoencoder whose encoder outputs the parameters of a distribution (mean and variance) over the latent code rather than a single point, trained with an added KL-divergence term that packs the latent space densely around the origin, making it possible to sample new, plausible outputs. See [Autoencoders](05-deep-learning-architectures/05-autoencoders.md).

**Vanishing Gradient** — the shrinkage of gradients toward zero as they are multiplied backward through many layers each with a per-layer derivative factor less than 1 (e.g., sigmoid's derivative is bounded by `0.25`), which for decades made deep networks nearly untrainable; ReLU-family activations largely avoid it. See [Activation Functions](04-neural-networks/03-activation-functions.md).

**Variance** — the average squared distance of a random variable from its mean, $Var(\mathbf{X}) = \mathbf{E}[X^2] - (\mathbf{E}[\mathbf{X}])^2$, measuring how spread out its values are. See [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md).

**Vector** — an ordered list of numbers, written in bold as **v**, representing either a data point or a set of model parameters, and picturable as an arrow in space. See [Linear Algebra](01-math-foundations/01-linear-algebra.md).

**Vector Quantization** — compressing high-dimensional vectors by running k-means on them and storing only each vector's centroid index, the technique behind product quantization in billion-scale vector search and behind palette-based image compression. See [Clustering](03-classical-ml/08-clustering.md).

## W

**WCSS (Within-Cluster Sum of Squares)** — the k-means objective, the total squared distance from every point to its assigned centroid, $\sum ᵢ ‖xᵢ - \mu _{c(i)}‖^2$; also called inertia in scikit-learn. It always decreases as $k$ grows, which is why choosing $k$ needs the elbow method or silhouette score rather than raw WCSS. See [Clustering](03-classical-ml/08-clustering.md).

**Weight Decay** — the effect of L2 regularization rewritten as $\mathbf{w} ← \mathbf{w}(1-\alpha \lambda ) - \alpha \cdot \partial \mathbf{L}/\partial \mathbf{w}$: every update first multiplicatively shrinks each weight toward zero by a constant factor, before the usual gradient step is applied. See [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md).

## X
## Y

## Z

**Zero-Shot Prompting** — asking a model to perform a task directly from a natural-language instruction alone, with no worked examples in the prompt, relying entirely on what the model absorbed about the task during pretraining. See [Prompting and In-Context Learning](06-large-language-models/07-prompting-and-in-context-learning.md).
