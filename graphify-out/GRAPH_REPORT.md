# Graph Report - Machine Learning  (2026-08-15)

## Corpus Check
- 61 files · ~337,254 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 294 nodes · 296 edges · 72 communities (21 shown, 51 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 28 edges (avg confidence: 0.79)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- How To Use This Book
- Test Verify Chapter Make Valid
- Math Foundations Calculus Vanishing
- Neural Networks Loss Functions
- Large Language Models Scaling
- Neural Networks Optimizers
- Math Foundations Linear Algebra
- Classical Ml Naive Bayes
- Large Language Models Inference
- Large Language Models Tokenization
- Large Language Models Kv
- Scripts Latex Converter
- Math Foundations Calculus Gradient
- Math Foundations Calculus Chain
- Math Foundations Probability And
- Large Language Models Chain
- Large Language Models Quantization
- Practical Ml Engineering Training
- Ml Interviews And Systems
- Math Foundations Linear Algebra
- Math Foundations Calculus Sigmoid
- Math Foundations Probability And
- Math Foundations Probability And
- Classical Ml Ensemble Methods
- Large Language Models Bleu
- Practical Ml Engineering Drift
- Ml Interviews And Systems
- Ml Interviews And Systems
- Github Copilot Instructions Doc
- Agents Rules Graphify Rule
- Math Foundations Linear Algebra
- Math Foundations Calculus Derivative
- Math Foundations Probability And
- Math Foundations Probability And
- Math Foundations Optimization Basics
- Math Foundations Optimization Basics
- Ml Foundations What Is
- Ml Foundations Data Features
- Ml Foundations Data Features
- Ml Foundations Data Features
- Ml Foundations Bias Variance
- Ml Foundations Bias Variance
- Ml Foundations Evaluating Models
- Ml Foundations Evaluating Models
- Ml Foundations Evaluating Models
- Classical Ml Logistic Regression
- Classical Ml K Nearest
- Classical Ml Support Vector
- Neural Networks Regularization Early
- Large Language Models Zero
- Large Language Models Evaluating
- Large Language Models Humaneval
- Large Language Models Mmlu
- Large Language Models Batching
- Practical Ml Engineering Binning
- Practical Ml Engineering Experiment
- Practical Ml Engineering Experiment
- Practical Ml Engineering Hyperparameter
- Practical Ml Engineering Batch
- Practical Ml Engineering Canary
- Practical Ml Engineering Online
- Ml Interviews And Systems
- Ml Interviews And Systems
- Ml Interviews And Systems
- Claude Settings Local Settings
- Scripts Verify Chapter Rationale
- Tests Test Verify Chapter Rationale
- Tests Test Verify Chapter Rationale
- Tests Test Verify Chapter Rationale
- Tests Test Verify Chapter Rationale

## God Nodes (most connected - your core abstractions)
1. `verify_chapter()` - 14 edges
2. `make_valid_chapter()` - 13 edges
3. `write_chapter()` - 13 edges
4. `Transformer encoder block` - 9 edges
5. `Principal Component Analysis (PCA)` - 8 edges
6. `Naive Bayes conditional independence assumption` - 7 edges
7. `Adam optimizer` - 7 edges
8. `Backpropagation algorithm` - 6 edges
9. `Tokenization (chapter)` - 6 edges
10. `LoRA (Low-Rank Adaptation)` - 6 edges

## Surprising Connections (you probably didn't know these)
- `LoRA (Low-Rank Adaptation)` --semantically_similar_to--> `Principal Component Analysis (PCA)`  [INFERRED] [semantically similar]
  06-large-language-models/05-fine-tuning-and-peft.md → 03-classical-ml/09-dimensionality-reduction.md
- `Bayes' Theorem` --semantically_similar_to--> `Information Gain (ID3)`  [INFERRED] [semantically similar]
  01-math-foundations/03-probability-and-statistics.md → 03-classical-ml/04-decision-trees.md
- `Learning Rate` --semantically_similar_to--> `Gradient Boosting`  [INFERRED] [semantically similar]
  01-math-foundations/04-optimization-basics.md → 03-classical-ml/05-ensemble-methods.md
- `Mixed-Precision Training` --semantically_similar_to--> `Quantization`  [INFERRED] [semantically similar]
  08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md → 06-large-language-models/09-inference-optimization.md
- `Missing zero_grad() Bug (Category 3)` --semantically_similar_to--> `Training-Debugging Checklist`  [INFERRED] [semantically similar]
  08-ml-interviews-and-systems/06-ml-coding-interview-patterns.md → 07-practical-ml-engineering/02-experiment-tracking-and-debugging.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Complexity Dial as Bias-Variance Control** — 02_ml_foundations_03_bias_variance_overfitting_decomposition, 03_classical_ml_03_k_nearest_neighbors_k_hyperparameter, 03_classical_ml_04_decision_trees_pruning_depth_control, 03_classical_ml_01_linear_regression_ridge_lasso, 03_classical_ml_06_support_vector_machines_c_parameter [INFERRED 0.85]
- **Universal Gradient-Descent Training Loop** — 01_math_foundations_04_optimization_basics_gradient_descent, 03_classical_ml_01_linear_regression_ols, 03_classical_ml_02_logistic_regression_binary_cross_entropy, 03_classical_ml_05_ensemble_methods_gradient_boosting [EXTRACTED 1.00]
- **Linear Score + Squashing/Margin Family** — 02_ml_foundations_01_what_is_machine_learning_nearest_mean_classifier, 03_classical_ml_02_logistic_regression_sigmoid, 03_classical_ml_06_support_vector_machines_max_margin [INFERRED 0.85]
- **Adam as the combination of momentum and RMSProp** — 04_neural_networks_05_optimizers_momentum, 04_neural_networks_05_optimizers_rmsprop, 04_neural_networks_05_optimizers_adam [EXTRACTED 1.00]
- **Sub-mechanisms that jointly form a Transformer encoder block** — 05_deep_learning_architectures_03_attention_mechanism_mha, 05_deep_learning_architectures_04_transformers_residual_connection, 05_deep_learning_architectures_04_transformers_layer_norm, 05_deep_learning_architectures_04_transformers_feedforward_sublayer, 05_deep_learning_architectures_04_transformers_positional_encoding [EXTRACTED 1.00]
- **Three-stage RLHF alignment pipeline (SFT, reward model, RL policy optimization)** — 06_large_language_models_05_fine_tuning_and_peft_full_ft, 06_large_language_models_06_rlhf_and_alignment_reward_model, 06_large_language_models_06_rlhf_and_alignment_ppo, 06_large_language_models_06_rlhf_and_alignment_dpo [EXTRACTED 1.00]
- **Five-Step Template Applied Across Part 8 Chapters** — 08_ml_interviews_and_systems_01_five_step_template, 08_ml_interviews_and_systems_02_recommendation_systems, 08_ml_interviews_and_systems_03_ranking_and_search_systems, 08_ml_interviews_and_systems_07_applied_ml_case_studies [EXTRACTED 1.00]
- **Retrieval-Then-Ranking Pattern Recurring Across Systems** — 08_ml_interviews_and_systems_03_retrieval_then_ranking, 08_ml_interviews_and_systems_02_matrix_factorization, 08_ml_interviews_and_systems_07_news_feed_ranking, 08_ml_interviews_and_systems_07_search_autocomplete [EXTRACTED 1.00]
- **Training/Serving Skew and Point-in-Time Correctness Failure Family** — 07_practical_ml_engineering_01_training_serving_skew, 08_ml_interviews_and_systems_04_training_serving_skew_worked, 08_ml_interviews_and_systems_04_point_in_time_correctness, 07_practical_ml_engineering_03_drift_monitoring [INFERRED 0.85]

## Communities (72 total, 51 thin omitted)

### Community 0 - "How To Use This Book"
Cohesion: 0.09
Nodes (26): Nine-Section Chapter Template, How to Use This Book, Linear Algebra, L1 / L2 Norms, Calculus, Probability and Statistics, Optimization Basics, What Is Machine Learning (+18 more)

### Community 1 - "Test Verify Chapter Make Valid"
Cohesion: 0.23
Nodes (21): make_valid_chapter(), Missing python code block under Library Implementation (but has one under From-S, Missing python code block under From-Scratch Implementation., Four purely conceptual exercises with no coding exercise., Four exercises where the fourth (coding) has a code fence on the line after the, test_coding_exercise_with_fence_on_next_line(), test_each_required_heading_individually_enforced(), test_missing_coding_exercise() (+13 more)

### Community 2 - "Math Foundations Calculus Vanishing"
Cohesion: 0.11
Nodes (21): Vanishing Gradient Problem, Backpropagation (chapter), Backpropagation algorithm, Automatic differentiation (autograd), Computational graph (forward/backward pass), Activation Functions (chapter), Leaky ReLU activation, ReLU activation (+13 more)

### Community 3 - "Neural Networks Loss Functions"
Cohesion: 0.11
Nodes (21): Loss Functions (chapter), Categorical cross-entropy, Huber loss, MSE / MAE loss, Recurrent Networks (RNN/LSTM/GRU) (chapter), Vanilla RNN cell, The Attention Mechanism (chapter), Seq2seq bottleneck problem (+13 more)

### Community 4 - "Large Language Models Scaling"
Cohesion: 0.11
Nodes (21): GPT parameter counting method, Weight tying (embedding/output head), Scaling Laws (chapter), Chinchilla scaling law L(N,D), Compute-optimal training (N/D tradeoff), Kaplan et al. scaling laws, Fine-Tuning and PEFT (LoRA) (chapter), Adapter modules (PEFT) (+13 more)

### Community 5 - "Neural Networks Optimizers"
Cohesion: 0.12
Nodes (19): Optimizers (chapter), Adam optimizer, Learning rate schedules (step decay, cosine annealing), Momentum (SGD with velocity), RMSProp, Regularization and Training Dynamics (chapter), Batch normalization, Dropout (+11 more)

### Community 6 - "Math Foundations Linear Algebra"
Cohesion: 0.15
Nodes (16): Eigenvalues and Eigenvectors, Curse of Dimensionality, Clustering (chapter), Agglomerative hierarchical clustering, DBSCAN density-based clustering, Elbow method for choosing k, k-means clustering / Lloyd's algorithm, k-means++ initialization (+8 more)

### Community 7 - "Classical Ml Naive Bayes"
Cohesion: 0.13
Nodes (16): Naive Bayes (chapter), Bayes' Theorem applied to classification, Bernoulli Naive Bayes, Naive Bayes calibration problem (rationale: why probabilities are wrong), Gaussian Naive Bayes, Generative vs discriminative model comparison (NB vs logistic regression), Laplace / Lidstone Smoothing, Log-space scoring and log-sum-exp trick (+8 more)

### Community 8 - "Large Language Models Inference"
Cohesion: 0.13
Nodes (15): Inference Optimization (chapter), Data Pipelines and Feature Engineering (chapter), Deployment Basics (chapter), Model Serialization, Five-Step ML System Design Template, Spam Detection Worked Example, Recommendation Systems (chapter), Ranking and Search Systems (chapter) (+7 more)

### Community 9 - "Large Language Models Tokenization"
Cohesion: 0.22
Nodes (10): Tokenization (chapter), Byte-Pair Encoding (BPE), Special tokens (BOS/EOS/PAD/UNK), Subword tokenization tradeoff (vocab size vs sequence length), Collaborative Filtering, Matrix Factorization, Approximate Nearest Neighbor (ANN) Search, Retrieval-Then-Ranking Architecture (+2 more)

### Community 10 - "Large Language Models Kv"
Cohesion: 0.20
Nodes (10): GPT Architecture Deep Dive (chapter), KV Cache, Data Leakage (general pattern), Target Encoding, Training-Debugging Checklist, Cold-Start Problem, Content-Based Filtering, Point-in-Time Correctness (+2 more)

### Community 11 - "Scripts Latex Converter"
Cohesion: 0.48
Nodes (4): convert_chunk(), main(), process_file(), to_latex()

### Community 12 - "Math Foundations Calculus Gradient"
Cohesion: 0.33
Nodes (6): Gradient (multivariate), Gradient Descent, Learning Rate, Ordinary Least Squares / MSE Loss, AdaBoost, Gradient Boosting

### Community 13 - "Math Foundations Calculus Chain"
Cohesion: 0.50
Nodes (4): Dot Product, Chain Rule, Nearest-Mean Classifier, Maximum Margin / Support Vectors

### Community 14 - "Math Foundations Probability And"
Cohesion: 0.67
Nodes (3): Bernoulli Distribution, Binary Cross-Entropy Loss, Hinge Loss / Soft Margin

### Community 15 - "Large Language Models Chain"
Cohesion: 0.67
Nodes (3): Chain-of-Thought Prompting, Few-Shot Prompting, In-Context Learning

### Community 16 - "Large Language Models Quantization"
Cohesion: 0.67
Nodes (3): Quantization, Mixed-Precision Training, Further Reading Appendix

### Community 17 - "Practical Ml Engineering Training"
Cohesion: 0.67
Nodes (3): Training/Serving Skew, Feature Stores and Data at Scale (chapter), Training/Serving Skew (numeric worked example)

### Community 18 - "Ml Interviews And Systems"
Cohesion: 0.67
Nodes (3): NDCG, Pairwise Ranking Loss (RankNet-style), Formula Cheatsheet

## Knowledge Gaps
- **130 isolated node(s):** `Claude Settings (local)`, `Graphify Workflow`, `Copilot Instructions`, `Mermaid AI Skills Instructions`, `Nine-Section Chapter Template` (+125 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **51 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Transformer encoder block` connect `Neural Networks Loss Functions` to `Large Language Models Tokenization`, `Math Foundations Calculus Vanishing`, `Neural Networks Optimizers`?**
  _High betweenness centrality (0.109) - this node is a cross-community bridge._
- **Why does `Tokenization (chapter)` connect `Large Language Models Tokenization` to `Neural Networks Loss Functions`, `Large Language Models Scaling`?**
  _High betweenness centrality (0.082) - this node is a cross-community bridge._
- **Are the 12 inferred relationships involving `verify_chapter()` (e.g. with `test_coding_exercise_with_fence_on_next_line()` and `test_each_required_heading_individually_enforced()`) actually correct?**
  _`verify_chapter()` has 12 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Claude Settings (local)`, `Graphify Workflow`, `Copilot Instructions` to the rest of the system?**
  _130 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `How To Use This Book` be split into smaller, more focused modules?**
  _Cohesion score 0.08923076923076922 - nodes in this community are weakly interconnected._
- **Should `Math Foundations Calculus Vanishing` be split into smaller, more focused modules?**
  _Cohesion score 0.10952380952380952 - nodes in this community are weakly interconnected._
- **Should `Neural Networks Loss Functions` be split into smaller, more focused modules?**
  _Cohesion score 0.10952380952380952 - nodes in this community are weakly interconnected._