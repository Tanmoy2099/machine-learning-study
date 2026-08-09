# Machine Learning: From First Principles to LLMs

A self-contained, job-readiness-grade machine learning book — from math foundations through classical ML, deep learning, large language models, and ML systems/interview preparation. No prior math background assumed. See `docs/superpowers/specs/2026-08-08-ml-book-design.md` for the full design.

## How to Use This Book

Start with [00 – How to Use This Book](00-how-to-use-this-book/01-how-to-use-this-book.md), then read parts in order — each part builds on the math and concepts from the ones before it.

By the end of this book, you will be able to derive and implement classical ML and deep learning models both from scratch (NumPy) and with standard libraries (scikit-learn, PyTorch, Hugging Face), explain and fine-tune large language models (tokenization, pretraining, LoRA, RLHF, inference optimization), and hold your own in ML system design and ML coding interviews at a Meta-level engineering bar — the kind of end-to-end fluency, from a dot product to a production recommendation system, that job-readiness in applied ML actually requires.

## Table of Contents

### Part 0: Orientation
- [How to Use This Book](00-how-to-use-this-book/01-how-to-use-this-book.md)

### Part 1: Math Foundations
- [Linear Algebra](01-math-foundations/01-linear-algebra.md)
- [Calculus](01-math-foundations/02-calculus.md)
- [Probability and Statistics](01-math-foundations/03-probability-and-statistics.md)
- [Optimization Basics](01-math-foundations/04-optimization-basics.md)

### Part 2: ML Foundations
- [What Is Machine Learning](02-ml-foundations/01-what-is-machine-learning.md)
- [Data, Features, and Preprocessing](02-ml-foundations/02-data-features-and-preprocessing.md)
- [Bias, Variance, and Overfitting](02-ml-foundations/03-bias-variance-overfitting.md)
- [Evaluating Models](02-ml-foundations/04-evaluating-models.md)

### Part 3: Classical ML
- [Linear Regression](03-classical-ml/01-linear-regression.md)
- [Logistic Regression](03-classical-ml/02-logistic-regression.md)
- [K-Nearest Neighbors](03-classical-ml/03-k-nearest-neighbors.md)
- [Decision Trees](03-classical-ml/04-decision-trees.md)
- [Ensemble Methods](03-classical-ml/05-ensemble-methods.md)
- [Support Vector Machines](03-classical-ml/06-support-vector-machines.md)
- [Naive Bayes](03-classical-ml/07-naive-bayes.md)
- [Clustering](03-classical-ml/08-clustering.md)
- [Dimensionality Reduction](03-classical-ml/09-dimensionality-reduction.md)

### Part 4: Neural Networks
- [The Perceptron and Multilayer Perceptron](04-neural-networks/01-perceptron-and-mlp.md)
- [Backpropagation](04-neural-networks/02-backpropagation.md)
- [Activation Functions](04-neural-networks/03-activation-functions.md)
- [Loss Functions](04-neural-networks/04-loss-functions.md)
- [Optimizers](04-neural-networks/05-optimizers.md)
- [Regularization and Training Dynamics](04-neural-networks/06-regularization-and-training-dynamics.md)

### Part 5: Deep Learning Architectures
- [Convolutional Neural Networks](05-deep-learning-architectures/01-convolutional-networks.md)
- [Recurrent Networks (RNN, LSTM, GRU)](05-deep-learning-architectures/02-recurrent-networks.md)
- [The Attention Mechanism](05-deep-learning-architectures/03-attention-mechanism.md)
- [Transformers](05-deep-learning-architectures/04-transformers.md)
- [Autoencoders](05-deep-learning-architectures/05-autoencoders.md)
- [Generative Models (GANs and Diffusion)](05-deep-learning-architectures/06-generative-models.md)

### Part 6: Large Language Models
- [Tokenization](06-large-language-models/01-tokenization.md)
- [Pretraining Objectives](06-large-language-models/02-pretraining-objectives.md)
- [GPT Architecture Deep Dive](06-large-language-models/03-gpt-architecture-deep-dive.md)
- [Scaling Laws](06-large-language-models/04-scaling-laws.md)
- [Fine-Tuning and PEFT (LoRA)](06-large-language-models/05-fine-tuning-and-peft.md)
- [RLHF and Alignment](06-large-language-models/06-rlhf-and-alignment.md)
- [Prompting and In-Context Learning](06-large-language-models/07-prompting-and-in-context-learning.md)
- [Evaluating LLMs](06-large-language-models/08-evaluating-llms.md)
- [Inference Optimization](06-large-language-models/09-inference-optimization.md)

### Part 7: Practical ML Engineering
- [Data Pipelines and Feature Engineering](07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md)
- [Experiment Tracking and Debugging](07-practical-ml-engineering/02-experiment-tracking-and-debugging.md)
- [Deployment Basics](07-practical-ml-engineering/03-deployment-basics.md)

### Part 8: ML Interviews and Systems
- [ML System Design Fundamentals](08-ml-interviews-and-systems/01-ml-system-design-fundamentals.md)
- [Recommendation Systems](08-ml-interviews-and-systems/02-recommendation-systems.md)
- [Ranking and Search Systems](08-ml-interviews-and-systems/03-ranking-and-search-systems.md)
- [Feature Stores and Data at Scale](08-ml-interviews-and-systems/04-feature-stores-and-data-at-scale.md)
- [Distributed and Large-Scale Training](08-ml-interviews-and-systems/05-distributed-and-large-scale-training.md)
- [ML Coding Interview Patterns](08-ml-interviews-and-systems/06-ml-coding-interview-patterns.md)
- [Applied ML Case Studies](08-ml-interviews-and-systems/07-applied-ml-case-studies.md)

### Appendices
- [Formula Cheatsheet](appendices/formula-cheatsheet.md)
- [Further Reading](appendices/further-reading.md)

## Glossary

See [GLOSSARY.md](GLOSSARY.md) for definitions of every technical term used in this book.
