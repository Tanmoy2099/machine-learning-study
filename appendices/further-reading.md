# Further Reading

A consolidated list of the "Further Reading" entries already placed at the end of each of this book's 47 chapters, organized by part and chapter. These are the sources the chapters themselves point to for the proofs, papers, and deeper treatments this book's applied-rigor level intentionally leaves out — nothing here is new. A standalone closing section lists the named results this book used without a formal proof, and where to find one.

## Part 1: Math Foundations

### Linear Algebra
- Gilbert Strang, *Introduction to Linear Algebra* — the standard undergraduate text; the chapters on matrix multiplication, determinants, and eigenvalues cover this material at full depth, including the proofs deliberately omitted here (such as the spectral theorem).
- MIT OpenCourseWare 18.06, *Linear Algebra* (Gilbert Strang) — free video lectures matching the book above; Lectures 1-3 (vectors and elimination) and 21-22 (eigenvalues) map directly onto this chapter.
- 3Blue1Brown, *Essence of Linear Algebra* — a short animated video series that builds the geometric intuition for linear transformations, determinants, and eigenvectors.
- Goodfellow, Bengio, and Courville, *Deep Learning*, Chapter 2 — a compact, ML-oriented linear algebra review, including norms and eigendecomposition.
- The NumPy documentation on broadcasting (numpy.org/doc/stable/user/basics.broadcasting.html) — governs what happens when you combine arrays of different but compatible shapes.

### Calculus
- James Stewart, *Calculus: Early Transcendentals* — the standard first-year text; Chapters 2-3 cover limits and differentiation rules, Chapter 14 covers partial derivatives, gradients, and directional derivatives.
- MIT OpenCourseWare 18.01 and 18.02 — free lecture videos and problem sets covering this material.
- 3Blue1Brown, *Essence of Calculus* — an animated series building visual intuition for the derivative and the chain rule.
- Goodfellow, Bengio, and Courville, *Deep Learning*, Chapter 6.5 ("Back-Propagation and Other Differentiation Algorithms") — the chain rule scaled up to full computational graphs.
- The PyTorch autograd tutorial (pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) — how $requires_{grad}$ and `.backward()` implement the chain rule on real tensors.

### Probability and Statistics
- Joseph Blitzstein and Jessica Hwang, *Introduction to Probability* — the clearest modern first course, with Harvard Stat 110 lecture videos.
- Sheldon Ross, *A First Course in Probability* — the standard reference, including the full proof of the Central Limit Theorem and Bessel's correction.
- David MacKay, *Information Theory, Inference, and Learning Algorithms* (free online) — links probability to information theory and cross-entropy.
- Judea Pearl and Dana Mackenzie, *The Book of Why* — correlation versus causation, confounders, and randomized experiments.
- The SciPy `scipy.stats` documentation — the catalog of distributions used throughout this chapter.

### Optimization Basics
- Stephen Boyd and Lieven Vandenberghe, *Convex Optimization* (free online) — the standard reference on convexity.
- Sebastian Ruder, "An Overview of Gradient Descent Optimization Algorithms" (ruder.io/optimizing-gradient-descent/) — survey of momentum, Adagrad, RMSProp, and Adam.
- Goodfellow, Bengio, and Courville, *Deep Learning*, Chapter 8 ("Optimization for Training Deep Models").
- Kingma and Ba, "Adam: A Method for Stochastic Optimization" (2014).
- The PyTorch optimization documentation (pytorch.org/docs/stable/optim.html).

## Part 2: ML Foundations

### What Is Machine Learning
- Tom Mitchell, *Machine Learning* (1997), Chapter 1 — the source of the standard definition of learning.
- Pedro Domingos, "A Few Useful Things to Know About Machine Learning" (CACM, 2012).
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 2 (free online).
- Andrew Ng, *Machine Learning Yearning* (free).
- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., free online), Chapter 1.

### Data, Features, and Preprocessing
- Aurélien Géron, *Hands-On Machine Learning*, Chapter 2 ("End-to-End Machine Learning Project").
- The scikit-learn User Guide, sections 6.3 (Preprocessing) and 3.1 (Cross-validation).
- Shachar Kaufman et al., "Leakage in Data Mining: Formulation, Detection, and Avoidance" (KDD 2011).
- Max Kuhn and Kjell Johnson, *Feature Engineering and Selection* (free online).
- Roderick Little and Donald Rubin, *Statistical Analysis with Missing Data*.

### Bias, Variance, and Overfitting
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 7 ("Model Assessment and Selection") (free online).
- James, Witten, Hastie, and Tibshirani, *An Introduction to Statistical Learning*, Chapters 2 and 6 (free online).
- Andrew Ng, *Machine Learning Yearning*, Parts II-III.
- Belkin, Hsu, Ma, and Mandal, "Reconciling Modern Machine Learning Practice and the Bias-Variance Trade-off" (PNAS, 2019).
- Trevor Hastie et al., "Statistical Learning with Sparsity" (free online).

### Evaluating Models
- The scikit-learn User Guide, section 3.4 ("Metrics and scoring").
- Tom Fawcett, "An Introduction to ROC Analysis" (Pattern Recognition Letters, 2006).
- Davis and Goadrich, "The Relationship Between Precision-Recall and ROC Curves" (ICML 2006).
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 7.10 (free online).
- Gareth James et al., *An Introduction to Statistical Learning*, Chapter 5 (free online).
- Google's Machine Learning Crash Course, "Classification" module.

## Part 3: Classical ML

### Linear Regression
- Gareth James et al., *An Introduction to Statistical Learning*, Chapter 3 — simple and multiple regression, interpreting coefficients, interaction terms, and a careful discussion of the assumptions. Free online.
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 3 — the geometry of least squares as a projection, and the full development of ridge, lasso, and subset selection. Free online.
- Gilbert Strang, *Introduction to Linear Algebra*, chapter on projections and least squares — where the normal equation comes from geometrically.
- The scikit-learn User Guide, section 1.1 ("Linear Models").
- The Gauss-Markov theorem — see any graduate econometrics text (Wooldridge, *Introductory Econometrics*, Chapter 3).
- Frank Anscombe, "Graphs in Statistical Analysis" (1973) — the source of Anscombe's quartet.

### Logistic Regression
- Gareth James et al., *An Introduction to Statistical Learning*, Chapter 4 — logistic regression with the odds-ratio interpretation, plus LDA and QDA. Free online.
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Section 4.4 — the full maximum-likelihood development and the Newton-Raphson (IRLS) solver. Free online.
- Andrew Ng's Machine Learning course, the logistic regression week.
- The scikit-learn User Guide, section 1.1.11 ("Logistic regression").
- The scikit-learn documentation on probability calibration (`sklearn.calibration`).
- Chris Bishop, *Pattern Recognition and Machine Learning*, Chapter 4.3.

### K-Nearest Neighbors
- Gareth James et al., *An Introduction to Statistical Learning*, Sections 2.2.3 and 4.7.6. Free online.
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 13.3 and Section 2.5. Free online.
- Beyer, Goldstein, Ramakrishnan, and Shaft, "When Is 'Nearest Neighbor' Meaningful?" (ICDT 1999).
- The scikit-learn User Guide, section 1.6 ("Nearest Neighbors").
- Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs" (2016).
- Aggarwal, Hinneburg, and Keim, "On the Surprising Behavior of Distance Metrics in High Dimensional Space" (ICDT 2001).

### Decision Trees
- Gareth James et al., *An Introduction to Statistical Learning*, Chapter 8.1. Free online.
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 9.2. Free online.
- J. Ross Quinlan, *C4.5: Programs for Machine Learning* (1993); Quinlan, "Induction of Decision Trees" (*Machine Learning* 1:81–106, 1986).
- The scikit-learn User Guide, section 1.10 ("Decision Trees").
- The scikit-learn documentation on permutation importance (`sklearn.inspection`).
- Leo Breiman et al., *Classification and Regression Trees* (1984).

### Ensemble Methods
- Leo Breiman, "Bagging Predictors" (*Machine Learning*, 1996) and "Random Forests" (*Machine Learning*, 2001).
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapters 10, 15, and 16. Free online.
- Jerome Friedman, "Greedy Function Approximation: A Gradient Boosting Machine" (*Annals of Statistics*, 2001); Friedman, "Stochastic Gradient Boosting" (2002).
- Chen and Guestrin, "XGBoost: A Scalable Tree Boosting System" (KDD 2016); Ke et al., "LightGBM" (NeurIPS 2017).
- The scikit-learn User Guide, section 1.11 ("Ensembles").
- Grinsztajn, Oyallon, and Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" (NeurIPS 2022).
- Lundberg and Lee, "A Unified Approach to Interpreting Model Predictions" (NeurIPS 2017).

### Support Vector Machines
- Cortes and Vapnik, "Support-Vector Networks" (*Machine Learning*, 1995); Boser, Guyon, and Vapnik (COLT 1992).
- Christopher Burges, "A Tutorial on Support Vector Machines for Pattern Recognition" (*Data Mining and Knowledge Discovery*, 1998).
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 12. Free online.
- Schölkopf and Smola, *Learning with Kernels* (MIT Press, 2002).
- Chang and Lin, "LIBSVM: A Library for Support Vector Machines" (2011); Fan et al., "LIBLINEAR" (JMLR 2008).
- The scikit-learn User Guide, section 1.4 ("Support Vector Machines").
- Platt, "Probabilistic Outputs for Support Vector Machines" (1999); Guo et al., "On Calibration of Modern Neural Networks" (ICML 2017).

### Naive Bayes
- Jurafsky and Martin, *Speech and Language Processing*, Chapter 4 ("Naive Bayes and Sentiment Classification"). Free online.
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Sections 6.6.3 and 4.3.
- Andrew Ng and Michael Jordan, "On Discriminative vs. Generative Classifiers" (NeurIPS 2001).
- Harry Zhang, "The Optimality of Naive Bayes" (FLAIRS 2004).
- Rennie, Shih, Teevan, and Karger, "Tackling the Poor Assumptions of Naive Bayes Text Classifiers" (ICML 2003).
- Wang and Manning, "Baselines and Bigrams: Simple, Good Sentiment and Topic Classification" (ACL 2012).
- The scikit-learn User Guide, section 1.9 ("Naive Bayes").
- Niculescu-Mizil and Caruana, "Predicting Good Probabilities With Supervised Learning" (ICML 2005).

### Clustering
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 14 ("Unsupervised Learning"), Sections 14.3.6–14.3.12. Free online.
- Arthur and Vassilvitskii, "k-means++: The Advantages of Careful Seeding" (SODA 2007).
- Lloyd, "Least Squares Quantization in PCM" (1957/1982).
- Ester, Kriegel, Sander, and Xu, "A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise" (KDD 1996); Schubert et al., "DBSCAN Revisited, Revisited" (TODS 2017).
- Campello, Moulavi, and Sander, "Density-Based Clustering Based on Hierarchical Density Estimates" (PAKDD 2013) — HDBSCAN.
- Rousseeuw, "Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis" (1987).
- Aloise, Deshpande, Hansen, and Popat, "NP-hardness of Euclidean Sum-of-Squares Clustering" (Machine Learning, 2009).
- The scikit-learn User Guide, section 2.3 ("Clustering").
- von Luxburg, "A Tutorial on Spectral Clustering" (Statistics and Computing, 2007).
- Jain, "Data Clustering: 50 Years Beyond K-Means" (Pattern Recognition Letters, 2010).

### Dimensionality Reduction
- Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Sections 14.5, 3.4.1, 14.9, 14.8. Free online.
- Jolliffe, *Principal Component Analysis* (2nd ed.); Jolliffe and Cadima, "Principal component analysis: a review and recent developments" (2016).
- Trefethen and Bau, *Numerical Linear Algebra*, Lectures 4–5 and 31.
- van der Maaten and Hinton, "Visualizing Data using t-SNE" (JMLR, 2008); Wattenberg, Viégas, and Johnson, "How to Use t-SNE Effectively" (Distill, 2016).
- McInnes, Healy, and Melville, "UMAP: Uniform Manifold Approximation and Projection" (2018) and the $umap-learn$ documentation.
- The scikit-learn User Guide, sections 2.5 ("Decomposing signals in components") and 2.2 ("Manifold learning").
- Turk and Pentland, "Eigenfaces for Recognition" (1991).
- Dasgupta and Gupta, "An Elementary Proof of a Theorem of Johnson and Lindenstrauss" (2003).

## Part 4: Neural Networks

### The Perceptron and the Multilayer Perceptron
- Frank Rosenblatt, "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain" (Psychological Review, 1958).
- Minsky and Papert, *Perceptrons* (MIT Press, 1969).
- Novikoff, "On Convergence Proofs on Perceptrons" (1962).
- Cybenko (1989) and Hornik, Stinchcombe & White (1989) — the original Universal Approximation Theorem papers.
- Goodfellow, Bengio, and Courville, *Deep Learning* (MIT Press, 2016), Chapter 6.

### Backpropagation
- Rumelhart, Hinton, and Williams, "Learning Representations by Back-Propagating Errors" (Nature, 1986).
- Matt Mazur, "A Step by Step Backpropagation Example" (blog, 2015).
- Goodfellow, Bengio, and Courville, *Deep Learning* (MIT Press, 2016), Chapter 6.5.
- This book's [Calculus](../01-math-foundations/02-calculus.md) chapter, section on the chain rule.
- The PyTorch Autograd Mechanics documentation (pytorch.org/docs/stable/notes/autograd.html).

### Activation Functions
- Nair and Hinton, "Rectified Linear Units Improve Restricted Boltzmann Machines" (ICML 2010).
- Maas, Hannun, and Ng, "Rectifier Nonlinearities Improve Neural Network Acoustic Models" (ICML 2013).
- Hochreiter, "Untersuchungen zu dynamischen neuronalen Netzen" (Diploma thesis, 1991); Bengio, Simard, and Frasconi, "Learning Long-Term Dependencies with Gradient Descent is Difficult" (IEEE Trans. Neural Networks, 1994).
- Glorot and Bengio, "Understanding the Difficulty of Training Deep Feedforward Neural Networks" (AISTATS 2010).
- This book's [Calculus](../01-math-foundations/02-calculus.md) chapter.

### Loss Functions
- Huber, "Robust Estimation of a Location Parameter" (Annals of Mathematical Statistics, 1964).
- Goodfellow, Bengio, and Courville, *Deep Learning* (2016), Chapters 5 and 6.
- This book's [Logistic Regression](../03-classical-ml/02-logistic-regression.md) chapter.
- PyTorch documentation for `torch.nn.CrossEntropyLoss`.

### Optimizers
- Kingma and Ba, "Adam: A Method for Stochastic Optimization" (ICLR 2015).
- Tieleman and Hinton, RMSProp (Coursera "Neural Networks for Machine Learning," Lecture 6e, 2012).
- Polyak, "Some Methods of Speeding Up the Convergence of Iteration Methods" (1964).
- Loshchilov and Hutter, "Decoupled Weight Decay Regularization" (ICLR 2019).
- This book's [Optimization Basics](../01-math-foundations/04-optimization-basics.md) chapter.

### Regularization and Training Dynamics
- Ioffe and Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift" (ICML 2015).
- Srivastava, Hinton, Krizhevsky, Sutskever, and Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from Overfitting" (JMLR 2014).
- Pascanu, Mikolov, and Bengio, "On the Difficulty of Training Recurrent Neural Networks" (ICML 2013).
- Tikhonov, "On the Stability of Inverse Problems" (Doklady Akademii Nauk SSSR, 1943).
- This book's [Bias-Variance and Overfitting](../02-ml-foundations/03-bias-variance-overfitting.md) chapter.

## Part 5: Deep Learning Architectures

### Convolutional Networks
- LeCun, Bottou, Bengio, and Haffner, "Gradient-Based Learning Applied to Document Recognition" (Proceedings of the IEEE, 1998).
- Krizhevsky, Sutskever, and Hinton, "ImageNet Classification with Deep Convolutional Neural Networks" (NeurIPS, 2012).
- He, Zhang, Ren, and Sun, "Deep Residual Learning for Image Recognition" (CVPR, 2016).
- Stanford CS231n course notes (cs231n.github.io).
- The PyTorch `torch.nn.Conv2d` documentation.

### Recurrent Networks (RNN, LSTM, GRU)
- Hochreiter and Schmidhuber, "Long Short-Term Memory" (Neural Computation, 1997).
- Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation" (EMNLP, 2014).
- Christopher Olah, "Understanding LSTM Networks" (colah.github.io, 2015).
- Bengio, Simard, and Frasconi, "Learning Long-Term Dependencies with Gradient Descent is Difficult" (1994).
- The PyTorch `torch.nn.LSTM` and `torch.nn.GRU` documentation.

### The Attention Mechanism
- Bahdanau, Cho, and Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate" (ICLR, 2015).
- Vaswani et al., "Attention Is All You Need" (NeurIPS, 2017).
- Jay Alammar, "The Illustrated Transformer" (jalammar.github.io, 2018).
- This book's [Backpropagation](../04-neural-networks/02-backpropagation.md) chapter.
- The PyTorch `torch.nn.MultiheadAttention` documentation.

### Transformers
- Vaswani et al., "Attention Is All You Need" (NeurIPS, 2017).
- Ba, Kiros, and Hinton, "Layer Normalization" (arXiv, 2016).
- He et al., "Deep Residual Learning for Image Recognition" (CVPR, 2016).
- Jay Alammar, "The Illustrated Transformer" (jalammar.github.io, 2018).
- This book's [Backpropagation](../04-neural-networks/02-backpropagation.md) and [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md) chapters.
- This book's [Recurrent Networks](../05-deep-learning-architectures/02-recurrent-networks.md) chapter.

### Autoencoders
- Baldi and Hornik, "Neural Networks and Principal Component Analysis: Learning from Examples Without Local Minima" (Neural Networks, 1989).
- Kingma and Welling, "Auto-Encoding Variational Bayes" (ICLR, 2014).
- Vincent et al., "Extracting and Composing Robust Features with Denoising Autoencoders" (ICML, 2008).
- This book's [Dimensionality Reduction](../03-classical-ml/09-dimensionality-reduction.md) chapter.
- Kullback and Leibler, "On Information and Sufficiency" (Annals of Mathematical Statistics, 1951).

### Generative Models (GANs and Diffusion)
- Goodfellow et al., "Generative Adversarial Networks" (NeurIPS, 2014).
- Salimans et al., "Improved Techniques for Training GANs" (NeurIPS, 2016).
- Ho, Jain, and Abbeel, "Denoising Diffusion Probabilistic Models" (NeurIPS, 2020).
- Song and Ermon, "Generative Modeling by Estimating Gradients of the Data Distribution" (NeurIPS, 2019).
- Hugging Face `diffusers` documentation.
- This book's [Autoencoders](../05-deep-learning-architectures/05-autoencoders.md) chapter.

## Part 6: Large Language Models

### Tokenization
- Sennrich, Haddow, and Birch, "Neural Machine Translation of Rare Words with Subword Units" (ACL, 2016).
- Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2 paper, 2019).
- Kudo and Richardson, "SentencePiece: A Simple and Language Independent Subword Tokenizer" (EMNLP, 2018).
- Hugging Face `tokenizers` library documentation.
- This book's [Transformers](../05-deep-learning-architectures/04-transformers.md) chapter.

### Pretraining Objectives
- Radford et al., "Improving Language Understanding by Generative Pre-Training" (GPT-1 paper, 2018).
- Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (NAACL, 2019).
- This book's [Neural Networks](../04-neural-networks/) part.
- This book's [Transformers](../05-deep-learning-architectures/04-transformers.md) chapter.
- This book's [GPT Architecture Deep Dive](../06-large-language-models/03-gpt-architecture-deep-dive.md) chapter.

### GPT Architecture Deep Dive
- Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2 paper, 2019).
- Radford et al., "Improving Language Understanding by Generative Pre-Training" (GPT-1 paper, 2018).
- Press and Wolf, "Using the Output Embedding to Improve Language Models" (EACL, 2017).
- This book's [Transformers](../05-deep-learning-architectures/04-transformers.md) chapter.
- This book's [Pretraining Objectives](../06-large-language-models/02-pretraining-objectives.md) chapter.
- This book's [Scaling Laws](../06-large-language-models/04-scaling-laws.md) chapter.

### Scaling Laws
- Kaplan et al., "Scaling Laws for Neural Language Models" (2020).
- Hoffmann et al., "Training Compute-Optimal Large Language Models" (Chinchilla paper, 2022).
- Touvron et al., "LLaMA: Open and Efficient Foundation Language Models" (2023).
- This book's [GPT Architecture Deep Dive](../06-large-language-models/03-gpt-architecture-deep-dive.md) chapter.
- This book's [Fine-Tuning and PEFT](../06-large-language-models/05-fine-tuning-and-peft.md) chapter.

### Fine-Tuning and PEFT (LoRA)
- Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021).
- Houlsby et al., "Parameter-Efficient Transfer Learning for NLP" (2019).
- Li and Liang, "Prefix-Tuning: Optimizing Continuous Prompts for Generation" (2021).
- Hugging Face `peft` library documentation.
- This book's [Scaling Laws](../06-large-language-models/04-scaling-laws.md) chapter.
- This book's [Prompting and In-Context Learning](../06-large-language-models/07-prompting-and-in-context-learning.md) chapter.

### RLHF and Alignment
- Christiano et al., "Deep Reinforcement Learning from Human Preferences" (2017).
- Ouyang et al., "Training Language Models to Follow Instructions with Human Feedback" (InstructGPT paper, 2022).
- Schulman et al., "Proximal Policy Optimization Algorithms" (2017).
- Bradley and Terry, "Rank Analysis of Incomplete Block Designs" (1952).
- Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023).
- Hugging Face `trl` library documentation.
- This book's [Fine-Tuning and PEFT](../06-large-language-models/05-fine-tuning-and-peft.md) chapter.

### Prompting and In-Context Learning
- Brown et al., "Language Models are Few-Shot Learners" (GPT-3 paper, NeurIPS 2020).
- Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (NeurIPS 2022).
- Wei et al., "Emergent Abilities of Large Language Models" (TMLR 2022).
- This book's [Fine-Tuning and PEFT](../06-large-language-models/05-fine-tuning-and-peft.md) chapter.
- This book's [Tokenization](../06-large-language-models/01-tokenization.md) chapter.

### Evaluating LLMs
- Papineni et al., "BLEU: a Method for Automatic Evaluation of Machine Translation" (ACL, 2002).
- Lin, "ROUGE: A Package for Automatic Evaluation of Summaries" (ACL Workshop, 2004).
- Hendrycks et al., "Measuring Massive Multitask Language Understanding" (ICLR, 2021).
- Chen et al., "Evaluating Large Language Models Trained on Code" (2021).
- Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (NeurIPS, 2023).
- This book's [Pretraining Objectives](../06-large-language-models/02-pretraining-objectives.md) chapter.
- This book's [RLHF and Alignment](../06-large-language-models/06-rlhf-and-alignment.md) chapter.

### Inference Optimization
- Pope et al., "Efficiently Scaling Transformer Inference" (2022).
- Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale" (NeurIPS, 2022).
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (vLLM paper, SOSP 2023).
- Hugging Face `transformers` documentation on `generate()` and $use_{cache}$.
- This book's [GPT Architecture Deep Dive](../06-large-language-models/03-gpt-architecture-deep-dive.md) chapter.

## Part 7: Practical ML Engineering

### Data Pipelines and Feature Engineering
- Shachar Kaufman et al., "Leakage in Data Mining: Formulation, Detection, and Avoidance" (KDD 2011).
- The scikit-learn User Guide, section on `TargetEncoder`.
- Max Kuhn and Kjell Johnson, *Feature Engineering and Selection* (free online).
- Feast documentation ("What is a Feature Store").
- Chip Huyen, *Designing Machine Learning Systems*, Chapter 5 ("Feature Engineering").

### Experiment Tracking and Debugging
- The MLflow documentation ("Tracking").
- Andrej Karpathy, "A Recipe for Training Neural Networks".
- James Bergstra and Yoshua Bengio, "Random Search for Hyper-Parameter Optimization" (JMLR 2012).
- Jasper Snoek, Hugo Larochelle, and Ryan Adams, "Practical Bayesian Optimization of Machine Learning Algorithms" (NeurIPS 2012).
- Chip Huyen, *Designing Machine Learning Systems*, Chapter 6.

### Deployment Basics
- Chip Huyen, *Designing Machine Learning Systems*, Chapters 7-8.
- The scikit-learn documentation on model persistence.
- The FastAPI documentation, "Testing".
- Frank J. Massey Jr., "The Kolmogorov-Smirnov Test for Goodness of Fit" (JASA, 1951).
- Google Cloud, "MLOps: Continuous delivery and automation pipelines in machine learning".

## Part 8: ML Interviews and Systems

### ML System Design Fundamentals
- Chip Huyen, *Designing Machine Learning Systems*.
- Alex Xu and Sahn Lam, *Machine Learning System Design Interview*.
- Google's "Rules of Machine Learning" (Martin Zinkevich).
- This book's [Evaluating Models](../02-ml-foundations/04-evaluating-models.md) chapter.
- This book's [Data Pipelines and Feature Engineering](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md) and [Deployment Basics](../07-practical-ml-engineering/03-deployment-basics.md) chapters.

### Recommendation Systems
- Koren, Bell, and Volinsky, "Matrix Factorization Techniques for Recommender Systems" (IEEE Computer, 2009).
- Sarwar et al., "Item-Based Collaborative Filtering Recommendation Algorithms" (WWW 2001).
- The `surprise` library documentation.
- Covington, Adams, and Sargin, "Deep Neural Networks for YouTube Recommendations" (RecSys 2016).
- This book's [ML System Design Fundamentals](../08-ml-interviews-and-systems/01-ml-system-design-fundamentals.md) chapter.

### Ranking and Search Systems
- Burges et al., "Learning to Rank Using Gradient Descent" (ICML 2005).
- Järvelin and Kekäläinen, "Cumulated Gain-Based Evaluation of IR Techniques" (2002).
- Burges, "From RankNet to LambdaRank to LambdaMART: An Overview" (Microsoft Research, 2010).
- Malkov and Yashunin, "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs" (2016).
- The `xgboost` documentation on learning-to-rank.
- This book's [Recommendation Systems](../08-ml-interviews-and-systems/02-recommendation-systems.md) and [ML System Design Fundamentals](../08-ml-interviews-and-systems/01-ml-system-design-fundamentals.md) chapters.

### Feature Stores and Data at Scale
- The Feast documentation ("What is a Feature Store").
- Uber Engineering, "Michelangelo: Uber's Machine Learning Platform".
- The $pandas.merge_{asof}$ documentation.
- This book's [Data Pipelines and Feature Engineering](../07-practical-ml-engineering/01-data-pipelines-and-feature-engineering.md) chapter.
- Chip Huyen, *Designing Machine Learning Systems*, Chapter 6.

### Distributed and Large-Scale Training
- This book's [Scaling Laws](../06-large-language-models/04-scaling-laws.md) chapter.
- This book's [Optimizers](../04-neural-networks/05-optimizers.md) chapter.
- PyTorch Distributed documentation, `DistributedDataParallel`.
- Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM".
- Micikevicius et al., "Mixed Precision Training".

### ML Coding Interview Patterns
- This book's [Logistic Regression](../03-classical-ml/02-logistic-regression.md) and [Backpropagation](../04-neural-networks/02-backpropagation.md) chapters.
- This book's [Clustering](../03-classical-ml/08-clustering.md) chapter.
- PyTorch documentation, `torch.optim.Optimizer.zero_grad`.
- "Cracking the Coding Interview" style ML supplements and scikit-learn's own source code.

### Applied ML Case Studies
- This book's [ML System Design Fundamentals](../08-ml-interviews-and-systems/01-ml-system-design-fundamentals.md) chapter.
- This book's [Ranking and Search Systems](../08-ml-interviews-and-systems/03-ranking-and-search-systems.md) chapter.
- This book's [Tokenization](../06-large-language-models/01-tokenization.md) chapter.
- This book's [Logistic Regression](../03-classical-ml/02-logistic-regression.md) and [Evaluating Models](../02-ml-foundations/04-evaluating-models.md) chapters.
- Alex Xu and Sahn Lam, *Machine Learning System Design Interview*.

## Named Results Not Formally Proved in This Book

Per this book's applied-rigor policy, the following named results were stated and used, worked through numerically, or explained intuitively, but never given a formal mathematical proof. Consult the listed source for the rigorous treatment.

- **Bias-variance decomposition** — Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning*, Chapter 7.
- **Gradient descent convergence guarantees** (for convex functions) — Boyd and Vandenberghe, *Convex Optimization*.
- **Perceptron convergence theorem** — Novikoff, "On Convergence Proofs on Perceptrons" (1962).
- **Universal approximation theorem** — Cybenko (1989); Hornik, Stinchcombe & White (1989).
- **Gauss-Markov theorem** (OLS is BLUE) — Wooldridge, *Introductory Econometrics*, Chapter 3.
- **NP-hardness of k-means** — Aloise, Deshpande, Hansen, and Popat, "NP-hardness of Euclidean Sum-of-Squares Clustering" (Machine Learning, 2009).
- **Scaling laws (Chinchilla/Kaplan)** — Kaplan et al., "Scaling Laws for Neural Language Models" (2020); Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022).
- **PCA-autoencoder equivalence** — Baldi and Hornik, "Neural Networks and Principal Component Analysis: Learning from Examples Without Local Minima" (1989).
- **VAE's ELBO / score-matching connection** — Kingma and Welling, "Auto-Encoding Variational Bayes" (2014); Song and Ermon, "Generative Modeling by Estimating Gradients of the Data Distribution" (2019).
- **DDPM forward/reverse process derivation** — Ho, Jain, and Abbeel, "Denoising Diffusion Probabilistic Models" (2020).
- **PPO's policy-gradient/trust-region theory** — Schulman et al., "Proximal Policy Optimization Algorithms" (2017).
- **DPO's closed-form reward substitution** — Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023).
