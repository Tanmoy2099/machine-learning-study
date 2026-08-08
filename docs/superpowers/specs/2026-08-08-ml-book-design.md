# Design: Machine Learning Knowledge Base / Book

**Date:** 2026-08-08
**Status:** Approved

## Purpose

A self-study Markdown book that teaches machine learning from absolute
first principles (assuming no prior math background) through classical
ML, deep learning, and modern LLM training/fine-tuning. Written so a
motivated 15-year-old can start at Part 1 and, part by part, build up
to understanding how large language models are trained and fine-tuned.

Primary use case: a reference the author (Tan) returns to repeatedly —
organized for both linear reading and targeted lookup.

## Audience & Math Level

No math background assumed. Linear algebra, calculus, probability,
and statistics are taught inline in Part 1, the first time they're
needed, before being used anywhere else in the book.

## Scope

Classical ML → Deep Learning → Large Language Models (pretraining,
fine-tuning, PEFT/LoRA, RLHF/alignment, inference optimization).
Excludes narrower specialized tracks (reinforcement learning as a
standalone field, graph neural networks, full MLOps/infra) beyond
what's needed to understand the above — those may become future,
separate additions if desired, not part of this spec.

## Structure

Numbered part/chapter folders under the repo root, each chapter a
single Markdown file. Numbering enforces reading order and sorts
correctly in any file browser.

```
Machine Learning/
├── README.md                          # Master table of contents + how to use this book
├── GLOSSARY.md                        # Cross-referenced term definitions
├── 00-how-to-use-this-book/
│   └── 01-how-to-use-this-book.md
├── 01-math-foundations/
│   ├── 01-linear-algebra.md
│   ├── 02-calculus.md
│   ├── 03-probability-and-statistics.md
│   └── 04-optimization-basics.md
├── 02-ml-foundations/
│   ├── 01-what-is-machine-learning.md
│   ├── 02-data-features-and-preprocessing.md
│   ├── 03-bias-variance-overfitting.md
│   └── 04-evaluating-models.md
├── 03-classical-ml/
│   ├── 01-linear-regression.md
│   ├── 02-logistic-regression.md
│   ├── 03-k-nearest-neighbors.md
│   ├── 04-decision-trees.md
│   ├── 05-ensemble-methods.md
│   ├── 06-support-vector-machines.md
│   ├── 07-naive-bayes.md
│   ├── 08-clustering.md
│   └── 09-dimensionality-reduction.md
├── 04-neural-networks/
│   ├── 01-perceptron-and-mlp.md
│   ├── 02-backpropagation.md
│   ├── 03-activation-functions.md
│   ├── 04-loss-functions.md
│   ├── 05-optimizers.md
│   └── 06-regularization-and-training-dynamics.md
├── 05-deep-learning-architectures/
│   ├── 01-convolutional-networks.md
│   ├── 02-recurrent-networks.md
│   ├── 03-attention-mechanism.md
│   ├── 04-transformers.md
│   ├── 05-autoencoders.md
│   └── 06-generative-models.md
├── 06-large-language-models/
│   ├── 01-tokenization.md
│   ├── 02-pretraining-objectives.md
│   ├── 03-gpt-architecture-deep-dive.md
│   ├── 04-scaling-laws.md
│   ├── 05-fine-tuning-and-peft.md
│   ├── 06-rlhf-and-alignment.md
│   ├── 07-prompting-and-in-context-learning.md
│   ├── 08-evaluating-llms.md
│   └── 09-inference-optimization.md
├── 07-practical-ml-engineering/
│   ├── 01-data-pipelines-and-feature-engineering.md
│   ├── 02-experiment-tracking-and-debugging.md
│   └── 03-deployment-basics.md
└── appendices/
    ├── formula-cheatsheet.md
    └── further-reading.md
```

## Chapter Template

Every chapter Markdown file follows this fixed structure:

1. **Intuition** — plain-language explanation of why the concept
   exists and what problem it solves, before any math.
2. **Math** — every formula introduced with every symbol defined.
   No formula appears without:
   - A concrete numeric example problem.
   - A **step-by-step derivation/solution**, one step per line/block,
     each step followed by a plain-language explanation of what just
     happened and why.
3. **Where and why it's used in ML** — concrete scenarios/situations
   that call for this technique, and situations where it doesn't fit.
4. **Diagrams** — one or more Mermaid diagrams per major concept
   (data flow, architecture, decision process, gradient flow, etc.).
   Chapters should contain multiple diagrams, not a single token one,
   wherever a visual clarifies the mechanism.
5. **From-scratch implementation** — plain Python/NumPy, no ML
   libraries, to expose the mechanics.
6. **Library implementation** — the same task using the standard
   library for that domain (scikit-learn for classical ML, PyTorch
   for neural nets/deep learning, Hugging Face for LLM topics).
7. **Exercises** — 3-5 conceptual questions + 1-2 coding exercises,
   with worked answers.
8. **Key takeaways** — short bulleted recap.
9. **Further reading** — relative links to related chapters.

Explanations must be complete: no step is skipped as "obvious," and
no symbol is used before it's defined.

## Navigation

- `README.md`: full table of contents linking every chapter, plus a
  short "how to use this book" pointer.
- `GLOSSARY.md`: every technical term defined in one place, cross-
  linked from chapters where the term is first introduced.
- Chapters cross-link to prerequisite and related chapters via
  relative Markdown links.

## Build Plan

Built and reviewed **one part at a time**, in dependency order:

1. Scaffold `README.md`, `GLOSSARY.md`, and empty folder structure.
2. Part 1 — Math Foundations
3. Part 2 — ML Foundations
4. Part 3 — Classical ML
5. Part 4 — Neural Networks
6. Part 5 — Deep Learning Architectures
7. Part 6 — Large Language Models
8. Part 7 — Practical ML Engineering
9. Appendices

After each part, the user reviews before the next part starts.
`README.md` and `GLOSSARY.md` are updated incrementally as each part
lands (not written once and left static).

## Tooling

- Format: Markdown (`.md`) with Mermaid code blocks for diagrams and
  standard Markdown math notation (LaTeX-style `$...$` / `$$...$$`)
  for formulas.
- Code: Python 3, NumPy for from-scratch implementations; scikit-learn
  / PyTorch / Hugging Face for library-based implementations.
- Version control: plain git. Repo is initialized at the project root;
  one commit per completed part.

## Out of Scope (for this spec)

- Reinforcement learning as a standalone track.
- Graph neural networks.
- Full MLOps/infrastructure (CI/CD, orchestration, monitoring at
  production scale) beyond the basics chapter in Part 7.

These may become their own future specs if the user wants to extend
the book later.
