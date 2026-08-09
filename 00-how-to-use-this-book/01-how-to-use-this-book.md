# How to Use This Book

## Who This Book Is For

This book is for anyone who wants to become a working machine learning engineer and does not currently have the math background to get there. You do not need to have taken linear algebra, calculus, probability, or statistics before starting. You do not need a computer science degree. What you need is the willingness to work through ideas slowly, in order, and to actually run the code as you go.

The bar this book aims at is deliberately high: by the end, you should be able to walk into an ML engineering interview at a top-tier tech company — the kind of interview loop used at a company like Meta, which mixes ML theory, coding, and system design — and hold your own. That means the book does not stop at "here's how to call `model.fit()`." It builds up from first principles so that when an interviewer asks *why* a technique works, or asks you to derive it on a whiteboard, or asks you to design a recommendation system from scratch, you have the underlying understanding to reason your way there instead of recalling a memorized answer.

Two kinds of readers fit this book well: someone starting from zero who wants a single, ordered path to job-readiness, and someone with practical ML experience but shaky fundamentals who wants to fill the gaps before an interview cycle. Both should start at the beginning — the ordering matters, and later chapters assume earlier ones without repeating them.

## What "Self-Sufficient" Means Here

This book is written to be self-contained. That is a specific promise, not just an aspiration: you should never need to pause, open a browser, and go read a math textbook, a blog post, or another course to understand something introduced here. Every piece of mathematics is taught *inline, immediately before it is first used*, and only to the depth needed to understand and implement the ML technique that motivated it. If a chapter on logistic regression needs derivatives and the chain rule, those are explained where they're needed — either in that chapter or in an earlier math chapter it points back to — rather than assumed.

This has a few consequences worth knowing up front. First, math is taught as a tool in service of a model, not as a subject in its own right — you will not find abstract theorem-proving detached from an ML use case. Second, nothing is hand-waved as "left as an exercise for the reader" when it's load-bearing for understanding; if it matters, it's worked through. Third, external links are used sparingly and only for optional, deeper exploration (see [Further Reading](../appendices/further-reading.md) at the end of the book) — never as a substitute for material the book itself should teach.

## The Chapter Template

Starting in Part 1, every technical chapter follows the same fixed nine-section structure. Learning this template once, here, means every subsequent chapter is immediately navigable — you'll always know where to look for a quick intuition, where to find the math, or where to find working code.

1. **Intuition** — a plain-language explanation of what the technique does and why it exists, with no equations, aimed at giving you a correct mental model before any formalism.
2. **The Math** — the formal derivation, built up step by step from concepts already established earlier in the book.
3. **Where This Is Used in Machine Learning** — the real-world contexts and problems this technique actually shows up in, so the theory stays connected to practice.
4. **Diagrams** — visual depictions of the mechanism (architecture, data flow, or geometry) to reinforce the intuition and the math with a picture.
5. **From-Scratch Implementation** — a working implementation built using only NumPy (or Python's standard library), so you see every moving part with nothing hidden inside a library call.
6. **Library Implementation** — the same technique implemented using the standard production library for that part of the book (e.g., scikit-learn, PyTorch, or Hugging Face), showing how the from-scratch version maps onto real-world tooling.
7. **Exercises** — a mix of conceptual questions and coding tasks to test and reinforce what you just learned.
8. **Key Takeaways** — a short, scannable summary of the chapter's essential points, useful for later review or interview prep.
9. **Further Reading** — optional pointers to deeper or adjacent material, for readers who want to go beyond what the book covers.

Part 0 (this chapter) is the one exception to this template — it's orientation, not a technical topic, so it doesn't follow this structure.

## Recommended Reading Order

The book is organized into parts, and they are not all equally order-dependent:

- **Parts 1–2 (Math Foundations and ML Foundations) are mandatory prerequisites for everything after them.** Part 1 builds the linear algebra, calculus, probability, and optimization you'll need throughout the book. Part 2 builds the core vocabulary and concepts of machine learning itself — what a model is, how data is prepared, what overfitting means, how models are evaluated. Every later part assumes you've completed both. Do not skip ahead.
- **Parts 3–7 (Classical ML, Neural Networks, Deep Learning Architectures, Large Language Models, and Practical ML Engineering) can be read straight through in order, or used topically as a reference once Parts 1–2 are done.** Each of these parts builds naturally on the ones before it — Part 4's neural networks lean on Part 3's foundations, Part 5's architectures lean on Part 4, Part 6's language models lean on Part 5 — so reading them in sequence gives the smoothest experience. But if you already know, say, classical ML and just need to shore up transformers, you can jump directly to Part 5 or 6 as long as Parts 1–2 are solid.
- **Part 8 (ML Interviews and Systems) assumes Parts 1–7.** It is where the book pulls everything together into system design, interview coding patterns, and applied case studies, and it leans on material from every earlier part without re-explaining it.

If your goal is interview readiness on a deadline, the safest path is still front-to-back: Parts 1–2 first, no exceptions, then 3 through 7 in order, then Part 8 as the capstone.

## Running the Code Examples

Every code example in this book runs on **Python 3.10 or later**. The from-scratch implementations in every chapter use only **NumPy** — no other dependencies — so you can build and test the underlying algorithms with nothing more than a base Python and NumPy install.

The library implementation sections use different tooling depending on which part of the book you're in, matching what's standard in industry for that kind of model:

- **Part 3 (Classical ML)** uses **scikit-learn**.
- **Parts 4–5 (Neural Networks and Deep Learning Architectures)** use **PyTorch**.
- **Part 6 (Large Language Models)** uses Hugging Face **`transformers`**, **`peft`**, and **`trl`**.

You only need to install a part's extra dependency when you reach that part — there's no need to install PyTorch or Hugging Face libraries before you get to Parts 4 or 6. A working setup for the whole book is simply: Python 3.10+, NumPy, and then scikit-learn, PyTorch, and `transformers`/`peft`/`trl` added in as you reach the parts that use them.

## Looking Up Terms and Formulas

Two reference documents support the whole book and are worth knowing about now, even though you won't need them yet:

- **[GLOSSARY.md](../GLOSSARY.md)** defines every technical term used in the book, in one alphabetical place. If a chapter uses a term you've forgotten or want a quick refresher on, check there first before searching elsewhere.
- **[appendices/formula-cheatsheet.md](../appendices/formula-cheatsheet.md)** is a compact, single-page reference of the book's key formulas. It starts out mostly empty and fills in as each part is completed, so it becomes progressively more useful the further into the book you get — by the end, it's a fast way to review before an interview without re-reading whole chapters.

With that, you're ready to begin. Start with Part 1: Math Foundations.
