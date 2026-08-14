# Experiment Tracking and Debugging

## Intuition

A single model, trained once, is easy to keep track of in your head. The trouble starts the moment you try a second learning rate, then a third feature set, then a colleague reruns your notebook a week later and gets a different number. **Ad-hoc notebook experimentation** — a sequence of cells edited in place, with results eyeballed and remembered rather than recorded — breaks down for a specific, recurring reason: notebooks overwrite their own history. Cell 14 held the best model you have found so far; cell 14 gets edited in place to try idea 15; the best model's exact hyperparameters, and the code that produced it, are gone. Three weeks and forty experiments later, nobody — including the person who ran them — can say which configuration produced the number in this week's slide, whether it used last month's data snapshot or this month's, or whether it can be reproduced at all.

**Experiment tracking** is the discipline of recording, for every training run, everything needed to reproduce and compare it: the hyperparameters that went in, the metrics that came out, which version of the code and which version of the data were used, and ideally an artifact (the saved model weights) that can be reloaded without retraining. Once that record exists, "which run was best" and "what did I change between run 12 and run 15" become lookups instead of archaeology.

The second half of this chapter's practical skill is orthogonal but related: **debugging a model that will not learn.** A loss that never decreases, a loss that explodes to `NaN`, or a validation score suspiciously close to the training score's opposite extreme are common, and the underlying causes cluster into a short, checkable list — a bad learning rate, leaked or duplicated data, mislabeled examples, or a bug in the loss computation itself. Both halves of this chapter are about turning invisible problems (a forgotten configuration, a stuck training run) into visible, inspectable records: a run log you can query, and a diagnostic checklist you can run down in order rather than guessing.

The last piece, **hyperparameter search**, is the systematic version of "trying a few more learning rates": grid search, random search, and Bayesian optimization are three increasingly clever ways to decide which combinations of hyperparameters to actually try, given that trying all of them is usually too expensive.

## The Math

### What to Log, and a Worked Experiment Log

At minimum, every run's record needs four kinds of information:

1. **Hyperparameters** — every knob that was set before training started (learning rate, number of estimators, regularization strength, random seed, architecture choices).
2. **Metrics** — every number training or evaluation produced (training loss per epoch, final validation loss, validation accuracy, wall-clock time).
3. **Code version** — a git commit hash, so the exact code that produced this run can be checked out again.
4. **Data version** — an identifier for the exact dataset snapshot used (a file hash, a dated table partition, a data-versioning tool's commit), since "the same code on different data" is a different experiment even if nobody changed a line.

**Worked example: a log of four training runs**, tuning two hyperparameters — $learning_{rate}$ and $n_{estimators}$ — for a gradient-boosted model predicting the `promoted` label from earlier chapters. The four runs are exactly the grid search worked out later in this chapter, so the numbers will be verified twice.

| run_id | learning_rate | n_estimators | val_loss | code_version | data_version |
|---|---|---|---|---|---|
| run-01 | 0.01 | 50  | 1.0600 | `a1b2c3d` | $2026-01-15$ |
| run-02 | 0.01 | 100 | 0.5600 | `a1b2c3d` | $2026-01-15$ |
| run-03 | 0.10 | 50  | 1.1500 | `a1b2c3d` | $2026-01-15$ |
| run-04 | 0.10 | 100 | 0.6500 | `a1b2c3d` | $2026-01-15$ |

With this table, three questions that are hard to answer from scattered notebook cells become one-line lookups: *which run is best* ($run-02$, lowest $val_{loss}$), *what changed between the best and second-best run* ($n_{estimators}$, holding $learning_{rate}$ fixed — $run-02$ vs $run-04$), and *can I reproduce it* (check out commit `a1b2c3d`, pull data snapshot $2026-01-15$, rerun with $learning_{rate}=0.01, n_{estimators}=100$). None of that is answerable if the four runs were four edits to the same notebook cell.

### Debugging a Model That Is Not Learning: A Step-by-Step Checklist

A model that fails to learn almost always announces itself through the training loss curve. The checklist below is ordered so that each step rules out one failure mode cheaply before moving to a more expensive one to check.

**Step 1: Is the loss decreasing at all?** Print or plot the training loss every epoch. If it is flat, compute what a "doing nothing" baseline loss would be and compare.

**Worked sub-example.** For binary cross-entropy with labels `{0, 1}`, a model that has learned nothing and outputs a constant $p = 0.5$ for every example has loss $-ln(0.5) = ln(2) \approx  0.6931$ regardless of the true label — verified directly: $-ln(0.5) = -(-0.6931) = 0.6931$. If five straight epochs of training loss read `0.693, 0.693, 0.693, 0.693, 0.693`, the model is outputting the constant prior and gradients are not updating the weights at all. That single number, `ln(2)`, is worth memorizing as the "no-signal" fingerprint of binary classification, the same way a 10-class balanced classifier's no-signal accuracy is `10%` and its no-signal cross-entropy is $ln(10) \approx  2.303$.

**Step 2: If the loss is flat, suspect the optimizer is not actually stepping.** Common causes: the learning rate is effectively zero (a typo, or a scheduler that decayed it to nothing before training started), gradients are not flowing to some or all parameters (a frozen layer left frozen by mistake, or a detached tensor breaking the computational graph — [Backpropagation](../04-neural-networks/02-backpropagation.md)), or the loss function is not actually connected to the model's output (a common copy-paste bug: computing loss against the wrong tensor).

**Step 3: If the loss is decreasing then exploding to `NaN`, suspect the learning rate is too high.** This is checkable directly by re-running a few steps at a much smaller learning rate and confirming the divergence disappears.

**Worked sub-example: gradient descent on $\mathbf{L}(\mathbf{w}) = w²$,** starting at $w₀ = 10$, so $dL/dw = 2w$.

At a reasonable learning rate $\alpha  = 0.1$, the update is $\mathbf{w} ← \mathbf{w} - 0.1\cdot (2w) = 0.8w$, shrinking $\mathbf{w}$ by 20% each step:

| step | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| w | 10.0 | 8.0 | 6.4 | 5.12 | 4.096 | 3.2768 | 2.62144 |

Each entry is `0.8` times the previous one ($10 \times  0.8 = 8$, $8 \times  0.8 = 6.4$, ...), and the loss $\mathbf{w}^2$ shrinks monotonically toward 0 — healthy convergence.

At an excessive learning rate $\alpha  = 1.1$, the update is $\mathbf{w} ← \mathbf{w} - 1.1\cdot (2w) = \mathbf{w}(1 - 2.2) = -1.2w$, which **overshoots past zero and grows in magnitude** every step because $|-1.2| > 1$:

| step | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| w | 10.0 | −12.0 | 14.4 | −17.28 | 20.736 | −24.8832 | 29.85984 |

Each entry is $-1.2$ times the previous one, alternating sign and growing without bound — this is exactly the shape of a training run whose loss oscillates and then overflows to `NaN` after enough steps multiply a finite-precision float past its representable range. The fix (Step 3's diagnosis) is to lower the learning rate, and [Optimizers](../04-neural-networks/05-optimizers.md) covers schedulers and adaptive methods (Adam, RMSProp) that make this failure mode less likely by adjusting step size automatically.

**Step 4: If the loss decreases nicely but validation performance is inexplicably bad (or inexplicably *perfect*), suspect data leakage or label errors before suspecting the model.** An unexpectedly perfect validation score is the signature from [Data Pipelines and Feature Engineering](01-data-pipelines-and-feature-engineering.md): a leaked feature, a preprocessing statistic fit on validation data, or a validation set that overlaps the training set. An unexpectedly *bad* validation score with good training loss is the signature of a genuine train/validation mismatch (a non-random split, or a batch normalization layer behaving differently at eval time — [Regularization and Training Dynamics](../04-neural-networks/06-regularization-and-training-dynamics.md)) or of **label errors**: if a meaningful fraction of validation labels are simply wrong, no model, however well trained, can exceed the accuracy ceiling those errors impose. The practical check is to manually inspect a sample of the model's worst-scoring validation predictions — a surprising number of "wrong" predictions on inspection turn out to be correct predictions against an incorrect label.

**Step 5: If none of the above explains it, suspect the loss function or metric computation itself.** Confirm the loss is being computed against the correct target tensor, in the correct units (logits vs. probabilities — a common bug is applying $\text{sigmoid} $ twice, or passing raw logits to a loss function that expects probabilities), and that any custom metric code has been checked against a hand-computed value on a tiny batch, the same way every formula in this book has been checked against a worked numeric example.

### Hyperparameter Search: Grid, Random, and Bayesian

A **hyperparameter** is any setting chosen before training rather than learned during it — a learning rate, the number of trees in an ensemble, the strength of an L2 penalty. Choosing good hyperparameters requires trying several combinations and comparing validation performance, and there are three standard strategies for choosing which combinations to try.

**Grid search** evaluates every combination in a fixed, explicit grid of values per hyperparameter.

**Worked example: a 2×2 grid, computed by hand.** Two hyperparameters: $learning_{rate} ∈ {0.01, 0.1}$ and $n_{estimators} ∈ {50, 100}$, four combinations total. Take a (deliberately simple, fully worked-out) stand-in validation-loss surface, $loss(lr, n) = 100\cdot (lr - 0.05)² + 0.001\cdot (n - 80)²$, which has its true minimum at $lr = 0.05, n = 80$ — a point the grid does not contain, on purpose, to illustrate the grid's blind spot.

**Step 1: $lr=0.01, n=50$.** $(0.01-0.05)² = (-0.04)² = 0.0016$, times 100 $= 0.16$. $(50-80)² = 900$, times 0.001 $= 0.9$. Total $= 0.16 + 0.9 = 1.06$.

**Step 2: $lr=0.01, n=100$.** Same first term, `0.16`. $(100-80)² = 400$, times 0.001 $= 0.4$. Total $= 0.16 + 0.4 = 0.56$.

**Step 3: $lr=0.1, n=50$.** $(0.1-0.05)² = 0.0025$, times 100 $= 0.25$. Second term as in Step 1, `0.9`. Total $= 0.25 + 0.9 = 1.15$.

**Step 4: $lr=0.1, n=100$.** First term `0.25` as in Step 3, second term `0.4` as in Step 2. Total $= 0.25 + 0.4 = 0.65$.

**Step 5: Pick the winner.** The four losses are `1.06, 0.56, 1.15, 0.65`; the minimum is $run-02$ ($lr=0.01, n=100$) at `0.56` — exactly the experiment log table above, which recorded these same four runs.

**Step 6: Note what the grid missed.** The true minimum of the underlying surface is at $lr=0.05, n=80$, giving loss `0` — but `0.05` and `80` are not on the grid, so grid search cannot find them. This is grid search's core limitation: **its resolution is fixed by the values you chose up front**, and a hyperparameter that matters a lot (here, $learning_{rate}$, whose coefficient `100` makes it far more sensitive than $n_{estimators}$'s coefficient `0.001`) gets exactly as many distinct tries as one that barely matters — two values of $learning_{rate}$, two of $n_{estimators}$, no more resolution on the important one just because it is important.

**Random search** samples hyperparameter combinations at random from a specified distribution over each hyperparameter, for a fixed budget of trials, instead of enumerating a grid.

**Worked comparison, same budget of 4 trials, sampled at random** from $learning_{rate} ~ Uniform(0.01, 0.1)$ and $n_{estimators} ~ Uniform{50, ..., 100}$ (verified by running the sampler; see From-Scratch Implementation for the exact code and seed):

| trial | learning_rate | n_estimators | loss |
|---|---|---|---|
| 1 | 0.0797 | 60 | 0.4879 |
| 2 | 0.0495 | 54 | 0.6760 |
| 3 | 0.0873 | 76 | 0.1549 |
| 4 | 0.0728 | 99 | 0.4128 |

**Step 1: Compare best-of-4.** Random search's best trial (trial 3, loss `0.1549`) beats grid search's best (`0.56`) with the identical budget of 4 evaluations, because trial 3's $n_{estimators}=76$ happens to land much closer to the true optimum $n=80$ than either grid value (`50` or `100`) — a value the grid could never produce since it only ever tries `50` or `100`.

**Step 2: The general reason random search tends to win under a fixed budget.** With $k$ hyperparameters and a grid of $m$ values each, grid search spends `mᵏ` evaluations but only ever tests $m$ *distinct* values of any single hyperparameter — the other $k-1$ dimensions are moved while one is held at one of only $m$ settings. Random sampling, for the same total budget, tests as many distinct values along *every* dimension as there are trials, so it explores each individual hyperparameter's effect more finely — which matters most for exactly the hyperparameters (like $learning_{rate}$ above, with its coefficient of `100`) that the loss is most sensitive to, since sensitivity is rarely known in advance.

**Bayesian optimization** goes a step further: instead of choosing the next combination to try independently of past results (as both grid and random search do), it fits a probabilistic model (commonly a Gaussian process) of "hyperparameters → validation loss" using every trial run so far, and uses that model to choose the next combination expected to be most informative — typically balancing trying combinations predicted to be good (exploitation) against combinations the model is most uncertain about (exploration). It usually finds a strong combination in fewer total trials than random search, at the cost of being sequential (each new trial depends on all previous ones, so it parallelizes far less easily than grid or random search, which can run every combination simultaneously) and more complex to implement and reason about.

**When to use which.** Grid search is defensible with one or two hyperparameters and cheap training runs, where exhaustive coverage is affordable and interpretable. Random search is the standard default beyond that — simple to implement, trivially parallel, and empirically competitive with far more sophisticated methods for a given budget. Bayesian optimization (and its relatives, like Hyperband and population-based training) earns its complexity when each training run is expensive enough that shaving trials off the search matters more than the extra engineering.

## Where This Is Used in Machine Learning

**Experiment tracking is table stakes at any organization training models seriously**, and tools like MLflow, Weights & Biases, and Neptune exist specifically to automate the run-logging table above, attach saved model artifacts to each run, and make runs searchable and comparable across a whole team rather than one person's notebook.

**The training-debugging checklist is the single most transferable skill this chapter teaches**, because it applies unchanged whether the model is a gradient-boosted tree, a CNN, or a multi-billion-parameter transformer: check the loss is moving, check the learning rate is sane, check for leakage, check the labels. Part 4 and Part 5's chapters on optimizers and regularization assume this checklist as background when discussing why a network "isn't training."

**Hyperparameter search underlies essentially every reported result in this book's classical-ML and deep-learning chapters** — the regularization strength in [Regularization](../02-ml-foundations/03-bias-variance-overfitting.md#regularization), the number of trees and their depth in [Ensemble Methods](../03-classical-ml/05-ensemble-methods.md), and the learning rate and batch size for every neural network, are all chosen by exactly this grid/random/Bayesian machinery, almost never by a single guess.

**Data versioning alongside code versioning is what makes an ML result an experiment rather than an anecdote** — Part 8's system-design chapters assume "which model, on which data, with which code" is always answerable, which is only true if this chapter's logging discipline was followed when the model was trained.

## Diagrams

**The experiment-tracking data model: what one run is made of.**

```mermaid
flowchart TD
    RUN["Run<br/>run-02, timestamp, code_version=a1b2c3d,<br/>data_version=2026-01-15"]
    RUN --> HP["Hyperparameters<br/>learning_rate=0.01<br/>n_estimators=100"]
    RUN --> MET["Metrics (per-epoch or final)<br/>val_loss=0.56<br/>val_accuracy=0.83"]
    RUN --> ART["Artifacts<br/>saved model weights (.pkl/.pt)<br/>plots, confusion matrix"]
    HP --> CMP["Comparable across runs<br/>-> which combo won"]
    MET --> CMP
    ART --> RELOAD["Reload without retraining"]

    style RUN fill:#dae8fc
    style CMP fill:#d5e8d4
```

**Training-debugging decision flowchart.**

```mermaid
flowchart TD
    START["Loss not behaving as expected"] --> Q1{"Is training loss<br/>decreasing at all?"}
    Q1 -->|"No, flat at the<br/>no-signal value (e.g. ln 2)"| C1["Check: LR ~ 0?<br/>Frozen layers?<br/>Loss disconnected<br/>from model output?"]
    Q1 -->|"Decreasing, then NaN<br/>or oscillating"| C2["Check: learning rate<br/>too high -> lower it,<br/>add gradient clipping"]
    Q1 -->|"Yes, decreasing nicely"| Q2{"Is validation<br/>performance sane?"}
    Q2 -->|"Suspiciously PERFECT"| C3["Check for leakage:<br/>fit-before-split, overlapping<br/>train/val rows"]
    Q2 -->|"Surprisingly BAD"| C4["Check: non-random split,<br/>train/eval mode mismatch,<br/>label errors -- inspect<br/>worst predictions by hand"]
    Q2 -->|"Reasonable"| DONE["Proceed to<br/>hyperparameter search"]

    style Q1 fill:#fff2cc
    style Q2 fill:#fff2cc
    style DONE fill:#d5e8d4
```

**Grid search vs. random search: coverage of a 2D hyperparameter space under the same budget of 4 trials.**

```mermaid
flowchart LR
    subgraph GRID["GRID (4 trials = 2x2)"]
        direction TB
        G1["lr: only 2 distinct values tried<br/>{0.01, 0.1}"]
        G2["n_estimators: only 2 distinct values tried<br/>{50, 100}"]
        G3["True optimum (lr=0.05, n=80)<br/>is NOT on the grid<br/>-> unreachable"]
        G1 --- G3
        G2 --- G3
    end

    subgraph RAND["RANDOM (4 trials, sampled)"]
        direction TB
        R1["lr: 4 distinct values tried<br/>0.0495, 0.0728, 0.0797, 0.0873"]
        R2["n_estimators: 4 distinct values tried<br/>54, 60, 76, 99"]
        R3["Best trial (lr=0.0873, n=76)<br/>lands much closer to the<br/>true optimum, loss=0.1549"]
        R1 --- R3
        R2 --- R3
    end

    style G3 fill:#f8cecc
    style R3 fill:#d5e8d4
```

## From-Scratch Implementation

A minimal experiment logger that writes one JSON file per run (hyperparameters, metrics, code/data version), plus the grid-search and random-search sweeps computed above, in pure Python.

```python
import json
import os
import itertools
import numpy as np
from datetime import datetime, timezone

# ----------------------------------------------------------------------
# 1. A minimal experiment logger: one JSON record per run.
# ----------------------------------------------------------------------
def log_run(log_dir, run_id, params, metrics, code_version, data_version):
    os.makedirs(log_dir, exist_ok=True)
    record = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "params": params,
        "metrics": metrics,
        "code_version": code_version,
        "data_version": data_version,
    }
    path = os.path.join(log_dir, f"{run_id}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    return path


def load_all_runs(log_dir):
    runs = []
    for fname in sorted(os.listdir(log_dir)):
        if fname.endswith(".json"):
            with open(os.path.join(log_dir, fname)) as f:
                runs.append(json.load(f))
    return runs


def best_run(runs, metric, minimize=True):
    key = (lambda r: r["metrics"][metric]) if minimize else (lambda r: -r["metrics"][metric])
    return min(runs, key=key)


# ----------------------------------------------------------------------
# 2. The validation-loss stand-in used throughout The Math.
#    Its true minimum is at (lr=0.05, n=80), deliberately off the grid.
# ----------------------------------------------------------------------
def val_loss(lr, n_estimators):
    return 100 * (lr - 0.05) ** 2 + 0.001 * (n_estimators - 80) ** 2


# ----------------------------------------------------------------------
# 3. Grid search: every combination of a fixed grid.
# ----------------------------------------------------------------------
def grid_search(grid_lr, grid_n, log_dir, code_version, data_version):
    results = []
    for i, (lr, n) in enumerate(itertools.product(grid_lr, grid_n), start=1):
        loss = val_loss(lr, n)
        run_id = f"run-{i:02d}"
        log_run(log_dir, run_id, {"learning_rate": lr, "n_estimators": n},
                 {"val_loss": round(loss, 4)}, code_version, data_version)
        results.append((run_id, lr, n, loss))
    return results


# ----------------------------------------------------------------------
# 4. Random search: same budget, sampled uniformly.
# ----------------------------------------------------------------------
def random_search(n_trials, lr_range, n_range, seed):
    rng = np.random.default_rng(seed)
    lrs = rng.uniform(lr_range[0], lr_range[1], size=n_trials)
    ns = rng.integers(n_range[0], n_range[1] + 1, size=n_trials)
    results = []
    for lr, n in zip(lrs, ns):
        results.append((float(lr), int(n), val_loss(lr, n)))
    return results


# ======================================================================
# Run it all
# ======================================================================
LOG_DIR = "/tmp/experiment_log_demo"
CODE_VERSION = "a1b2c3d"
DATA_VERSION = "2026-01-15"

grid_results = grid_search([0.01, 0.1], [50, 100], LOG_DIR, CODE_VERSION, DATA_VERSION)
print("Grid search results (also written to JSON):")
for run_id, lr, n, loss in grid_results:
    print(f"  {run_id}: lr={lr}, n_estimators={n} -> val_loss={loss:.4f}")

runs = load_all_runs(LOG_DIR)
best = best_run(runs, "val_loss")
print(f"\nBest logged run: {best['run_id']} "
      f"(lr={best['params']['learning_rate']}, n_estimators={best['params']['n_estimators']}, "
      f"val_loss={best['metrics']['val_loss']})")
print("Example JSON record:")
print(json.dumps(best, indent=2, sort_keys=True))

print("\nRandom search, 4 trials, seed=42:")
random_results = random_search(4, (0.01, 0.1), (50, 100), seed=42)
for lr, n, loss in random_results:
    print(f"  lr={lr:.4f}, n_estimators={n} -> val_loss={loss:.4f}")
best_random = min(random_results, key=lambda r: r[2])
print(f"Best random trial: lr={best_random[0]:.4f}, n_estimators={best_random[1]}, "
      f"val_loss={best_random[2]:.4f}")

# ----------------------------------------------------------------------
# 5. The learning-rate diagnostic from the debugging checklist.
# ----------------------------------------------------------------------
def gradient_descent_trace(w0, lr, steps):
    w = w0
    trace = [w]
    for _ in range(steps):
        grad = 2 * w              # dL/dw for L(w) = w^2
        w = w - lr * grad
        trace.append(w)
    return trace

print("\nGood learning rate (0.1):", [round(w, 4) for w in gradient_descent_trace(10.0, 0.1, 6)])
print("Too-high learning rate (1.1):", [round(w, 4) for w in gradient_descent_trace(10.0, 1.1, 6)])
```

Output:


$$
Grid search results (also written to JSON):
  run-01: lr=0.01, n_{estimators}=50 -> val_{loss}=1.0600
  run-02: lr=0.01, n_{estimators}=100 -> val_{loss}=0.5600
  run-03: lr=0.1, n_{estimators}=50 -> val_{loss}=1.1500
  run-04: lr=0.1, n_{estimators}=100 -> val_{loss}=0.6500

Best logged run: run-02 (lr=0.01, n_{estimators}=100, val_{loss}=0.56)
Example JSON record:
{
  "code_{version}": "a1b2c3d",
  "data_{version}": "2026-01-15",
  "metrics": {
    "val_{loss}": 0.56
  },
  "params": {
    "learning_{rate}": 0.01,
    "n_{estimators}": 100
  },
  "run_{id}": "run-02",
  "timestamp": "2026-08-09T04:33:48.247724+00:00"
}

Random search, 4 trials, seed=42:
  lr=0.0797, n_{estimators}=60 -> val_{loss}=0.4879
  lr=0.0495, n_{estimators}=54 -> val_{loss}=0.6760
  lr=0.0873, n_{estimators}=76 -> val_{loss}=0.1549
  lr=0.0728, n_{estimators}=99 -> val_{loss}=0.4128
Best random trial: lr=0.0873, n_{estimators}=76, val_{loss}=0.1549

Good learning rate (0.1): [10.0, 8.0, 6.4, 5.12, 4.096, 3.2768, 2.6214]
Too-high learning rate (1.1): [10.0, -12.0, 14.4, -17.28, 20.736, -24.8832, 29.8598]
$$


Every number matches The Math: the four grid losses `1.06, 0.56, 1.15, 0.65`, the four random-search results down to four decimal places, and both learning-rate traces exactly (the `timestamp` field is `datetime.now()` at logging time and will differ on every run; every other field is deterministic).

## Library Implementation

The same grid-search sweep logged with $mlflow.log_{param}$/$mlflow.log_{metric}$, then read back to confirm what was recorded — MLflow's tracking store instead of hand-written JSON files, same underlying data model as the diagram above.

```python
import warnings
warnings.filterwarnings("ignore")

import tempfile
import mlflow

def val_loss(lr, n_estimators):
    return 100 * (lr - 0.05) ** 2 + 0.001 * (n_estimators - 80) ** 2

tmpdir = tempfile.mkdtemp()
mlflow.set_tracking_uri(f"sqlite:///{tmpdir}/mlflow.db")
mlflow.set_experiment("promotion-classifier")

run_ids = []
for lr, n in [(0.01, 50), (0.01, 100), (0.1, 50), (0.1, 100)]:
    with mlflow.start_run(run_name=f"lr{lr}_n{n}") as run:
        mlflow.log_param("learning_rate", lr)
        mlflow.log_param("n_estimators", n)
        loss = val_loss(lr, n)
        mlflow.log_metric("val_loss", round(loss, 4))
        run_ids.append(run.info.run_id)

# Read every run back and reconstruct the same log table as The Math.
client = mlflow.tracking.MlflowClient()
print(f"{'run_id':<10}{'learning_rate':<16}{'n_estimators':<14}{'val_loss':<10}")
best_run_id, best_loss = None, float("inf")
for rid in run_ids:
    data = client.get_run(rid).data
    lr = float(data.params["learning_rate"])
    n = int(data.params["n_estimators"])
    loss = data.metrics["val_loss"]
    print(f"{rid[:8]:<10}{lr:<16}{n:<14}{loss:<10}")
    if loss < best_loss:
        best_run_id, best_loss = rid, loss

print(f"\nBest run: {best_run_id[:8]} with val_loss={best_loss}")
```

Output (MLflow's own setup-logging lines, e.g. `INFO mlflow.store.db.utils: Creating initial MLflow database tables...`, printed to stderr on first use of a fresh SQLite store, are omitted below for brevity):


$$
run_{id}    learning_{rate}   n_{estimators}  val_{loss}  
6e633ced  0.01            50            1.06      
e3e3fc05  0.01            100           0.56      
42c45266  0.1             50            1.15      
d4f5f808  0.1             100           0.65      

Best run: e3e3fc05 with val_{loss}=0.56
$$


(Run IDs are randomly generated hex strings assigned by MLflow at $start_{run}()$ time — the exact hexadecimal shown here will differ on every execution, but the four $val_{loss}$ values and which run wins are exactly the grid-search numbers from The Math and the From-Scratch Implementation, reproduced through a real experiment-tracking backend instead of hand-written JSON.)

## Exercises

1. **Diagnose the flatline.** A binary classifier's training loss reads `0.6931, 0.6931, 0.6932, 0.6931, 0.6930` over five epochs, and accuracy stays at exactly 51% (the majority class's share of the dataset). What is the model doing, and name two concrete causes to check first.

   **Answer.** $0.6931 \approx  ln(2)$, the loss of a model outputting a constant $~0.5$ for every input regardless of the true label — the model has not learned anything past its initialization; the tiny fluctuations (`0.6932`, `0.6930`) are floating-point noise from an essentially frozen set of weights, not real learning. The 51% accuracy confirms this: it matches "always predict the majority class," which is what a constant-probability-around-0.5 output rounds to under a 0.5 threshold whenever the classes are close to balanced. **First checks:** (1) the learning rate — verify it is not zero or being decayed to zero before the first optimizer step (a scheduler bug, or an accidental $lr=1e-8$); (2) whether gradients are actually reaching the parameters — check that the loss tensor is connected to the model's output in the computational graph (a common bug: computing loss against a detached copy of the output, or against the wrong variable name after a refactor) and that no relevant layer has been accidentally frozen ($requires_{grad}=False$, or an optimizer that was constructed before some parameters existed).

2. **Diagnose the explosion.** Training loss reads `2.31, 1.87, 1.02, 15.4, 8.3e6, NaN` over six epochs. What is the most likely cause, and what is the first thing to try?

   **Answer.** The loss decreases sensibly for two steps, then grows explosively and overflows to `NaN` by epoch 6 — the signature diagnosed in The Math's gradient-descent trace at $\alpha =1.1$, where each step multiplies the parameter by a factor larger than 1 in magnitude (there, $-1.2$), so the parameter (and the loss, its square) grows without bound until it exceeds floating-point range. **Most likely cause:** the learning rate is too high for at least part of training — possibly fine at initialization but too aggressive once the loss landscape sharpens, or a single unusually large gradient (from an outlier batch, or a numerically unstable operation like an unclipped $\exp $ or $\log $) that the optimizer takes a full, oversized step on. **First thing to try:** re-run a handful of steps at a learning rate an order of magnitude smaller (mirroring $\alpha =0.1$ vs. $\alpha =1.1$ in the worked example) and confirm the divergence disappears; if it does, either lower the learning rate permanently, add a warmup schedule, or add gradient clipping so no single step can be arbitrarily large regardless of the raw gradient's magnitude.

3. **Diagnose the too-good validation score.** Training loss decreases normally; validation accuracy reaches 99.8% on the second epoch and stays there, on a task (predicting loan default) where the best published results are around 80%. What should be checked before celebrating, and in what order?

   **Answer.** An offline score this far above any known benchmark is evidence of a leak, not of a breakthrough — this chapter's Step 4 and the previous chapter's central theme. **Order of checks:** (1) verify the train/validation split does not overlap — duplicate or near-duplicate rows (the same loan application appearing in both sets, or heavily correlated rows from the same customer) let the model partially memorize validation examples during training; (2) check every preprocessing step (scaling, imputation, target encoding) was fit on the training set only and not on the full dataset before splitting — [Data Pipelines and Feature Engineering](01-data-pipelines-and-feature-engineering.md)'s central leak; (3) check the feature set for a column that is a disguised proxy for the label or only known after the outcome — the classic example for loan default is a $days_{past}_due$ or $write_{off}_amount$ column that is only populated for loans that already defaulted, which trivially predicts the label using information that would not exist yet at prediction time; (4) only after ruling out 1-3 should you consider that the task might genuinely be easier on this particular dataset than the published benchmark's, which is the least likely explanation and should be the last one reached for.

4. **Grid vs. random by hand.** A validation-loss surface is $loss(a, b) = 4\cdot (a - 3)² + (b - 20)²$ with true minimum at $a=3, b=20$. Compute the grid search over `a ∈ {1, 5}`, `b ∈ {10, 30}` (4 combinations) by hand, then explain, without computing it, why a random sample of `a` from `Uniform(1,5)` and $b$ from `Uniform(10,30)` has a chance of beating the grid's best value that the grid itself has no chance of achieving.

   **Answer.**
   **Step 1: $a=1, b=10$.** $4(1-3)² = 4\cdot 4 = 16$. $(10-20)² = 100$. Total $= 116$.
   **Step 2: $a=1, b=30$.** `16` again. $(30-20)² = 100$. Total $= 116$.
   **Step 3: $a=5, b=10$.** $4(5-3)² = 4\cdot 4 = 16$. $(10-20)² = 100$. Total $= 116$.
   **Step 4: $a=5, b=30$.** `16` and `100` again. Total $= 116$.
   **Step 5: All four grid combinations tie at 116**, because `1` and `5` are equally far (distance 2) from the true optimum $a=3$, and `10` and `30` are equally far (distance 10) from $b=20$ — a coincidence of this particular grid's symmetry, and a vivid illustration that grid search can pick corners that are all equally mediocre. **Why random search can do strictly better:** any sampled `a` strictly between `1` and `5` other than exactly `3` already has $(a-3)²$ smaller than `4` (the grid's value), and likewise for $b$ between `10` and `30` closer to `20` than the grid's endpoints — so a random draw has a continuum of values available between the grid's four corners, some of which land closer to `(3, 20)` than any corner does, while the grid, having fixed only `{1,5}` and `{10,30}` in advance, can *never* produce a lower loss than `116` no matter how many times you rerun it with the same grid — it is not that random search sometimes gets lucky, it is that the grid has a hard floor the random sampler does not share.

5. **Coding exercise.** Extend this chapter's $log_{run}$/$load_{all}_runs$/$best_{run}$ functions with a new function $compare_{runs}(log_{dir}, param_{name})$ that loads all logged runs, groups them by every *other* logged hyperparameter's value, and for each group prints how $val_{loss}$ changed as $param_{name}$ varied — a simple form of "what did changing this one knob do, holding the others fixed." Run it on the four grid-search runs already logged in this chapter ($log_{dir}="/tmp/experiment_{\log }_demo"$) with $param_{name}="n_{estimators}"$, and interpret the result.

   **Answer.**

   ```python
   import json
   import os
   from collections import defaultdict

   def load_all_runs(log_dir):
       runs = []
       for fname in sorted(os.listdir(log_dir)):
           if fname.endswith(".json"):
               with open(os.path.join(log_dir, fname)) as f:
                   runs.append(json.load(f))
       return runs

   def compare_runs(log_dir, param_name):
       runs = load_all_runs(log_dir)
       groups = defaultdict(list)
       for r in runs:
           other_params = tuple(
               (k, v) for k, v in sorted(r["params"].items()) if k != param_name
           )
           groups[other_params].append((r["params"][param_name], r["metrics"]["val_loss"]))

       for other_params, points in groups.items():
           points.sort()
           print(f"holding {dict(other_params)} fixed:")
           for value, loss in points:
               print(f"  {param_name}={value} -> val_loss={loss}")
           deltas = [round(points[i+1][1] - points[i][1], 4) for i in range(len(points) - 1)]
           print(f"  change in val_loss as {param_name} increases: {deltas}")

   compare_runs("/tmp/experiment_log_demo", "n_estimators")
   ```

   Output (using the four runs logged earlier in this chapter):

   
$$
holding {'learning_{rate}': 0.01} fixed:
     n_{estimators}=50 -> val_{loss}=1.06
     n_{estimators}=100 -> val_{loss}=0.56
     change in val_{loss} as n_{estimators} increases: [-0.5]
   holding {'learning_{rate}': 0.1} fixed:
     n_{estimators}=50 -> val_{loss}=1.15
     n_{estimators}=100 -> val_{loss}=0.65
     change in val_{loss} as n_{estimators} increases: [-0.5]
$$


   **Interpretation.** Holding $learning_{rate}$ fixed at either value, increasing $n_{estimators}$ from 50 to 100 lowers $val_{loss}$ by exactly `0.5` both times — a consistent, additive effect, which matches the underlying formula $100(lr-0.05)² + 0.001(n-80)²$ being separable (a sum of a term depending only on `lr` and a term depending only on `n`), so changing `n` by a fixed amount changes the loss by the same amount regardless of `lr`'s value. This is exactly the kind of pattern a one-hyperparameter-at-a-time comparison is built to surface, and it is also why, in general (for a non-separable loss surface, where the two hyperparameters interact), the same comparison would show *different* deltas in each group — which is itself a diagnostic: if changing one hyperparameter's effect depends on another's value, the two interact, and a search strategy that varies them independently (as a naive one-at-a-time sweep does) will not find the joint optimum, which is one more reason grid and random search vary all hyperparameters jointly rather than one at a time.

## Key Takeaways

- **Ad-hoc notebook experimentation breaks down because editing a cell in place destroys the record of what produced a previous result.** Experiment tracking fixes this by recording, per run: hyperparameters, metrics, code version (a git commit), and data version (a dataset snapshot identifier).
- **A training-loss flatline near a task's "no-signal" value** ($ln(2) \approx  0.6931$ for binary cross-entropy) means the optimizer is not effectively updating the weights — check the learning rate, frozen layers, and whether the loss is connected to the right output tensor.
- **A loss that decreases then explodes to `NaN`** is the signature of too high a learning rate — verified by the worked gradient-descent trace, where $\alpha =0.1$ converges smoothly ($10 \rightarrow  8 \rightarrow  6.4 \rightarrow  ...$) while $\alpha =1.1$ overshoots and diverges ($10 \rightarrow  -12 \rightarrow  14.4 \rightarrow  ...$), because the effective per-step multiplier's magnitude exceeds 1.
- **An unexpectedly excellent validation score is evidence of leakage or a proxy feature, not of a breakthrough**; an unexpectedly bad one is evidence of a train/validation mismatch or label errors — inspect the model's worst predictions by hand before trusting either extreme.
- **Grid search** tries every combination of a fixed set of values per hyperparameter; it is exhaustive but its resolution is fixed in advance and it can never reach a value between grid points — worked example: all four grid combinations of a symmetric 2D surface tied at loss `116`, a floor no rerun of the same grid can beat.
- **Random search** samples combinations from a distribution for a fixed budget; for the same number of trials it tests more distinct values along every hyperparameter dimension than grid search does, and in the worked comparison it beat grid search's best loss (`0.56`) with an equal budget of 4 trials, reaching `0.1549`.
- **Bayesian optimization** uses a probabilistic model fit to past trials to choose the next combination, typically needing fewer trials than random search but at the cost of being sequential rather than trivially parallel.
- **The general debugging discipline:** check that the loss is moving, check the learning rate, check for leakage, check the labels — in that order, cheapest check first.

## Further Reading

- **The MLflow documentation ("Tracking")** — the authoritative reference for $mlflow.log_{param}$/$log_{metric}$/$start_{run}$, the tracking-store data model used in this chapter's Library Implementation, and how it extends to model registries and artifact storage.
- **Andrej Karpathy, "A Recipe for Training Neural Networks"** — a widely read, practitioner-focused essay whose "loss not going down" and "loss explodes" sections directly parallel this chapter's debugging checklist, with additional war stories from production deep learning.
- **James Bergstra and Yoshua Bengio, "Random Search for Hyper-Parameter Optimization" (JMLR 2012)** — the paper that established random search's empirical competitiveness with grid search, with the theoretical argument (low effective dimensionality of most hyperparameter surfaces) behind this chapter's grid-vs-random comparison.
- **Jasper Snoek, Hugo Larochelle, and Ryan Adams, "Practical Bayesian Optimization of Machine Learning Algorithms" (NeurIPS 2012)** — the paper that popularized Gaussian-process-based Bayesian optimization for hyperparameter tuning in ML specifically.
- **Chip Huyen, *Designing Machine Learning Systems*, Chapter 6 ("Model Development and Offline Evaluation")** — covers experiment tracking and debugging workflows at the level of team practice rather than a single practitioner's notebook.
