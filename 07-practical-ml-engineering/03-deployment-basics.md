# Deployment Basics

## Intuition

Every model in this book has, up to now, ended its life as an object sitting in a notebook's memory, evaluated once against a test set. **Deployment** is what happens next: turning that object into something other software can call, repeatedly, reliably, at whatever speed and scale the product needs — and then watching it, because a model's accuracy on the day it shipped is not a permanent property.

Two design questions come first. **Batch or online?** If predictions are needed for a whole population at once, on a schedule (score every customer for churn risk overnight, recommend content for every user once a day), a **batch inference** job that reads a table and writes a table is simpler, cheaper, and easier to debug than anything else. If a prediction is needed the instant a specific event happens (is this credit card swipe fraudulent, right now, before the transaction completes), only **online (real-time) inference** — a live service that accepts one request and returns one prediction in milliseconds — will do. The two are not interchangeable: forcing a millisecond-latency requirement onto a batch architecture, or forcing a nightly-batch job's throughput needs onto a single request-at-a-time service, both produce systems that are needlessly expensive or simply too slow.

**How does the trained model become a callable object?** Whatever produced it — a fitted $scikit-learn$ estimator, a PyTorch $state_{dict}$, a set of tree splits — has to be written to disk in a form that can be loaded back, in a different process, possibly on a different machine, possibly weeks later, and produce bit-for-bit (or at least numerically equivalent) predictions. This is **model serialization**, and getting it wrong (loading with a different library version, forgetting to save the preprocessing pipeline alongside the model) is one of the most common causes of training/serving skew from [Data Pipelines and Feature Engineering](01-data-pipelines-and-feature-engineering.md).

Finally, shipping is not the end. The world the model was trained on keeps changing after deployment — customer behavior shifts, a competitor changes the market, a pandemic changes everything at once — and a model's inputs or the relationship it learned can silently stop matching reality. **Monitoring for drift**, and **rolling out changes carefully** (shadow deployments, canary releases) rather than flipping a switch for every user at once, are what separate a model that degrades quietly for months before anyone notices from one whose problems are caught within hours.

## The Math

### Batch vs. Online Inference: The Latency/Throughput Tradeoff

The core tradeoff is **latency** (time to answer one request) versus **throughput** (total predictions produced per unit time) versus **freshness** (how current the input data is when scored).

| | Batch inference | Online inference |
|---|---|---|
| Typical latency | minutes to hours (not applicable per-request) | milliseconds to low seconds |
| Typical throughput | very high (process millions of rows in one job) | bounded by concurrent request capacity |
| Input freshness | as of the last batch run | as of the exact request moment |
| Infrastructure | a scheduled job (Airflow, Spark, a cron-triggered script) reading/writing tables | a persistently running service (behind a load balancer, autoscaled) |
| Failure mode | a late or failed job delays *all* predictions until the next run | a single request can fail without affecting others, but the whole service can go down |

**Worked example: throughput math for a batch job.** A batch scoring job must score 50 million customers overnight, and the model + infrastructure can score `20,000` rows per second on the available hardware.

**Step 1:** Total time $= 50,000,000 / 20,000 = 2,500$ seconds.

**Step 2:** Convert to minutes: $2,500 / 60 \approx  41.7$ minutes. Comfortably inside an overnight window — batch is the right architecture here, since no individual customer needs their score sooner than "some time before business hours."

**Step 3: Contrast with an online latency budget.** A fraud-detection API has a service-level objective of $p99 latency < 100ms$ (99% of requests must complete in under 100 milliseconds — [Evaluating Models](../02-ml-foundations/04-evaluating-models.md)'s percentile ideas applied to latency instead of error). If the same model takes `40ms` to run a forward pass, that leaves `60ms` for network transit, feature lookup, and serialization — a budget that a batch job's 41.7-minute total runtime gives no information about at all, because batch and online latency are measuring different things: one end-to-end job duration, the other a single request's round trip.

### Model Serialization

**Serialization** writes a trained model's learned parameters (and, for some formats, its architecture) to a file that can be reloaded into a running process without repeating training. For $scikit-learn$ models, the standard tool is `joblib`, which pickles the object efficiently, including any NumPy arrays it holds internally (`joblib.dump`/`joblib.load`, verified in From-Scratch and Library Implementation below). For PyTorch, the standard is saving a $state_{dict}$ — a dictionary mapping each layer's name to its weight tensors — via `torch.save`, rather than pickling the whole model object, because a $state_{dict}$ does not depend on the exact class definition being importable from the exact same file path at load time.

**What must travel with the model.** A model alone is not enough to reproduce predictions: whatever fitted preprocessing (the `StandardScaler`, the `TargetEncoder`, the exact feature order) transformed the training data must be saved and reapplied identically at serving time, or the model receives inputs on a different scale than it learned from — the training/serving-skew failure mode from the previous chapter, now happening at the serialization boundary instead of the pipeline-code boundary. The `Pipeline` objects from [Data Pipelines and Feature Engineering](01-data-pipelines-and-feature-engineering.md) exist partly for this reason: serializing one `Pipeline` object serializes the preprocessing and the model together, so there is no way to load one without the other.

**Worked example: verifying a round-trip is exact.** Fit a small logistic regression on the standardized $experience$/`salary` features and the `promoted` label from earlier chapters, save it, reload it in a fresh variable, and confirm the reloaded model's predictions match the original's exactly rather than approximately — this is the correctness bar for serialization, checked directly in From-Scratch and Library Implementation (`np.array_equal(model.predict(X_test), loaded.predict(X_test))` returns `True`).

### Monitoring for Drift: A Worked Numeric Comparison

A model's input features and the relationship between features and label can both change after deployment, and the two failure modes have standard names.

- **Data drift (covariate shift):** the distribution of an input feature changes, even though the relationship between features and label has not — e.g., average order size grows over time as the customer base matures, but a given order size still predicts the same probability of return.
- **Concept drift:** the relationship between features and label itself changes — e.g., a spam filter's word features stay similarly distributed, but spammers change their tactics, so the same word pattern that used to mean "spam" now means "legitimate marketing email."

Both are detected the same practical way: compare a feature's (or the model's error rate's) distribution at training time against its distribution in current production traffic.

**Worked example: comparing training-time and production-time distributions of one feature.** Take a feature — say, "average order value in dollars" — with these two small samples (small enough to compute by hand; the from-scratch code below extends this to larger, more realistic sample sizes):

`train = [10, 12, 14, 16, 18]`, $prod = [14, 16, 18, 20, 22]$.

**Step 1: Compute both means.** Train: $(10+12+14+16+18)/5 = 70/5 = 14$. Prod: $(14+16+18+20+22)/5 = 90/5 = 18$.

**Step 2: Compute both population standard deviations.** Train deviations from 14: $-4,-2,0,2,4$; squares `16,4,0,4,16`, sum `40`, variance $40/5=8$, $\sigma  = \\sqrt {8}  \approx  2.8284$. Prod deviations from 18: $-4,-2,0,2,4$ — identical spread, just recentered; same sum of squares `40`, same variance `8`, same $\sigma  \approx  2.8284$. The two samples have **identical shape and spread**, shifted by a constant.

**Step 3: The standardized mean shift.** Compute how many training standard deviations apart the two means are: $(18 - 14) / 2.8284 \approx  1.414$. A shift of roughly 1.4 standard deviations in the mean, with unchanged spread, is a moderate-to-notable drift signal — production orders are meaningfully larger on average than anything the model was trained on, even though the *shape* of the distribution (how spread out values are around their own mean) has not changed at all. This is exactly analogous to comparing z-scores across datasets, from [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md): the same arithmetic, applied to compare two distributions instead of standardizing one.

**Step 4: A distribution-shape-sensitive check: the Kolmogorov-Smirnov (KS) statistic.** The mean/variance comparison above can miss drift where the mean does not move but the *shape* changes (e.g., a distribution that becomes bimodal while keeping the same mean). The KS statistic instead compares the two **empirical cumulative distribution functions (ECDFs)** directly: $F(\mathbf{x})$ is the fraction of a sample that is $\leq  \mathbf{x}$. The KS statistic is the largest vertical gap between the two ECDFs, $\mathbf{D} = max_x |F_{train}(\mathbf{x}) - F_{prod}(\mathbf{x})|$.

**Step 5: Compute the ECDFs by hand at every distinct value in the combined data**, `{10, 12, 14, 16, 18, 20, 22}`:

| x | F_train(x) | F_prod(x) | \|F_train(x) − F_prod(x)\| |
|---|---|---|---|
| 10 | 1/5 = 0.2 | 0/5 = 0.0 | 0.2 |
| 12 | 2/5 = 0.4 | 0/5 = 0.0 | 0.4 |
| 14 | 3/5 = 0.6 | 1/5 = 0.2 | 0.4 |
| 16 | 4/5 = 0.8 | 2/5 = 0.4 | 0.4 |
| 18 | 5/5 = 1.0 | 3/5 = 0.6 | 0.4 |
| 20 | 5/5 = 1.0 | 4/5 = 0.8 | 0.2 |
| 22 | 5/5 = 1.0 | 5/5 = 1.0 | 0.0 |

**Step 6: Read off the maximum.** The largest gap is `0.4`, achieved at $\mathbf{x} = 12, 14, 16,$ and `18` simultaneously — so $D = 0.4$. ($F_{train}(12) = 2/5$ because two training values, `10` and `12`, are $\leq  12$; $F_{prod}(12) = 0/5$ because no production value is that small yet — verified directly by $scipy.stats.ks_{2samp}$, which returns the identical statistic `0.4` in Library Implementation.)

**Step 7: Interpret $D$.** $D$ ranges from `0` (identical ECDFs, no detectable drift) to `1` (completely non-overlapping distributions). At $D=0.4$ with only 5 points per sample, this particular difference is not yet statistically significant (the associated p-value, computed in Library Implementation, is well above the conventional `0.05` threshold) — a reminder that a moderate $D$ on a small sample is exactly as consistent with "no real drift, just sampling noise from a small window" as it is with "real drift," and the fix is either to accumulate a larger production sample before alerting, or to require the drift check to fire consistently over several consecutive windows rather than once.

## Where This Is Used in Machine Learning

**Batch inference underlies most large-scale recommendation and risk-scoring systems' bulk computation** — nightly batch jobs pre-compute a score or a candidate list for every user, which a fast online layer then filters and ranks in real time; this hybrid (batch for the expensive bulk computation, online for the fast final step) is the standard architecture in industrial recommender systems and is assumed background for Part 8's system-design chapters.

**Online inference is required wherever a decision blocks a user-facing action** — fraud detection at checkout, ad auction bidding, content moderation on upload — and its latency budget (this chapter's $p99 < 100ms$ example) is a standard interview and design-review artifact, directly informing model-size and hardware choices the way [Inference Optimization](../06-large-language-models/09-inference-optimization.md) discusses for LLMs specifically.

**Drift monitoring is the production analogue of the train/validation/test discipline from [Data, Features, and Preprocessing](../02-ml-foundations/02-data-features-and-preprocessing.md)** — just as a held-out test set exists to catch overfitting before it reaches a decision, drift monitoring exists to catch a live model quietly degrading after a decision (to ship it) has already been made; it is the single most common trigger for a scheduled retraining pipeline.

**Shadow deployments and canary releases are the standard risk-mitigation pattern anywhere a new model version could plausibly be worse than the one it replaces** — used identically whether the "model" is a classical `sklearn` pipeline, a deep ranking model, or a new LLM checkpoint, making this vocabulary a prerequisite for Part 8's ML-systems-design interviews.

## Diagrams

**Batch vs. online inference architectures.**

```mermaid
flowchart TD
    subgraph BATCH["BATCH INFERENCE"]
        direction TB
        BT["Scheduled trigger<br/>(cron, Airflow DAG)"]
        BD[("Input table<br/>e.g. all customers")]
        BJ["Batch job loads model,<br/>scores every row"]
        BO[("Output table<br/>predictions written back")]
        BT --> BJ
        BD --> BJ --> BO
    end

    subgraph ONLINE["ONLINE (REAL-TIME) INFERENCE"]
        direction TB
        OC["Client request<br/>(one event)"]
        OS["Always-on serving process<br/>model loaded in memory"]
        OR["Response<br/>milliseconds later"]
        OC --> OS --> OR
    end

    style BJ fill:#d5e8d4
    style OS fill:#dae8fc
```

**Model-serving request flow: client to model and back.**

```mermaid
flowchart LR
    CLIENT["Client<br/>(app, service)"] -->|"HTTP request<br/>JSON payload"| API["API layer<br/>(FastAPI/Flask)"]
    API --> VALIDATE["Validate & parse<br/>request schema"]
    VALIDATE --> PREP["Apply the SAME<br/>fitted preprocessing<br/>(loaded alongside model)"]
    PREP --> MODEL["Loaded model<br/>.predict() / .predict_proba()"]
    MODEL --> FORMAT["Format response<br/>JSON"]
    FORMAT -->|"HTTP response"| CLIENT

    style API fill:#dae8fc
    style MODEL fill:#d5e8d4
```

**Canary release: gradually shifting traffic to a new model version.**

```mermaid
flowchart TD
    TRAFFIC["100% of live traffic"]
    TRAFFIC --> SPLIT{"Traffic splitter"}
    SPLIT -->|"95%"| OLD["Model v1 (current)<br/>proven, stable"]
    SPLIT -->|"5%"| NEW["Model v2 (canary)<br/>new candidate"]
    NEW --> MONITOR["Monitor v2's metrics closely:<br/>error rate, latency, business KPI"]
    MONITOR -->|"v2 looks healthy"| RAMP["Increase v2's share:<br/>5% -> 25% -> 50% -> 100%"]
    MONITOR -->|"v2 looks worse"| ROLLBACK["Roll back to 0%<br/>before most users are affected"]
    RAMP --> SPLIT

    style OLD fill:#d5e8d4
    style NEW fill:#fff2cc
    style ROLLBACK fill:#f8cecc
```

## From-Scratch Implementation

A drift-detection check comparing two samples' means, variances, and a from-scratch KS-statistic computation — verified against the hand-worked numbers above.

```python
import numpy as np

train = np.array([10, 12, 14, 16, 18], dtype=float)
prod = np.array([14, 16, 18, 20, 22], dtype=float)


def compare_distributions(train, prod):
    mu_t, sigma_t = train.mean(), train.std()
    mu_p, sigma_p = prod.mean(), prod.std()
    mean_shift_in_train_sds = (mu_p - mu_t) / sigma_t
    variance_ratio = (sigma_p ** 2) / (sigma_t ** 2)
    return {
        "train_mean": mu_t, "train_std": sigma_t,
        "prod_mean": mu_p, "prod_std": sigma_p,
        "mean_shift_in_train_sds": mean_shift_in_train_sds,
        "variance_ratio": variance_ratio,
    }


def ecdf(sample, x):
    """Fraction of `sample` that is <= x."""
    return np.sum(sample <= x) / len(sample)


def ks_statistic(train, prod):
    """Largest gap between the two samples' empirical CDFs,
    checked only at the values where a jump can occur."""
    grid = np.union1d(train, prod)
    gaps = [abs(ecdf(train, x) - ecdf(prod, x)) for x in grid]
    max_gap = max(gaps)
    argmax_x = grid[int(np.argmax(gaps))]
    return max_gap, argmax_x, list(zip(grid.tolist(), gaps))


def drift_alert(train, prod, sd_threshold=1.0, ks_threshold=0.3):
    """A simple, illustrative combination rule: flag drift if EITHER
    the mean has moved more than `sd_threshold` training-SDs, OR the
    KS statistic exceeds `ks_threshold`. Real systems also gate on a
    minimum sample size and a p-value / multiple-window rule (see The
    Math, Step 7) before actually alerting."""
    stats = compare_distributions(train, prod)
    ks, ks_at, _ = ks_statistic(train, prod)
    mean_flag = abs(stats["mean_shift_in_train_sds"]) > sd_threshold
    ks_flag = ks > ks_threshold
    return {
        **stats, "ks_statistic": ks, "ks_at": ks_at,
        "mean_shift_flag": mean_flag, "ks_flag": ks_flag,
        "drift_flagged": mean_flag or ks_flag,
    }


result = drift_alert(train, prod)
for k, v in result.items():
    print(f"{k}: {v}")

_, _, gap_table = ks_statistic(train, prod)
print("\nECDF gap at every distinct value:")
for x, gap in gap_table:
    print(f"  x={x}: |F_train - F_prod| = {gap:.4f}")
```

Output:


$$
train_{mean}: 14.0
train_{std}: 2.8284271247461903
prod_{mean}: 18.0
prod_{std}: 2.8284271247461903
mean_shift_in_train_sds: 1.414213562373095
variance_{ratio}: 1.0
ks_{statistic}: 0.4
ks_{at}: 12.0
mean_shift_flag: True
ks_{flag}: True
drift_{flagged}: True

ECDF gap at every distinct value:
  \mathbf{x}=10.0: |F_{train} - F_{prod}| = 0.2000
  \mathbf{x}=12.0: |F_{train} - F_{prod}| = 0.4000
  \mathbf{x}=14.0: |F_{train} - F_{prod}| = 0.4000
  \mathbf{x}=16.0: |F_{train} - F_{prod}| = 0.4000
  \mathbf{x}=18.0: |F_{train} - F_{prod}| = 0.4000
  \mathbf{x}=20.0: |F_{train} - F_{prod}| = 0.2000
  \mathbf{x}=22.0: |F_{train} - F_{prod}| = 0.0000
$$


Every number matches The Math: means `14.0` and `18.0`, both standard deviations `2.8284` (variance ratio exactly `1.0`, confirming identical spread), mean shift `1.4142` training-SDs, and KS statistic `0.4`, first achieved at $\mathbf{x}=12$ — the code reports the smallest such $\mathbf{x}$ because `np.argmax` returns the first maximum it encounters, matching the hand-computed table exactly.

## Library Implementation

Serializing a trained $scikit-learn$ model with `joblib`, serving it behind a minimal `FastAPI` endpoint (exercised directly with `TestClient`, no separate running server needed), and confirming the from-scratch KS statistic against $scipy.stats.ks_{2samp}$.

```python
import warnings
warnings.filterwarnings("ignore")

import os
import tempfile
import numpy as np
import joblib
from scipy import stats
from sklearn.linear_model import LogisticRegression
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

# --- 1. Verify the from-scratch KS statistic against scipy ----------------
train = np.array([10, 12, 14, 16, 18], dtype=float)
prod = np.array([14, 16, 18, 20, 22], dtype=float)
ks_stat, p_value = stats.ks_2samp(train, prod)
print("scipy KS statistic:", ks_stat, " p-value:", p_value)

# --- 2. Train, serialize, and reload a model -------------------------------
# Standardized experience/salary features and promoted label, from
# Data, Features, and Preprocessing.
X_train = np.array([
    [-2.0, -1.4], [0.0, -1.0], [0.0, -1.0],
    [0.0, -0.2], [1.0, 0.2], [1.0, 1.0],
])
y_train = np.array([0, 0, 1, 0, 1, 1])

model = LogisticRegression().fit(X_train, y_train)
print("\ncoef:", model.coef_, "intercept:", model.intercept_)
print("train probabilities:", model.predict_proba(X_train)[:, 1].round(4))

tmpdir = tempfile.mkdtemp()
model_path = os.path.join(tmpdir, "model.joblib")
joblib.dump(model, model_path)
print("serialized size (bytes):", os.path.getsize(model_path))

loaded_model = joblib.load(model_path)
X_test = np.array([[3.0, 1.7], [-2.0, -1.4]])
print("original vs loaded predictions match:",
      np.array_equal(model.predict(X_test), loaded_model.predict(X_test)))

# --- 3. Wrap the loaded model behind a minimal FastAPI endpoint -----------
app = FastAPI()
_model = joblib.load(model_path)          # loaded once, at process startup


class PredictRequest(BaseModel):
    experience_z: float
    salary_z: float


class PredictResponse(BaseModel):
    promoted_probability: float
    promoted_prediction: int


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    x = np.array([[req.experience_z, req.salary_z]])
    proba = float(_model.predict_proba(x)[0, 1])
    pred = int(_model.predict(x)[0])
    return PredictResponse(promoted_probability=round(proba, 4), promoted_prediction=pred)


# Exercise the endpoint directly -- no separate server process needed.
client = TestClient(app)
resp_high = client.post("/predict", json={"experience_z": 3.0, "salary_z": 1.7})
resp_low = client.post("/predict", json={"experience_z": -2.0, "salary_z": -1.4})
print("\nhigh-experience request:", resp_high.status_code, resp_high.json())
print("low-experience request: ", resp_low.status_code, resp_low.json())
```

Output:


$$
scipy KS statistic: 0.4  p-value: 0.873015873015873

coef: [[0.74639393 0.4097375 ]] intercept: [0.12556706]
train probabilities: [0.1256 0.4294 0.4294 0.5109 0.7219 0.7827]
serialized size (bytes): 863
original vs loaded predictions match: True

high-experience request: 200 {'promoted_{probability}': 0.9553, 'promoted_{prediction}': 1}
low-experience request:  200 {'promoted_{probability}': 0.1256, 'promoted_{prediction}': 0}
$$


$scipy.stats.ks_{2samp}$ reproduces the hand-computed $D = 0.4$ exactly, and its p-value (`0.873`) confirms Step 7's point: with only 5 points per sample this gap is not statistically significant. The serialized-then-reloaded model's predictions match the original exactly (`True`), and the low-experience request's `0.1256` matches the raw model's `train probabilities[0]` from the same input — the FastAPI layer changed nothing about the number, only how it is transported.

## Exercises

1. **Batch or online?** For each scenario, say whether batch or online inference is the right architecture, and justify it in one sentence: (a) recommending the next video to autoplay after the current one ends; (b) flagging potentially fraudulent wire transfers before they are approved; (c) scoring every existing customer's churn risk once a week for a retention email campaign; (d) generating personalized weekly digest emails.

   **Answer.**
   (a) **Online** — the prediction is needed the instant the current video ends, a moment that cannot be scheduled in advance.
   (b) **Online** — the decision must be made before the transfer completes, with a tight latency budget, exactly this chapter's fraud-detection example.
   (c) **Batch** — a week-old score is perfectly adequate for a weekly campaign, and scoring the full customer base at once is far more efficient than one request per customer.
   (d) **Batch** — the email only needs to go out once a week, so precomputing it overnight before send time is simpler and cheaper than any real-time system.

2. **Latency budget arithmetic.** A recommendation service has an end-to-end `p99` latency budget of `150ms`. Network round-trip and feature lookup together take `90ms` (measured, not a guess). The model's forward pass takes `35ms`. (a) How much margin is left for everything else (serialization, logging, queuing)? (b) A proposed model upgrade improves offline accuracy but increases forward-pass time to `70ms` — does it fit the budget, and what would you check before approving it anyway?

   **Answer.**
   **(a)** $150 - 90 - 35 = 25ms$ of margin for serialization, logging, and queuing overhead.
   **(b)** $90 + 70 = 160ms$, already `10ms` over the `150ms` budget before accounting for any serialization/logging overhead at all — it does not fit. Before approving it anyway: check whether the `p99` budget has any slack in practice (real `p99` network+lookup time might run under the measured `90ms` on average, though `p99` budgets exist precisely to cover the worse cases, so this is risky reasoning); check whether the model can be optimized (quantization, distillation, a smaller architecture — [Inference Optimization](../06-large-language-models/09-inference-optimization.md)) to recover the needed `35ms`; or check whether the accuracy gain is large enough to justify renegotiating the latency SLO itself with the product team, which is a business decision, not a purely technical one.

3. **Drift or no drift?** A feature's training-time statistics are $mean=100, std=15$. Three months into production, a monitoring job reports a new sample with $mean=103, std=16$. (a) Compute the mean shift in units of the training standard deviation. (b) Would you flag this for investigation using a threshold of 1.0 training-SDs? (c) The same feature is checked again three months later with $mean=145, std=15$. Recompute and compare.

   **Answer.**
   **(a)** $(103 - 100)/15 = 3/15 = 0.2$ training-SDs.
   **(b)** No — `0.2` is well under a `1.0`-SD threshold, and the standard deviation itself is nearly unchanged (`16` vs. `15`), so this reads as normal sampling variation rather than drift.
   **(c)** $(145 - 100)/15 = 45/15 = 3.0$ training-SDs, with the standard deviation unchanged at `15`. A 3-SD mean shift with unchanged spread is a strong, unambiguous drift signal — the same pattern as this chapter's worked KS example (a pure location shift), and well past any reasonable alerting threshold; this should trigger an investigation into whether the underlying customer population or process generating this feature has genuinely changed, and likely a decision about whether the model needs retraining on more recent data.

4. **KS statistic by hand.** Given `train = [5, 10, 15]` and $prod = [5, 10, 15]$ (identical samples), compute the KS statistic and explain why the result makes sense as a sanity check for the from-scratch implementation.

   **Answer.** At every value `x ∈ {5, 10, 15}`, $F_{train}(\mathbf{x})$ and $F_{prod}(\mathbf{x})$ are identical by construction ($\mathbf{F}(5)=1/3$ in both, $\mathbf{F}(10)=2/3$ in both, $\mathbf{F}(15)=1$ in both), so every gap is `0` and $\mathbf{D} = max(0,0,0) = 0$. This is the correct sanity check because the KS statistic's minimum value, `0`, should occur exactly when the two empirical distributions are indistinguishable — if the from-scratch $ks_{statistic}$ function returned anything nonzero for two identical input arrays, that would indicate a bug (e.g., an off-by-one in the ECDF's $\leq $ vs. $<$ comparison) rather than real drift.

5. **Coding exercise.** Extend this chapter's $drift_{alert}$ function to accept a list of features (a dict mapping feature name to $(train_{array}, prod_{array})$) and return a summary report listing, for each feature, whether drift was flagged and by which rule (mean-shift, KS, or both). Run it on two features: $"order_{value}"$ using this chapter's `train`/`prod` arrays, and $"session_{length}"$ using $train=[30, 32, 35, 31, 33]$, $prod=[31, 33, 34, 32, 30]$ (deliberately unshifted). Report which feature(s) get flagged.

   **Answer.**

   ```python
   import numpy as np

   def compare_distributions(train, prod):
       mu_t, sigma_t = train.mean(), train.std()
       mu_p, sigma_p = prod.mean(), prod.std()
       return {
           "mean_shift_in_train_sds": (mu_p - mu_t) / sigma_t,
           "variance_ratio": (sigma_p ** 2) / (sigma_t ** 2),
       }

   def ecdf(sample, x):
       return np.sum(sample <= x) / len(sample)

   def ks_statistic(train, prod):
       grid = np.union1d(train, prod)
       gaps = [abs(ecdf(train, x) - ecdf(prod, x)) for x in grid]
       return max(gaps)

   def drift_alert(train, prod, sd_threshold=1.0, ks_threshold=0.3):
       stats = compare_distributions(train, prod)
       ks = ks_statistic(train, prod)
       mean_flag = abs(stats["mean_shift_in_train_sds"]) > sd_threshold
       ks_flag = ks > ks_threshold
       return {**stats, "ks_statistic": ks, "mean_shift_flag": mean_flag,
               "ks_flag": ks_flag, "drift_flagged": mean_flag or ks_flag}

   def drift_report(feature_samples):
       report = {}
       for name, (train, prod) in feature_samples.items():
           result = drift_alert(np.asarray(train, dtype=float), np.asarray(prod, dtype=float))
           rules = [r for r, flagged in
                    [("mean-shift", result["mean_shift_flag"]), ("KS", result["ks_flag"])]
                    if flagged]
           report[name] = {"flagged": result["drift_flagged"], "rules": rules,
                            "mean_shift_in_train_sds": round(result["mean_shift_in_train_sds"], 4),
                            "ks_statistic": round(result["ks_statistic"], 4)}
       return report

   features = {
       "order_value": ([10, 12, 14, 16, 18], [14, 16, 18, 20, 22]),
       "session_length": ([30, 32, 35, 31, 33], [31, 33, 34, 32, 30]),
   }
   report = drift_report(features)
   for name, info in report.items():
       print(name, "->", info)
   ```

   Output:

   
$$
order_{value} -> {'flagged': True, 'rules': ['mean-shift', 'KS'], 'mean_shift_in_train_sds': 1.4142, 'ks_{statistic}': 0.4}
   session_{length} -> {'flagged': False, 'rules': [], 'mean_shift_in_train_sds': -0.1162, 'ks_{statistic}': 0.2}
$$


   **Result.** $order_{value}$ is flagged by both rules, reproducing this chapter's worked drift example. $session_{length}$ — constructed so `prod` is just a reordering of values very close to `train`'s own distribution — has a tiny mean shift ($-0.1162$ training-SDs) and a small KS statistic (`0.2`, below the `0.3` threshold), so it is correctly left unflagged: a drift-detection system that fires on every dataset regardless of actual change is as useless as one that never fires, and this pair of features is a minimal test that the implementation distinguishes the two cases.

## Key Takeaways

- **Batch inference** scores a large population on a schedule and optimizes for throughput; **online inference** answers one request at a time and optimizes for latency. The right choice follows directly from whether any individual prediction is needed sooner than the next scheduled batch run.
- **Model serialization** (`joblib.dump`/`joblib.load` for scikit-learn, $state_{dict}$ + `torch.save` for PyTorch) must round-trip predictions *exactly* — verified directly in this chapter by confirming $model.predict(\mathbf{X}) == loaded_{\text{model}}.predict(\mathbf{X})$ — and must carry the fitted preprocessing pipeline alongside the model, not just the model itself.
- **Data drift** is a change in a feature's distribution; **concept drift** is a change in the relationship between features and label. Both are detected by comparing training-time and production-time statistics of the same feature.
- **Mean/variance comparison** catches location and spread shifts cheaply; the worked example found a `1.4142`-training-SD mean shift with unchanged variance (ratio exactly `1.0`).
- **The KS statistic** $\mathbf{D} = max_x |F_{train}(\mathbf{x}) - F_{prod}(\mathbf{x})|$ catches shape differences a mean/variance comparison can miss, by comparing empirical CDFs directly; the worked example found $D = 0.4$, verified against $scipy.stats.ks_{2samp}$. A moderate $D$ from a small sample can still be statistically insignificant — check the p-value or accumulate more data before alerting.
- **Shadow deployment** runs a new model on live traffic without its predictions affecting any real decision, purely to compare its behavior against the current production model risk-free. **Canary release** gradually shifts a small, increasing fraction of real traffic to a new model version while closely monitoring its metrics, so a regression affects only a small fraction of users and can be rolled back before reaching everyone.
- Deployment is not a one-time event: the model must be watched after it ships, because the data it sees in production will eventually stop resembling the data it was trained on.

## Further Reading

- **Chip Huyen, *Designing Machine Learning Systems*, Chapters 7-8 ("Model Deployment and Prediction Serving", "Data Distribution Shifts and Monitoring")** — the standard industry-practitioner reference for this chapter's entire scope, including batch/online serving patterns and drift monitoring in production detail.
- **The scikit-learn documentation on model persistence** — the authoritative reference on `joblib` versus `pickle`, and the caveats around version compatibility this chapter's "what must travel with the model" section warns about.
- **The FastAPI documentation, "Testing"** — covers `TestClient` in depth, the tool used in this chapter to exercise a real endpoint without running a separate server process.
- **Frank J. Massey Jr., "The Kolmogorov-Smirnov Test for Goodness of Fit" (JASA, 1951)** — the original paper behind the KS statistic verified numerically in this chapter.
- **Google Cloud, "MLOps: Continuous delivery and automation pipelines in machine learning"** — a widely cited practitioner overview of canary releases, shadow deployments, and CI/CD applied specifically to ML systems, extending this chapter's deployment patterns into full pipeline automation.
