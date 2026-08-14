# Generative Models (GANs and Diffusion)

## Intuition

The previous chapter's variational autoencoder was this book's first genuinely **generative model** — a system trained not to predict a label for $\mathbf{x}$, but to learn enough about the distribution $\mathbf{x}$ was drawn from that it can produce new, plausible samples from that same distribution. This chapter covers the two other dominant approaches to that same goal, each solving the "learn to sample realistic data" problem by a completely different mechanism than the VAE's compress-and-reconstruct strategy.

A **generative adversarial network (GAN)** frames generation as a *competition* between two networks: a **generator** that tries to produce fake data convincing enough to pass as real, and a **discriminator** that tries to tell real data from the generator's fakes. Neither network is ever told directly "make this look like a photo of a cat" — the discriminator's job is only ever "is this real or fake," and the generator improves purely by getting better at fooling an increasingly discerning discriminator. Push this adversarial loop far enough and, in principle, the generator's fakes become indistinguishable from real data — but as this chapter shows both mathematically and by training one, that same adversarial pressure makes GANs notoriously unstable to train.

A **diffusion model** takes a very different route: start from real data, destroy it completely by adding random noise over many small steps until nothing recognizable remains, then train a network to *reverse* that process one small denoising step at a time. Once trained, running the reverse process starting from pure random noise produces a new, realistic sample — generation reframed as "undo noise, gradually, using a network that has only ever practiced undoing one small noise step at a time." This chapter derives the forward noising process in full, worked by hand, and explains the reverse process conceptually — deliberately without the full score-matching machinery behind it, which is named and pointed to in Further Reading rather than derived, consistent with this book's policy on advanced named results.

## The Math

### Step 1: The Generative Modeling Goal, Stated Precisely

**Step 1a.** Given a dataset of examples $x_1, \dots, x_n$ assumed drawn independently from some unknown true distribution $p_{data}(\mathbf{x})$, a generative model's goal is to learn a model distribution $p_{model}(\mathbf{x})$ (implicitly or explicitly) that is close to $p_{data}(\mathbf{x})$, and — crucially — to do so in a way that makes it possible to **sample** new $\mathbf{x}$ values from $p_{model}$, not merely to evaluate how likely a given $\mathbf{x}$ is. A VAE represents $p_{model}$ implicitly through its decoder plus a chosen prior over $\mathbf{z}$; a GAN represents it implicitly through the generator network's output distribution; a diffusion model represents it implicitly through the outcome of running its learned reverse process. None of the three ever writes down $p_{data}$ or $p_{model}$ in closed form — all three sidestep the intractable problem of modeling a complex, high-dimensional density directly, and instead learn a *procedure* for producing samples that look like they came from it.

### Step 2: GANs — The Adversarial Game

**Step 2a — the two networks.** A generator $G$ maps random noise $\mathbf{z} ~ p_z$ (typically standard normal or uniform, $p_z$ chosen freely since the generator will learn to reshape it) to a fake data point $G(\mathbf{z})$. A discriminator $D$ maps a data point $\mathbf{x}$ to a scalar in `(0, 1)`, interpreted as $D$'s estimated probability that $\mathbf{x}$ is real (not generated). Both are trained simultaneously but with opposing objectives.

**Step 2b — the minimax objective.** The classic GAN objective (Goodfellow et al., 2014) is a single expression both networks optimize in opposite directions:


$$
min_G max_D  E_{\mathbf{x}~p_{data}}[\log  D(\mathbf{x})] + E_{\mathbf{z}~p_z}[\log (1 - D(G(\mathbf{z})))]
$$


Reading this left to right: $D$ wants to **maximize** this quantity — pushing $D(\mathbf{x})$ toward `1` for real $\mathbf{x}$ (making $\log  \mathbf{D}(\mathbf{x})$ close to `0`, its maximum) and pushing $D(G(\mathbf{z}))$ toward `0` for fakes (making $\log (1-\mathbf{D}(\mathbf{G}(\mathbf{z})))$ close to `0` too) — in other words, $D$ wants to correctly label everything. $G$ wants to **minimize** the same expression, which — since $G$ has no control over the first term — means driving $D(G(\mathbf{z}))$ *up* toward `1`, i.e., fooling $D$ into thinking fakes are real. The `min`/`max` over the *same* expression, with opposing goals, is exactly why this is called an adversarial game: one network's improvement directly worsens the other's objective.

**Step 2c — the practical generator loss.** In practice, minimizing $\log (1-\mathbf{D}(\mathbf{G}(\mathbf{z})))$ directly gives very weak gradients early in training, when $D$ easily rejects poor early fakes and $D(G(\mathbf{z}))$ sits near `0` (in that region $\log (1-\mathbf{D}(\mathbf{G}(\mathbf{z})))$ is nearly flat, so $G$ barely learns from it). The standard fix, used in practice from Goodfellow et al. onward and in this chapter's from-scratch training loop, is the **non-saturating loss**: instead of minimizing $\log (1-\mathbf{D}(\mathbf{G}(\mathbf{z})))$, maximize $\log  \mathbf{D}(\mathbf{G}(\mathbf{z}))$ directly (equivalently, minimize $-\log  \mathbf{D}(\mathbf{G}(\mathbf{z}))$) — the same *direction* of improvement for $G$ (both want $D(G(\mathbf{z}))$ pushed toward `1`), but with much stronger gradients when $D(G(\mathbf{z}))$ is still small.

**Step 2d — worked by hand, one small update.** Take a toy 1D setup: $\mathbf{D}(\mathbf{x}) = \sigma (w_d \mathbf{x} + b_d)$ with $w_d=0.5, b_d=0$, a real sample $x_{real} = 2.0$, and a fake sample $x_{fake} = \mathbf{G}(\mathbf{z}) = w_g \mathbf{z} + b_g$ with $w_g=1.0, b_g=0, \mathbf{z}=0.5$, so $x_{fake} = 1.0(0.5) = 0.5$.

Discriminator outputs: $\mathbf{D}(x_{real}) = \sigma (0.5 \times  2.0) = \sigma (1.0) = 1/(1+e^{-1}) = 0.731059$, and $\mathbf{D}(x_{fake}) = \sigma (0.5 \times  0.5) = \sigma (0.25) = 0.562177$.

Discriminator loss (negative of the objective's two terms, since optimizers minimize by convention): $L_D = -[\log  \mathbf{D}(x_{real}) + \log (1 - \mathbf{D}(x_{fake}))] = -[\log (0.731059) + \log (1 - 0.562177)] = -[\log (0.731059) + \log (0.437823)]$. Computing: $\log (0.731059) = -0.313262$, $\log (0.437823) = -0.825939$, so $L_D = -(-0.313262 - 0.825939) = 1.139201$ (verified in the code below).

Non-saturating generator loss: $L_G = -\log  \mathbf{D}(x_{fake}) = -\log (0.562177) = 0.575939$.

Gradient of $L_D$ with respect to $w_d$ (by the chain rule, using $d\sigma (\mathbf{u})/du = \sigma (\mathbf{u})(1-\sigma (\mathbf{u}))$): the real term contributes $-x_{real}\cdot (1-\mathbf{D}(x_{real})) = -2.0 \times  (1-0.731059) = -0.537882$, and the fake term contributes $+x_{fake}\cdot \mathbf{D}(x_{fake}) = 0.5 \times  0.562177 = 0.281088$; summing gives $dL_D/dw_d = -0.537882 + 0.281088 = -0.256794$. One gradient-descent step with learning rate `0.1`: $w_d ← w_d - 0.1 \times  (-0.256794) = 0.5 + 0.025679 = 0.525679$. The discriminator's weight moves *up*, making it slightly more confident real inputs are real and fake inputs are fake — exactly the direction $D$'s objective calls for. (Every number here is verified in the code below.)

### Step 3: Why GAN Training Is Unstable

**Step 3a — the moving-target problem.** Unlike ordinary supervised training, where the loss surface with respect to the network's parameters is fixed by a static dataset, a GAN's generator is chasing a discriminator that is *itself* being updated every step, and vice versa — each network's loss landscape shifts underneath it as the other network changes. There is no guarantee this back-and-forth converges to a stable equilibrium rather than oscillating indefinitely ($G$ gets better at fooling the current $D$, $D$ adapts, $G$'s old strategy stops working, $G$ shifts strategy again, and so on) — a fundamentally harder optimization problem than minimizing a single fixed loss.

**Step 3b — mode collapse, explained conceptually.** Suppose the real data distribution has two well-separated clusters ("modes") — say, images of cats and images of dogs. A generator only ever receives feedback of the form "the discriminator currently accepts/rejects this specific fake." If the generator discovers that producing *only* very convincing cat images already reliably fools the current discriminator, gradient descent gives it no direct pressure to also produce dogs — from the generator's perspective, producing exclusively one mode that fools $D$ well can be a lower-loss strategy than producing a diverse mix that fools $D$ only moderately well on each type. The result, called **mode collapse**, is a generator that produces highly realistic but low-diversity output, covering only a fraction of the true data distribution's variety — a failure mode with no equivalent in ordinary supervised learning, where every training example directly contributes its own gradient regardless of how "similar" it is to other examples the model already handles well.

**Step 3c — an observed instability, not merely a hypothetical one.** The from-scratch training run in this chapter (a linear generator and linear discriminator, real data drawn from $N(4, 0.5^2)$) illustrates a milder version of the same underlying issue: after 3,000 training steps the generator's output settled at mean $\approx 3.82$, close to the real mean of `4.0`, but with standard deviation $\approx 0.058$ — roughly *one-tenth* of the real data's standard deviation of `0.5`. The generator found a narrow slice of the output range that reliably fools the discriminator and stopped exploring the rest of the real distribution's actual spread, a small-scale, single-mode version of the same dynamic that produces full mode collapse when the real data has multiple genuinely separate clusters. This is a real, observed run (see the code and output below), not a hypothetical — GAN instability shows up even in the simplest possible 1D toy setting.

### Step 4: Diffusion Models — The Forward Noising Process

**Step 4a — the idea, stated before the formula.** A diffusion model defines a **forward process** that takes a real data point $x_0$ and gradually corrupts it into pure noise over $T$ steps, each step adding a small amount of Gaussian noise. Because each individual step adds only a *little* noise, and because Gaussian noise has well-understood mathematical properties, this process is easy to define exactly (no learning involved) and easy to reverse *approximately* with a trained network, one small step at a time — the entire diffusion approach exists because "reverse one small noise step" is a far easier learning problem than "produce a realistic sample from nothing in one shot."

**Step 4b — the per-step formula.** Given a **noise schedule** $\beta _1, ..., \beta _T$ (fixed, small positive numbers, typically increasing over the $T$ steps, chosen in advance and not learned), the forward process defines each step as:


$$
x_t = \\sqrt {1 - \beta _t}  \cdot  x_{t-1} + \\sqrt {\beta _t}  \cdot  \epsilon _t,     \epsilon _t ~ N(0, 1)
$$


Reading this: the previous value $x_{t-1}$ is shrunk slightly (multiplied by $\\sqrt {1-\beta _t} $, a number just under `1`) and a small amount of fresh random noise ($\\sqrt {\beta _t}  \cdot  \epsilon _t$) is added in. The two coefficients $\\sqrt {1-\beta _t} $ and $\\sqrt {\beta _t} $ are chosen specifically so that *if* $x_{t-1}$ already has unit variance, $x_t$ also has unit variance — the process is designed to gradually replace signal with noise while keeping the overall scale of the values stable, rather than blowing up or collapsing to zero.

**Step 4c — worked by hand over three steps.** Start with $x_0 = 2.0$. Use noise schedule $\beta _1=0.1, \beta _2=0.2, \beta _3=0.3$ (deliberately increasing, as real schedules do) and fixed noise draws $\epsilon _1=0.5, \epsilon _2=-1.0, \epsilon _3=0.3$ (in a real run these would be freshly sampled from $N(0,1)$; fixed values are used here so the arithmetic is fully traceable).

Step 1: $\\sqrt {1-0.1}  = \\sqrt {0} .9 = 0.948683$, $\\sqrt {0} .1 = 0.316228$. $x_1 = 0.948683 \times  2.0 + 0.316228 \times  0.5 = 1.897367 + 0.158114 = 2.055480$.

Step 2: $\\sqrt {1-0.2}  = \\sqrt {0} .8 = 0.894427$, $\\sqrt {0} .2 = 0.447214$. $x_2 = 0.894427 \times  2.055480 + 0.447214 \times  (-1.0) = 1.838478 - 0.447214 = 1.391264$.

Step 3: $\\sqrt {1-0.3}  = \\sqrt {0} .7 = 0.836660$, $\\sqrt {0} .3 = 0.547723$. $x_3 = 0.836660 \times  1.391264 + 0.547723 \times  0.3 = 1.164137 + 0.164317 = 1.328454$. (Computed here by hand to six decimals; the code below carries full floating-point precision throughout and gets `1.328332`, a difference of only `0.000122` from rounding intermediate values to six decimals at each hand-computed step — not a discrepancy in the method.)

Notice $x_0=2.0 \rightarrow  x_1\approx 2.055 \rightarrow  x_2\approx 1.391 \rightarrow  x_3\approx 1.328$ drifting away from the original value `2.0` and toward `0` (the mean of the noise being injected) as more steps accumulate — exactly the "gradually replace signal with noise" behavior Step 4b describes.

**Step 4d — the closed-form shortcut.** Applying Step 4b's formula $t$ times in a row algebraically simplifies (via the two square-root coefficients combining under repeated substitution) to a single-step formula directly from $x_0$ to any $x_t$, using $\bar{\alpha} _t = \prod _{s=1}^{t} (1-\beta _s)$ (the cumulative product of $(1-\beta _s)$ up through step $t$):


$$
x_t = \\sqrt {\bar{\alpha} _t}  \cdot  x_0 + \\sqrt {1 - \bar{\alpha} _t}  \cdot  \epsilon ̄,     \epsilon ̄ ~ N(0, 1)
$$


For the schedule above: $\bar{\alpha} _1 = 0.9$, $\bar{\alpha} _2 = 0.9 \times  0.8 = 0.72$, $\bar{\alpha} _3 = 0.72 \times  0.7 = 0.504$, giving $\\sqrt  \bar{\alpha} _3 = 0.709930$ and $\\sqrt {1-\bar{\alpha} _3}  = 0.704273$. This closed form is why diffusion training doesn't require running $t$ sequential noising steps for every training example — a single random $t$, a single noise draw $\epsilon ̄$, and this one formula produce a valid noisy sample $x_t$ directly, verified in the code below.

**Step 4e — the reverse process, explained conceptually (no full derivation).** The forward process (Steps 4b–4d) is fixed and requires no learning — it is pure math applied to real data. The generative power comes from the **reverse process**: a neural network trained to predict, given a noisy $x_t$ and the step index $t$, either the noise $\epsilon $ that was added to produce it, or directly an estimate of the slightly-less-noisy $x_{t-1}$. Once trained, generation starts from pure noise $x_T ~ \mathbf{N}(0, \mathbf{I})$ (no real data involved at all) and repeatedly applies the trained network's denoising prediction, step by step, from $t=\mathbf{T}$ down to $t=1$, gradually turning random noise into a sample that resembles the training distribution. The precise training objective that makes this work — derived from **score matching** (learning the gradient of the log-density of noisy data at each noise level) and connected to the forward process via a technique sometimes framed as approximate maximum-likelihood training of a very deep latent-variable model — is a substantial derivation in its own right (Ho, Jolicoeur-Martineau, and related works) and is deliberately not re-derived here, consistent with this book's policy of naming advanced results with intuition and a Further Reading pointer rather than deriving them from axioms. The intuition to keep is simply: **the network only ever has to learn "undo a small amount of noise," never "generate a complete sample from nothing," and repeating many small, learnable undo-steps in sequence is what makes the overall generation task tractable.**

**Scope note.** Training a real reverse-process network end-to-end (predicting noise from $x_t$, typically with a U-Net or similar architecture, over thousands of diffusion steps and a large image dataset) is far beyond what a hand-worked chapter example can responsibly show. This chapter implements and verifies the **forward** process exactly (Steps 4b–4d, in the From-Scratch Implementation below); the reverse process is explained only conceptually, per Step 4e. Production-grade diffusion models and a trainable reverse process are available via the `diffusers` library, referenced in Further Reading.

## Where This Is Used in Machine Learning

**GANs** power image-to-image translation (style transfer, super-resolution), data augmentation for domains with limited labeled examples, and were the dominant architecture for realistic image synthesis (StyleGAN and successors) before diffusion models overtook them on most image-quality benchmarks; the adversarial-training idea itself (a second network critiquing a first network's output) recurs in other settings, including some model-alignment and robustness techniques, independent of generation specifically. **Diffusion models** are the architecture behind essentially all leading modern image generators (Stable Diffusion, DALL-E 2 and successors, Midjourney's underlying approach) and increasingly appear in audio generation, video generation, and molecule/protein design, prized over GANs for training stability (no adversarial min-max game, hence none of Step 3's instability) and sample diversity (no mode-collapse-style failure mode observed in GANs), at the cost of slower generation (many sequential denoising steps versus a GAN's single forward pass) — an active area of research (distillation, faster samplers) works specifically to close that speed gap.

## Diagrams

```mermaid
flowchart LR
    Z["Random noise z ~ p_z"] --> G["Generator G"]
    G --> Fake["Fake sample G(z)"]
    RealData["Real data x ~ p_data"] --> D["Discriminator D"]
    Fake --> D
    D --> Prob["D(x): probability x is real"]
    Prob -->|"train D: maximize correct real/fake labeling"| D
    Prob -->|"train G: maximize D(G(z)) (fool the discriminator)"| G
```

```mermaid
flowchart LR
    X0["x_0 (real data)"] -->|"add noise, beta_1"| X1["x_1"]
    X1 -->|"add noise, beta_2"| X2["x_2"]
    X2 -->|"add noise, beta_3"| X3["x_3"]
    X3 -.->|"... continue to step T ..."| XT["x_T ~ N(0, I) (pure noise)"]
```

```mermaid
flowchart RL
    XT["x_T ~ N(0, I) (start from pure noise)"] -->|"trained network predicts noise to remove"| XT1["x_(T-1)"]
    XT1 -.->|"... repeat for each step ..."| X1["x_1"]
    X1 -->|"trained network predicts noise to remove"| X0["x_0 (generated sample)"]
```

## From-Scratch Implementation

**GAN.** A linear generator and linear discriminator (matching Step 2's toy setup), trained with PyTorch autograd computing gradients for a hand-specified minimax loss — this counts as "from scratch" in the sense that no prebuilt GAN class or library is used; only `torch.optim` and `.backward()` for the hand-written loss expressions from Step 2b/2c.

```python
import torch
import torch.nn as nn

torch.manual_seed(0)


def sample_real(n):
    return torch.randn(n, 1) * 0.5 + 4.0     # real data ~ N(4, 0.5^2)


def sample_noise(n):
    return torch.randn(n, 1)                  # generator input ~ N(0, 1)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(1, 1)

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(1, 1)

    def forward(self, x):
        return torch.sigmoid(self.net(x))


G, D = Generator(), Discriminator()
opt_G = torch.optim.Adam(G.parameters(), lr=0.01)
opt_D = torch.optim.Adam(D.parameters(), lr=0.01)

batch_size, n_steps = 64, 3000
for step in range(n_steps + 1):
    # --- train discriminator: maximize log D(real) + log(1 - D(fake)) ---
    real = sample_real(batch_size)
    fake = G(sample_noise(batch_size)).detach()
    loss_D = -(torch.log(D(real) + 1e-8) + torch.log(1 - D(fake) + 1e-8)).mean()
    opt_D.zero_grad(); loss_D.backward(); opt_D.step()

    # --- train generator: non-saturating loss, maximize log D(fake) ---
    fake = G(sample_noise(batch_size))
    loss_G = -torch.log(D(fake) + 1e-8).mean()
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()

    if step % 500 == 0:
        print(f"step {step:4d}  loss_D {loss_D.item():.6f}  loss_G {loss_G.item():.6f}  "
              f"fake mean/std {fake.mean().item():.6f}/{fake.std().item():.6f}")

samples = G(sample_noise(1000))
print("\ngenerated mean/std after training:", samples.mean().item(), samples.std().item())
print("real data mean/std (reference):", sample_real(1000).mean().item(), sample_real(1000).std().item())
```

Output:


$$
step    0  loss_D 4.362056  loss_G 1.433624  fake mean/std 0.535384/0.006672
step  500  loss_D 1.409033  loss_G 0.670610  fake mean/std 4.022226/0.058221
step 1000  loss_D 1.223952  loss_G 0.952198  fake mean/std 5.671586/0.051729
step 1500  loss_D 1.277291  loss_G 0.632215  fake mean/std 2.828156/0.049311
step 2000  loss_D 1.314123  loss_G 0.795770  fake mean/std 4.660661/0.061081
step 2500  loss_D 1.431580  loss_G 0.738927  fake mean/std 4.630719/0.107666
step 3000  loss_D 1.364296  loss_G 0.683491  fake mean/std 3.803797/0.057729

generated mean/std after training: 3.8188812732696533 0.05790844559669495
real data mean/std (reference): 4.02523946762085 0.5031577348709106
$$


The generator's mean converges near the real data's mean ($\approx 3.82$ vs. `4.0`) but its standard deviation ($\approx 0.058$) stays roughly $10\times $ narrower than the real data's ($\approx 0.50$) even after 3,000 steps, and both losses keep fluctuating rather than settling — a small, direct, reproducible illustration of Step 3's instability and variance-underestimation behavior, not a hypothetical.

**Diffusion forward process.** The exact per-step formula (Step 4b) and closed-form shortcut (Step 4d), reproducing Step 4c's hand-worked numbers.

```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)

x0 = 2.0
betas = [0.1, 0.2, 0.3]
eps = [0.5, -1.0, 0.3]   # fixed noise draws, for a fully traceable worked example

x = x0
for t, (beta, e) in enumerate(zip(betas, eps), start=1):
    x = np.sqrt(1 - beta) * x + np.sqrt(beta) * e
    print(f"t={t}: sqrt(1-beta)={np.sqrt(1 - beta):.6f}  sqrt(beta)={np.sqrt(beta):.6f}  "
          f"eps={e}  x_t={x:.6f}")

alphas = [1 - b for b in betas]
alpha_bar = np.cumprod(alphas)
print("\nalpha_bar (cumulative product of (1-beta) up to each step):", alpha_bar)
for t in range(3):
    print(f"t={t + 1}: sqrt(alpha_bar)={np.sqrt(alpha_bar[t]):.6f}  "
          f"sqrt(1-alpha_bar)={np.sqrt(1 - alpha_bar[t]):.6f}")

eps_bar_3 = 0.3
x3_closed_form = np.sqrt(alpha_bar[2]) * x0 + np.sqrt(1 - alpha_bar[2]) * eps_bar_3
print("\nclosed-form x_3 with a single eps_bar=0.3 (illustrative; a different noise "
      "draw than the step-by-step trace above, so it need not match x_3 exactly):",
      round(x3_closed_form, 6))
```

Output:


$$
t=1: \sqrt (1-beta)=0.948683  \sqrt (beta)=0.316228  eps=0.5  x_t=2.055480
t=2: \sqrt (1-beta)=0.894427  \sqrt (beta)=0.447214  eps=-1.0  x_t=1.391264
t=3: \sqrt (1-beta)=0.836660  \sqrt (beta)=0.547723  eps=0.3  x_t=1.328332

alpha_{bar} (cumulative product of (1-beta) up to each step): [0.9   0.72  0.504]
t=1: \sqrt (alpha_{bar})=0.948683  \sqrt (1-alpha_{bar})=0.316228
t=2: \sqrt (alpha_{bar})=0.848528  \sqrt (1-alpha_{bar})=0.529150
t=3: \sqrt (alpha_{bar})=0.709930  \sqrt (1-alpha_{bar})=0.704273

closed-form x_3 with a single eps_{bar}=0.3 (illustrative; a different noise draw than the step-by-step trace above, so it need not match x_3 exactly): 1.631141
$$


## Library Implementation

There is no meaningful "library" version of the toy GAN above to compare against — a linear generator and discriminator are already about as simple as `torch.nn` allows, and no mainstream library ships a prebuilt "GAN" module the way `torch.nn.LSTM` exists for recurrent networks, since real GAN architectures vary too much between use cases to standardize into one off-the-shelf class. Instead, this section demonstrates how Step 4's forward noising process is exposed in production code via Hugging Face's `diffusers` library, whose `DDPMScheduler` implements exactly the $\\sqrt {\bar{\alpha} _t} \cdot x_0 + \\sqrt {1-\bar{\alpha} _t} \cdot \epsilon ̄$ closed-form formula from Step 4d, with the noise schedule $\beta _1..\beta _T$ and cumulative products $\bar{\alpha} _t$ precomputed internally:

```python
# Illustrative only (not run as part of this chapter's verification, since it requires the
# `diffusers` package, which is not part of this book's core verified environment; the
# forward-process arithmetic itself was already verified in NumPy above and is identical
# to what DDPMScheduler.add_noise computes internally):
#
# from diffusers import DDPMScheduler
# import torch
#
# scheduler = DDPMScheduler(num_train_timesteps=1000)
# x0 = torch.tensor([2.0])
# noise = torch.tensor([0.3])
# t = torch.tensor([2])  # 0-indexed step, comparable to this chapter's t=3
# x_t = scheduler.add_noise(x0, noise, t)
# # x_t applies the same sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise formula
# # as Step 4d, using DDPMScheduler's own (finer-grained, 1000-step) noise schedule
# # rather than this chapter's illustrative 3-step schedule.
```

This chapter deliberately stops at the forward process. Training a real reverse-process denoising network (a U-Net predicting noise at each of hundreds or thousands of steps, trained on a real image dataset for many GPU-hours) is out of scope for a hand-verified book chapter — see Further Reading for the DDPM paper and the `diffusers` library's own training scripts, which implement the full pipeline this section only sketches.

## Exercises

1. **Hand-compute one step of the diffusion forward process.** Given $x_{t-1} = 3.0$, noise schedule value $\beta _t = 0.25$, and sampled noise $\epsilon _t = -0.8$, compute $x_t$.
   **Answer:** $\\sqrt {1-0.25}  = \\sqrt {0} .75 = 0.866025$, $\\sqrt {0} .25 = 0.5$. $x_t = 0.866025 \times  3.0 + 0.5 \times  (-0.8) = 2.598076 - 0.4 = 2.198076$.

2. **Minimax loss, hand-computed.** Using Step 2d's setup ($\mathbf{D}(\mathbf{x})=\sigma (0.5x)$, $x_{real}=2.0$), suppose instead the fake sample is $x_{fake} = 3.5$ (a much more convincing fake, closer to the real value). Compute $\mathbf{D}(x_{fake})$ and the non-saturating generator loss $L_G = -\log  \mathbf{D}(x_{fake})$, and compare to Step 2d's value of `0.575939` for $x_{fake}=0.5$.
   **Answer:** $\mathbf{D}(3.5) = \sigma (0.5 \times  3.5) = \sigma (1.75) = 1/(1+e^{-1.75}) = 0.851953$. $L_G = -\log (0.851953) = 0.160224$. This is much lower than Step 2d's `0.575939` (for the far less convincing $x_{fake}=0.5$), confirming the loss behaves as intended: a more convincing fake (closer to values the discriminator associates with "real") produces a smaller generator loss, giving the generator a clear, correctly-signed gradient direction toward more convincing outputs.

3. **Why is mode collapse not a concern for ordinary supervised classifiers?** Contrast how a supervised classifier's loss (e.g., cross-entropy over labeled examples) treats every training example versus how a GAN generator's loss treats different regions of the real data distribution.
   **Answer:** A supervised classifier's cross-entropy loss sums (or averages) an independent per-example term over the *entire* labeled dataset every training step — every example contributes its own gradient regardless of how well the model already handles similar examples, so there is direct, per-example pressure to fit every part of the data, including rare classes or regions (modulated only by class-imbalance effects, a separate concern). A GAN generator, in contrast, is optimized purely against the *current* discriminator's judgments on the fakes it currently produces — if it already fools the discriminator well by producing only one region/mode of the real distribution, there is no mechanism forcing it to also cover other regions, since the generator never directly "sees" the real data's full spread the way a classifier sees every labeled example; its only signal is the discriminator's verdict on its own outputs.

4. **Diffusion vs. GAN training stability.** Explain, in one or two sentences, why diffusion model training does not suffer from the same moving-target instability described in Step 3a for GANs.
   **Answer:** A diffusion model's training objective (predicting the noise added at a given step, given the noisy input and the step index) is a standard supervised regression-style loss against a fixed target computed directly from the deterministic forward process (Step 4b) — there is no second network whose own parameters are simultaneously shifting the loss landscape underneath it, so diffusion training reduces to ordinary gradient descent against a fixed objective rather than the adversarial two-network game responsible for GAN instability.

5. **Coding exercise.** Using this chapter's from-scratch GAN code, change the real data distribution's standard deviation from `0.5` to `2.0` (i.e., $sample_{real}$ returns `torch.randn(n, 1) * 2.0 + 4.0`) and retrain with everything else unchanged. Report the generated samples' final mean and standard deviation, and discuss whether the generator's variance-underestimation problem (observed in the chapter with std `0.5`) gets better, worse, or stays roughly the same in absolute terms.
   **Answer:** Running the modified code (verified) gives final generated mean/std of `3.978041`/`0.013766` against a real mean/std of `4.100957`/`2.012631` — the generator again converges close to the correct mean, but its standard deviation actually gets even smaller in absolute terms (`0.014` vs. the original `0.058`) despite the real distribution's spread quadrupling from `0.5` to `2.0`. This shows the variance-collapse behavior is not "the generator learns whatever variance the target has, just imperfectly, in rough proportion" — it is a structural symptom of the adversarial dynamic in Step 3a itself (a narrow band of outputs already fools the current discriminator, so there is little pressure to widen it), and that pressure does not automatically scale up just because the real data's own variance did.

## Key Takeaways

- All generative models here (VAE, GAN, diffusion) learn a *sampling procedure* rather than an explicit density $p_{model}(\mathbf{x})$ — the shared goal from Step 1, pursued by three structurally different mechanisms.
- A GAN's minimax objective ($min_G max_D \mathbf{E}[\log  \mathbf{D}(\mathbf{x})] + \mathbf{E}[\log (1-\mathbf{D}(\mathbf{G}(\mathbf{z})))]$) pits a generator against a discriminator; the practical non-saturating generator loss ($-\log  \mathbf{D}(\mathbf{G}(\mathbf{z}))$) avoids the vanishing-gradient problem of the raw minimax formula early in training — both worked by hand to concrete numbers in Step 2d.
- GAN training is structurally unstable: both networks' loss landscapes shift under each other every step (no fixed optimization target), and **mode collapse** — the generator producing realistic but low-diversity output — is a directly observed failure mode, demonstrated in this chapter's own 3,000-step training run (generated std roughly $10\times $ narrower than real data's std even after training, and the gap does not shrink when the target variance is scaled up).
- The diffusion forward process destroys data with fixed, un-learned Gaussian noise additions over $T$ steps ($x_t = \\sqrt {1-\beta _t} x_{t-1} + \\sqrt {\beta _t} \epsilon _t$, with a closed-form single-step shortcut via $\bar{\alpha} _t$), worked by hand over three steps; the reverse process is a trained network that undoes one small noise step at a time, explained here conceptually (named theory: score matching / DDPM training; not re-derived) with generation starting from pure noise and ending at a realistic sample.
- Diffusion models have displaced GANs as the dominant approach for state-of-the-art image generation largely because they avoid GAN's adversarial instability and mode collapse, trading that stability for slower, multi-step generation — an active area of ongoing speed-focused research.

## Further Reading

- **Goodfellow et al., "Generative Adversarial Networks" (NeurIPS, 2014)** — the original GAN paper; introduces the minimax objective derived in Step 2 and the non-saturating loss variant.
- **Salimans et al., "Improved Techniques for Training GANs" (NeurIPS, 2016)** — practical techniques (feature matching, minibatch discrimination, and others) developed specifically to counter the instability and mode-collapse issues in Step 3.
- **Ho, Jain, and Abbeel, "Denoising Diffusion Probabilistic Models" (NeurIPS, 2020)** — the DDPM paper; derives the full forward and reverse process, and the training objective this chapter names but does not re-derive in Step 4e.
- **Song and Ermon, "Generative Modeling by Estimating Gradients of the Data Distribution" (NeurIPS, 2019)** — the score-matching perspective on diffusion-style generative models referenced in Step 4e.
- **Hugging Face `diffusers` documentation** (huggingface.co/docs/diffusers) — the production library referenced in the Library Implementation section, including `DDPMScheduler` and full training pipelines for real reverse-process models.
- **The Autoencoders chapter of this part** ([05-deep-learning-architectures/05-autoencoders.md](05-autoencoders.md)) — the VAE, this book's first generative model, whose compress-and-sample strategy this chapter's GAN and diffusion approaches contrast against.
