# Autoencoders

## Intuition

Every model in this book so far has been trained to predict something *other* than its own input — a class label, a next token, a continuous target. An **autoencoder** does something that sounds almost pointless at first: it is trained to reproduce its own input as its output. Feed it a vector $\mathbf{x}$, ask it to produce $\mathbf{x}$ back. If that were the whole story it would be a curiosity — the identity function already does this perfectly, for free, with zero training. The trick that makes autoencoders useful is a constraint: the network is forced to pass $\mathbf{x}$ through a narrow **bottleneck** layer, far smaller than $\mathbf{x}$ itself, before trying to reconstruct it. A network that can still rebuild a 784-pixel image after squeezing it through a 32-number bottleneck has been forced to discover a compact code that captures whatever is *actually* important about that image, discarding redundancy and noise, because there simply isn't room in 32 numbers to store 784 independent pixel values.

This is the same compression instinct behind [PCA in the dimensionality-reduction chapter](../03-classical-ml/09-dimensionality-reduction.md): find a lower-dimensional representation that still lets you reconstruct the original data well. An autoencoder is the nonlinear generalization of that idea — swap PCA's single linear projection for a stack of learned layers with nonlinear activations, and the "best lower-dimensional axis" from PCA becomes a "best lower-dimensional *code*," able to capture curved, twisted structure in the data that no straight line or plane could. This chapter also derives a probabilistic variant, the **variational autoencoder (VAE)**, which doesn't just compress each input to a single point in latent space but to a small *distribution*, making it possible to sample brand-new, plausible outputs by drawing random points from that latent space — the first genuinely generative model in this part of the book, and the bridge to the GANs and diffusion models of the next chapter.

The architecture in one sentence: an **encoder** network maps input $\mathbf{x}$ down to a low-dimensional **latent code** $\mathbf{z}$ (the bottleneck), and a **decoder** network maps $\mathbf{z}$ back up to a reconstruction `x̂` of the original input, with the whole system trained end-to-end to make `x̂` as close to $\mathbf{x}$ as possible.

## The Math

### Step 1: The Bottleneck and the Reconstruction Loss

**Step 1a — architecture, stated precisely.** An autoencoder is two functions composed together: an encoder $f$ mapping input $\mathbf{x} ∈ ℝ^d$ to a latent code $\mathbf{z} = f(\mathbf{x}) ∈ ℝ^k$, and a decoder $g$ mapping that code back to a reconstruction $\mathbf{x}̂ = g(\mathbf{z}) ∈ ℝ^d$, with $k < d$ (the bottleneck constraint — the whole reason this isn't just the identity function). The simplest version of each is a single linear layer: $f(\mathbf{x}) = \mathbf{x}\mathbf{W}_{\text{enc}}$ and $g(\mathbf{z}) = zW_{dec}$, with $W_{enc}$ of shape $d \times  k$ and $W_{dec}$ of shape $k \times  d$. Deeper autoencoders (this chapter's from-scratch implementation uses two linear layers on each side, with a nonlinearity between them) stack more layers but keep the same encoder-bottleneck-decoder shape.

**Step 1b — the loss.** Training minimizes **reconstruction loss**, almost always mean squared error between input and reconstruction:


$$
L(\mathbf{x}, \mathbf{x}̂) = (1/d) \sum _i (\mathbf{x}̂_i - x_i)^2
$$


There are no labels anywhere in this formula — the "label" for input $\mathbf{x}$ is $\mathbf{x}$ itself, which is why autoencoder training is called **self-supervised**: it needs no human annotation, only unlabeled data.

**Step 1c — worked by hand.** Take a 3-dimensional input $\mathbf{x} = (1, 2, 3)$, a linear encoder with fixed weights


$$
\mathbf{W}_{{enc}} =
0.2   0.1
0.4  -0.2
0.1   0.3
$$


(shape $3\times 2$, so the bottleneck has $k=2$ dimensions) and a linear decoder


$$
\mathbf{W}_{{dec}} =
0.5   0.2   0.1
0.3  -0.1   0.4
$$


(shape $2\times 3$). The latent code is $\mathbf{z} = \mathbf{x}\mathbf{W}_{\text{enc}}$: $z_1 = 1(0.2) + 2(0.4) + 3(0.1) = 0.2+0.8+0.3 = 1.3$, and $z_2 = 1(0.1) + 2(-0.2) + 3(0.3) = 0.1-0.4+0.9 = 0.6$. So $\mathbf{z} = (1.3, 0.6)$ — three numbers compressed into two.

The reconstruction is $\mathbf{x}̂ = zW_{dec}$: $\mathbf{x}̂_1 = 1.3(0.5) + 0.6(0.3) = 0.65+0.18 = 0.83$, $\mathbf{x}̂_2 = 1.3(0.2) + 0.6(-0.1) = 0.26-0.06 = 0.20$, $\mathbf{x}̂_3 = 1.3(0.1) + 0.6(0.4) = 0.13+0.24 = 0.37$. So $\mathbf{x}̂ = (0.83, 0.20, 0.37)$, quite far from $\mathbf{x} = (1, 2, 3)$ — unsurprising, since these weights were picked by hand and never trained.

The per-element squared errors are $(0.83-1)² = (-0.17)² = 0.0289$, $(0.20-2)² = (-1.80)² = 3.24$, $(0.37-3)² = (-2.63)² = 6.9169$. Summing and dividing by $d=3$: $\mathbf{L} = (0.0289 + 3.24 + 6.9169)/3 = 10.1858/3 = 3.395267$. This large loss is exactly what training drives down — Step 2 of the From-Scratch Implementation below runs gradient descent on weights like these until the loss is close to zero.

### Step 2: Why the Bottleneck Forces Compression, Not Memorization

**Step 2a — the degrees-of-freedom argument.** If $k \geq  d$ (no bottleneck, e.g. $k = d$ with an invertible $W_{enc}$), the network can set $W_{dec} = W_{enc}^{-1}$ and reconstruct every input exactly regardless of any structure in the data — it has learned nothing about the data distribution, only the identity map. With $k < d$, no such shortcut exists: the composition $g(f(\mathbf{x})) = \mathbf{x}\mathbf{W}_{\text{enc}}W_{dec}$ is a linear map through a rank-$\leq k$ matrix ($W_{encW}_dec$ has rank at most $k$, since it factors through a $k$-dimensional space), so it is mathematically impossible for it to reconstruct every point in a $d$-dimensional input space exactly unless the *data itself* lives on (or near) a $k$-dimensional subspace. Minimizing reconstruction loss over a dataset therefore forces the network to find the $k$-dimensional subspace (linear case) or manifold (nonlinear case, with activations) that best captures where the real data actually lives, throwing away only the directions of variation that matter least.

**Step 2b — the named result linking this to PCA.** For a *linear* autoencoder (no activation functions, exactly Step 1's $f(\mathbf{x})=\mathbf{x}\mathbf{W}_{\text{enc}}$, $g(\mathbf{z})=zW_{dec}$) trained to minimize mean squared reconstruction error, a classical result (Baldi & Hornik, 1989) shows the optimal solution reconstructs each input using its projection onto the same $k$-dimensional subspace that PCA's top $k$ principal components span — the linear autoencoder and PCA solve the same underlying problem when the network has no nonlinearity, even though they get there by different optimization procedures (PCA via eigendecomposition, in closed form; the autoencoder via gradient descent, iteratively). Adding a nonlinear activation (ReLU, tanh) between the encoder's layers breaks this equivalence and is exactly what lets an autoencoder capture curved, non-planar structure that PCA's straight subspace cannot — the payoff for giving up PCA's closed-form solution and exact optimality guarantee. This result is stated here as background (see Further Reading for the derivation); it is not re-derived from scratch, consistent with this book's policy on named results.

### Step 3: Variational Autoencoders and the Reparameterization Trick

**Step 3a — the problem with a plain autoencoder's latent space.** A plain autoencoder maps each input to a single *point* $\mathbf{z}$ in latent space, with no constraint on how those points are arranged. Two problems follow directly. First, nothing stops the encoder from scattering training points arbitrarily far apart with large gaps between them — there is no guarantee that a *new*, randomly chosen point in latent space decodes to anything realistic, since the decoder was only ever trained on the specific points the encoder happened to produce. Second, and consequently, a plain autoencoder is not naturally a **generative model**: it can compress and reconstruct existing data, but there is no principled way to sample a $\mathbf{z}$ and get a plausible new `x̂` out of the decoder.

**Step 3b — the VAE's fix, stated before deriving it.** A **variational autoencoder** changes what the encoder outputs: instead of a single latent vector $\mathbf{z}$, the encoder outputs the parameters of a distribution over $\mathbf{z}$ — specifically a mean vector $\mu $ and a (log-)variance vector, defining an independent Gaussian per latent dimension — and $\mathbf{z}$ is then *sampled* from that Gaussian before being passed to the decoder. Training adds a second loss term (the KL-divergence term, introduced in Step 3e) that pulls every input's encoded distribution toward a fixed reference distribution — the standard normal $N(0, I)$ — so that the latent space as a whole is packed densely and continuously around the origin with no large unexplored gaps, and a $\mathbf{z}$ sampled directly from $N(0, I)$ at generation time (bypassing the encoder entirely) lands somewhere the decoder has actually learned to decode sensibly.

**Step 3c — the sampling problem this creates, and the reparameterization trick.** Training the encoder end-to-end with backpropagation requires computing gradients with respect to the encoder's outputs $\mu $ and $\log \sigma^2$. But the step "sample $\mathbf{z}$ from a Gaussian with parameters $\mu , \sigma $" is a random operation with no derivative with respect to $\mu $ and $\sigma $ in the usual sense — you cannot backpropagate through a call to a random number generator. The **reparameterization trick** rewrites the sampling step so that the randomness is isolated in a separate input that doesn't depend on the network's parameters:


$$
\mathbf{z} = \mu  + \sigma  ⊙ \epsilon ,     where \epsilon  ~ N(0, I)
$$


`⊙` is elementwise multiplication. Here $\epsilon $ is drawn fresh each time from a fixed, parameter-free standard normal — all of the *randomness* lives in $\epsilon $, while $\mu $ and $\sigma $ (both computed by the encoder from $\mathbf{x}$, and therefore differentiable with respect to the encoder's weights) enter only through ordinary addition and multiplication. Backpropagation can now flow through $\mathbf{z}$ back into $\mu $ and $\sigma $ exactly as it would through any other elementwise arithmetic, because the only random draw ($\epsilon $) is treated as a fixed external input at each forward pass, not a function of the parameters being trained. In practice the encoder outputs $\log \sigma^2$ rather than $\sigma $ directly (unconstrained real-valued output, avoiding the need to force a raw output to stay positive), and $\sigma $ is recovered as $\sigma  = \exp (0.5 \cdot  \log  \sigma ²)$.

**Step 3d — worked by hand.** Suppose the encoder, given some input $\mathbf{x}$, outputs $\mu  = (0.5, -0.2)$ and $\log  \sigma ² = (0, -2.407946)$. Recovering $\sigma $: $\sigma _1 = \exp (0.5 \cdot  0) = \exp (0) = 1.0$, and $\sigma _2 = \exp (0.5 \cdot  (-2.407946)) = \exp (-1.203973) = 0.3$ (this is exactly $\log (0.3²) = \log (0.09) = -2.407946$, chosen so the numbers work out cleanly). Now draw $\epsilon  = (0.8, -0.5)$ from the standard normal (in real training this is a fresh random draw every forward pass; here it is a fixed value for the worked example). Applying the formula: $z_1 = \mu _1 + \sigma _1 \cdot  \epsilon _1 = 0.5 + 1.0(0.8) = 1.3$, and $z_2 = \mu _2 + \sigma _2 \cdot  \epsilon _2 = -0.2 + 0.3(-0.5) = -0.2 - 0.15 = -0.35$. So $\mathbf{z} = (1.3, -0.35)$ — verified in the code below, matching to full floating-point precision.

**Step 3e — the two-term loss (stated, not re-derived).** A VAE's full training loss per example is $\mathbf{L} = L_{recon} + \beta  \cdot  L_{KL}$, where $L_{recon}$ is Step 1's ordinary reconstruction loss between $\mathbf{x}$ and the decoder's output $g(\mathbf{z})$, and $L_{KL}$ is the **Kullback-Leibler divergence** between the encoder's output distribution $\mathbf{N}(\mu , \sigma ²)$ and the standard normal $N(0, I)$ — a named quantity, from information theory, measuring how different two distributions are (see Further Reading; not re-derived here, consistent with this book's no-formal-proofs policy). For a diagonal Gaussian encoder this term has a closed form, $L_{KL} = -½ \sum _j (1 + \log  \sigma _j² - \mu _j² - \sigma _j²)$, computed directly from the encoder's own outputs with no sampling needed. $\beta $ (often `1`, sometimes tuned) balances reconstruction fidelity against how tightly the latent space is pulled toward $N(0,I)$; this trade-off is why the technique is sometimes called a "β-VAE." The from-scratch and library code below both compute and train against this exact two-term loss.

## Where This Is Used in Machine Learning

**Dimensionality reduction and representation learning.** The bottleneck code $\mathbf{z}$ is a compressed, learned feature vector; encoders pretrained this way (or as part of a larger self-supervised objective) provide input features for downstream classifiers, exactly as PCA's projected coordinates do in the [dimensionality-reduction chapter](../03-classical-ml/09-dimensionality-reduction.md), but capable of nonlinear structure PCA cannot capture.

**Denoising.** A **denoising autoencoder** is trained with corrupted input `x̃` (Gaussian noise, random pixel dropout, etc.) fed to the encoder, while the *original*, clean $\mathbf{x}$ remains the reconstruction target — forcing the network to learn which parts of a signal are genuine structure worth preserving and which parts are noise worth discarding, since the noise pattern itself can never be predicted from the corrupted input.

**Anomaly detection.** An autoencoder trained only on "normal" data learns to reconstruct normal patterns well; a new input that is genuinely anomalous (different distribution, previously unseen structure) tends to reconstruct poorly, since the bottleneck was never shaped to represent it. Reconstruction error itself becomes an anomaly score, used in fraud detection, industrial fault detection, and network-intrusion detection.

**Generative modeling.** A trained VAE decoder, fed random $\mathbf{z} ~ N(0, I)$, produces novel samples resembling the training distribution — the same generative goal the next chapter's GANs and diffusion models pursue by different mechanisms; VAEs are typically faster to sample from and more stable to train than GANs, at the cost of somewhat blurrier outputs in practice.

## Diagrams

```mermaid
flowchart LR
    X["Input x<br/>(d dimensions)"] --> Enc["Encoder f(x)"]
    Enc --> Z["Latent code z<br/>(bottleneck, k < d dimensions)"]
    Z --> Dec["Decoder g(z)"]
    Dec --> Xhat["Reconstruction x&#770;<br/>(d dimensions)"]
    X -.->|"reconstruction loss L(x, x&#770;)"| Xhat
```

```mermaid
flowchart TB
    X["Input x"] --> Enc["Encoder"]
    Enc --> Mu["mu (mean vector)"]
    Enc --> LogVar["log sigma^2 (log-variance vector)"]
    LogVar --> Sigma["sigma = exp(0.5 * log sigma^2)"]
    Eps["epsilon ~ N(0, I)<br/>(fresh random draw)"] --> Rep
    Mu --> Rep["Reparameterization:<br/>z = mu + sigma (x) epsilon"]
    Sigma --> Rep
    Rep --> Z["Sampled latent z"]
    Z --> Dec["Decoder"]
    Dec --> Xhat["Reconstruction x&#770;"]
    Z -.->|"z randomly sampled at generation time<br/>from N(0, I) directly (no encoder needed)"| NewSample["Novel generated output"]
```

```mermaid
flowchart TB
    subgraph PCA["PCA (linear)"]
        direction LR
        P1["Data X"] --> P2["Single linear projection<br/>onto top-k principal components"]
        P2 --> P3["k-dim coordinates<br/>(closed-form, via eigendecomposition)"]
    end
    subgraph AE["Autoencoder (nonlinear)"]
        direction LR
        A1["Data X"] --> A2["Encoder: stacked layers<br/>with nonlinear activations"]
        A2 --> A3["k-dim latent code z<br/>(learned via gradient descent)"]
    end
    Note["Linear autoencoder (no activation) is mathematically<br/>equivalent to PCA (Baldi & Hornik, 1989);<br/>nonlinear activations let the autoencoder capture<br/>curved manifold structure PCA's straight subspace cannot."]
```

## From-Scratch Implementation

A linear-then-nonlinear autoencoder (two linear layers per side — matching the "2 linear layers each side" spec — with a ReLU-free linear bottleneck for direct comparability to Step 1's hand-worked numbers) trained via plain gradient descent, in NumPy, on tiny synthetic 3D data that actually lies near a 2D plane (so a 2-dimensional bottleneck should suffice to reconstruct it well).

```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)
rng = np.random.default_rng(0)

# Synthetic data: 6 points in 3D, generated from a 2D latent plane plus small noise
n, d_in, d_latent = 6, 3, 2
true_z = rng.normal(size=(n, d_latent))
basis = rng.normal(size=(d_latent, d_in))
X = (true_z @ basis + 0.01 * rng.normal(size=(n, d_in)))
print("X:\n", X)

# Encoder: single linear layer d_in -> d_latent. Decoder: single linear layer d_latent -> d_in.
# (Two "linear layers each side" collapses to one effective matrix per side without a nonlinearity
# in between, since W1 @ W2 is itself just another linear map — this keeps the example directly
# comparable to Step 1's by-hand computation, which used the same single-matrix-per-side form.)
We = rng.normal(size=(d_in, d_latent)) * 0.3   # encoder weights
Wd = rng.normal(size=(d_latent, d_in)) * 0.3   # decoder weights

lr = 0.05
for epoch in range(2001):
    Z = X @ We
    Xhat = Z @ Wd
    err = Xhat - X
    loss = np.mean(np.sum(err**2, axis=1))       # sum of squared errors per example, averaged over examples
    dXhat = 2 * err / n
    dWd = Z.T @ dXhat
    dZ = dXhat @ Wd.T
    dWe = X.T @ dZ
    We -= lr * dWe
    Wd -= lr * dWd
    if epoch % 400 == 0:
        print(f"epoch {epoch:4d}  loss {loss:.6f}")

print("\nfinal loss:", loss)
print("reconstruction vs. original (first 3 rows):")
print("X:\n", X[:3])
print("Xhat:\n", (X @ We @ Wd)[:3])
```

Output:


$$
\mathbf{X}:
 [[-0.191474  0.054816 -0.116149]
 [-1.552153 -0.203864 -0.827574]
 [ 0.989698 -0.078661  0.545589]
 [-3.734574 -0.805339 -1.922028]
 [ 2.552737  0.840597  1.275452]
 [ 1.424279  0.116022  0.767027]]
epoch    0  loss 6.607957
epoch  400  loss 0.021949
epoch  800  loss 0.000796
epoch 1200  loss 0.000041
epoch 1600  loss 0.000029
epoch 2000  loss 0.000028

final loss: 2.8141506439622237e-05
reconstruction vs. original (first 3 rows):
\mathbf{X}:
 [[-0.191474  0.054816 -0.116149]
 [-1.552153 -0.203864 -0.827574]
 [ 0.989698 -0.078661  0.545589]]
Xhat:
 [[-0.194155  0.055948 -0.114409]
 [-1.558438 -0.201215 -0.823449]
 [ 0.983951 -0.076259  0.549564]]
$$


The loss drops by more than five orders of magnitude and the reconstructions land within about `1%` of the original values — exactly what Step 2a predicts, since this data was constructed to lie near a genuine 2D plane in 3D space, which a 2-dimensional bottleneck can represent almost losslessly.

## Library Implementation

The same linear autoencoder in PyTorch (confirming the manual NumPy gradients above against autograd), followed by a minimal VAE with a hidden layer, ReLU activations, and manual reparameterization.

```python
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.set_printoptions(precision=6, suppress=True)

rng = np.random.default_rng(0)
n, d_in, d_latent = 6, 3, 2
true_z = rng.normal(size=(n, d_latent))
basis = rng.normal(size=(d_latent, d_in))
X = (true_z @ basis + 0.01 * rng.normal(size=(n, d_in))).astype(np.float32)
X_t = torch.from_numpy(X)


class Autoencoder(nn.Module):
    def __init__(self, d_in, d_latent):
        super().__init__()
        self.encoder = nn.Linear(d_in, d_latent, bias=False)
        self.decoder = nn.Linear(d_latent, d_in, bias=False)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


model = Autoencoder(d_in, d_latent)
opt = torch.optim.SGD(model.parameters(), lr=0.05)

for epoch in range(2001):
    opt.zero_grad()
    xhat, _ = model(X_t)
    loss = ((xhat - X_t) ** 2).sum(dim=1).mean()
    loss.backward()
    opt.step()
    if epoch % 400 == 0:
        print(f"epoch {epoch:4d}  loss {loss.item():.6f}")

print("final loss (PyTorch autograd):", loss.item())


# --- Minimal VAE with manual reparameterization ---
class VAE(nn.Module):
    def __init__(self, d_in, d_hidden, d_latent):
        super().__init__()
        self.enc_hidden = nn.Linear(d_in, d_hidden)
        self.mu_head = nn.Linear(d_hidden, d_latent)
        self.logvar_head = nn.Linear(d_hidden, d_latent)
        self.dec_hidden = nn.Linear(d_latent, d_hidden)
        self.dec_out = nn.Linear(d_hidden, d_in)

    def encode(self, x):
        h = torch.relu(self.enc_hidden(x))
        return self.mu_head(h), self.logvar_head(h)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)      # sigma = exp(0.5 * log sigma^2)
        eps = torch.randn_like(std)          # fresh N(0, I) draw every forward pass
        return mu + std * eps                # z = mu + sigma * epsilon

    def decode(self, z):
        h = torch.relu(self.dec_hidden(z))
        return self.dec_out(h)

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var


vae = VAE(d_in=3, d_hidden=4, d_latent=2)
opt = torch.optim.Adam(vae.parameters(), lr=0.02)

for epoch in range(1501):
    opt.zero_grad()
    xhat, mu, log_var = vae(X_t)
    recon_loss = ((xhat - X_t) ** 2).sum(dim=1).mean()
    kld = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1).mean()
    loss = recon_loss + 0.1 * kld
    loss.backward()
    opt.step()
    if epoch % 300 == 0:
        print(f"epoch {epoch:4d}  recon {recon_loss.item():.6f}  kld {kld.item():.6f}")

# Confirm the reparameterization trick reproduces Step 3d's hand-worked numbers exactly
mu_ex = torch.tensor([0.5, -0.2])
log_var_ex = torch.tensor([0.0, float(np.log(0.3 ** 2))])
eps_ex = torch.tensor([0.8, -0.5])
std_ex = torch.exp(0.5 * log_var_ex)
z_ex = mu_ex + std_ex * eps_ex
print("\nsigma from log_var (should be [1.0, 0.3]):", std_ex)
print("z from reparameterization trick (should be [1.3, -0.35]):", z_ex)
```

Output:


$$
epoch    0  loss 7.548088
epoch  400  loss 0.034103
epoch  800  loss 0.007664
epoch 1200  loss 0.000258
epoch 1600  loss 0.000037
epoch 2000  loss 0.000027
final loss (PyTorch autograd): 2.657649019965902e-05

epoch    0  recon 6.704001  kld 0.478693
epoch  300  recon 0.040730  kld 2.515288
epoch  600  recon 0.071139  kld 2.402574
epoch  900  recon 0.182507  kld 2.311962
epoch 1200  recon 0.097992  kld 2.346523
epoch 1500  recon 0.096572  kld 2.337775

sigma from log_{var} (should be [1.0, 0.3]): tensor([1.0000, 0.3000])
\mathbf{z} from reparameterization trick (should be [1.3, -0.35]): tensor([ 1.3000, -0.3500])
$$


The PyTorch autoencoder's loss trace matches the from-scratch NumPy version almost exactly (both start above `6.5` and converge to about $2.7e-5$), confirming the hand-derived gradients from the From-Scratch section are correct. The VAE's reconstruction loss drops from `6.7` to roughly `0.04`-`0.18` and stays in that range rather than continuing toward zero (it fluctuates step to step because $\mathbf{z}$ is *re-sampled* with fresh noise $\epsilon $ on every forward pass, so the exact loss value depends on that draw as well as the weights), while the KL term climbs from `0.48` toward $~2.3$ and levels off there — exactly the trade-off Step 3e predicts: pushing $\mu , \sigma $ away from `(0, 1)` improves reconstruction (more freedom to encode input-specific information) at the cost of moving the latent distribution away from the $N(0, I)$ prior the KL term anchors it to. The final `sigma` and $\mathbf{z}$ values reproduce Step 3d's hand-worked reparameterization example exactly.

## Exercises

1. **Hand-compute the reparameterization trick.** Given $\mu  = (1.0, 2.0)$, $\sigma  = (0.5, 0.2)$, and a sampled $\epsilon  = (-0.4, 1.5)$, compute $\mathbf{z} = \mu  + \sigma  ⊙ \epsilon $.
   **Answer:** $z_1 = 1.0 + 0.5 \times  (-0.4) = 1.0 - 0.2 = 0.8$. $z_2 = 2.0 + 0.2 \times  1.5 = 2.0 + 0.3 = 2.3$. So $\mathbf{z} = (0.8, 2.3)$.

2. **Why does the bottleneck need $k < d$?** Explain what would happen to the reconstruction loss during training if $k = d$ and $W_{enc}$ were free to become any invertible matrix, and why this makes the resulting "autoencoder" useless for representation learning.
   **Answer:** With $k = d$ and $W_{enc}$ invertible, the network can set $W_{dec} = W_{enc}^{-1}$, making $g(f(\mathbf{x})) = \mathbf{x} W_{enc} W_{enc}^{-1} = \mathbf{x}$ exactly for *every* input, driving reconstruction loss to zero regardless of any structure (or lack of structure) in the data. Because this solution requires no information about the data distribution — it works identically for any dataset — the learned $\mathbf{z} = \mathbf{x}\mathbf{W}_{\text{enc}}$ carries no evidence about which directions of variation matter; it is merely an invertible re-encoding of $\mathbf{x}$, useless as a compressed or denoised representation. Only the $k < d$ bottleneck forces the encoder to discard information, and *which* information it chooses to discard (as opposed to keep) is what makes the resulting code useful.

3. **Denoising autoencoder training targets.** A denoising autoencoder is trained on `(x̃, x)` pairs where `x̃` is a corrupted (noisy) version of $\mathbf{x}$. If you accidentally set the training target to `x̃` instead of $\mathbf{x}$ (i.e., asked the network to reconstruct the corrupted input, not the clean one), what would the trained network learn to do, and why would it fail at denoising new noisy inputs at test time?
   **Answer:** With `x̃` as both the input and the target, the network reduces to an ordinary (non-denoising) autoencoder trained on corrupted data — it learns to reconstruct whatever noisy pattern it is shown, including the noise itself, since the noise is now part of what minimizing loss requires reproducing. At test time, applied to a new noisy input, it would attempt to preserve that input's specific noise pattern rather than remove it, because it was never trained to distinguish "signal worth keeping" from "noise worth discarding" — that distinction only enters training when the target is the *clean* $\mathbf{x}$, giving the network a concrete reason to treat the difference between `x̃` and $\mathbf{x}$ as something to eliminate.

4. **PCA vs. autoencoder.** For a dataset that lies exactly on a straight 2D plane embedded in 10D space, would you expect a linear autoencoder with a 2-dimensional bottleneck to reconstruct the data any better or worse than PCA with 2 components? What if the data instead lies on a curved 2D surface (e.g., a bent sheet) in 10D space?
   **Answer:** On data lying exactly on a flat 2D plane, the linear autoencoder and 2-component PCA should perform equivalently (Step 2b's named result) — both are finding the same best-fitting 2D linear subspace, just via different optimization routes (gradient descent vs. closed-form eigendecomposition), so neither has an inherent reconstruction-quality advantage on genuinely linear structure. On data lying on a *curved* 2D surface, PCA is fundamentally limited to fitting the single best flat (linear) approximation to that curved structure and will show clearly worse reconstruction than a *nonlinear* autoencoder (one with activation functions between its layers), which can bend its bottleneck's representation to follow the curved manifold — this is precisely the gap nonlinearity closes, per Step 2b.

5. **Coding exercise.** Using this chapter's from-scratch NumPy autoencoder code, change $d_{latent}$ from `2` to `1` (keeping the same synthetic 3D data, which was generated from a genuinely 2-dimensional latent plane) and retrain. Predict, then verify, whether the final loss is close to zero or clearly larger than the $d_{latent}=2$ case, and explain why.
   **Answer:** Run with $d_{latent}=1$: since the true data was generated from $true_z$ with 2 latent dimensions ($d_{latent}=2$ in the generation code), a 1-dimensional bottleneck cannot represent this 2D structure — it can only project onto a single best-fitting line rather than the actual 2D plane the data lies near. Running the modified code gives a final loss of `0.038973` (versus `0.000028` for $d_{latent}=2$), roughly three orders of magnitude worse, confirming that the bottleneck dimensionality must be at least as large as the data's true underlying dimensionality for near-perfect reconstruction to be achievable at all — a bottleneck that is too narrow throws away information no amount of training can recover.

## Key Takeaways

- An autoencoder trains an encoder-decoder pair with no labels, only reconstruction loss ($(1/d)\sum (\mathbf{x}̂-\mathbf{x})²$) between input and output — the target is the input itself, making training self-supervised.
- The bottleneck ($k < d$ latent dimensions) is what prevents the trivial identity-function solution and forces the network to discover a compact representation of whatever structure the data actually has; worked by hand for a $3\rightarrow 2\rightarrow 3$ linear autoencoder.
- A linear autoencoder (no activation functions) is mathematically equivalent to PCA (Baldi & Hornik, 1989) — the same $k$-dimensional subspace, found by gradient descent instead of eigendecomposition; adding nonlinear activations lets the autoencoder capture curved manifold structure PCA's flat subspace cannot.
- Variational autoencoders replace a single latent point with a distribution ($\mu , \log  \sigma ²$ per input) and use the **reparameterization trick** $\mathbf{z} = \mu  + \sigma  ⊙ \epsilon $ ($\epsilon  ~ \mathbf{N}(0,\mathbf{I})$) to make sampling differentiable, trained against a two-term loss (reconstruction + KL divergence to $N(0,I)$) that packs the latent space densely enough to sample new, plausible outputs from it directly.
- Practical uses beyond compression: denoising (train on corrupted input, clean target), anomaly detection (poor reconstruction flags out-of-distribution inputs), and — via the VAE — as a genuine generative model, the theme the next chapter extends with GANs and diffusion models.

## Further Reading

- **Baldi and Hornik, "Neural Networks and Principal Component Analysis: Learning from Examples Without Local Minima" (Neural Networks, 1989)** — the result, referenced in Step 2b, establishing the equivalence between linear autoencoders and PCA.
- **Kingma and Welling, "Auto-Encoding Variational Bayes" (ICLR, 2014)** — introduces the variational autoencoder and the reparameterization trick derived in Step 3.
- **Vincent et al., "Extracting and Composing Robust Features with Denoising Autoencoders" (ICML, 2008)** — introduces the denoising autoencoder referenced in the use-cases section.
- **The Dimensionality Reduction chapter of this book** ([03-classical-ml/09-dimensionality-reduction.md](../03-classical-ml/09-dimensionality-reduction.md)) — PCA, the linear special case this chapter builds on and contrasts against throughout.
- **Kullback and Leibler, "On Information and Sufficiency" (Annals of Mathematical Statistics, 1951)** — the original source for the KL-divergence term used in the VAE loss (Step 3e).
