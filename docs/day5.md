# Generative Models for Molecular Science: AlphaFold as a Case Study

Generative machine learning describes methods that learn a data distribution or a
procedure for sampling from it. In molecular science, generated objects may include
chemical structures, SMILES strings, molecular graphs, amino-acid sequences, and
three-dimensional atomic coordinates. These methods help researchers propose new
molecules, investigate structural alternatives, and design candidate proteins.

This module introduces the basic principles of generative modeling and connects
them to biomolecular structure prediction and design. We begin with probability
distributions and sampling, then examine autoregressive models, variational autoencoders
(VAEs), generative adversarial networks (GANs), diffusion models, and flow matching.
Finally, we compare the AlphaFold family with models developed for protein design.

A central distinction runs throughout the course: **predicting the structure of a
specified protein** is not the same scientific task as **designing a new protein
structure**. Nevertheless, a predictive system may contain a generative model internally.
AlphaFold 2, AlphaFold 3, RFdiffusion, and SimpleFold provide useful examples of this
distinction.


## Learning Objectives and Prerequisites

After completing this module, students should be able to:

* Distinguish property prediction, structure prediction, and molecular generation.
* Explain likelihood, latent variables, conditional distributions, and sampling.
* Compare autoregressive models, VAEs, GANs, diffusion models, and flow matching.
* Describe how geometric symmetries affect molecular structure generation.
* Explain how AlphaFold evolved from predicting distances to generating atomic coordinates.
* Compare the purposes of AlphaFold 3, RFdiffusion, and SimpleFold.
* Interpret structural confidence estimates, including pLDDT, PAE, pTM, and ipTM.
* Distinguish model confidence from accuracy, physical stability, and biological function.

Basic familiarity with Python, NumPy, neural networks, molecular structures, and protein
sequences is helpful. Practical examples use `numpy`, `matplotlib`, `biopython`, and
optionally `torch`.

??? note "Python environment"

    Install the packages used in the exercises in a suitable virtual environment:

    ```bash
    python -m pip install numpy matplotlib biopython torch
    ```

    The numerical examples use NumPy and Matplotlib. The protein example also needs
    Biopython and a PDB coordinate file (downloaded by the example), while the neural-network exercise uses
    PyTorch. These demonstrations do not require AlphaFold weights or a GPU.

## 1. What Is a Generative Model?

A **generative model** learns the statistical structure of a dataset and uses this
information to produce new samples. The goal is to learn a distribution
$p_{\theta}(\mathbf{x})$ that approximates the distribution of the training data.
Here, $\mathbf{x}$ represents a data example and $\theta$ represents the learned
model parameters.

For a model trained on molecular structures, the aim is to learn patterns shared by the examples
and generate other plausible structures. A model can also memorize training examples, so check for duplicates and novelty.
Some generative models provide a probability density that can be
evaluated directly. Others define only a procedure for sampling.

For molecular applications, $\mathbf{x}$ might encode a molecular graph, a SMILES string,
a protein sequence, or an array of atomic coordinates. Each representation brings its own
constraints. A generated SMILES string must describe a valid molecular graph; a generated
protein backbone must obey geometrical and stereochemical constraints.

![Generative models for molecular science](../images/generative-models.png){: style="width: 600px;"}

### Predictive and generative modeling

A conventional supervised prediction model learns a mapping from an input to a
target, for example $\hat y=f_{\theta}(\mathbf{x})$.

For example, a QSPR regressor maps molecular descriptors to predicted solubility. A
generative model instead defines how to sample candidate objects. Conditional generative
models may perform generation **given an input** rather than generating freely.

```text
Property prediction:       molecule  --->  predicted solubility
Protein prediction:        sequence  --->  predicted structure
Molecular generation:      noise     --->  candidate molecule
Conditional generation:    noise + constraints  --->  candidate structure
```

These categories describe **tasks**, not necessarily exclusive network architectures. A
structure predictor that uses diffusion to generate its output is performing a predictive
scientific task through a generative mechanism.

## 2. Probability Distributions and Sampling

A probability distribution describes which outcomes are possible and how likely
they are. For discrete outcomes, their probabilities sum to one. For continuous
values, the total area under the probability density is one.

**Sampling** means drawing observations according to such a distribution. A simple
example is the Gaussian (normal) distribution,

$$
x\sim\mathcal{N}(\mu,\sigma^2),
$$

where $\mu$ is the mean (the center of the distribution) and $\sigma$ is the
standard deviation (its spread). Repeated draws from the same distribution need
not give the same value.

??? note "Example: sampling from a Gaussian distribution"

    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    mu = 0.0
    sigma = 1.0

    samples = rng.normal(loc=mu, scale=sigma, size=5000)
    print(f"Sample mean: {samples.mean():.3f}")
    print(f"Sample std:  {samples.std(ddof=1):.3f}")

    plt.figure(figsize=(7, 5))
    plt.hist(samples, bins=50, density=True, alpha=0.7)
    plt.xlabel("x")
    plt.ylabel("Probability density")
    plt.title("Samples from a Gaussian Distribution")
    plt.tight_layout()
    plt.savefig("gaussian_samples.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```

This is a sampling demonstration, not a **learned** generative model. Its value is to make
clear what it means to draw multiple, nonidentical examples from one probability
distribution. Try changing `mu`, `sigma`, and the number of samples. Compare the
histogram with the printed sample mean and standard deviation.

## 3. Unconditional and Conditional Generation

An **unconditional model** samples directly from a learned distribution
$p_{\theta}(\mathbf{x})$. A **conditional generative model** uses additional information
$\mathbf{c}$ and samples from

$$
p_{\theta}(\mathbf{x}\mid\mathbf{c}).
$$

The condition can represent a desired physicochemical property, a protein sequence, a
binding partner, a structural motif, a chemical composition, or experimentally measured
information. For example, generating a protein backbone around a fixed catalytic motif is
a conditional generation task.

```text
Condition: sequence, binding target, or structural motif
                         +
                    random sample
                         |
                         v
              Conditional generator
                         |
                         v
                   3D structure
```

Conditioning does not guarantee that an output satisfies every scientific requirement.
Generated candidates still require structural validation, property assessment, and often
experimental testing. 

??? info "Advanced Material"
    Both unconditional and conditional generative models can use random sampling
    to introduce variability into the generation process. In many generative
    architectures, a random vector $\mathbf{z}$ is sampled from a probability
    distribution, such as a standard multivariate Gaussian distribution.

    $$
    \mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
    $$

    In unconditional generation, the generator transforms this random input
    into a new observation,

    $$
    \mathbf{x}=G_\theta(\mathbf{z}).
    $$

    In conditional generation, the generator also receives additional information
    $\mathbf{c}$ that guides the generation process,

    $$
    \mathbf{x}=G_\theta(\mathbf{z},\mathbf{c}).
    $$

    The random input introduces diversity among the generated samples, while
    the condition guides the model toward observations with desired
    characteristics. For example, different random inputs combined with the
    same target solubility may produce several distinct molecular candidates
    with similar predicted solubilities.

### Chemical engineering applications and design constraints

In chemical engineering, conditional generation can help propose candidate solvents,
catalysts, polymers, or porous materials with desired properties. For example, a model
might generate molecular structures conditioned on target solubility, selectivity, or
transport characteristics. However, satisfying a predicted property target is not
equivalent to identifying a practical engineering solution.
The proposed candidates must
undergo further evaluation through computational simulations, experimental
validation, and engineering analysis to determine whether they satisfy the
required performance, safety, synthesis, and process compatibility criteria.


## 4. Latent Variables and Learned Representations

In Section 2, we drew random numbers from a Gaussian distribution. In Section 3,
we used a random input to generate different samples, even when the condition
stayed the same. In the generator shown there, this input is the
**latent vector** $\mathbf{z}$. We call its components *latent* because we do not
observe them directly in the molecular data.

To visualize the idea, draw two independent numbers from a standard normal
distribution and use them as the coordinates of a point on a plane.

$$
\mathbf{z} = (z_1, z_2),
\qquad
\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2).
$$

The plane is a two-dimensional **latent space**. Each point gives the generator
one possible input. For unconditional generation, we write
$\mathbf{x} = G_\theta(\mathbf{z})$. For conditional generation, we also
supply a condition $\mathbf{c}$ and write
$\mathbf{x} = G_\theta(\mathbf{z}, \mathbf{c})$.

??? note "Example: One Formula, Three Isomers"

    Suppose we specify the molecular formula $\mathrm{C_3H_8O}$ as the condition.
    The formula fixes the number of atoms of each element but leaves open how
    they are connected. In the figure, changing $\mathbf{z}$ while keeping the
    formula fixed gives three different structures.

    ![Three points in a two-dimensional latent space map to propan-1-ol, propan-2-ol, and methoxyethane.](../images/latent-space.png)

    Points A and B give alcohols with the hydroxyl group on different carbon atoms.
    Point C gives an ether with the oxygen atom between two carbon atoms. These
    assignments were chosen to illustrate the idea.

    ### What Does the Model Learn?

    In this example, we choose the Gaussian distribution in advance. During
    training, a generator learns how to use the coordinates to produce molecular
    structures. Neither axis has a prescribed chemical meaning. Nearby points may
    produce similar molecules, but a small change in position can also change the
    bonding pattern.

    [Explore the interactive example](latent-space.html)

    Keep the formula fixed and move the point from A to B. Then keep point B
    fixed and switch to $\mathrm{C_4H_{10}O}$. Which change moves the hydroxyl
    group, and which change adds a carbon atom? Select **Show regions** to see
    why several different vectors can produce the same molecule in this example.


## 5. Training Generative Models with Likelihood

One way to train a probabilistic generative model is **maximum likelihood estimation**.
The idea is to adjust the model parameters so that the observed training examples are
assigned high probability (or high probability density for continuous data).

In practice, we often minimize the **mean negative log-likelihood**, the negative average
of the log probabilities or log densities assigned to the training examples. Taking
the logarithm turns a product over independent observations into a sum and makes computation easier.
A smaller loss means the model assigns higher likelihood to the observed data.

Not every generative model uses this loss explicitly. VAEs optimize a likelihood-related
lower bound, GANs use an adversarial objective, and diffusion/flow-matching models are
often trained with denoising or velocity-matching losses.

## 6. Autoregressive Models

An autoregressive model generates a sequence one element at a time. At each step,
it estimates a probability distribution for the next element based on the elements
already generated. It samples from this distribution and adds the result to the
sequence. Repeating the procedure gives a complete sample.

For proteins, each element may represent an amino-acid identity. The model predicts a
distribution over possible next residues, samples one, and repeats. Real protein language
models typically use learned contextual representations and a vocabulary covering the 20 standard amino acids
plus special tokens. The example below uses only four residues and considers only the preceding one.

??? note "Example: a basic sequential amino-acid generator"

    ```python
    import numpy as np

    amino_acids = ["A", "G", "L", "V"]

    # Invented transition probabilities for teaching.
    transitions = {
        "A": [0.10, 0.30, 0.40, 0.20],
        "G": [0.30, 0.20, 0.20, 0.30],
        "L": [0.25, 0.15, 0.40, 0.20],
        "V": [0.30, 0.20, 0.30, 0.20],
    }

    rng = np.random.default_rng(42)
    sequence = ["A"]

    for _ in range(19):
        previous = sequence[-1]
        next_residue = rng.choice(
            amino_acids, p=transitions[previous]
        )
        sequence.append(next_residue)

    print("Generated basic sequence:", "".join(sequence))
    ```

This example is a **first-order Markov chain with hand-chosen probabilities**, not a
trained protein language model. It illustrates the sampling process, but it does not
produce validated biological sequences. Try changing one row of `transitions`
(keeping its probabilities nonnegative and summing to one), and generate several
sequences using different seeds. How do the residue patterns change?

??? info "Advanced Material"

    ### Markov Chains

    A **Markov chain** is a stochastic process that describes how a system
    transitions between different states according to a set of probabilities.
    Markov chains provide a simple mathematical framework for understanding
    sequential generation in autoregressive models.

    Consider a sequence of random variables

    $$
    X_1, X_2, X_3, \ldots, X_T,
    $$

    where each variable represents the state of a system at a particular step.
    For example, in molecular applications, each state could represent an amino
    acid in a protein sequence or a token in a SMILES representation.

    #### The Markov Property

    A first-order Markov chain assumes that the probability of the next state
    depends only on the current state. This assumption is known as the
    **Markov property**.

    $$
    P(X_{t+1} \mid X_t, X_{t-1}, \ldots, X_1)
    =
    P(X_{t+1} \mid X_t).
    $$

    Consequently, once the current state is known, previous states provide
    no additional information about the probability of the next state.

    #### Transition Probability Matrix

    For a system containing $N$ possible states, the transition probabilities
    can be organized into a matrix $\mathbf{P}$.

    $$
    \mathbf{P} =
    \begin{bmatrix}
    p_{11} & p_{12} & \cdots & p_{1N} \\
    p_{21} & p_{22} & \cdots & p_{2N} \\
    \vdots & \vdots & \ddots & \vdots \\
    p_{N1} & p_{N2} & \cdots & p_{NN}
    \end{bmatrix},
    $$

    where each element represents the probability of transitioning from
    state $i$ to state $j$.

    $$
    p_{ij} = P(X_{t+1}=j \mid X_t=i).
    $$

    For a time-homogeneous Markov chain, these transition probabilities
    remain constant throughout the generation process.

    Each probability must satisfy

    $$
    0 \leq p_{ij} \leq 1,
    $$

    and each row of the transition matrix must sum to one.

    $$
    \sum_{j=1}^{N} p_{ij} = 1.
    $$


## 7. Variational Autoencoders

A **Variational Autoencoder (VAE)** combines a probabilistic encoder and a decoder [arxiv:1312.6114](https://arxiv.org/pdf/1312.6114).
Instead of assigning each input to a single latent vector, the encoder predicts a
distribution of possible latent vectors, often described by a mean and a variance.
A vector sampled from that distribution is passed to the decoder to reconstruct
the input.

Training balances two goals:

* **Reconstruction:** the decoder should recover the important features of the input.
* **Regularization:** the encoder's latent distribution should stay reasonably close
  to a simple reference distribution (the prior), usually a standard Gaussian.

The second goal is measured using the Kullback–Leibler (KL) divergence. The expected
reconstruction log-likelihood minus this divergence is the evidence lower bound (ELBO) from Day 4.
Maximizing it encourages the decoder to work with latent vectors drawn from the prior.
Unlike a conventional autoencoder, the VAE is explicitly trained to support this
sampling process.

```text
Training:   molecule --> encoder --> latent z --> decoder --> reconstruction
Generation: random z -------------------------> decoder --> new candidate
```

VAEs have been explored for molecular generation using continuous latent representations
of molecules and molecular structures.

??? info "Advanced Material"

    ### 7.1 Mathematical Formulation of Variational Autoencoders

    A Variational Autoencoder consists of two neural networks, an encoder and
    a decoder, with trainable parameters $\phi$ and $\theta$, respectively.

    #### Encoder

    Given an input vector $\mathbf{x}$ representing a molecule, the encoder
    estimates a probability distribution over the latent variables
    $\mathbf{z}$. This distribution is commonly approximated by a multivariate
    Gaussian distribution with a diagonal covariance matrix.

    $$
    q_{\phi}(\mathbf{z}\mid\mathbf{x})
    =
    \mathcal{N}\left(
    \boldsymbol{\mu},
    \operatorname{diag}(\boldsymbol{\sigma}^2)
    \right).
    $$

    The encoder produces two vectors,

    $$
    \boldsymbol{\mu}=f_{\phi}^{(\mu)}(\mathbf{x}),
    $$

    $$
    \boldsymbol{\sigma}^2=f_{\phi}^{(\sigma^2)}(\mathbf{x}),
    $$

    representing the mean and variance of each latent dimension.

    In practice, the encoder typically predicts the logarithm of the variance
    for numerical stability.

    #### Sampling and the Reparameterization Trick

    To generate a latent vector from the distribution predicted by the encoder,
    we first sample a random vector from a standard Gaussian distribution.

    $$
    \boldsymbol{\epsilon}
    \sim
    \mathcal{N}(\mathbf{0},\mathbf{I}).
    $$

    The latent vector is then calculated as

    $$
    \mathbf{z}
    =
    \boldsymbol{\mu}
    +
    \boldsymbol{\sigma}
    \odot
    \boldsymbol{\epsilon},
    $$

    where $\odot$ denotes element-wise multiplication and
    $\boldsymbol{\sigma}$ is the vector of standard deviations.

    This procedure is known as the **reparameterization trick**. It separates
    the random sampling operation from the trainable parameters, allowing
    gradients to propagate through the encoder during backpropagation.

    #### Decoder

    The decoder receives the sampled latent vector $\mathbf{z}$ and estimates
    the probability distribution of the original input.

    $$
    p_{\theta}(\mathbf{x}\mid\mathbf{z}).
    $$

    A reconstruction of the input can be obtained from the decoder output,
    which we represent schematically as

    $$
    \hat{\mathbf{x}}=g_{\theta}(\mathbf{z}).
    $$

    The objective is to reconstruct the original molecular representation
    as accurately as possible while maintaining a latent space suitable
    for generating new samples.

    #### Loss Function

    The VAE loss function consists of two contributions, the reconstruction
    loss and the regularization loss.

    $$
    \mathcal{L}_{\mathrm{VAE}}
    =
    \mathcal{L}_{\mathrm{reconstruction}}
    +
    \mathcal{L}_{\mathrm{KL}}.
    $$

    **Reconstruction loss**

    The reconstruction loss measures how accurately the decoder reconstructs
    the original input.

    $$
    \mathcal{L}_{\mathrm{reconstruction}} = -\mathbb{E}_{q_{\phi}(\mathbf{z}\mid\mathbf{x})}
    \left[ \log p_{\theta}(\mathbf{x}\mid\mathbf{z}) \right].
    $$

    For continuous molecular descriptors, a Gaussian decoder with fixed
    variance leads to a reconstruction loss proportional to the squared
    error, up to an additive constant.

    $$
    \mathcal{L}_{\mathrm{MSE}}
    = \frac{1}{D} \sum_{i=1}^{D} (x_i-\hat{x}_i)^2,
    $$

    where $D$ is the number of input features.

    For binary molecular fingerprints, a Bernoulli decoder can be used
    with a binary cross-entropy reconstruction loss.

    **Regularization loss**

    The Kullback–Leibler (KL) divergence measures how much the latent
    distribution predicted by the encoder differs from a reference
    distribution, usually a standard multivariate Gaussian.

    $$
    p(\mathbf{z})=\mathcal{N}(\mathbf{0},\mathbf{I}).
    $$

    The regularization term is defined as

    $$
    \mathcal{L}_{\mathrm{KL}} = D_{\mathrm{KL}}
    \left( q_{\phi}(\mathbf{z}\mid\mathbf{x}) \parallel p(\mathbf{z}) \right).
    $$

    For a Gaussian encoder with diagonal covariance and a standard
    Gaussian prior, this expression has an analytical solution.

    $$
    \mathcal{L}_{\mathrm{KL}} = \frac{1}{2} \sum_{j=1}^{d} \left( \mu_j^2
    + \sigma_j^2 - \log\sigma_j^2 - 1 \right),
    $$

    where $d$ is the dimensionality of the latent space.

    This term encourages the latent distributions to remain close to the
    prior, making it easier to generate new observations by sampling
    from the latent space.

    #### Evidence Lower Bound (ELBO)

    Combining both contributions gives the Evidence Lower Bound (ELBO).

    $$
    \mathrm{ELBO} = \mathbb{E}_{q_{\phi}(\mathbf{z}\mid\mathbf{x})} \left[
    \log p_{\theta}(\mathbf{x}\mid\mathbf{z}) \right]
    - D_{\mathrm{KL}} \left( q_{\phi}(\mathbf{z}\mid\mathbf{x}) \parallel
    p(\mathbf{z}) \right).
    $$

    The ELBO provides a lower bound on the logarithm of the probability
    density or probability mass assigned to the observed data.

    $$
    \log p_{\theta}(\mathbf{x}) \geq \mathrm{ELBO}.
    $$

    Training a VAE consists of maximizing the ELBO or, equivalently,
    minimizing its negative.

    $$
    \boxed{ \mathcal{L}_{\mathrm{VAE}} = -\mathrm{ELBO} }
    $$

    Both the encoder and decoder parameters are optimized through
    backpropagation.

    #### Generating New Molecules

    Once the VAE has been trained, new molecular representations can
    be generated without providing an input molecule to the encoder.

    A random latent vector is sampled directly from the prior distribution,

    $$
    \mathbf{z} \sim \mathcal{N}(\mathbf{0},\mathbf{I}),
    $$

    and passed through the trained decoder,

    $$
    \mathbf{x}_{\mathrm{new}} \sim p_{\theta}(\mathbf{x}\mid\mathbf{z}).
    $$

    Repeating this procedure with different latent vectors allows the
    model to generate diverse molecular candidates. The chemical validity
    and physical properties of the generated structures must subsequently
    be evaluated.

## 8. Generative Adversarial Networks

A **Generative Adversarial Network (GAN)** trains two networks together: a generator
and a discriminator. The generator transforms random noise into candidate samples,
while the discriminator attempts to distinguish generated samples from real data.

The discriminator learns to recognize generated examples, and the generator learns
to produce examples that the discriminator cannot easily distinguish from real ones.
Once training is complete, the generator can be used without the discriminator.

GAN training can generate realistic samples, but it can also suffer from instability or
**mode collapse**, where the generator produces insufficient diversity. GANs are useful
historical context before considering diffusion and flow-based methods that are now
prominent in geometric generative modeling.

## 9. Diffusion Models: Forward Noising and Reverse Generation

A **diffusion model** learns to reverse a process that progressively corrupts data with
noise. It consists conceptually of a **forward noising process** and a learned **reverse
generative process**.

For a discrete-time Gaussian diffusion model, a noisy sample at step $t$ can be
constructed directly from a clean example $\mathbf{x}_0$:

$$
\mathbf{x}_t
=\sqrt{\bar\alpha_t}\,\mathbf{x}_0
+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,
\qquad
\boldsymbol\epsilon\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
$$

Here, $\boldsymbol\epsilon$ is random Gaussian noise with one component for each
data coordinate. With per-step noise variances $\beta_s$, the coefficient $\bar\alpha_t=\prod_{s=1}^t(1-\beta_s)$ decreases from one toward
zero as the noise level increases. It controls how much signal from the original sample
is retained. This particular equation is used in the Python exercises below;
other diffusion models can use different noise schedules and parameterizations.

When $\bar\alpha_t$ is near one, the sample remains close to the original data. When
$\bar\alpha_t$ becomes small, the sample is dominated by noise.

```text
Forward (fixed):   clean x0 --> noisier x1 --> ... --> noise xT
Reverse (learned): noise xT --> denoise --> ... --> generated x0
```

During generation, the reverse model begins from an approximately Gaussian sample and
gradually transforms it into a sample resembling the training distribution. The reverse
transitions are **learned**, rather than being obtained by simply subtracting arbitrary
noise.

### Noise-prediction and clean-sample objectives

A common diffusion training strategy is to select a clean example, add noise at a
randomly chosen noise level, and ask the neural network to estimate the noise
that was added. The network receives the noisy sample and its noise level.
Training minimizes the mean squared difference between the true and predicted
noise. Over many examples, the network learns patterns that distinguish data
from random noise.

An alternative is to predict the **clean sample** directly. This
distinction matters for AlphaFold 3: its diffusion module is trained to take noisy atomic
coordinates and predict denoised coordinates. Its objective differs from the noise-prediction
loss used in the next exercise.

??? note "Example: visualize progressive diffusion noise"

    The objective of this exercise is to illustrate how the forward diffusion
    process gradually transforms a structured dataset into approximately
    Gaussian noise. Starting from two clearly separated clusters, we introduce
    increasing levels of Gaussian noise while progressively reducing the
    contribution of the original data. You can observe how the underlying
    structure becomes increasingly difficult to distinguish as the noise
    level increases.

    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    x0 = rng.normal(loc=[-2, 0], scale=0.35, size=(250, 2))
    x1 = rng.normal(loc=[2, 0], scale=0.35, size=(250, 2))
    clean = np.vstack([x0, x1])

    alpha_bar_values = [1.0, 0.8, 0.3, 0.01]
    # Reuse noise to compare marginal distributions. These panels are not a single Markov trajectory.
    noise = rng.normal(size=clean.shape)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), sharex=True, sharey=True)

    for ax, alpha_bar in zip(axes, alpha_bar_values):
        noisy = (
            np.sqrt(alpha_bar) * clean
            + np.sqrt(1.0 - alpha_bar) * noise
        )
        ax.scatter(noisy[:, 0], noisy[:, 1], s=8, alpha=0.5)
        ax.set_title(f"alpha_bar = {alpha_bar:.2f}")
        ax.set_xlabel("x")
        ax.set_xlim(-4, 4)
        ax.set_ylim(-3, 3)

    axes[0].set_ylabel("y")
    plt.suptitle("Forward Diffusion: Increasing Noise")
    plt.tight_layout()
    plt.savefig("forward_diffusion.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```

The two clusters above are synthetic and have no molecular meaning. They are useful
because the effect of the noise schedule can be seen clearly in two dimensions.

## 10. Practical Exercise: Train a Small Denoising Model

The preceding example only adds noise. To demonstrate **learning**, we can train a small
neural network to predict the added noise for synthetic two-dimensional data. The network
receives both the corrupted point $\mathbf{x}_t$ and the diffusion step $t$, and learns a
noise estimate $\boldsymbol\epsilon_{\theta}(\mathbf{x}_t,t)$.

After training, the model performs approximate reverse diffusion. The demonstration is
deliberately small and is **not** a molecular generator or an implementation of AlphaFold.

??? note "Example: a learned two-dimensional diffusion model (PyTorch)"

    ```python
    import torch
    import torch.nn as nn
    import matplotlib.pyplot as plt

    torch.manual_seed(42)

    # 1. Two synthetic clusters (training data)
    n = 2000
    left = torch.randn(n // 2, 2) * 0.35 + torch.tensor([-2.0, 0.0])
    right = torch.randn(n // 2, 2) * 0.35 + torch.tensor([2.0, 0.0])
    training_data = torch.cat([left, right], dim=0)

    # 2. Gaussian diffusion schedule. Array index 0 is the first noising step (mathematical t = 1).
    T = 80
    betas = torch.linspace(0.0005, 0.12, T)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    print(f"Final alpha_bar: {alpha_bars[-1].item():.4f}")

    # 3. Model input: [x_coordinate, y_coordinate, normalized_time]
    denoiser = nn.Sequential(
        nn.Linear(3, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 2),
    )
    optimizer = torch.optim.Adam(denoiser.parameters(), lr=1e-3)

    # 4. Learn to predict noise at randomly selected timesteps
    training_steps = 800
    for step in range(training_steps):
        idx = torch.randint(0, n, (256,))
        x0 = training_data[idx]
        t = torch.randint(0, T, (256,))
        epsilon = torch.randn_like(x0)

        a_bar = alpha_bars[t].unsqueeze(1)
        xt = torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * epsilon
        time_feature = (t.float() / (T - 1)).unsqueeze(1)

        predicted_noise = denoiser(torch.cat([xt, time_feature], dim=1))
        loss = ((predicted_noise - epsilon) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 200 == 0 or step + 1 == training_steps:
            print(f"Step {step + 1}: loss = {loss.item():.4f}")

    # 5. Generate samples by approximate reverse diffusion
    denoiser.eval()
    torch.manual_seed(123)  # Hold the sampling noise fixed when comparing training runs.
    with torch.no_grad():
        generated = torch.randn(500, 2)

        for t in reversed(range(T)):
            time_feature = torch.full((len(generated), 1), t / (T - 1))
            predicted_noise = denoiser(
                torch.cat([generated, time_feature], dim=1)
            )

            mean = (
                generated
                - betas[t] / torch.sqrt(1 - alpha_bars[t]) * predicted_noise
            ) / torch.sqrt(alphas[t])

            if t > 0:
                posterior_variance = (
                    betas[t] * (1 - alpha_bars[t - 1])
                    / (1 - alpha_bars[t])
                )
                generated = mean + torch.sqrt(posterior_variance) * torch.randn_like(generated)
            else:
                generated = mean

    # 6. Compare training and generated samples
    print("Fraction with x < 0:", (generated[:, 0] < 0).float().mean().item())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(training_data[:, 0], training_data[:, 1], s=5, alpha=0.3)
    axes[0].set_title("Training Distribution")
    axes[1].scatter(generated[:, 0], generated[:, 1], s=5, alpha=0.4)
    axes[1].set_title("Generated Samples")

    for ax in axes:
        ax.set_xlim(-4, 4)
        ax.set_ylim(-3, 3)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()
    plt.savefig("basic_learned_diffusion.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```

The final `alpha_bar` is close to zero, so the training distribution at the
largest noise level is approximately Gaussian. This makes starting reverse
sampling from Gaussian noise a reasonable approximation.

The network sees many noisy versions of the training points. During generation, the
learned noise estimates guide the reverse trajectory from random noise toward the data
distribution. Exact agreement is not expected: the network is small and trained for a
limited number of optimization steps. This exercise is intended to illustrate the
distinction between **adding noise** and **learning how to generate**.

## 11. Three-Dimensional Molecular Representations

For a molecule or protein with $N$ atoms, the coordinates can be collected in an
$N\times 3$ matrix $\mathbf{R}$. Each row contains the $x$, $y$, and $z$ coordinates
of one atom.

A coordinate array specifies geometry, but most arrays do not represent plausible molecules.
For example, bonded atoms must remain within a narrow range of distances.
Such constraints restrict molecular structures to a tiny fraction of coordinate space. Arbitrary
coordinate samples have unrealistic bond lengths, severe steric clashes, or incorrect
stereochemistry.

For protein modeling, a common coarse-grained representation uses the $C_\alpha$ atom of
each amino acid, while a more detailed representation retains backbone or all-atom
coordinates. A $C_\alpha$-only model cannot represent side-chain chemistry or all atomic
interactions directly.

## 12. Geometric Symmetry: Invariance and Equivariance

An isolated molecule in the absence of external fields has no preferred absolute orientation or position. Rotating or translating
it does not change its internal geometry. Two important consequences follow:

* **Invariance:** the potential energy of this system should have the same
  value before and after a global rotation or translation.
* **Equivariance:** a coordinate prediction should move and rotate consistently with
  the input structure. A predicted force should rotate with the molecule, but a
  translation should not change the force vector.

??? info "Advanced material"

    ### 1. Invariance

    A function is **invariant** under a transformation if its output remains
    unchanged when the transformation is applied to the input.

    Mathematically, this condition can be expressed as

    $$
    f(g\mathbf{x})=f(\mathbf{x}),
    $$

    where $\mathbf{x}$ represents the input and $g$ represents a transformation,
    such as a rotation or translation.

    #### Example: Invariance of Potential Energy

    Consider an isolated molecule with a potential energy of $-10$ eV.
    If we rotate the entire molecule by $90^\circ$ around the $z$-axis,
    its internal atomic distances and bond angles remain unchanged.
    Consequently, its potential energy should also remain unchanged.

    $$
    E(R\mathbf{x})=E(\mathbf{x})=-10\ \mathrm{eV},
    $$

    where $R$ is the rotation matrix applied to the coordinates of every
    atom in the molecule, and $\mathbf{x}$ represents the collection of
    atomic coordinates.

    The potential energy is therefore **invariant under rotation**.
    Similarly, translating the entire isolated molecule to another position
    in space does not change its potential energy.

    ### 2. Equivariance

    A function is **equivariant** under a transformation if transforming
    the input produces a corresponding transformation of the output.

    For a vector-valued function under rotation, this condition can be
    expressed as

    $$
    f(R\mathbf{x})=Rf(\mathbf{x}).
    $$

    This means that rotating the input before applying the function produces
    the same result as applying the function first and then rotating its
    output.

    #### Example: Equivariance of Atomic Forces

    Consider two atoms, $A$ and $B$, interacting through a harmonic
    potential described by Hooke's law.

    $$
    E(\mathbf{x}) = \frac{1}{2}k\left(\|\mathbf{x}\|-r_0\right)^2,
    $$

    where $k$ is the force constant, $r_0$ is the equilibrium bond
    distance, and $\mathbf{x}$ is the relative position vector between
    the two atoms.

    $$
    \mathbf{x}=\mathbf{r}_B-\mathbf{r}_A.
    $$

    The force acting on atom $A$ is given by

    $$
    \mathbf{F}_A(\mathbf{x}) = k\left(\|\mathbf{x}\|-r_0\right) \frac{\mathbf{x}}{\|\mathbf{x}\|}.
    $$

    Suppose that the atomic coordinates are

    $$
    \mathbf{r}_A=
    \begin{bmatrix}
    0\\
    0\\
    0
    \end{bmatrix},
    \qquad
    \mathbf{r}_B=
    \begin{bmatrix}
    1.5\\
    0\\
    0
    \end{bmatrix}
    \ \mathrm{\mathring{A}}.
    $$

    The relative position vector is therefore

    $$
    \mathbf{x}=
    \begin{bmatrix}
    1.5\\
    0\\
    0
    \end{bmatrix}
    \ \mathrm{\mathring{A}}.
    $$

    We also define the following parameters.

    $$
    k=4\ \mathrm{eV/\mathring{A}^2}, \qquad r_0=1\ \mathrm{\mathring{A}}.
    $$

    We rotate the system by $90^\circ$ around the $z$-axis using

    $$
    R=
    \begin{bmatrix}
    0 & -1 & 0\\
    1 & 0 & 0\\
    0 & 0 & 1
    \end{bmatrix}.
    $$

    To demonstrate rotational equivariance, we must verify that

    $$
    \mathbf{F}_A(R\mathbf{x}) = R\mathbf{F}_A(\mathbf{x}).
    $$

    ##### Step 1. Rotate the input and then calculate the force

    First, apply the rotation matrix to the relative position vector.

    $$
    R\mathbf{x} =
    \begin{bmatrix}
    0 & -1 & 0\\
    1 & 0 & 0\\
    0 & 0 & 1
    \end{bmatrix}
    \begin{bmatrix}
    1.5\\
    0\\
    0
    \end{bmatrix}
    =
    \begin{bmatrix}
    0\\
    1.5\\
    0
    \end{bmatrix}.
    $$

    The magnitude of the rotated vector is

    $$
    \|R\mathbf{x}\| = \sqrt{0^2+1.5^2+0^2} = 1.5.
    $$

    Now calculate the force using the rotated coordinates.

    $$
    \mathbf{F}_A(R\mathbf{x}) = k\left(\|R\mathbf{x}\|-r_0\right) \frac{R\mathbf{x}}{\|R\mathbf{x}\|}.
    $$

    Substituting the numerical values,

    $$
    \mathbf{F}_A(R\mathbf{x}) = 4(1.5-1) \frac{1}{1.5}
    \begin{bmatrix}
    0\\
    1.5\\
    0
    \end{bmatrix}.
    $$

    Therefore,

    $$
    \boxed{
    \mathbf{F}_A(R\mathbf{x})
    =
    \begin{bmatrix}
    0\\
    2\\
    0
    \end{bmatrix}
    \ \mathrm{eV/\mathring{A}}
    }
    $$

    ##### Step 2. Calculate the force and then rotate the result

    First, calculate the force using the original coordinates.

    $$
    \mathbf{F}_A(\mathbf{x})
    =
    k\left(\|\mathbf{x}\|-r_0\right)
    \frac{\mathbf{x}}{\|\mathbf{x}\|}.
    $$

    Substituting the numerical values,

    $$
    \mathbf{F}_A(\mathbf{x})
    =
    4(1.5-1)
    \frac{1}{1.5}
    \begin{bmatrix}
    1.5\\
    0\\
    0
    \end{bmatrix}
    =
    \begin{bmatrix}
    2\\
    0\\
    0
    \end{bmatrix}.
    $$

    Now apply the rotation matrix to the calculated force.

    $$
    R\mathbf{F}_A(\mathbf{x})
    =
    \begin{bmatrix}
    0 & -1 & 0\\
    1 & 0 & 0\\
    0 & 0 & 1
    \end{bmatrix}
    \begin{bmatrix}
    2\\
    0\\
    0
    \end{bmatrix}.
    $$

    Therefore,

    $$
    \boxed{
    R\mathbf{F}_A(\mathbf{x})
    =
    \begin{bmatrix}
    0\\
    2\\
    0
    \end{bmatrix}
    \ \mathrm{eV/\mathring{A}}
    }
    $$

    ##### Step 3. Verify equivariance

    Both procedures produce exactly the same result.

    $$
    \boxed{ \mathbf{F}_A(R\mathbf{x}) = R\mathbf{F}_A(\mathbf{x}) }
    $$

    This demonstrates that the force is rotationally equivariant.
    Rotating the atomic coordinates before calculating the force produces
    the same result as calculating the force first and then rotating it.

    The fundamental reason is that rotation preserves interatomic distances,

    $$
    \|R\mathbf{x}\|=\|\mathbf{x}\|,
    $$

    while transforming the direction of the relative position vector.
    Consequently, the magnitude of the force remains unchanged, and its
    direction rotates consistently with the molecular structure.


These distinctions are central in geometry-based molecular machine learning. Importantly,
**not every successful protein model hard-codes geometric equivariance into its neural
architecture**. In particular, AlphaFold 3 does not impose explicit rotation-equivariant
operations in its diffusion module; instead, its training and model formulation encourage
geometrically appropriate predictions. It is therefore important to distinguish a desired
physical symmetry from the architectural mechanism used to learn or enforce it.

??? info "Advanced material: removing rigid-body degrees of freedom"

    A collection of $N$ points in three dimensions has $3N$ Cartesian coordinates.
    Overall translation and rotation do not change internal geometry. Centering a
    structure (subtracting the mean position from each atom) removes translation,
    but not rotational freedom. Shape comparisons often additionally align two
    structures by finding a best-fit rotation. The treatment of these degrees of
    freedom depends on the model and its sampling procedure.

## 13. Python Example: Noising the $C_\alpha$ Coordinates of 3MUF

The next exercise connects diffusion mathematics to protein structure. We extract the
$C_\alpha$ coordinates of chain A from `3MUF.pdb` (also used on Day 3), center and normalize them, and add
Gaussian noise using the forward-diffusion equation. We then compare consecutive $C_\alpha$
distances before and after perturbation. Consecutive modeled atoms are not
necessarily adjacent residues in the sequence if the experimental structure
contains missing residues.

This demonstration deliberately **does not produce valid protein conformations**: it
applies generic Gaussian noise without a trained structural prior or stereochemical
constraints. The point is to visualize what a denoising model needs to learn.

??? note "Example: forward diffusion of 3MUF C-alpha coordinates"

    ```python
    from pathlib import Path
    from urllib.request import urlretrieve

    import numpy as np
    import matplotlib.pyplot as plt
    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import is_aa

    # 1. Download the file if it is not already available
    pdb_file = Path("3MUF.pdb")
    if not pdb_file.exists():
        urlretrieve(
            "https://files.rcsb.org/download/3MUF.pdb",
            str(pdb_file),
        )

    # 2. Read chain A and extract C-alpha atoms
    structure = PDBParser(QUIET=True).get_structure("3MUF", str(pdb_file))
    chain = structure[0]["A"]

    coordinates = []
    for residue in chain:
        if not is_aa(residue, standard=True) or "CA" not in residue:
            continue
        coordinates.append(residue["CA"].get_coord())

    coordinates = np.asarray(coordinates, dtype=float)
    if len(coordinates) < 2:
        raise RuntimeError("Not enough C-alpha atoms were found")
    print("C-alpha coordinate matrix:", coordinates.shape)

    # 3. Normalize to a dimensionless representation
    center = coordinates.mean(axis=0)
    scale = np.sqrt(np.mean((coordinates - center)**2))  # RMS component after centering, in Å
    if scale == 0:
        raise RuntimeError("Coordinate scale must be nonzero")
    x0 = (coordinates - center) / scale

    # 4. Add diffusion-style Gaussian noise
    rng = np.random.default_rng(42)
    alpha_bar = 0.50
    epsilon = rng.normal(size=x0.shape)
    xt = np.sqrt(alpha_bar) * x0 + np.sqrt(1 - alpha_bar) * epsilon

    # 5. Return noisy coordinates to the original distance scale
    noisy_coordinates = xt * scale + center
    original_distances = np.linalg.norm(np.diff(coordinates, axis=0), axis=1)
    noisy_distances = np.linalg.norm(np.diff(noisy_coordinates, axis=0), axis=1)

    print(f"Original mean successive modeled CA distance: {original_distances.mean():.2f} Å")
    print(f"Noisy mean successive modeled CA distance:    {noisy_distances.mean():.2f} Å")

    # 6. Plot an x-y projection, colored by residue index
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    residue_index = np.arange(len(coordinates))

    axes[0].scatter(
        coordinates[:, 0], coordinates[:, 1],
        c=residue_index, s=20, cmap="viridis"
    )
    axes[0].set_title("Original 3MUF C-alpha Coordinates")

    axes[1].scatter(
        noisy_coordinates[:, 0], noisy_coordinates[:, 1],
        c=residue_index, s=20, cmap="viridis"
    )
    axes[1].set_title("Forward-Diffused Coordinates")

    for ax in axes:
        ax.set_xlabel("x (Å)")
        ax.set_ylabel("y (Å)")
        ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    plt.savefig(f"3muf_forward_diffusion_{alpha_bar:.2f}.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```

The example uses **only the modeled $C_\alpha$ atoms**, not the ligands, waters, or
side-chain atoms. Dividing by a single scale after centering preserves shape. The added noise has standard deviation
`scale` $\times\sqrt{1-\bar\alpha_t}$ in Å per Cartesian component after rescaling. Practical models use
task-specific coordinate representations, noise schedules and geometric constraints.

## 14. Flow Matching: Learning Continuous Generative Dynamics

**Flow matching** is another approach to generative modeling. It learns a time-dependent
velocity field that transports samples from a simple reference distribution toward a
target data distribution. A sample follows an ordinary differential equation,

$$
\frac{d\mathbf{x}_t}{dt}
=\mathbf{v}_{\theta}(\mathbf{x}_t,t),
\qquad t\in[0,1].
$$

Here time runs from noise to data, so $\mathbf{x}_0$ denotes a random starting point, unlike the clean $\mathbf{x}_0$ in Section 9. Integrating the learned vector
field can produce a sample whose distribution resembles the training data at $t=1$.

During training, the model learns the direction and speed at which a point should
move at different positions and times. A simple teaching example connects a random
point $\mathbf{x}_0$ to a training point $\mathbf{x}_1$ along $\mathbf{x}_t=(1-t)\mathbf{x}_0+t\mathbf{x}_1$. The constant velocity $\mathbf{x}_1-\mathbf{x}_0$
provides a training target. The fitted field averages over possible paths at each position and time. At inference it
gradually transforms random samples into data-like samples.

Flow matching and diffusion are closely related areas of generative modeling, but they are
not identical algorithms. Diffusion is commonly framed through stochastic noising and
learned denoising, whereas flow matching learns a continuous transport vector field.
Either approach may be made conditional on a molecular or protein context $\mathbf{c}$.

For sequence-conditioned generation, the velocity also depends on the input condition,
such as a protein sequence. The same initial noise can then follow different
trajectories depending on which sequence is supplied.

## 15. Protein Structure as a Learning Problem

A protein-structure prediction model uses an amino-acid sequence to estimate a
three-dimensional structure. In simple terms, it maps the sequence to a set of
atomic coordinates.

In practice, the conditioning information may include multiple sequence alignments,
structural templates, or information about other molecular components. Protein modeling
must account for local geometry, nonlocal contacts, folding constraints, and the existence
of multiple possible conformations.

### Folding landscapes and structural ensembles

Protein folding is often illustrated as motion over a free-energy landscape. Different
conformations have different free energies, and stable or metastable conformational states
may occupy distinct basins [Science, 338, 1042-1046 (2012)].

![Energy landscape](../images/ener_surf.png){: style="width: 600px;"}

At thermal equilibrium, a conformational basin of lower free energy has a higher equilibrium population
than one of higher free energy under the same conditions. The populations depend on temperature.
This is the idea behind the Boltzmann distribution. Neither AlphaFold 2 nor
AlphaFold 3 directly provides these equilibrium populations in general.

Because proteins fluctuate in solution, a single static structure is not a full
description of protein dynamics. This distinction becomes particularly important when
interpreting multiple samples from a generative structure model.

## 16. AlphaFold: From Distance Prediction to Generative Structure Prediction

AlphaFold has evolved from predicting geometrical restraints to predicting complete
atomic structures. The three versions illustrate different ways of approaching the
same general problem: determining how specified molecular components are arranged
in three dimensions.

### AlphaFold 1: Learning residue-level geometry

AlphaFold 1 [Proteins, 87, 1141-1148 (2019); Nature, 577, 706-710 (2020)] achieved a major 
advance in the CASP13 protein-structure prediction
assessment. It predicted distributions over distances between pairs of residues
(**distograms**). These predictions were converted into restraints or potentials
used to optimize a three-dimensional protein structure. Predicting probabilities
for distances is not the same as learning to sample complete structures.

One of the major advances following AlphaFold 1 was the introduction of
Transformer-based architectures. AlphaFold 2 introduced the Evoformer, while
AlphaFold 3 further developed this approach through the Pairformer and
the incorporation of a generative diffusion model.

#### Transformers

A **Transformer** is a neural network architecture introduced by Vaswani et al.
[Adv. Neural Inf. Process. Syst., 30, 5998–6008(2017)] that uses 
a mechanism called **self-attention** to learn relationships
between different elements of an input sequence. Unlike recurrent neural networks
(RNNs), Transformers can process multiple sequence positions in parallel without
requiring a sequentially updated hidden state. Self-attention allows each element
to assign different weights to other elements according to their relevance.
This makes Transformers particularly useful for capturing long-range dependencies.
For example, in protein structure prediction, two amino acid residues that are
far apart in the sequence may be close together in three-dimensional space.
Transformer-based architectures, such as the Evoformer in AlphaFold 2 and the
Pairformer in AlphaFold 3, help capture these relationships.

### AlphaFold 2: Direct structure prediction

AlphaFold 2 [Nature, 596, 583-589 (2021)] introduced the **Evoformer**, which processes multiple sequence
alignments (MSAs) and representations of residue pairs. An MSA aligns related
protein sequences; patterns of correlated changes in these sequences can provide
clues about residues that interact in the folded protein.

A geometry-aware structure module converts the learned representations into
coordinates using residue frames and side-chain torsion angles. Recycling feeds
information from an earlier prediction back into the network to refine it.

```text
Sequence + MSA + optional templates
                 |
                 v
             Evoformer
                 |
                 v
           Structure module
                 |
                 v
         Predicted 3D structure
```

AlphaFold 2 is primarily a structure predictor. Recycling refines a prediction,
but it is not the learned denoising process used by a diffusion generator.

### AlphaFold 3: Conditional generative structure prediction

AlphaFold 3 [Nature, 630, 493-500 (2024)] extends structure prediction to complexes containing proteins, nucleic
acids, small molecules, ions, and modified residues. Its two major architectural
changes are the **Pairformer** and a **diffusion module** that directly generates
atomic coordinates.

```text
Protein / nucleic-acid / ligand / ion information
                         |
                         v
                   Input features
                (atoms and tokens)
                         |
                         v
           MSA and template processing
                         |
                         v
                Pairformer (trunk)
             single + pair representations
                         |
                         v
                Diffusion module <--- Random atomic coordinates
                 (repeated denoising)
                         |
                         v
              Predicted atomic structure
                         |
                         v
                   Confidence head
                 pLDDT, PAE, etc.
```

This diagram simplifies the information flow: the diffusion and confidence
modules also receive features from the trunk, and recycling refines the trunk
representations before coordinate sampling.

#### 1. Input representation: atoms and tokens

AlphaFold 3 needs a common representation for different types of molecules.
A standard amino acid or nucleotide is generally represented by one **token**,
whereas individual atoms serve as tokens for small molecules and modified
residues. Input features encode atom identities, chemical bonds, and reference
geometry where available.

Tokens provide a coarser level at which the network can reason about the overall
structure, while atom-level representations allow it to resolve local geometry.

#### 2. Pairformer: learning the structural context

The Pairformer replaces the Evoformer as the main processing block. AlphaFold 3
still uses evolutionary information from MSAs where available, but a smaller MSA
module transfers this information into the pair representation before the
Pairformer. Templates can also contribute structural information.

The Pairformer repeatedly updates two kinds of learned representations:

* **Single representation:** information associated with each token.
* **Pair representation:** information about relationships between pairs of tokens,
  such as possible spatial interactions.

For example, relationships between a ligand atom and several protein residues
can help the model determine a plausible binding pose. Triangular updates allow
the relationship between two tokens to be refined using information from a third
token. This helps the network reason about geometrically consistent arrangements.

The Pairformer does not itself produce the final coordinates. Its representations,
together with the input features, provide the structural context for the diffusion
module.

#### 3. Diffusion module: generating atomic coordinates

During training, Gaussian noise at different levels is added to known structures.
The diffusion module learns to recover clean atomic positions given the noisy
coordinates, the noise level, and the molecular context.

A useful simplified description of the training input is

$$
\mathbf{R}_{\sigma}
=\mathbf{R}_{\mathrm{clean}}+\sigma\boldsymbol\epsilon,
$$

where $\boldsymbol\epsilon$ is standard Gaussian noise and $\sigma$ controls its
strength. AlphaFold 3 uses its own noise schedule and directly predicts denoised
coordinates; the noise-prediction network in Section 10 illustrates a related
but different training objective.

The denoising network moves between the atom and token levels in three stages.

* An atom-level encoder processes noisy atom positions and chemical features,
  then aggregates information into tokens.
* A token-level transformer uses the learned structural context to reason about
  the overall arrangement, including long-range interactions.
* An atom-level decoder maps the updated representations back to denoised atomic
  coordinates.

At high noise levels, learning to denoise requires knowledge of the broad
arrangement of the molecular system. At low noise levels, the model learns more
about local features such as bond geometry and stereochemistry.

Unlike AlphaFold 2, this module works directly with Cartesian coordinates rather
than constructing coordinates from amino-acid-specific frames and torsion angles.
This makes it easier to accommodate chemically diverse molecules. The diffusion
module does not enforce rotation equivariance through explicit equivariant layers;
random rotations and translations are used in training to help it learn the
appropriate geometric behavior.

#### 4. Inference: from noise to a structure

Once the model is trained, the clean structure is no longer supplied. Instead:

1. The input molecular system is encoded into learned representations.
2. The initial atomic coordinates are sampled from a Gaussian distribution.
3. The diffusion module estimates cleaner coordinates using the molecular context.
4. A sampling algorithm updates the coordinates and reduces the noise level.
5. The process repeats until a candidate structure is obtained.

The same trained denoising network is used at successive noise levels.
The number and identities of the atoms are determined by the input molecular
system; the diffusion process generates their spatial arrangement.

The confidence head evaluates candidate structures using the predicted coordinates
and learned representations. Scores such as pLDDT and PAE describe local and relative confidence.
The [ranking score](https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md) also uses predicted TM-scores, disorder and clash information. It cannot establish physical stability.

### What makes AlphaFold 3 generative?

AlphaFold 3 learns a procedure for sampling atomic coordinates conditioned on the
specified molecular system. Schematically, this can be written as

$$
\mathbf{R}\sim p_{\theta}(\mathbf{R}\mid\mathbf{c}),
$$

where $\mathbf{c}$ includes the molecular identities, sequences, and other context.
The model need not provide an explicit, evaluable probability density to sample
from it.

For the same input, different initial random coordinates or sampling trajectories
can lead to different structural predictions. The key distinction is the learned reverse diffusion process.
AlphaFold 2 can also yield different predictions when its inputs or sampling settings vary.

Nevertheless, **AlphaFold 3 is a structure-prediction system with a conditional
generative mechanism**, not a model that invents new protein sequences or ligand
identities. RFdiffusion, discussed in Section 17, uses a related generative principle for
a different scientific task: proposing new protein backbones.

### Important limitations

Multiple samples produced with different random seeds should **not** automatically be
interpreted as a Boltzmann-weighted or equilibrium conformational ensemble. AlphaFold 3
primarily models structures represented in its training data, and its authors explicitly
caution that repeated sampling does not recover the physical solution ensemble. Generated
structures may also be confidently ordered in regions that are actually disordered, or may
miss biologically relevant conformational states.

Consequently, generative sampling must be distinguished from molecular dynamics,
statistical-mechanical sampling, and experimental characterization of conformational
distributions.

For the original architecture, see Figures 1 and 2 of
[Abramson et al. (2024)](https://doi.org/10.1038/s41586-024-07487-w) and the
[EMBL-EBI AlphaFold 3 training materials](https://www.ebi.ac.uk/training/online/courses/alphafold/alphafold-3-and-alphafold-server/introducing-alphafold-3/how-does-alphafold-3-work/).

### The AlphaFold 2 ecosystem

**ColabFold** makes AlphaFold-style structure prediction more accessible and uses MMseqs2
for rapid homology searches. It is well suited for notebook demonstrations and workflows
in which obtaining the MSA efficiently is important.

**AlphaFold-Multimer** extends AlphaFold 2 to protein complexes and places particular
emphasis on predicting the arrangement of interacting chains and their interfaces.

**AlphaPulldown** builds workflows for screening potential protein-protein interactions
with AlphaFold-based models. It is particularly relevant to batch processing, dataset
preparation, and high-performance computing.

**[AlphaFold Unmasked](https://pubmed.ncbi.nlm.nih.gov/39379372/)** extends AlphaFold 2-related approaches to incorporate resolved
experimental structure information and to fill missing structural regions through
inpainting. Structural inpainting is closely related to conditional completion, though the
use of a reconstruction or completion task does not automatically mean the model is a
diffusion generator.

These tools expand the use cases of AlphaFold 2, but should be distinguished from methods
specifically trained for generative structure sampling.

## 17. RFdiffusion: Generative Design of Protein Backbones

**RFdiffusion** provides a direct example of generative modeling for proteins. It adapts
the RoseTTAFold structure-prediction framework to a diffusion process capable of sampling
**new protein backbones**, including structures conditioned on design constraints.

During training, protein structures are corrupted by noise. The model learns to denoise
these representations and, during generation, begins from random structural states and
constructs protein-like backbones iteratively.

The condition could specify a target-binding surface, a structural motif, a
topology, or symmetry requirements. The model aims to sample a backbone
compatible with the condition rather than predicting the fold of a fixed sequence.

```text
Noise + optional design constraints
                  |
                  v
        RFdiffusion model
                  |
                  v
     Iterative backbone denoising
                  |
                  v
        New protein backbone
                  |
                  v
      Sequence design / testing
```

The original RFdiffusion formulation models residue-level rigid-body frames, including
positions and orientations, rather than merely adding independent coordinate noise to
$C_\alpha$ positions. Designed backbones may subsequently be assigned amino-acid sequences
using tools such as **ProteinMPNN**, after which structure prediction and experimental
characterization can be used to assess the design.

RFdiffusion therefore illustrates a different scientific objective from conventional
AlphaFold structure prediction: instead of asking how a **specified protein sequence**
folds, it can propose a **new structural design** compatible with chosen constraints.

## 18. SimpleFold and Flow-Based Protein Structure Prediction

**SimpleFold** is a protein-folding approach that uses a generative **flow-matching
objective** with general-purpose transformer blocks. In contrast to architectures centered
on specialized pair-representation and triangular-update machinery, SimpleFold explores
whether a comparatively general transformer design can perform competitive structure
prediction through a learned generative flow.

Starting from random coordinates, SimpleFold learns how to move atoms toward
a plausible protein structure. The supplied sequence guides the direction of
this movement. Integrating the learned velocity field produces a structural
sample.

SimpleFold is a useful comparison to AlphaFold 3 because it demonstrates that
**conditional generative structure prediction** need not be implemented only through
discrete-time diffusion. AlphaFold 3 uses a continuous noise scale with discrete sampling steps. SimpleFold also motivates discussion of
alternative architectural designs and the challenge of predicting structural ensembles.

The following comparison is particularly useful for students:

| Model | Primary task | Central architectural idea | Generative mechanism |
|:--|:--|:--|:--|
| AlphaFold 1 | Protein structure prediction | Learned geometrical restraints | Optimization of a learned potential |
| AlphaFold 2 | Protein structure prediction | Evoformer and structure module | Direct coordinate prediction with recycling |
| AlphaFold 3 | Biomolecular complex prediction | Pairformer and coordinate diffusion module | Conditional diffusion |
| RFdiffusion | De novo protein-backbone design | RoseTTAFold-derived denoising | Diffusion-based generation |
| SimpleFold | Protein structure prediction | General-purpose transformer | Flow matching |

This classification describes the main scientific roles of the systems and should not be
interpreted as implying that all their architectures or sampling objectives are
equivalent.

## 19. Protein-Structure Prediction and Protein Design

Several related tasks are often grouped together under the broad term **protein
modeling**, but they involve different inputs and outputs.

**Structure prediction** seeks the structure corresponding to a sequence and relevant
context.

**Inverse folding or sequence design** seeks sequences compatible with a desired
structure.

**De novo backbone generation** produces a new structural candidate from a learned model,
often conditioned on a functional motif or target.

```text
Structure prediction:    sequence + context --> structure
Inverse folding:         target structure   --> candidate sequence
Backbone generation:     noise + constraints --> new backbone
```

An end-to-end design workflow might therefore involve backbone generation, sequence
assignment, structural validation, and experimental assessment. A model that predicts the
structure of a proposed sequence may be very useful in such a workflow without itself
being the generator of the sequence or backbone.

## 20. Evaluating Predictive and Generative Protein Models

The evaluation of structure-prediction models and generative-design models overlaps, but
their main questions differ. In prediction, we may ask whether the proposed coordinates
resemble a reference experimental structure. In design, we must also ask whether the new
structure is plausible, diverse, novel, functionally appropriate, and experimentally
realizable.

### Structural similarity and geometrical quality

For two sets of $N$ corresponding atoms, after superposition by translation and proper rotation, a basic structural error is the **root-mean-square
deviation**,

$$
\mathrm{RMSD}
=\sqrt{
\frac{1}{N}
\sum_{i=1}^{N}
\left\|
\mathbf{r}_i-\hat{\mathbf{r}}_i
\right\|_2^2
}.
$$

RMSD depends on the atom mapping and alignment procedure. Other structural similarity
measures, such as **TM-score**, are often useful because they account for protein-length
and fold-similarity considerations differently.

A generated structure should also be checked for reasonable bond lengths and angles,
steric clashes, stereochemical consistency, and physically plausible interfaces. For a
coarse-grained $C_\alpha$ backbone, adjacent $C_\alpha$ separations are a useful initial
diagnostic, but they are not sufficient to establish structural validity.

### Accuracy metrics: comparing predictions with reference structures

**Structural accuracy** is measured by comparing predicted coordinates with a suitable
reference, typically an experimentally determined structure. It is distinct from the
**confidence estimates** that AlphaFold generates without access to a reference.

#### Local Distance Difference Test (lDDT)

The **local distance difference test (lDDT)** assesses whether local interatomic
distances are preserved in the prediction. Unlike RMSD, it does not require global
superposition.

Select nearby atom pairs in the reference structure and compare their distances
with those in the prediction. For each of the four thresholds (0.5, 1, 2 and 4 Å),
compute the fraction of pairs whose absolute distance error is below that threshold.
Average the four fractions to obtain the score. Full lDDT implementations specify
atom selection and additional evaluation rules.

The score ranges from zero to one, with larger values indicating better agreement.
It is useful for assessing local structural accuracy without allowing a global
rotation or translation to affect the result.

#### TM-score and RMSD

**TM-score** assesses overall structural similarity after alignment and applies a
protein-length-dependent normalization. Higher values indicate greater structural
agreement. **RMSD** is the square root of the mean squared distance between corresponding atoms after alignment.
It is reported in Å and is sensitive to outliers, atom selection and the alignment procedure.
Neither metric measures thermodynamic stability or biological function.

### AlphaFold confidence estimates: no reference structure required

AlphaFold also predicts **confidence metrics** that estimate the likely quality of
its own structure predictions. These are especially valuable when an experimental
reference is unavailable, but their values are not experimentally measured errors.

#### Predicted lDDT (pLDDT)

**pLDDT** estimates local structural accuracy. AlphaFold 2 reports it per
residue, whereas AlphaFold 3 provides per-atom estimates. It is conventionally
reported on a scale from **0 to 100**, with larger values indicating higher confidence.
For AlphaFold 2 protein residues, a common rule of thumb is

| pLDDT score | Typical interpretation |
| :-- | :-- |
| 90–100 | Very high local confidence |
| 70 to <90 | Confident local structure |
| 50 to <70 | Low local confidence; interpret cautiously |
| Below 50 | Very low confidence; may reflect disorder or modeling difficulty |

These ranges are heuristics, not guarantees of accuracy. A residue with high
pLDDT can still belong to a domain whose placement relative to another domain
is uncertain. Conversely, low pLDDT does not by itself prove intrinsic disorder.

**Important:** pLDDT estimates local agreement. Calculating the corresponding lDDT requires a
reference structure. In many AlphaFold 2 PDB files, pLDDT is stored in the
temperature-factor (`B-factor`) field. This convention must **not** be applied
to an experimental PDB file such as `3MUF.pdb`, where B factors describe atomic displacement or disorder.

#### Predicted Aligned Error (PAE)

**PAE** is predicted aligned error in Å. In the [AlphaFold 3 output array](https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md), entry $(i,j)$ estimates the positional error of token $j$
when the predicted and reference structures are aligned using the frame of
token $i$. In simple terms, if we align one part of
the structure, PAE tells us how uncertain the position of another part is.

At inference, the confidence head predicts this error without having access to
an experimental reference.

PAE is a matrix and can be asymmetric, so $\mathrm{PAE}_{ij}$ need not equal
$\mathrm{PAE}_{ji}$. Low PAE within a domain but high PAE between domains
suggests that the individual domains may be reliable while their relative
orientation remains uncertain. PAE should not be confused with an interatomic
distance matrix or with an error computed from experimental coordinates.

#### Predicted TM-score (pTM) and interface pTM (ipTM)

**pTM** estimates confidence in the global fold and relative arrangement of
structural regions, on a scale from **0 to 1**. For molecular complexes,
**ipTM** estimates confidence in the relative positioning of different chains
or molecular components across interfaces. Both are model predictions;
they are different from a reference-based TM-score.

An interface with high ipTM can be structurally plausible without being a
biologically relevant interaction. Binding affinity, thermodynamic stability,
and function require additional evidence. For short chains, interpret pTM and ipTM with care.
The paper discusses **predicted distance error (PDE)**. The standard AlphaFold 3 output files include PAE
and confidence summaries for individual chains and chain pairs. Check which quantities your software exports.

#### Summary of common structural metrics

| Metric | Requires a reference? | Scale | Main question |
| :-- | :-- | :-- | :-- |
| RMSD | Yes | Å; lower is better | How far apart are aligned coordinates? |
| lDDT | Yes | 0–1; higher is better | Are local distances reproduced? |
| TM-score | Yes | Approximately 0–1; higher is better | Is the overall fold similar? |
| pLDDT | No | 0–100; higher is better | How reliable is the local geometry? |
| PAE | No | Å; lower is better | How certain is the relative placement? |
| pTM | No | 0–1; higher is better | How reliable is the global arrangement? |
| ipTM | No | 0–1; higher is better | How reliable is the predicted interface? |

??? note "Example: interpreting pLDDT and PAE with synthetic data"

    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    # Two hypothetical domains, each containing 40 residues.
    # These values are invented to illustrate the metrics.
    n_residues = 80
    plddt = np.full(n_residues, 92.0)
    plddt[35:45] = 65.0  # A less certain linker region

    # Low within-domain PAE, high between-domain PAE.
    pae = np.full((n_residues, n_residues), 18.0)
    pae[:40, :40] = 2.0
    pae[40:, 40:] = 2.0
    np.fill_diagonal(pae, 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(np.arange(1, n_residues + 1), plddt)
    axes[0].set_ylim(0, 100)
    axes[0].set_xlabel("Residue index")
    axes[0].set_ylabel("pLDDT")
    axes[0].set_title("Illustrative local confidence")

    image = axes[1].imshow(
        pae, origin="lower", extent=(0.5, n_residues + 0.5, 0.5, n_residues + 0.5), cmap="viridis", vmin=0, vmax=20
    )
    axes[1].set_xlabel("Evaluated residue j")
    axes[1].set_ylabel("Aligned-on residue i")
    axes[1].set_title("Illustrative PAE (Å)")
    fig.colorbar(image, ax=axes[1], label="Expected aligned error (Å)")

    plt.tight_layout()
    plt.savefig("alphafold_confidence_example.png", dpi=300,
                bbox_inches="tight")
    plt.show()
    ```

In this hypothetical example, most residues have high local confidence, but
the two domains have a high predicted error in their relative placement.
This illustrates why **pLDDT and PAE should be interpreted together**.
For real predictions, read the confidence arrays from the corresponding
AlphaFold output files rather than constructing them as shown here.

### Generative quality

**Validity** asks whether generated structures satisfy chemical and geometric constraints.
**Diversity** asks whether repeated samples explore distinct solutions. **Novelty** asks
whether samples differ meaningfully from known or training structures. **Conditional
consistency** asks whether the output satisfies its specified motif, interface, or target
requirements. **Functional performance** asks whether the designed object actually carries
out the desired biological role.

Model-provided confidence scores, including AlphaFold's pLDDT-related predictions, are
useful diagnostics of expected structural accuracy under the model's assumptions. They are
**not** direct measures of binding affinity, thermodynamic stability, experimental
function, or the probability that a de novo design will succeed in the laboratory.

??? info "Advanced material: Why many generated structures do not form a thermodynamic ensemble"

    At thermal equilibrium, the relative populations of different conformations
    depend on their free energies and the temperature. For two basins with molar free energies $G_A$ and $G_B$ at fixed temperature and pressure, $P_A/P_B=\exp[-(G_A-G_B)/(RT)]$, where $R$ is the gas constant.

    A generative model samples from its learned distribution. Unless it has
    been trained or constrained to reproduce equilibrium statistics, its sample
    frequencies need not reflect physical equilibrium populations. This is why
    multiple AlphaFold 3 predictions should not automatically be treated as an
    equilibrium ensemble.

## 21. Practical Exercises and Discussion Questions

### Exercise A: Prediction or generation?

Classify the role of machine learning in the following applications and justify your
answer in one or two sentences:

1. Predict aqueous solubility from molecular descriptors.
2. Predict a structure from a specified protein sequence using AlphaFold 2.
3. Generate a new protein backbone with RFdiffusion under a motif constraint.
4. Produce atomic coordinates from the AlphaFold 3 diffusion module.
5. Generate new amino-acid sequences using an autoregressive language model.
6. Evaluate the expected quality of a proposed protein structure with a confidence model.

??? note "Suggested interpretation"

    The first, second, and sixth examples concern **prediction or evaluation**.
    The third and fifth concern **generation**. The fourth uses a **conditional
    generative mechanism within a structure-prediction system**. The key
    distinction is between the scientific task and the mechanism used.

### Exercise B: Limiting cases of the diffusion equation

Starting from

$$
\mathbf{x}_t
=\sqrt{\bar\alpha_t}\,\mathbf{x}_0
+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,
$$

explain what happens as $\bar\alpha_t\rightarrow 1$ and as $\bar\alpha_t\rightarrow 0$.

??? note "Suggested solution"

    If $\bar\alpha_t\rightarrow 1$, then $\mathbf{x}_t\rightarrow\mathbf{x}_0$.
    The data are almost unchanged.

    If $\bar\alpha_t\rightarrow 0$, then $\mathbf{x}_t\rightarrow\boldsymbol\epsilon$.
    Information about the original example is largely lost.

    This intuition assumes the data have been represented and scaled
    appropriately for the chosen Gaussian noise process.

### Exercise C: Protein coordinate perturbation

Using the 3MUF example, change `alpha_bar` to `1.0`, `0.9`, `0.5`, and `0.1`.
Rerun the cell for each value with the same random seed. The filename includes `alpha_bar` so you can compare all four plots.

1. Record the mean distance in Å between successive modeled $C_\alpha$ atoms. Check that `alpha_bar=1.0` recovers the original distances.
2. Compare the coordinate plots at each noise level.
3. Why does the geometry rapidly cease to resemble a valid protein?
4. What extra structural knowledge would a trained denoiser need?

??? note "Suggested interpretation"

    When `alpha_bar = 1`, the original structure is recovered exactly up to
    numerical precision. As `alpha_bar` decreases, the random displacements
    disrupt the regular spacing and spatial arrangement of the backbone.
    Consecutive $C_\alpha$ atoms in an ordinary protein chain are typically
    about 3.8 Å apart, although missing residues can cause longer distances
    between successive modeled atoms.

    A trained denoiser needs to learn both local geometry and the longer-range
    relationships that determine protein folds. For all-atom generation,
    bond angles, stereochemistry, and steric clashes also matter. The noisy
    structures here are numerical perturbations, not physical conformations.

### Exercise D: Conditional structure modeling

Suppose a model is asked to produce a protein that binds a known target. Identify possible
conditioning variables and propose at least two independent ways to assess the generated
candidate. Explain why a high predicted confidence score alone is insufficient to
establish successful binding.

??? note "Suggested interpretation"

    Possible conditions include the target structure, a desired binding region,
    and a structural motif that the designed protein should contain.

    A candidate can be assessed computationally by checking backbone geometry,
    steric clashes, and the predicted interface after sequence design. Binding
    assays and structural experiments can then provide independent evidence
    of binding and the actual molecular arrangement.

    A confidence score estimates structural accuracy, not the binding affinity
    or the probability of experimental success.

### Exercise E: Learn and sample from a distribution

Run the two-dimensional denoising example in Section 10.

1. Compare the training and generated point clouds. Are both clusters recovered?
2. Set `training_steps` to `100`, `800` and `1600` in turn. Rerun the entire cell each time with both seeds fixed.
   Record the final mini-batch loss and the fraction of generated points with a negative first coordinate. Compare the spread within each cluster.
3. Keep the trained model fixed and change only the sampling seed (`123`) immediately before
   the block that initializes `generated`. Rerun the sampling and plotting blocks. Does the model return the same points?
4. Explain why the forward-noising example in Section 9 is not a learned
   generator, while this example is.

??? note "Suggested interpretation"

    The model should learn the two-cluster pattern, though the generated samples
    may differ in spread, position, or relative cluster size. Roughly half should have a negative first coordinate. More training may
    improve the result, but the final mini-batch loss is noisy and a lower value alone does not establish
    better sample quality.

    Changing the sampling seed changes the generated points without changing
    what the network has learned. The reverse process is guided by a trained
    denoiser, unlike the forward process, which only adds noise.

### Exercise F: Why is AlphaFold 3 generative?

Imagine providing AlphaFold 3 with a protein sequence and a specified ligand.

1. What information is fixed by the input, and what is generated?
2. What is the role of the Pairformer? Does it generate atomic coordinates?
3. What is the role of the diffusion module during training and inference?
4. If five different structures are sampled, can their relative frequency be
   interpreted as an equilibrium population? Explain.
5. How would the scientific task change if RFdiffusion were used instead to
   design a new protein backbone around a binding motif?

??? note "Suggested interpretation"

    The input determines the molecular components and their atom identities.
    The Pairformer builds representations of tokens and their relationships.
    The diffusion module learns to recover clean coordinates from noisy
    structures during training. During inference, it generates coordinates
    from noise using those learned representations as conditions.

    Multiple samples need not reproduce physical conformational populations.
    RFdiffusion can instead propose a new backbone to satisfy design constraints,
    rather than predicting the structure of a specified protein sequence.

### Exercise G: Interpreting AlphaFold confidence

Run the synthetic pLDDT and PAE example in Section 20.

1. Which residues have the lowest local confidence?
2. Why can both domains have high pLDDT while the between-domain PAE is high?
3. Change the between-domain PAE from `18.0` to `3.0`. What changes in your
   interpretation, even though the pLDDT values remain the same?

??? note "Suggested interpretation"

    The linker (residues 36–45) has lower local confidence. The domains can
    each be modeled accurately while their relative orientation is uncertain.
    Reducing between-domain PAE implies more confidence in their relative
    placement, but it does not establish that the prediction is correct or
    that the protein is biologically functional.

## 22. Computational Considerations and HPC Workflows

Large protein structure models often separate sequence processing, database searches,
neural-network inference, and downstream analysis into distinct computational stages. For
some AlphaFold 2-based workflows, generating multiple sequence alignments can be CPU- and
I/O-intensive, while the structure-inference stage benefits from GPUs.

```text
Protein sequences / molecular components
                  |
                  v
      Data preparation and, when needed,
      sequence search / MSA generation
                  |
                  v
           Model features
                  |
                  v
     Accelerator-based model inference
                  |
                  v
       Predicted/generated structures
                  |
                  v
      Validation and downstream analysis
```

On an HPC system, computational planning should account for model weights, software
environments, database storage, temporary files, GPU memory, job scheduling, and the
number of independent prediction or generation jobs. Different tools have different
requirements: an AlphaFold 2/ColabFold workflow may depend heavily on MSA preparation,
whereas some newer models reduce that dependency.

The Python examples in this chapter demonstrate mathematical operations and lightweight
training principles; they do **not** require running the full AlphaFold 3 or RFdiffusion
models.

## 23. Summary

A generative model learns statistical structure from observed data and uses it to produce
samples. Some models provide explicit probability densities, while others define implicit
sampling mechanisms. Conditioning makes it possible to generate structures that depend on
sequences, molecules, target properties, or geometric constraints.

Autoregressive models generate sequences step by step, VAEs sample from latent-variable
models, GANs learn through an adversarial objective, diffusion models reverse a noising
process, and flow matching learns continuous transport between distributions. For
molecular structures, the validity of generated coordinates and the treatment of
rotational and translational symmetry are central concerns.

The AlphaFold family highlights the difference between a **scientific task** and the
**generative mechanism used to perform it**. AlphaFold 2 is primarily a
structure-prediction system, AlphaFold 3 uses diffusion-based coordinate generation for
conditional biomolecular structure prediction, and RFdiffusion is designed to generate new
protein backbones. SimpleFold shows how flow matching can also be applied to protein
structure modeling.

The major practical lesson is that producing a plausible structure is not equivalent to
establishing chemical validity, physical equilibrium, biological function, or experimental
success. Generative modeling is a powerful approach for proposing and exploring
candidates, but careful evaluation remains essential.

## References and Suggested Reading

The following references cover both the foundational generative-model methods and the
protein structure models discussed in the chapter.

1. Kingma, D. P. and Welling, M. **Auto-Encoding Variational Bayes** (2014).
   [arXiv:1312.6114](https://arxiv.org/abs/1312.6114).
2. Goodfellow, I. et al. **Generative Adversarial Nets** (2014).
   [arXiv:1406.2661](https://arxiv.org/abs/1406.2661).
3. Ho, J., Jain, A. and Abbeel, P. **Denoising Diffusion Probabilistic Models** (2020).
   [arXiv:2006.11239](https://arxiv.org/abs/2006.11239).
4. Lipman, Y. et al. **Flow Matching for Generative Modeling** (2023).
   [arXiv:2210.02747](https://arxiv.org/abs/2210.02747).
5. Senior, A. W. et al. **Improved protein structure prediction using potentials from
   deep learning**. *Nature* 577, 706–710 (2020).
   [DOI](https://doi.org/10.1038/s41586-019-1923-7).
6. Jumper, J. et al. **Highly accurate protein structure prediction with AlphaFold**.
   *Nature* 596, 583–589 (2021). [DOI](https://doi.org/10.1038/s41586-021-03819-2).
7. Mirdita, M. et al. **ColabFold: making protein folding accessible to all**.
   *Nature Methods* 19, 679–682 (2022).
   [DOI](https://doi.org/10.1038/s41592-022-01488-1).
8. Watson, J. L. et al. **De novo design of protein structure and function with
   RFdiffusion**. *Nature* 620, 1089–1100 (2023).
   [DOI](https://doi.org/10.1038/s41586-023-06415-8).
9. Abramson, J. et al. **Accurate structure prediction of biomolecular interactions
   with AlphaFold 3**. *Nature* 630, 493–500 (2024).
   [DOI](https://doi.org/10.1038/s41586-024-07487-w).
10. Wang, Y. et al. **SimpleFold: Folding Proteins is Simpler than You Think**.
    *ICLR 2026*. [arXiv:2509.18480](https://arxiv.org/abs/2509.18480).
11. Mariani, V. et al. **lDDT: a local superposition-free score for comparing protein
    structures and models using distance difference tests**. *Bioinformatics* 29,
    2722–2728 (2013). [DOI](https://doi.org/10.1093/bioinformatics/btt473).
12. Google DeepMind. **AlphaFold 3 output and confidence metrics**.
    [Official documentation](https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md).
13. EMBL-EBI. **AlphaFold training: interpreting predicted structure confidence**.
    [Training materials](https://www.ebi.ac.uk/training/online/courses/alphafold/).

For specialized AlphaFold-Multimer, AlphaPulldown, and AlphaFold Unmasked
applications, consult their corresponding papers and official documentation.

??? info "Advanced material: score-based diffusion"

    The **score** $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$ describes how the log density of noisy samples changes as a point
    moves through coordinate space. Where nonzero, it points locally toward
    regions of higher probability density.

    A score-based model learns this quantity for noisy data at different noise
    levels. The learned score can then be used to guide reverse-time sampling.

??? info "Advanced material: conditional denoising"

    A conditional denoiser receives a noisy sample, a noise level, and the
    condition (for example, molecular identities and a protein sequence).

    It may learn to predict either the added noise or the clean coordinates.
    These are related but distinct parameterizations. The basic diffusion
    example uses noise prediction, whereas AlphaFold 3 predicts denoised
    atomic coordinates directly.

