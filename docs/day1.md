# Mathematics for Machine Learning

## 1. Linear Algebra

Linear algebra forms the mathematical foundation of machine learning. Data, model parameters, neural 
network activations, and transformations are typically represented using vectors and matrices.

### Topics

- Scalars, vectors, and matrices
- Matrix multiplication
- Dot products
- Norms and distances
- Eigenvalues and eigenvectors
- Tensor operations

### Example: Vector Operations in PyTorch

??? note "Example"

    ```python
    import torch
    import numpy as np

    # VECTOR OPERATIONS WITH PYTORCH AND NUMPY

    # Create vectors with PyTorch
    x_torch = torch.tensor([1.0, 2.0, 3.0])
    y_torch = torch.tensor([4.0, 5.0, 6.0])

    # Create vectors with NumPy
    x_numpy = np.array([1.0, 2.0, 3.0])
    y_numpy = np.array([4.0, 5.0, 6.0])

    # DOT PRODUCT
    # Mathematical expression:
    # x · y = Σ_i x_i y_i

    # PyTorch version
    dot_product_torch = torch.dot(x_torch, y_torch)

    # NumPy version
    dot_product_numpy = np.dot(x_numpy, y_numpy)

    print("PyTorch dot product:", dot_product_torch)
    print("NumPy dot product:", dot_product_numpy)

    # VECTOR NORM
    # Euclidean norm:
    # ||x|| = sqrt(Σ_i x_i²)

    # PyTorch version
    norm_torch = torch.linalg.vector_norm(x_torch)

    # NumPy version
    norm_numpy = np.linalg.norm(x_numpy)

    print("\nPyTorch vector norm:", norm_torch)
    print("NumPy vector norm:", norm_numpy)
    ```

Use NumPy for scientific computing and preprocessing. PyTorch tensors are useful
for GPU acceleration, automatic differentiation, and deep learning models.

### Matrix Multiplication Example

??? note "Example"

    ```python
    import torch
    import numpy as np

    # MATRIX MULTIPLICATION WITH PYTORCH AND NUMPY

    # Create matrices with PyTorch
    A_torch = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    B_torch = torch.tensor([
        [5.0, 6.0],
        [7.0, 8.0]
    ])

    # Create matrices with NumPy
    A_numpy = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    B_numpy = np.array([
        [5.0, 6.0],
        [7.0, 8.0]
    ])

    # MATRIX MULTIPLICATION
    # Mathematical expression:
    # C = AB
    # C_ij = Σ_k A_ik B_kj

    # PyTorch version
    C_torch = torch.matmul(A_torch, B_torch)

    # NumPy version
    C_numpy = np.matmul(A_numpy, B_numpy)

    # Alternative NumPy syntax
    C_numpy_alt = A_numpy @ B_numpy

    print("PyTorch matrix multiplication:")
    print(C_torch)

    print("\nNumPy matrix multiplication:")
    print(C_numpy)

    print("\nNumPy matrix multiplication using @ operator:")
    print(C_numpy_alt)
    ```

PyTorch can take advantage of Graphics Processing Units (GPUs), which are specialized processors designed to 
perform large numbers of numerical operations in parallel. GPUs are particularly efficient for workloads 
involving matrix and tensor computations, such as the matrix multiplications, vector operations, and 
convolutions commonly used in deep learning. Because thousands of GPU cores can execute arithmetic operations 
simultaneously, tasks such as matrix-matrix multiplication can be performed much faster on a GPU than on a 
CPU for large matrices. For small inputs, transferring the data can take longer than the calculation.

??? note "Example"

    ```python
    import torch
    import time

    # Matrix-Matrix Multiplication: CPU vs GPU

    # Matrix dimensions
    N = 10000

    print(f"Creating two {N} x {N} matrices...")

    # Create matrices on CPU
    A_cpu = torch.randn(N, N, dtype=torch.float32)
    B_cpu = torch.randn(N, N, dtype=torch.float32)

    # Warm up the CPU 
    torch.matmul(A_cpu, B_cpu)
    print("\nPerforming matrix multiplication on CPU...")
    start_cpu = time.perf_counter()
    C_cpu = torch.matmul(A_cpu, B_cpu)
    end_cpu = time.perf_counter()
    cpu_time = end_cpu - start_cpu
    print(f"CPU time: {cpu_time:.4f} seconds")

    # GPU Multiplication
    if torch.cuda.is_available():

        device = torch.device("cuda")

        print(f"\nUsing GPU: {torch.cuda.get_device_name(0)}")

        # Copy matrices to GPU
        A_gpu = A_cpu.to(device)
        B_gpu = B_cpu.to(device)

        # Warm-up run
        torch.matmul(A_gpu, B_gpu)
        torch.cuda.synchronize()

        print("Performing matrix multiplication on GPU...")

        start_gpu = time.perf_counter()
        C_gpu = torch.matmul(A_gpu, B_gpu)
        # Wait until GPU finishes
        torch.cuda.synchronize()
        end_gpu = time.perf_counter()
        gpu_time = end_gpu - start_gpu
        print(f"GPU time: {gpu_time:.4f} seconds")
        print(f"Speedup: {cpu_time / gpu_time:.2f}x")

        # Verify correctness
        C_gpu_cpu = C_gpu.cpu()

        max_difference = torch.max(
            torch.abs(C_cpu - C_gpu_cpu)
        )

        print(f"Maximum difference: {max_difference:.6e}")

    else:
        print("\nCUDA GPU not available.")
    ```

### Singular Value Decomposition (SVD)

Singular Value Decomposition (SVD) is one of the most important matrix factorization techniques in linear algebra and machine 
learning. It decomposes a matrix into orthogonal components and reveals its intrinsic geometric structure.

Given a matrix $A \in \mathbb{R}^{m \times n}$, the Singular Value Decomposition is:

$$
A = U \Sigma V^T
$$

where:

- $U\in\mathbb{R}^{m\times m}$ is orthogonal, with the left singular vectors as columns.
- $\Sigma\in\mathbb{R}^{m\times n}$ has the singular values on its main diagonal and zeros elsewhere.
- $V\in\mathbb{R}^{n\times n}$ is orthogonal, with the right singular vectors as columns.

The singular values are always non-negative and are usually ordered from largest to smallest:
$\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_{\min(m,n)} \geq 0$,
with exactly $r=\operatorname{rank}(A)$ positive singular values.

#### Geometric Interpretation

SVD can be interpreted as a sequence of geometric transformations:

1. Rotate or reflect the input using $V^T$.
2. Scale along orthogonal directions using $\Sigma$, dropping or adding coordinates as needed.
3. Rotate or reflect the result using $U$.

For a column-centered data matrix with samples in rows, the columns of $V$ are the principal directions of variation.

#### Applications in Machine Learning

SVD is widely used in machine learning and scientific computing:

- Dimensionality reduction
- Principal Component Analysis (PCA)
- Noise reduction and denoising
- Recommender systems
- Compression of large matrices
- Latent semantic analysis in natural language processing

#### Low-Rank Approximation

A matrix can be approximated using only the largest singular values:

$$
A_k = U_k \Sigma_k V_k^T
$$

where $k < r$. Retain the first $k$ columns of $U$ and $V$ and the leading $k \times k$ block of $\Sigma$.

This produces the best rank-$k$ approximation of the matrix in the least-squares sense.

#### Example: Singular Value Decomposition in Python

??? note "Example"

    ```python
    import numpy as np
    import torch

    # MATRIX FOR SVD
    A_numpy = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0]
    ])

    A_torch = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0]
    ])

    # NUMPY SVD
    U_numpy, S_numpy, VT_numpy = np.linalg.svd(A_numpy)

    print("NumPy SVD")
    print("\nU matrix:")
    print(U_numpy)

    print("\nSingular values:")
    print(S_numpy)

    print("\nV^T matrix:")
    print(VT_numpy)

    # PYTORCH SVD
    U_torch, S_torch, VT_torch = torch.linalg.svd(A_torch)

    print("\n\nPyTorch SVD")
    print("\nU matrix:")
    print(U_torch)

    print("\nSingular values:")
    print(S_torch)

    print("\nV^T matrix:")
    print(VT_torch)

    # RECONSTRUCT ORIGINAL MATRIX
    Sigma_numpy = np.zeros_like(A_numpy)
    np.fill_diagonal(Sigma_numpy, S_numpy)

    A_reconstructed = U_numpy @ Sigma_numpy @ VT_numpy

    print("\nReconstructed matrix:")
    print(A_reconstructed)
    ```

The two libraries may choose opposite signs for a pair of singular vectors without changing the product.
Check the reconstruction with `np.allclose(A_reconstructed, A_numpy)`. How does the error change if you keep only the largest singular value?


## 2. Optimization

Optimization is the process of finding model parameters that minimize a loss function. Many
machine learning algorithms use iterative methods such as gradient descent.


### Taylor Series and Local Approximations


Taylor expansions provide the mathematical foundation for many core ideas in
machine learning. Optimization algorithms rely on local approximations of
functions, and Taylor series explain why these approximations work: gradient-based
methods use the first-order term, Newton's method incorporates the second-order
term, and more general second-order optimizers exploit curvature information
through the Hessian matrix. Taylor expansions also underlie stability analysis
and make precise what it means to approximate a loss function locally.

Taylor series approximate a function locally around a point using derivatives.
For a function $f$ that equals its Taylor series near $x_0$, we have

$$
f(x)
=
f(x_0)
+
f'(x_0)(x - x_0)
+
\frac{1}{2}f''(x_0)(x - x_0)^2
+
\cdots
$$

The first-order approximation is:

$$
f(x)
\approx
f(x_0)
+
f'(x_0)(x - x_0)
$$

This approximation forms the basis of gradient descent methods.
The second-order approximation includes curvature information:

$$
f(x)
\approx
f(x_0)
+
f'(x_0)(x - x_0)
+
\frac{1}{2}f''(x_0)(x - x_0)^2
$$

In multiple dimensions, the Taylor expansion becomes:

$$
f(\mathbf{x})
\approx
f(\mathbf{x}_0)
+
\nabla f(\mathbf{x}_0)^T
(\mathbf{x} - \mathbf{x}_0)
+
\frac{1}{2}
(\mathbf{x} - \mathbf{x}_0)^T
H
(\mathbf{x} - \mathbf{x}_0)
$$

where:

- $\nabla f$ is the gradient
- $H$ is the Hessian matrix

These approximations are fundamental in optimization algorithms used in machine learning.


### Gradient Descent Concept

The goal is to iteratively update parameters:

$$
\theta_{\mathrm{new}} = \theta_{\mathrm{old}} - \eta \nabla L(\theta_{\mathrm{old}})
$$

Here $\theta$ denotes the model parameters, $\eta>0$ is the learning rate, and $L$ is the loss function. A step that is too large can increase the loss.

#### Example: Gradient Descent in PyTorch

??? note "Example"

    ```python
    import torch

    # Parameter to optimize
    x = torch.tensor([5.0], requires_grad=True)

    learning_rate = 0.1

    for step in range(20):

        # Example loss function
        loss = (x - 2) ** 2

        # Compute gradients
        loss.backward()

        # Update parameter
        with torch.no_grad():
            x -= learning_rate * x.grad

        # Reset gradients
        x.grad.zero_()

        print(f"Step {step + 1}: x = {x.item():.4f}, loss = {(x.item() - 2)**2:.4f}")
    ```

### Chain Rule

The chain rule is a fundamental concept in calculus and optimization. It allows derivatives 
of composite functions to be computed efficiently and forms the mathematical foundation of 
backpropagation in deep learning.

If a function depends on another function:

$$
y = f(g(x))
$$

then the derivative of $y$ with respect to $x$ is:

$$
\frac{dy}{dx}=f'(g(x))\,g'(x)
$$

The chain rule decomposes complex derivatives into products of simpler derivatives.

#### Example: Chain rule

??? note "Example"

    Consider the function:

    $$
    y = (3x + 1)^2
    $$

    Define:

    $$
    u = 3x + 1
    $$

    Then:

    $$
    y = u^2
    $$

    Using the chain rule:

    $$
    \frac{dy}{dx}= \frac{dy}{du} \frac{du}{dx}
    $$

    Compute each derivative:

    $$
    \frac{dy}{du} = 2u
    $$

    $$
    \frac{du}{dx} = 3
    $$

    Substituting:

    $$
    \frac{dy}{dx} = 2u \cdot 3
    $$

    Since $u = 3x + 1$:

    $$
    \frac{dy}{dx} = 6(3x + 1)
    $$

#### Chain Rule in Multiple Dimensions

In machine learning, functions often depend on many variables. For a multivariable function:

$$
z = f(x, y)
$$

where:

$$
x = g(t) \quad \text{and} \quad y = h(t)
$$

the chain rule becomes:

$$
\frac{dz}{dt} = \frac{\partial z}{\partial x} \frac{dx}{dt} + \frac{\partial z}{\partial y} \frac{dy}{dt}
$$

This generalized form is heavily used in neural networks.

#### Importance in Machine Learning


The chain rule is essential to modern deep learning. Frameworks such as PyTorch
and TensorFlow compute gradients by repeatedly applying it through the layers of
a neural network (a process known as backpropagation) which in turn enables
gradient descent to update the network's parameters. This same mechanism
underlies automatic differentiation, where computational graphs make the
chain rule's repeated application explicit and efficient.

#### Example: Chain Rule with PyTorch

??? note "Example"

    ```python
    import torch

    # VARIABLE WITH GRADIENT TRACKING
    x = torch.tensor(2.0, requires_grad=True)

    # COMPOSITE FUNCTION
    y = (3 * x + 1) ** 2

    # COMPUTE DERIVATIVE
    y.backward()

    # RESULTS
    print("x =", x.item())
    print("y =", y.item())
    print("dy/dx =", x.grad.item())
    ```

    **Mathematical Verification**

    The function is:

    $$
    y = (3x + 1)^2
    $$

    The derivative is:

    $$
    \frac{dy}{dx} = 2(3x + 1)(3)
    $$

    For $x = 2$:

    $$
    \frac{dy}{dx} = 2(7)(3) = 42
    $$

### Automatic Differentiation

Machine learning frameworks construct a computational graph that tracks operations and 
automatically computes gradients during backpropagation.

Automatic differentiation is a computational technique used to evaluate derivatives
efficiently and accurately. It is a core component of modern machine learning
frameworks such as PyTorch, TensorFlow, and JAX.

Unlike symbolic differentiation, automatic differentiation does not manipulate
mathematical expressions symbolically. Unlike numerical differentiation, it does
not rely on finite difference approximations. Instead, it applies the chain rule
systematically through a sequence of elementary operations.

Given a composite function $f(x) = f_3(f_2(f_1(x)))$, let $u_1 = f_1(x)$,
$u_2 = f_2(u_1)$, and $u_3 = f_3(u_2)$. The chain rule gives:

$$
\frac{du_3}{dx} = \frac{du_3}{du_2} \cdot \frac{du_2}{du_1} \cdot \frac{du_1}{dx}
$$

Machine learning frameworks construct a computational graph that tracks these
elementary operations and their dependencies. Gradients are then computed by
traversing this graph, either forward (forward-mode AD) or backward
(reverse-mode AD, of which backpropagation is the most well-known application).

#### Forward and Reverse Mode Differentiation

Forward-mode automatic differentiation propagates derivatives from inputs to
outputs alongside the computation itself. One pass computes a directional
derivative, for example along one input coordinate. Computing the full
Jacobian this way takes one such pass per input coordinate, which is efficient
when there are few inputs relative to the number of outputs.

Reverse-mode automatic differentiation, by contrast, propagates derivatives
backward from outputs to inputs. Each backward pass computes the derivative of
one scalar output with respect to all inputs. Computing the full Jacobian takes
one such pass per output coordinate. This makes reverse mode
particularly efficient when the output is a scalar, as is the case with loss
functions in deep learning. The cost of each pass still depends on the network.
Backpropagation is the most well-known application of reverse-mode automatic
differentiation.

#### Computational Graphs

A computational graph represents mathematical operations as nodes connected by edges.
For example:

$$
y = x^2 + 3x + 1
$$

can be decomposed into multiplications and additions.
The framework stores intermediate values and computes derivatives automatically.

#### Example: Automatic Differentiation with PyTorch

??? note "Example"

    ```python
    import torch

    # CREATE A TENSOR WITH GRADIENT TRACKING
    x = torch.tensor(2.0, requires_grad=True)

    # DEFINE A FUNCTION
    y = x**2 + 3*x + 1

    # COMPUTE DERIVATIVE dy/dx
    y.backward()

    # PRINT RESULTS
    print("x =", x.item())
    print("y =", y.item())
    print("dy/dx =", x.grad.item())
    ```

    **Mathematical Verification**

    The function is:

    $$
    y = x^2 + 3x + 1
    $$

    Its analytical derivative is:

    $$
    \frac{dy}{dx} = 2x + 3
    $$

    For $x = 2$:

    $$
    \frac{dy}{dx} = 2(2) + 3 = 7
    $$

    The value computed using automatic differentiation matches the analytical result.

#### Importance in Machine Learning

Automatic differentiation enables efficient training of neural networks by computing 
gradients of loss functions with respect to millions of parameters.

Applications include:

- Backpropagation
- Gradient descent optimization
- Physics-informed neural networks
- Scientific machine learning
- Deep generative models

Without automatic differentiation, training modern deep learning models would be 
computationally impractical.


## 3. Probability and Statistics

Probability and statistics are fundamental for understanding uncertainty, noise, 
model evaluation, and probabilistic learning.

### Gaussian Distribution

The Gaussian distribution, also called the normal distribution, is one of the most important probability 
distributions in statistics and machine learning. It describes continuous variables that tend to cluster 
around a mean value.

The probability density function of a Gaussian distribution is:

$$
p(x) = \frac{1}{ \sqrt{2\pi\sigma^2} } \exp \left( -\frac{ (x - \mu)^2 }{ 2\sigma^2 } \right)
$$

Here $\mu$ is the mean, $\sigma^2$ is the variance, and $\sigma>0$ is the standard deviation.

#### Properties of the Gaussian Distribution

The Gaussian distribution has several important properties:

- Symmetric around the mean
- Bell-shaped curve
- Mean, median, and mode are equal
- Controlled by only two parameters: mean and variance

#### Standard Normal Distribution

A Gaussian distribution with $\mu = 0$ and $\sigma^2 = 1$
is called the standard normal distribution.
It is commonly written as:

$$
\mathcal{N}(0, 1)
$$

#### Example: Gaussian Distribution

??? note "Example"

    ```python
    import torch
    import matplotlib.pyplot as plt

    # Generate samples from a normal distribution
    samples = torch.normal(mean=0.0, std=1.0, size=(1000,))

    plt.hist(samples.numpy(), bins=30)

    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.title("Gaussian Distribution")
    plt.savefig("gaussian.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```

### Mean and Standard Deviation

??? note "Example"

    ```python
    import torch

    x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

    print("Mean:", torch.mean(x))
    print("Sample standard deviation (n − 1):", torch.std(x, correction=1))
    print("Population standard deviation (n):", torch.std(x, correction=0))
    ```

### Bayesian Inference

Bayesian inference is a probabilistic framework for updating beliefs using observed data. It is 
based on Bayes' theorem, which relates prior knowledge to new evidence.
Bayes' theorem is given by:

$$
P(\theta \mid D)= \frac{P(D \mid \theta) P(\theta)}{P(D)}
$$

Here $P(\theta \mid D)$ is the posterior, $P(D \mid \theta)$ the likelihood, $P(\theta)$ the prior and $P(D)$ the evidence. For continuous variables, interpret these quantities as densities where appropriate.

#### Interpretation

Bayesian inference updates our belief about parameters $\theta$ after observing data $D$.

The process can be summarized as:

$$
\text{Posterior}= \frac{\text{Likelihood} \times \text{Prior}}{\text{Evidence}}
$$

#### Advantages of Bayesian Methods

Bayesian methods describe uncertainty about model parameters using
probability distributions. Averaging predictions over the posterior
propagates parameter uncertainty into predictions. We can incorporate prior knowledge
directly into the model. An informative prior can help when data are
limited, but a poorly chosen prior can also bias the results.
These properties make Bayesian approaches especially valuable
in scientific machine learning and decision-making under uncertainty, where
knowing how confident a model is matters as much as the prediction itself.

??? note "Example"

    **Coin Toss Inference**

    Let $\theta$ be the probability of heads in independent tosses of the same coin.

    - Prior belief: $\theta$ is uniform on $[0,1]$.
    - Observed data: 7 heads and 3 tails.

    The posterior density is proportional to $\theta^7(1-\theta)^3$, so the posterior is $\mathrm{Beta}(8,4)$.
    The posterior mean is $8/(8+4)=2/3$. How would another ten tosses with the same counts change this estimate?

#### Applications in Machine Learning

Bayesian methods are widely used in:

- Bayesian neural networks
- Probabilistic graphical models
- Scientific modeling
- Reinforcement learning
- Uncertainty estimation
- Hyperparameter optimization


### Gaussian Processes

Gaussian Processes (GPs) are nonparametric probabilistic models used for regression and uncertainty estimation.

A Gaussian Process defines a probability distribution over functions:

$$
f(x) \sim \mathcal{GP}(m(x), k(x, x'))
$$

Here $m(x)$ is the mean function and $k(x, x')$ is the covariance kernel.

A Gaussian Process assumes that any finite collection of function values follows a multivariate Gaussian distribution.

#### Mean Function

The mean function is:

$$
m(x) = \mathbb{E}[f(x)]
$$

In practice, the mean is often assumed to be zero:

$$
m(x) = 0
$$

#### Covariance Kernel

The kernel defines similarity between input points.
One common kernel is the Radial Basis Function (RBF) kernel:

$$
k(x, x')= \sigma^2 \exp \left( -\frac{ ||x - x'||^2 }{ 2l^2 } \right)
$$

Here $\sigma^2$ is the marginal variance and $l>0$ is the length scale.

#### Intuition

With an RBF kernel, nearby points have strongly correlated function values and the sampled functions are smooth.
Predictions include a mean estimate and an uncertainty that depends on the kernel and assumed noise.
This makes Gaussian Processes particularly useful when uncertainty quantification is important.

#### Gaussian Process Regression

Given training data:

$$
X = \{x_1, x_2, \dots, x_n\}
$$

and target values:

$$
\mathbf{y} = [y_1, y_2, \dots, y_n]^T
$$

Gaussian Process regression predicts function values at new points while estimating uncertainty.

#### Advantages

Gaussian Processes provide:

- Uncertainty estimates
- Flexible nonlinear modeling
- Potentially good performance with small datasets when the kernel is appropriate
- Interpretable probabilistic predictions

#### Limitations

Exact GP regression usually factors a dense covariance matrix. The time cost is
$\mathcal{O}(n^3)$ and the storage cost is $\mathcal{O}(n^2)$ for $n$ training samples.

#### Applications in Machine Learning

Gaussian Processes are commonly used in:

- Bayesian optimization
- Scientific machine learning
- Time series modeling
- Robotics
- Active learning
- Surrogate modeling
- Materials science and molecular modeling

#### Example: Gaussian Process Regression in Python

??? note "Advanced: fitting a Gaussian process and plotting uncertainty"

    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF

    # TRAINING DATA
    X = np.array([[1.0], [3.0], [5.0], [6.0], [8.0]])
    y = np.sin(X).ravel()

    # DEFINE KERNEL
    kernel = 1.0 * RBF(length_scale=1.0)

    # CREATE GAUSSIAN PROCESS MODEL
    gp = GaussianProcessRegressor(kernel=kernel)

    # TRAIN MODEL
    gp.fit(X, y)

    # TEST POINTS
    X_test = np.linspace(0, 10, 100).reshape(-1, 1)

    # PREDICTIONS
    y_pred, sigma = gp.predict(X_test, return_std=True)

    # PLOT RESULTS
    plt.figure(figsize=(8, 5))

    plt.plot(X, y, 'o', label='Training Data')
    plt.plot(X_test, y_pred, label='GP Mean Prediction')

    plt.fill_between( X_test.ravel(), y_pred - 2 * sigma, y_pred + 2 * sigma, alpha=0.3, label='Uncertainty')

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.savefig("gaussian_process.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```

This example demonstrates how Gaussian Processes provide both predictions and 
pointwise uncertainty estimates. Here the band spans two posterior standard deviations on either side of the mean for a nearly noise-free function.


## 4. Information Theory

Information theory provides mathematical tools for quantifying uncertainty 
and information content in data.

### Entropy

Entropy measures the uncertainty of a probability distribution $p$. For a discrete
random variable $X$, it is defined as:

$$
H(X) = -\sum_i p(x_i) \log p(x_i)
$$

For a fixed finite set of outcomes, the uniform distribution maximizes entropy. A deterministic outcome has
zero entropy. Take $0\log 0=0$. Base-2 logarithms give bits and natural logarithms give nats.

### Example: Entropy Calculation

??? note "Example"

    ```python
    import torch

    # Probability distribution
    p = torch.tensor([0.1, 0.3, 0.6])

    entropy = torch.special.entr(p).sum() / torch.log(torch.tensor(2.0))  # Handles p = 0

    print("Entropy (bits):", entropy.item())
    ```

### Cross-Entropy Loss Example

Cross-entropy loss measures how well the predicted class probabilities agree with the true class label.
For a classification problem with logits $z_j$, the loss for the correct class $y$ is

$$
L = -\log\left(\frac{e^{z_y}}{\sum_j e^{z_j}}\right).
$$

For class indices, PyTorch's `nn.CrossEntropyLoss()` applies log-softmax and negative log-likelihood to raw logits in a
numerically stable way. It uses natural logarithms, so the loss is in nats.

??? note "Example"

    ```python
    import torch
    import torch.nn as nn

    loss_function = nn.CrossEntropyLoss()

    # Predicted logits
    predictions = torch.tensor([ [2.0, 0.5, 0.3] ])

    # Correct class
    labels = torch.tensor([0])

    loss = loss_function(predictions, labels)

    print("Cross-entropy loss:", loss.item())
    ```

### Kullback–Leibler (KL) Divergence

The **Kullback–Leibler (KL) divergence**, also known as relative entropy,
quantifies how much one probability distribution differs from another.
In machine learning, it is commonly used to compare a reference probability
distribution with an approximation produced by a model. It measures the
expected additional logarithmic loss incurred when using an approximate
distribution $Q$ to describe observations drawn from a distribution $P$.

#### Mathematical Definition

For two discrete probability distributions $P$ and $Q$, the KL divergence
is defined as

$$
D_{\mathrm{KL}}(P \parallel Q)
= \sum_{i=1}^{N} P(x_i) \log\left( \frac{P(x_i)}{Q(x_i)} \right).
$$

For continuous probability distributions with probability density
functions $p(x)$ and $q(x)$, the corresponding expression is

$$
D_{\mathrm{KL}}(P \parallel Q) = \int_{-\infty}^{\infty} p(x)
\log\left( \frac{p(x)}{q(x)} \right)\,dx.
$$

Equivalently, the KL divergence can be expressed using the expected value.

$$
D_{\mathrm{KL}}(P \parallel Q) = \mathbb{E}_{x\sim P}
\left[ \log\frac{p(x)}{q(x)} \right].
$$

When natural logarithms are used, the divergence is measured in units
called **nats**. When logarithms of base 2 are used, it is measured in
**bits**.

??? info "Advanced Material"

    #### Mathematical Properties

    The KL divergence is always nonnegative.

    $$
    D_{\mathrm{KL}}(P \parallel Q) \geq 0.
    $$

    When both probability distributions are identical,

    $$
    D_{\mathrm{KL}}(P \parallel Q)=0.
    $$

    In general, the KL divergence is asymmetric.

    $$
    D_{\mathrm{KL}}(P \parallel Q) \neq D_{\mathrm{KL}}(Q \parallel P).
    $$

    Consequently, the KL divergence is not a mathematical distance metric.

    #### Relationship Between Entropy, Cross-Entropy, and KL Divergence

    The entropy of a discrete probability distribution $P$ measures its
    inherent uncertainty.

    $$
    H(P)=-\sum_i P(x_i)\log P(x_i).
    $$

    The cross-entropy measures the expected logarithmic loss when using
    distribution $Q$ to describe observations drawn from $P$.

    $$
    H(P,Q)=-\sum_i P(x_i)\log Q(x_i).
    $$

    The relationship between these quantities is

    $$
    \boxed{ D_{\mathrm{KL}}(P\parallel Q) = H(P,Q)-H(P) }
    $$

    Since the entropy $H(P)$ remains constant when the reference distribution
    is fixed, minimizing the cross-entropy is equivalent to minimizing the
    KL divergence with respect to the model distribution $Q$.

    This relationship provides a mathematical justification for the widespread
    use of cross-entropy as a loss function in machine learning.

## 5. Basic Graph Theory

Graphs are widely used in machine learning for representing relationships between
objects. A graph consists of nodes connected by edges, and can be represented
algebraically as an adjacency matrix. Each node has a degree (the number of
edges connected to it) and the overall structure of the graph is characterized
by its connectivity. In chemistry, molecules are a natural application: atoms
are represented as nodes and bonds as edges, forming molecular graphs that
machine learning models can directly operate on.

### Example: Adjacency Matrix

Suppose we have a graph with 3 nodes:

```text
Node 0 --- Node 1
   \         /
     Node 2
```

All nodes are connected to each other.

??? note "Example"

    ```python
    import torch

    # Simple graph adjacency matrix
    adjacency = torch.tensor([
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0]
    ], dtype=torch.float32)

    print(adjacency)
    ```

* `1` → nodes are connected
* `0` → no connection

For example:

```text
adjacency[0,1] = 1
```

means:

* Node 0 is connected to Node 1.

### Graph Node Features

Each row corresponds to one node:

??? note "Example"

    ```python
    import torch

    # Example node features
    node_features = torch.tensor([
        [1.0, 0.0], #node 0
        [0.0, 1.0], #onde 1
        [1.0, 1.0]  #node 2
    ])

    print(node_features)
    ```

These features could represent:

* atom types,
* charges,
* local atomic descriptors,
* or learned embeddings.


### Aggregate neighbor information

```python
# Run the adjacency and node_features examples above first.
# adjacency × node_features

aggregated_features = torch.matmul( adjacency, node_features)

print("\nAggregated neighbor features:")
print(aggregated_features)
```

This multiplication sums the feature vectors of each node’s neighbors. For node 0, the result is [1, 2].
For example:

* Node 0 receives information from Nodes 1 and 2,
* Node 1 receives information from Nodes 0 and 2,
* Node 2 receives information from Nodes 0 and 1.

## 6. Dimensionality Reduction

Many scientific datasets contain high-dimensional data that can be difficult to
visualize or analyze directly. Dimensionality reduction techniques address this
by projecting data into lower-dimensional spaces while preserving important
structure. Principal component analysis (PCA) centers each feature before
projecting the data onto orthogonal directions ordered from highest to lowest variance.
The first few components preserve as much variance as possible for an orthogonal projection of that size.
A low-variance direction may still be important for predicting a chemical property.

Dimensionality reduction has two main practical uses in machine learning. The
first is data visualization: projecting high-dimensional data into two or three
dimensions makes it possible to inspect structure, clusters, and outliers
directly. The second is feature compression, where a lower-dimensional
representation reduces computational cost and can improve generalization by
removing noise and redundant information.

### Example: PCA with NumPy and scikit-learn

??? note "Example"

    ```python
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    # Molecular composition dataset
    #
    # Features:
    # [number of C atoms,
    #  number of H atoms,
    #  number of O atoms,
    #  number of N atoms]
    X = np.array([
        [1, 4, 0, 0],   # CH4
        [2, 6, 0, 0],   # C2H6
        [3, 8, 0, 0],   # C3H8
        [1, 4, 1, 0],   # CH3OH
        [2, 6, 1, 0],   # C2H5OH
        [1, 2, 1, 0],   # CH2O
        [2, 4, 2, 0],   # CH3COOH
        [1, 5, 0, 1],   # CH3NH2
        [2, 7, 0, 1],   # C2H5NH2
        [1, 1, 0, 1],   # HCN
    ], dtype=float)

    molecule_names = [
        "CH4",
        "C2H6",
        "C3H8",
        "CH3OH",
        "C2H5OH",
        "CH2O",
        "CH3COOH",
        "CH3NH2",
        "C2H5NH2",
        "HCN"
    ]

    # PCA centers these counts but does not scale them. Which atom count varies most?
    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X)

    # Explained variance
    print("Explained variance ratio:")
    print(pca.explained_variance_ratio_)
    print( "Total explained variance:", pca.explained_variance_ratio_.sum())

    # Plot
    plt.figure(figsize=(8, 6))
    plt.scatter( X_reduced[:, 0], X_reduced[:, 1], s=60)

    for i, name in enumerate(molecule_names):
        plt.annotate( name, (X_reduced[i, 0], X_reduced[i, 1]), xytext=(5, 5), textcoords="offset points")

    plt.xlabel( f"Principal Component 1 " f"({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    plt.ylabel( f"Principal Component 2 " f"({pca.explained_variance_ratio_[1]*100:.1f}% variance)")

    plt.title("PCA of Molecular Compositions")
    plt.tight_layout()
    plt.savefig( "molecular_pca.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```

## 7. Symmetries

A model can encode physical symmetries by specifying how its outputs should change when the inputs are transformed.
An **equivariant function** respects the transformation laws of the inputs and outputs. For a symmetry operation $g$
with input and output representations $D_{\mathrm{in}}(g)$ and $D_{\mathrm{out}}(g)$, this means

$$
f(D_{\mathrm{in}}(g)\mathbf{x}, w)= D_{\mathrm{out}}(g)f(\mathbf{x}, w),
$$

where $\mathbf{x}$ is the input and $w$ represents model parameters that remain unchanged under the transformation.

??? note "Example"


    Consider the simple function

    $$
    f(\mathbf{x}) = 2\mathbf{x}.
    $$

    This function is equivariant with respect to any 3D rotation because

    $$
    f(R\mathbf{x})=2R\mathbf{x}=R(2\mathbf{x})=Rf(\mathbf{x}).
    $$

    Let

    $$
    \mathbf{x}=
    \begin{bmatrix}
    1\\
    2\\
    0
    \end{bmatrix}.
    $$

    Now rotate the vector by $90^\circ$ around the $z$-axis using

    $$
    R=
    \begin{bmatrix}
    0 & -1 & 0\\
    1 & 0 & 0\\
    0 & 0 & 1
    \end{bmatrix}.
    $$

    First, rotate the input:

    $$
    R\mathbf{x}
    =
    \begin{bmatrix}
    0 & -1 & 0\\
    1 & 0 & 0\\
    0 & 0 & 1
    \end{bmatrix}
    \begin{bmatrix}
    1\\
    2\\
    0
    \end{bmatrix}
    =
    \begin{bmatrix}
    -2\\
    1\\
    0
    \end{bmatrix}.
    $$

    Then apply the function:

    $$
    f(R\mathbf{x})
    =
    2
    \begin{bmatrix}
    -2\\
    1\\
    0
    \end{bmatrix}
    =
    \begin{bmatrix}
    -4\\
    2\\
    0
    \end{bmatrix}.
    $$

    Now reverse the order of the operations. First apply the function:

    $$
    f(\mathbf{x})
    =
    2
    \begin{bmatrix}
    1\\
    2\\
    0
    \end{bmatrix}
    =
    \begin{bmatrix}
    2\\
    4\\
    0
    \end{bmatrix}.
    $$

    Then rotate the result:

    $$
    Rf(\mathbf{x})
    =
    \begin{bmatrix}
    0 & -1 & 0\\
    1 & 0 & 0\\
    0 & 0 & 1
    \end{bmatrix}
    \begin{bmatrix}
    2\\
    4\\
    0
    \end{bmatrix}
    =
    \begin{bmatrix}
    -4\\
    2\\
    0
    \end{bmatrix}.
    $$

    Therefore,

    $$
    f(R\mathbf{x})
    =
    Rf(\mathbf{x}),
    $$

    and both sides give

    $$
    \begin{bmatrix}
    -4\\
    2\\
    0
    \end{bmatrix}.
    $$

    This shows equivariance: rotating the input and then applying the function gives the same result as 
    applying the function first and then rotating the output.

Consider an isolated molecule with coordinates stored as columns. Let $R$ be a rotation applied to every atom.
If a molecule is rotated, the predicted force vectors should rotate in the same way:

$$
\mathbf{F}(R\mathbf{R})=R\mathbf{F}(\mathbf{R}).
$$

By contrast, scalar quantities such as the total energy should remain unchanged under rotation:

$$
E(R\mathbf{R})=E(\mathbf{R}).
$$

Thus, molecular energies are typically **rotation-invariant**, while molecular forces are **rotation-equivariant**.

## 8. Integrated Neural Network Example

This example illustrates training on synthetic data. To assess generalization, we would also need held-out data (Day 2).
A neural network transforms an input through a sequence of linear layers and
non-linear activation functions (here a ReLU) to produce predictions. The
quality of those predictions is measured by a loss function, in this case
cross-entropy, which quantifies the discrepancy between the predicted class
probabilities and the true labels. To minimize the loss, the optimizer (Adam)
updates the network's parameters using the gradients computed by
backpropagation. This training loop, repeated over many epochs, is the core
mechanism behind learning in deep neural networks.

??? note "Example"

    ```python
    import torch
    import torch.nn as nn
    import torch.optim as optim

    # Generate synthetic dataset
    torch.manual_seed(42)
    X = torch.randn(200, 5)

    y = (X.sum(dim=1) > 0).long()

    # Simple neural network
    model = nn.Sequential( nn.Linear(5, 10), nn.ReLU(), nn.Linear(10, 2))

    # Loss function and optimizer
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Training loop
    for epoch in range(50):

        predictions = model(X)
        loss = loss_function(predictions, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch}: loss = {loss.item():.4f}")
    ```

## Summary

This module of the course introduced the core mathematical concepts underlying machine learning and deep learning:

- Linear algebra for data representation
- Optimization for model training
- Probability and statistics for uncertainty and evaluation
- Information theory for measuring information and learning
- Graph theory for relational data
- Dimensionality reduction for visualization and feature compression
- Invariant energies and equivariant forces under rotations


## Resources and Further Reading

* Marc Peter Deisenroth, A. Aldo Faisal, and Cheng Soon Ong, *Mathematics for Machine Learning*,
Cambridge University Press, 2020.
