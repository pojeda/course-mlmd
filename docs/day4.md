# Deep Learning for Molecular Systems

## Learning Objectives


* Explain how neural networks learn molecular structure-property relationships.
* Choose suitable architectures and loss functions for regression and classification.
* Implement, train, and evaluate molecular models using PyTorch.
* Identify data leakage, overfitting, and limitations of molecular representations.
* Compare feedforward, convolutional, recurrent, and multi-task models.
* Explain when transfer learning may help and interpret predictions with appropriate caution.

## 1. Deep Learning Fundamentals

### 1.1 Why Deep Learning for Molecules?

Deep learning provides flexible models for learning relationships between molecular
structure and measured or simulated properties. Unlike models that rely exclusively
on hand-crafted descriptors, some neural architectures can learn useful features
from SMILES tokens, molecular graphs, or 3D atomic coordinates. However, the choice
of input representation and the quality of the training data remain essential.

**Key advantages**

* **Learned features:** Neural networks can learn useful representations from molecular
  inputs, reducing—but not eliminating—the need for feature engineering.
* **Nonlinear modeling:** Deep networks can capture interactions between molecular
  features that may be difficult to express with simple linear models.
* **Transfer learning:** Models pre-trained on large chemical datasets may be adapted
  to related tasks with limited labeled data.
* **End-to-end learning:** Suitable architectures can train feature extraction and
  property prediction together.
* **Multi-task learning:** One model can share representations across related
  prediction tasks, potentially improving data efficiency.

#### Motivating Examples

##### Example 1: Solubility Prediction

Traditional models often use descriptors such as LogP, molecular weight, and
hydrogen-bond counts. Sequence-based networks can instead learn statistical
patterns from tokenized SMILES strings, provided enough suitable training data.

```text
Input: "CC(=O)OC1=CC=CC=C1C(=O)O" (aspirin)

Patterns a model might learn from data include

- Aromatic rings → hydrophobic regions
- Carboxyl groups → polar regions
- Overall polarity balance → solubility behavior

Illustrative output: Predicted logS = -1.5 (not a measured result)
```

##### Example 2: Toxicity Prediction

Machine learning models can identify relationships between molecular structures
and toxicity without explicitly programmed chemical rules. For example, a model
may associate certain aromatic amines with carcinogenicity, epoxide groups with
DNA reactivity, and some nitro compounds with mutagenicity. It can also recognize
combinations of structural features that may contribute to toxic effects. These
associations require careful validation because toxicity depends on factors such
as dose, exposure conditions, and the biological endpoint being evaluated.

##### Example 3: Drug-Likeness Prediction

Machine learning models can complement traditional screening criteria, such as
Lipinski's Rule of Five, by learning relationships between molecular properties
and drug development outcomes. Relevant features may include molecular weight,
hydrogen-bonding capacity, lipophilicity, and indicators of metabolic stability.
For compounds targeting the central nervous system, features associated with
blood-brain barrier permeability may also be important. However, drug-likeness
alone cannot guarantee successful drug development, which also depends on
safety, clinical efficacy, and other pharmacological considerations.

##### Example 4: Crystalline Materials and Interatomic Potentials

In materials science, neural networks can learn relationships between atomic arrangements
and properties such as formation energy, band gap, or elastic response. Crystal models must
account for periodic boundary conditions: atoms at opposite faces of a unit cell can be
neighbors in the infinite crystal. Graph-based models can explicitly represent these
periodic neighbor connections. Structure-based descriptors can also include periodic neighbors.

Machine-learned interatomic potentials approximate the potential energy as a function
of atomic positions and species. When the learned energy is differentiable, forces are
obtained by automatic differentiation:

$$
\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E_{\theta}
\left(\{\mathbf{r}_j,Z_j\},\mathbf{A}\right).
$$

Here, $\mathbf{r}_i$ is the position of atom $i$, $Z_j$ denotes atomic species,
$\mathbf{A}$ contains the lattice vectors for a periodic system, and $\theta$ denotes 
the learned parameters. Molecular dynamics still requires
numerical time integration; the model changes how energies and forces are evaluated.

### 1.2 Neural Network Basics

A neural network consists of layers of units that apply mathematical operations
to inputs using adjustable weights and biases. These parameters are learned by
minimizing a loss function. Rosenblatt's perceptron [Psychological Review, 65(6), 386–408] was an important early
development, although modern multilayer networks are substantially more flexible.

![neuron-perceptron](../images/neuron-perceptron.png){: style="width: 600px;"}

A **feedforward neural network** processes information sequentially from the input layer to the output layer 
without feedback connections or recurrent cycles.

The first working model that contained several layers was published by Alexey Ivakhnenko and Valentin Lapa in 
*Cybernetic Predicting Devices* (1965). 

#### Architecture Components

##### Input Layer

The input layer receives molecular representations such as fingerprints, molecular descriptors, embeddings, 
or graph-based features. Its size is determined by the dimensionality of the input features.
No activation function is typically applied at this stage.

##### Hidden Layers

Hidden layers perform non-linear transformations that enable the network to learn complex patterns and 
hierarchical representations. Each neuron computes:

$$
z = \sum_{i=1}^{n} w_i x_i + b
$$

where: $x_i$ are the input features, $w_i$ are the learnable weights, and $b$ is the bias term.

The neuron output is then obtained through an activation function: $a = f(z)$.
Multiple hidden layers can progressively learn increasingly abstract representations
of molecular features.

##### Output Layer

The output layer generates the final prediction, which can be of different types:

* **Single-target regression:** typically uses a single output with a linear activation.
* **Binary classification:** typically uses one logit during training.
* **Multiclass classification:** typically uses one logit per class.

Logits are converted to probabilities using sigmoid or softmax at inference.
In PyTorch, use raw logits with numerically stable classification losses.


#### Mathematical Foundation

##### Single Neuron

Given an input vector $\mathbf{x} = [x_1, x_2, \dots, x_n]^T$ a weight vector
$\mathbf{w} = [w_1, w_2, \dots, w_n]^T$ and a bias term $b$, the neuron computes the 
affine transformation:

$$
z = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b
$$

which can be written compactly as:

$$
z = \mathbf{w}^T \mathbf{x} + b
$$

The activation value is then:

$$
a = f(z)
$$

where $f$ is a non-linear activation function.


##### Neural Network Layer

For layer $l$, the computations are:

$$
\mathbf{Z}^{[l]} = \mathbf{W}^{[l]} \mathbf{A}^{[l-1]} + \mathbf{b}^{[l]}
$$

$$
\mathbf{A}^{[l]} = f\left(\mathbf{Z}^{[l]}\right)
$$

where:

* $l$ is the layer index,
* $\mathbf{W}^{[l]}$ is the weight matrix for layer $l$,
* $\mathbf{A}^{[l-1]}$ represents the activations from the previous layer,
* $\mathbf{b}^{[l]}$ is the bias vector, broadcast across all samples,
* $f$ is the activation function applied element-wise.

With the convention used here, columns of $\mathbf{A}^{[l]}$ correspond to samples and rows
to features, so $\mathbf{A}^{[0]} = \mathbf{X}$ has shape (features, samples). 
The PyTorch models in Section 2 use the opposite order, (samples, features).

**Forward propagation.** Run this cell first. The NumPy examples through Section 1.5 share `np` and the network functions in this notebook.

??? note "Example"

    ```python
    # Forward pass through a network with two hidden layers.
    import numpy as np

    def relu(x):
        return np.maximum(0.0, x)

    def forward_propagation(X, parameters):
        """
        X: input features (n_features, m_samples)
        parameters: dictionary containing W1, b1, W2, b2, W3, b3
        """
        # Layer 1: Input → Hidden (128 neurons)
        Z1 = np.dot(parameters['W1'], X) + parameters['b1']
        A1 = relu(Z1)

        # Layer 2: Hidden → Hidden (64 neurons)
        Z2 = np.dot(parameters['W2'], A1) + parameters['b2']
        A2 = relu(Z2)

        # Layer 3: Hidden → Output (1 neuron for regression)
        Z3 = np.dot(parameters['W3'], A2) + parameters['b3']
        A3 = Z3  # Linear activation for regression

        cache = {'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2, 'Z3': Z3, 'A3': A3}
        return A3, cache
    ```

??? info "Advanced: what the universal approximation theorem guarantees"

    The Universal Approximation Theorem establishes the expressive capacity of certain
    neural networks. Under appropriate assumptions on the activation function, a
    feedforward network with one sufficiently wide hidden layer can approximate any
    continuous function on a compact domain to arbitrary accuracy. For a continuous
    function $f$ on a compact set $K$ and any $\varepsilon>0$, there exists a
    network $g$ such that

    $$
    \sup_{\mathbf{x}\in K}|f(\mathbf{x})-g(\mathbf{x})|<\varepsilon.
    $$

    A one-hidden-layer network can be written as

    $$
    g(\mathbf{x}) = \sum_{i=1}^{N} a_i \, \sigma(\mathbf{w}_i^\top \mathbf{x} + b_i),
    $$

    where $\sigma$ is an appropriate nonlinear activation function, $a_i$ are output
    weights, $\mathbf{w}_i$ are input weights, and $b_i$ are biases. The theorem
    does not guarantee that such a network can be trained efficiently, nor that
    it will generalize to new molecular structures (Cybenko, 1989; Hornik, 1991).

### 1.3 Activation Functions

Activation functions introduce non-linearity into neural networks, allowing them to learn
complex relationships in data. Composing affine layers without any nonlinearity
still gives a single affine transformation, regardless of depth.

#### ReLU (rectified linear unit)

The ReLU activation function is defined as:

$$
f(x) = \max(0, x)
$$

??? info "More details"

    Its derivative is:

    $$
    f'(x) =
    \begin{cases}
    1, & x > 0 \\
    0, & x < 0
    \end{cases}
    $$

    Strictly, ReLU is not differentiable at $x = 0$. In practice a subgradient is used, and the
    value $0$ is the conventional choice (the one adopted in the code below).

    ##### Advantages

    * Computationally efficient and easy to implement
    * Helps reduce the vanishing gradient problem
    * Encourages sparse activations since negative inputs produce zero output
    * Common default choice for hidden layers in deep networks

    ##### Disadvantages

    * Can suffer from the **dead ReLU problem**, in which a neuron outputs zero
    for most or all training inputs and may stop receiving useful gradients
    * Outputs are not zero-centered

```python
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.asarray(x > 0, dtype=float)
```

#### Leaky ReLU

Leaky ReLU introduces a small slope for negative inputs:

$$
f(x) =
\begin{cases}
x, & x > 0 \\
\alpha x, & x \leq 0
\end{cases}
$$

where $\alpha$ is typically 0.01. 

??? info "More details"

    Its derivative is:

    $$
    f'(x) =
    \begin{cases}
    1, & x > 0 \\
    \alpha, & x < 0
    \end{cases}
    $$

    ##### Advantages

    * Reduces the risk of dead neurons by allowing a nonzero slope for negative inputs
    * Maintains a small gradient for negative values

```python
def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.01):
    return np.where(x > 0, 1.0, alpha)
```

#### ELU (exponential linear unit)

For $\alpha>0$, ELU approaches $-\alpha$ as its input becomes very negative.

$$
f(x) =
\begin{cases}
x, & x > 0 \\
\alpha \left(e^{x} - 1\right), & x \leq 0
\end{cases}
$$

??? info "More details"

    ##### Advantages

    * Mean activations closer to zero, which can speed up convergence
    * Differentiable at zero when $\alpha=1$ (the common default)
    * Produces negative, saturating outputs rather than a constant zero

    ##### Disadvantages

    * More expensive than ReLU because of the exponential

```python
def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * np.expm1(np.minimum(x, 0)))

def elu_derivative(x, alpha=1.0):
    return np.where(x > 0, 1.0, alpha * np.exp(np.minimum(x, 0)))
```

#### Sigmoid

The sigmoid activation function maps inputs to values between 0 and 1:

$$
f(x) = \frac{1}{1 + e^{-x}}
$$

??? info "More details"

    Its derivative is:

    $$
    f'(x) = f(x)\left(1 - f(x)\right)
    $$

    ##### Common Use Cases

    * Output layer for binary classification
    * Gate functions in recurrent architectures such as LSTMs and GRUs

    ##### Disadvantages

    * Suffers from the vanishing gradient problem for large positive or negative inputs, where
    the derivative approaches zero
    * Outputs are not zero-centered
    * More computationally expensive than ReLU

```python
def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))  # Avoid overflow for large negative inputs.

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)
```

#### Tanh (Hyperbolic Tangent)

The hyperbolic tangent function is defined as:

$$
f(x) = \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

??? info "More details"

    Its derivative is:

    $$
    f'(x) = 1 - \tanh^2(x)
    $$

    ##### Advantages

    * Outputs of either sign can aid optimization compared with sigmoid
    * Produces stronger gradients near the origin, where $f'(0) = 1$ compared with $0.25$ for
    sigmoid

    ##### Disadvantages

    * Still affected by vanishing gradients for large input magnitudes

```python
def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x)**2
```

#### Softmax (Multi-Class Output)

Softmax converts a vector of raw scores $\mathbf{x} \in \mathbb{R}^{K}$ into a probability
distribution over $K$ classes:

$$
\operatorname{softmax}(\mathbf{x})_i = \frac{e^{x_i}}{\sum_{j=1}^{K} e^{x_j}}, \qquad i = 1, \dots, K
$$

??? info "More details"

    ##### Properties

    * Outputs are positive and sum to 1
    * Commonly used in the output layer for multi-class classification

```python
def softmax(x, axis=0):  # Classes in rows by default. Use axis=1 for (samples, classes).
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))  # Numerical stability
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
```

#### Activation Function Selection Guide

| Layer Type                                  | Recommended Activation | Reason                                                  |
| ------------------------------------------- | ---------------------- | ------------------------------------------------------- |
| Hidden layers (general)                     | ReLU                   | Fast, simple, and effective for deep networks           |
| Hidden layers (negative inputs)             | Leaky ReLU / ELU       | Allows gradients for negative pre-activations            |
| Output (regression)                         | Linear                 | Allows unrestricted output values                       |
| Binary classification at inference          | Sigmoid                | Converts a single logit to a probability                 |
| Multiclass classification at inference      | Softmax                | Converts class logits to probabilities                  |
| Recurrent neural networks                   | Tanh                   | Zero-centered and bounded activations improve stability |

### 1.4 Loss Functions and Backpropagation

Loss functions measure how well a neural network's predictions match the true target values.
During training, the optimizer adjusts the parameters to reduce the training loss.
Use separate validation data to assess whether the changes improve generalization.

The choice of loss function depends on the type of problem being solved, such as regression or
classification.

#### Mean Squared Error (MSE) — Regression

Mean Squared Error is one of the most common loss functions for regression tasks. It computes 
the average squared difference between predicted and true values:

$$
L(y, \hat{y}) =
\frac{1}{n}
\sum_{i=1}^{n}
(y_i - \hat{y}_i)^2
$$

where: $y_i$ is the true value, $\hat{y}_i$ is the predicted value, and $n$ is the number of samples.

??? info "More details"

    ##### Characteristics

    * Penalizes large prediction errors more strongly because of the squared term
    * Smooth and differentiable everywhere, which suits gradient-based optimization
    * Sensitive to outliers

    ##### Typical Use Cases

    * Molecular property prediction
    * Solubility estimation
    * Binding affinity prediction

```python
def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mse_derivative(y_true, y_pred):
    return 2 * (y_pred - y_true) / y_true.size
```

#### Mean Absolute Error (MAE) — Robust Regression

Mean Absolute Error computes the average absolute difference between predictions and targets:

$$
L(y, \hat{y}) =
\frac{1}{n}
\sum_{i=1}^{n}
|y_i - \hat{y}_i|
$$

??? info "More details"

    ##### Advantages

    * Less sensitive to large residuals than MSE. The absolute derivative with respect to a prediction
    is $1/n$ for any nonzero residual. The parameter gradient still depends on the input and the model.

    ##### Disadvantages

    * Nondifferentiable at zero error, where a subgradient is used
    * Gradients do not increase for large errors

    ##### Typical Use Cases

    * Noisy experimental datasets
    * Robust molecular property prediction

```python
def mae_loss(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))
```

#### Binary Cross-Entropy — Binary Classification

Binary Cross-Entropy (BCE) is commonly used for binary classification problems where the model
predicts the probability of belonging to a single class.

$$
L(y, \hat{y}) = -\frac{1}{n} \sum_{i=1}^{n}
\left[
y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)
\right]
$$

The predictions $\hat{y}_i$ are probabilities in $(0,1)$. In PyTorch,
prefer the raw model logits with `nn.BCEWithLogitsLoss`, which combines the
sigmoid transformation and binary cross-entropy in a numerically stable way.

??? info "More details"

    ##### Typical Use Cases

    * Toxic vs. non-toxic prediction
    * Active vs. inactive compounds
    * Disease classification

    ##### Common Output Activation

    * Sigmoid for converting inference-time logits to probabilities

```python
def binary_crossentropy(y_true, y_pred):
    epsilon = 1e-15  # Prevent log(0)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), epsilon, 1 - epsilon)

    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )
```

#### Categorical Cross-Entropy — Multi-Class Classification

Categorical Cross-Entropy is used when predicting one class among several mutually exclusive
categories.

$$
L(y, \hat{y}) =
-\frac{1}{n}
\sum_{i=1}^{n}
\sum_{j=1}^{C}
y_{ij}\log(\hat{y}_{ij})
$$

where: $C$ is the number of classes, $y_{ij}$ is the true label indicator,
and $\hat{y}_{ij}$ is the predicted probability for class $j$.

??? info "More details"

    The equation uses one-hot encoded targets: exactly one $y_{ij}$ equals 1 for
    each sample. PyTorch's `nn.CrossEntropyLoss` typically accepts integer class
    indices and raw logits, without an explicit softmax in the model.

    ##### Typical Use Cases

    * Assigning a compound to one of several mutually exclusive classes. Use separate binary outputs if several functional groups may coexist.
    * Protein family prediction
    * Multi-class toxicity prediction

    ##### Common Output Activation

    * Softmax for converting inference-time logits to class probabilities

```python
def categorical_crossentropy(y_true, y_pred):
      # y_true, y_pred: (n_samples, C), with one-hot targets and softmax(logits, axis=1)
    epsilon = 1e-15
    y_pred = np.clip(np.asarray(y_pred, dtype=float), epsilon, 1 - epsilon)

    return -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]
```

#### Backpropagation

Backpropagation applies reverse-mode automatic differentiation to compute gradients of the
loss with respect to model parameters. The optimizer then uses those gradients to update the parameters.

The algorithm relies on the **chain rule of calculus** to efficiently propagate errors backward
through the network.

#### Main Steps of a Training Iteration

##### 1. Forward Pass

* Compute activations layer by layer
* Generate predictions
* Evaluate the loss function

##### 2. Loss Gradient Computation

* Compute the gradient of the loss with respect to the output activations

##### 3. Backward Pass

* Propagate gradients backward through each layer
* Compute gradients for weights and biases

##### 4. Parameter update

* Update parameters using gradient descent or an optimization algorithm such as Adam

#### Mathematical Formulation

For layer $l$, let each column of $d\mathbf{A}$ and $d\mathbf{Z}$ represent the derivative of one sample’s loss. Average over the batch only when computing the parameter gradients.

$$
\mathbf{Z}^{[l]}
=
\mathbf{W}^{[l]}
\mathbf{A}^{[l-1]}
+
\mathbf{b}^{[l]}
$$

$$
\mathbf{A}^{[l]}
=
f\left(\mathbf{Z}^{[l]}\right)
$$

where:

* $\mathbf{W}^{[l]}$ is the weight matrix,
* $\mathbf{b}^{[l]}$ is the bias vector,
* $\mathbf{A}^{[l-1]}$ are the activations from the previous layer,
* $f$ is the activation function.

##### Error term

$$
d\mathbf{Z}^{[l]}
=
d\mathbf{A}^{[l]}
\odot
f'\left(\mathbf{Z}^{[l]}\right)
$$

Here $\odot$ denotes element-wise multiplication. This formula applies to element-wise activations. Softmax couples classes and requires a different derivative.

##### Weight gradient

$$
d\mathbf{W}^{[l]}
=
\frac{1}{m}
d\mathbf{Z}^{[l]}
\left(\mathbf{A}^{[l-1]}\right)^T
$$

##### Bias gradient

$$
d\mathbf{b}^{[l]}
=
\frac{1}{m}
\sum_{i=1}^{m}
d\mathbf{Z}^{[l](i)}
$$

##### Propagated gradient

$$
d\mathbf{A}^{[l-1]}
=
\left(\mathbf{W}^{[l]}\right)^T
d\mathbf{Z}^{[l]}
$$

where:

* $m$ is the number of training samples in the batch,
* $f'$ is the derivative of the activation function,
* $\mathbf{W}^{[l]}$ and $\mathbf{b}^{[l]}$ are the weights and biases of layer $l$.

#### Example: Backpropagation for a Three-Layer Network

The following implementation computes gradients for a neural network with two hidden ReLU layers
and a linear output layer. Run the forward pass and ReLU definitions first. Section 1.5 combines these functions into one training epoch.

??? note "Advanced: implementing backpropagation in NumPy"

    ```python
    def backward_propagation(X, Y, cache, parameters):
        """
        Backpropagation for a 3-layer neural network.

        Architecture:
            Input -> ReLU -> ReLU -> Linear Output

        Args:
            X: input features (n_features, m_samples)
            Y: true target values (n_outputs, m_samples)
            cache: stored activations and pre-activations
            parameters: dictionary containing weights and biases

        Returns:
            gradients: dictionary of parameter gradients
        """

        m = X.shape[1]

        # Retrieve cached values
        A1, A2, A3 = cache['A1'], cache['A2'], cache['A3']
        Z1, Z2 = cache['Z1'], cache['Z2']

        # Output gradient for MSE averaged over samples and outputs.
        # dW3 below divides by the batch size m, so include 2/n_outputs.
        dZ3 = 2.0 * (A3 - Y) / A3.shape[0]

        dW3 = (1 / m) * np.dot(dZ3, A2.T)
        db3 = (1 / m) * np.sum(dZ3, axis=1, keepdims=True)

        # Hidden layer 2
        dA2 = np.dot(parameters['W3'].T, dZ3)
        dZ2 = dA2 * relu_derivative(Z2)

        dW2 = (1 / m) * np.dot(dZ2, A1.T)
        db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

        # Hidden layer 1
        dA1 = np.dot(parameters['W2'].T, dZ2)
        dZ1 = dA1 * relu_derivative(Z1)

        dW1 = (1 / m) * np.dot(dZ1, X.T)
        db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

        gradients = {
            'dW1': dW1, 'db1': db1,
            'dW2': dW2, 'db2': db2,
            'dW3': dW3, 'db3': db3
        }

        return gradients
    ```

### 1.5 Optimization Algorithms

Optimization algorithms are responsible for updating the parameters of a neural network in order
to minimize the loss function. During training, the optimizer uses gradients computed through
backpropagation to determine how the weights and biases should change to improve model
performance. Efficient optimization is essential in deep learning because neural networks often contain
millions of parameters and highly non-convex loss surfaces.

#### Gradient Descent

Gradient descent is the foundational optimization method used in machine learning. The main idea
is to update parameters in the direction opposite to the gradient of the loss function.

For a parameter matrix $\mathbf{W}$ and bias vector $\mathbf{b}$:

$$
\mathbf{W}
\leftarrow
\mathbf{W}
-\alpha
\frac{\partial L}{\partial \mathbf{W}}
$$

$$
\mathbf{b}
\leftarrow
\mathbf{b}
-\alpha
\frac{\partial L}{\partial \mathbf{b}}
$$

where:

* $L$ is the loss function,
* $\alpha$ is the learning rate,
* $\frac{\partial L}{\partial \mathbf{W}}$ and $\frac{\partial L}{\partial \mathbf{b}}$ are
gradients computed through backpropagation.

The learning rate controls the step size of each parameter update:
large learning rates may cause unstable training or divergence while
small learning rates can lead to very slow convergence.

#### Batch Gradient Descent

Batch gradient descent computes gradients using the **entire training dataset** before updating
the parameters.

##### Advantages

* Uses the full training-loss gradient for each update
* Can converge smoothly for a smooth convex loss with a suitable step size

##### Disadvantages

* Computationally expensive for large datasets
* A single full-batch pass can require substantial memory. Accumulating gradients over smaller batches is an alternative.
* Updates occur infrequently

```python
def gradient_descent(parameters, gradients, learning_rate):
    """
    Update parameters using batch gradient descent.
    """

    for key in parameters.keys():
        parameters[key] -= learning_rate * gradients['d' + key]

    return parameters
```

#### Stochastic Gradient Descent (SGD)

In its single-sample form, stochastic gradient descent uses **one training example** per update. Libraries also use the name SGD for mini-batch updates.

For sample $i$:

$$
\mathbf{W}
\leftarrow
\mathbf{W}
-\alpha
\frac{\partial L_i}{\partial \mathbf{W}}
$$

##### Advantages

* Fast parameter updates
* Requires less memory
* Noise in the updates may help escape shallow local minima or saddle points

##### Disadvantages

* Highly noisy optimization trajectory
* Less stable convergence
* Training loss fluctuates significantly

SGD is commonly combined with momentum and learning rate scheduling to improve convergence.

#### Mini-Batch Gradient Descent

Mini-batch gradient descent is the most widely used training strategy in deep learning. Instead
of using the full dataset or a single sample, the optimizer updates parameters using small
batches of training examples.

Batch sizes of 32 to 256 are common starting points. Use smaller batches for small datasets or large structures.

##### Benefits

* More computationally efficient on GPUs
* More stable than pure SGD
* Updates parameters more frequently than full-batch gradient descent
* Provides a good balance between convergence quality and computational cost

For independent training examples, **shuffle at the start of
each epoch**. Keep the order within each time series or SMILES string intact. Without shuffling, the same examples appear in the
same order at each pass, which correlates successive updates. This matters particularly for
chemical datasets, which are frequently stored sorted by scaffold, assay, or molecular weight.

??? note "Advanced: one epoch using the NumPy forward, backward and gradient descent functions above"

    ```python
    def mini_batch_gradient_descent(
        X,
        Y,
        parameters,
        batch_size=32,
        learning_rate=0.01,
        rng=None
    ):
        """
        Mini-batch gradient descent implementation (one epoch).
        """

        m = X.shape[1]

        # Shuffle the samples at the start of the epoch
        rng = np.random.default_rng() if rng is None else rng
        permutation = rng.permutation(m)

        X_shuffled = X[:, permutation]
        Y_shuffled = Y[:, permutation]

        # Iterate over batches, including a final partial batch if
        # m is not divisible by batch_size
        for start in range(0, m, batch_size):

            end = min(start + batch_size, m)

            X_batch = X_shuffled[:, start:end]
            Y_batch = Y_shuffled[:, start:end]

            # Forward propagation
            predictions, cache = forward_propagation(X_batch, parameters)

            # Backpropagation
            gradients = backward_propagation(
                X_batch,
                Y_batch,
                cache,
                parameters
            )

            # Parameter update
            parameters = gradient_descent(
                parameters,
                gradients,
                learning_rate
            )

        return parameters
    ```

#### Momentum

Momentum improves SGD by accumulating a running average of previous gradients. This helps
accelerate optimization in consistent directions while reducing oscillations.

The velocity update is:

$$
\mathbf{v}
\leftarrow
\beta \mathbf{v}
+
(1-\beta)
\frac{\partial L}{\partial \mathbf{W}}
$$

The parameters are then updated using the velocity term:

$$
\mathbf{W}
\leftarrow
\mathbf{W}
-\alpha \mathbf{v}
$$

where:

* $\mathbf{v}$ is the velocity term, initialized to zero,
* $\beta$ is the momentum coefficient, typically $0.9$ or $0.99$.

Two conventions are in common use. The form above is an exponential moving average of the
gradients. Classical (Polyak) momentum — and the implementation in PyTorch's
`SGD(momentum=...)` — instead omits the $(1-\beta)$ factor:

$$
\mathbf{v} \leftarrow \beta\mathbf{v} + \frac{\partial L}{\partial \mathbf{W}}.
$$

The two differ by a factor of $(1-\beta)$ in the effective step size, which is a factor of ten
at $\beta = 0.9$. This is worth keeping in mind when transferring a learning rate between
implementations.

##### Benefits

* Faster convergence
* Reduced oscillations
* Improved optimization in narrow valleys of the loss surface

??? note "Advanced: implementing momentum in NumPy"

    ```python
    def momentum_optimizer(
        parameters,
        gradients,
        velocity,
        beta=0.9,
        learning_rate=0.01
    ):
        """
        Parameter update with momentum.
        The velocity dictionary should be initialized with zero arrays
        matching each parameter, e.g. velocity = {"v"+k: np.zeros_like(w) for k, w in parameters.items()}.
        """

        for key in parameters.keys():

            # Update velocity
            velocity['v' + key] = (
                beta * velocity['v' + key]
                + (1 - beta) * gradients['d' + key]
            )

            # Update parameters
            parameters[key] -= (
                learning_rate * velocity['v' + key]
            )

        return parameters, velocity
    ```

#### RMSprop (Root Mean Square Propagation)

RMSprop adapts the learning rate individually for each parameter based on the recent magnitude
of gradients. It scales each current gradient by the reciprocal of a running root mean square
plus a small constant in the denominator. The actual step also depends on the current gradient.

The moving average of squared gradients is computed as:

$$
\mathbf{s}
\leftarrow
\beta \mathbf{s}
+
(1-\beta)
\left(
\frac{\partial L}{\partial \mathbf{W}}
\right)^2
$$

The parameter update becomes:

$$
\mathbf{W}
\leftarrow
\mathbf{W}
-\alpha
\frac{
\dfrac{\partial L}{\partial \mathbf{W}}
}{
\sqrt{\mathbf{s}} + \epsilon
}
$$

where:

* $\epsilon$ is a small constant for numerical stability, typically $10^{-8}$,
* $\beta$ is set to $0.9$ here. The corresponding PyTorch argument is `alpha`, which defaults to $0.99$.

All operations are element-wise. Note that some references place $\epsilon$ inside the square
root, as $\sqrt{\mathbf{s} + \epsilon}$. The forms can differ markedly for small gradients. Adding it after the square root
matches the implementation below and PyTorch's default.

##### Benefits

* Automatically adjusts learning rates
* Works well for non-stationary objectives
* Particularly useful for recurrent neural networks

??? note "Advanced: implementing RMSprop in NumPy"

    ```python
    def rmsprop_optimizer(
        parameters,
        gradients,
        rms_cache,
        beta=0.9,
        learning_rate=0.001,
        epsilon=1e-8
    ):
        """
        RMSprop optimization.
        rms_cache holds the moving average of squared gradients and
        should be initialized as {"s"+k: np.zeros_like(w) for k, w in parameters.items()}.
        """

        for key in parameters.keys():

            # Update squared gradient cache
            rms_cache['s' + key] = (
                beta * rms_cache['s' + key]
                + (1 - beta) * gradients['d' + key] ** 2
            )

            # Update parameters
            parameters[key] -= (
                learning_rate
                * gradients['d' + key]
                / (np.sqrt(rms_cache['s' + key]) + epsilon)
            )

        return parameters, rms_cache
    ```

#### Adam (Adaptive Moment Estimation)

Adam combines the ideas of momentum and RMSprop. It maintains:

* A moving average of gradients (first moment)
* A moving average of squared gradients (second moment)

##### First Moment Estimate

$$
\mathbf{m}
\leftarrow
\beta_1 \mathbf{m}
+
(1-\beta_1)
\frac{\partial L}{\partial \mathbf{W}}
$$

##### Second Moment Estimate

$$
\mathbf{v}
\leftarrow
\beta_2 \mathbf{v}
+
(1-\beta_2)
\left(
\frac{\partial L}{\partial \mathbf{W}}
\right)^2
$$

##### Bias Correction

$$
\hat{\mathbf{m}}
=
\frac{\mathbf{m}}{1-\beta_1^t}
$$

$$
\hat{\mathbf{v}}
=
\frac{\mathbf{v}}{1-\beta_2^t}
$$

Both moments are initialized to zero, which biases them toward zero during the first few
iterations. The correction terms above, where $t$ is the iteration counter starting at 1,
compensate for this and matter most in early training.

##### Parameter update

$$
\mathbf{W}
\leftarrow
\mathbf{W}
-\alpha
\frac{
\hat{\mathbf{m}}
}{
\sqrt{\hat{\mathbf{v}}} + \epsilon
}
$$

Typical hyperparameter values are:

$$
\beta_1 = 0.9,
\quad
\beta_2 = 0.999,
\quad
\epsilon = 10^{-8}
$$

##### Benefits

* Often makes rapid initial progress
* Adapts the step size for each parameter
* Good default optimizer for many deep learning applications

??? note "Advanced: implementing Adam in NumPy"

    ```python
    def adam_optimizer(
        parameters,
        gradients,
        adam_cache,
        t,
        beta1=0.9,
        beta2=0.999,
        learning_rate=0.001,
        epsilon=1e-8
    ):
        """
        Adam optimization with bias correction.
        t counts updates from 1. Initialize adam_cache once with
        {p+k: np.zeros_like(w) for k, w in parameters.items() for p in ("m", "v")}.
        """

        for key in parameters.keys():

            # First moment
            adam_cache['m' + key] = (
                beta1 * adam_cache['m' + key]
                + (1 - beta1) * gradients['d' + key]
            )

            # Second moment
            adam_cache['v' + key] = (
                beta2 * adam_cache['v' + key]
                + (1 - beta2) * gradients['d' + key] ** 2
            )

            # Bias correction
            m_corrected = (
                adam_cache['m' + key]
                / (1 - beta1 ** t)
            )

            v_corrected = (
                adam_cache['v' + key]
                / (1 - beta2 ** t)
            )

            # Parameter update
            parameters[key] -= (
                learning_rate
                * m_corrected
                / (np.sqrt(v_corrected) + epsilon)
            )

        return parameters, adam_cache
    ```

#### AdamW (Adam with Weight Decay)

AdamW modifies Adam by decoupling weight decay from the gradient update.

The distinction is where the decay enters. Adding the penalty $\frac{\lambda}{2}\lVert\mathbf{W}\rVert_F^2$ to the loss means
adding $\lambda\mathbf{W}$ to the gradient, so the penalty passes through the moment estimates
and the adaptive denominator $\sqrt{\hat{\mathbf{v}}}+\epsilon$. The resulting shrinkage depends
on the history of the gradients for each parameter. AdamW
instead applies the decay directly to the weights, independently of the adaptive scaling:

$$
\mathbf{W}
\leftarrow
\mathbf{W}
-
\alpha
\left(
\frac{
\hat{\mathbf{m}}
}{
\sqrt{\hat{\mathbf{v}}} + \epsilon
}
+
\lambda \mathbf{W}
\right)
$$

where: $\lambda$ is the weight decay coefficient.

##### Benefits

* Allows weight decay to be tuned separately from adaptive gradient scaling
* Can improve generalization when validated for the task
* Commonly used in transformer architectures and modern deep learning models

```python
import torch.optim as optim
from torch import nn
model = nn.Linear(5, 1)  # Small regression model for the next three snippets.

optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01
)
```

#### Learning rate scheduling

The learning rate is an important hyperparameter. A fixed rate can work well, but
changing it during training may help. A larger rate can speed up early progress,
while a smaller rate later can reduce oscillations near a minimum.
A learning rate schedule specifies how $\alpha$ changes during training.

Common strategies include:

* **Step decay**: multiply the learning rate by a fixed factor at predetermined epochs
* **Exponential decay**: $\alpha_t = \alpha_0 e^{-kt}$
* **Cosine annealing**: decrease the rate following a cosine curve, widely used in modern
  training pipelines
* **Reduce on plateau**: lower the rate when the validation loss stops improving
* **Warmup**: increase the rate linearly for the first few hundred or thousand steps before
  applying a decay schedule; this stabilizes early training, particularly for transformers

```python
import torch
import torch.optim as optim

optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

# Cosine annealing over 100 epochs on a fixed synthetic batch.
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
inputs = torch.randn(32, 5)
targets = inputs.sum(dim=1, keepdim=True)

# Alternative: after validation, call scheduler.step(val_loss) for ReduceLROnPlateau.
# scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)

for epoch in range(100):
    optimizer.zero_grad()
    loss = (model(inputs) - targets).square().mean()
    loss.backward()
    optimizer.step()
    scheduler.step()  # Cosine schedule, once per epoch after optimizer.step().
```

#### Gradient clipping

When gradients become very large, a single update can destroy the progress made so far. Gradient
clipping bounds the norm of the gradient before the update is applied, which stabilizes training
for recurrent networks and deep architectures in particular:

```python
import torch.nn.utils as utils
optimizer.zero_grad()
loss = (model(inputs) - targets).square().mean()  # Fresh forward pass on the example batch

loss.backward()
utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

#### Optimizer Selection Guide (Starting Points)

| Scenario                      | Recommended Optimizer | Typical Learning Rate  |
| ----------------------------- | --------------------- | ---------------------- |
| General-purpose training      | Adam                  | $10^{-3}$              |
| Very large datasets           | SGD with momentum     | $10^{-2}$ with decay   |
| Recurrent neural networks     | Adam or RMSprop       | $10^{-3}$ to $10^{-4}$ |
| Fine-tuning pretrained models | AdamW                 | $10^{-5}$ to $10^{-4}$ |
| Sparse embedding gradients    | SparseAdam for these parameters | $10^{-3}$    |
| Weight decay                  | AdamW or SGD          | Tune rate and decay together |

An instructive comparison of different optimizers can be found in 
[mlreview_notebooks](https://github.com/Emergent-Behaviors-in-Biology/mlreview_notebooks/blob/master/NB2_CIV-gradient_descent.ipynb){:target="_blank"}
([arxiv:1803.08823](https://arxiv.org/pdf/1803.08823){:target="_blank"}).

## 2. Feedforward Neural Networks

### 2.1 Feedforward Neural Network Architecture Design

A **feedforward neural network (FNN)** is one of the most fundamental neural network
architectures in deep learning. In an FNN, information flows sequentially from the input layer
through one or more hidden layers to the output layer, without recurrent or feedback
connections.

For chemical engineering applications, the inputs may be molecular descriptors, fingerprints,
formulation variables, or process measurements. The network predicts a property such as
solubility, viscosity, reaction yield, or a classification label.

![Feedforward network for molecular property prediction](images/fnn_architecture.png)

Mathematically, the transformation at layer $l$ is:

$$
\mathbf{A}^{[l]}
=
f\left(
\mathbf{W}^{[l]}\mathbf{A}^{[l-1]}
+
\mathbf{b}^{[l]}
\right)
$$

where:

* $\mathbf{A}^{[l-1]}$ are the activations from the previous layer,
* $\mathbf{W}^{[l]}$ is the weight matrix,
* $\mathbf{b}^{[l]}$ is the bias vector,
* $f(\cdot)$ is the activation function.

For a single molecule, each activation is a column vector. With multiple samples stored as
columns, the same equation applies to a matrix of activations, with biases broadcast across
samples. PyTorch’s `nn.Linear` accepts a batch with samples in rows and uses the transpose of the weight matrix in that convention.

For molecular machine learning, feedforward networks are commonly applied to molecular
fingerprints, physicochemical descriptors, or learned molecular embeddings.

#### Design principles

Designing an effective neural network architecture requires balancing:

* model complexity,
* computational cost,
* generalization ability,
* and training stability.

A network that is too small may underfit the data, while an excessively large network may
overfit and memorize the training set.

##### Input layer

The input dimension corresponds to the number of molecular features.
Examples:

* Morgan fingerprints: $1024$–$4096$ bits
* Molecular descriptors: tens to hundreds of features
* Learned embeddings: variable dimensionality

For a $2048$-bit Morgan fingerprint:

$$
\text{Input dimension} = 2048
$$

##### Hidden layers

Hidden layers learn increasingly abstract representations of molecular structure-property
relationships. General recommendations:

* Consider modest hidden dimensions, such as 128–512 units, as initial candidates
* Try shallower and narrower models before increasing complexity
* Use ReLU-family activations as a practical starting point

A common strategy is:

$$
512 \rightarrow 256 \rightarrow 128
$$

which progressively compresses the learned representation.

##### Output layer

The output layer depends on the prediction task.

| Task                       | Output neurons    | Activation |
| -------------------------- | ----------------- | ---------- |
| Regression                 | 1                 | Linear     |
| Binary classification      | 1                 | Sigmoid    |
| Multi-class classification | Number of classes | Softmax    |

Examples:

* Solubility prediction → single linear neuron
* Toxic/non-toxic classification → sigmoid output
* Protein family classification → softmax output

These activations describe outputs at inference. In PyTorch, use raw logits when training
with `BCEWithLogitsLoss` or `CrossEntropyLoss`, which apply the appropriate probability
transformations internally.

??? note "Example"

    ```python
    import torch.nn as nn

    model = nn.Sequential(
        nn.Linear(2048, 512),
        nn.ReLU(),

        nn.Linear(512, 256),
        nn.ReLU(),

        nn.Linear(256, 128),
        nn.ReLU(),

        nn.Linear(128, 1)
    )
    ```

??? info "Advanced material: Common Architecture Patterns"

    ##### Pattern 1: Pyramid architecture

    A useful starting design for some molecular property prediction tasks.

    ```text
    Input (2048)
        ↓
    Hidden Layer (512)
        ↓
    Hidden Layer (256)
        ↓
    Hidden Layer (128)
        ↓
    Output (1)
    ```

    **Characteristics:**

    * Gradually compresses information
    * Encourages hierarchical feature learning
    * Reduces parameter count in deeper layers
    * May improve generalization, depending on the dataset and regularization

    This architecture is one option when the input is high-dimensional, as with molecular
    fingerprints.

    ##### Pattern 2: Bottleneck (hourglass) architecture

    ```text
    Input (2048)
        ↓
    Hidden Layer (256)
        ↓
    Bottleneck Layer (128)
        ↓
    Hidden Layer (256)
        ↓
    Output (1)
    ```

    **Characteristics:**

    * Encourages, but does not guarantee, compact internal representations
    * Can be useful for feature extraction when trained and evaluated appropriately

    The bottleneck layer acts as a compressed representation of the molecule. Note that the diagram
    above is a bottleneck *regressor*: it narrows and then re-expands before producing a single
    prediction. A true autoencoder shares the same hourglass shape but reconstructs its own input,
    so its output layer would have dimension 2048 rather than 1, and it is trained without labels.

    ##### Pattern 3: Constant-width architecture

    ```text
    Input (2048)
        ↓
    Hidden Layer (256)
        ↓
    Hidden Layer (256)
        ↓
    Hidden Layer (256)
        ↓
    Output (1)
    ```

    **Characteristics:**

    * Maintains representational capacity across layers
    * Useful for highly non-linear mappings
    * Easier to tune than aggressively shrinking architectures

    This design maintains width, although the extra parameters can overfit small molecular datasets.

    #### Depth vs. Width Trade-Off

    The architecture depth and width strongly affect learning behavior.

    | Architecture Type      | Advantages                                           | Disadvantages                                         | Best Use Cases                                  |
    | ---------------------- | ---------------------------------------------------- | ----------------------------------------------------- | ----------------------------------------------- |
    | Deep and narrow        | Can build hierarchical features                      | Optimization can be difficult                         | Tasks that benefit from composing many operations |
    | Shallow and wide       | Shorter path for gradients                           | Wide layers can require many parameters                | A useful comparison on tabular descriptors       |
    | Balanced architectures | Good compromise between expressiveness and stability | May not fully optimize extreme cases                  | Recommended starting point                      |

    One candidate architecture for molecular property prediction is:

    $$
    2048 \rightarrow 512 \rightarrow 256 \rightarrow 128 \rightarrow 1
    $$

#### Regularization Strategies

Deep neural networks can easily overfit molecular datasets, especially when training data are
limited.

Common regularization methods include:

* Dropout
* Weight decay
* Early stopping
* Batch normalization (primarily for optimization; it is not a substitute for regularization)

##### Dropout

Dropout randomly disables neurons during training to reduce co-adaptation. If the dropout
probability is $p$, each neuron is retained with probability $1 - p$. Typical values are
$p = 0.2$ to $0.5$.

Two practical points are easy to overlook. Dropout is applied **only during training**: at
evaluation time all neurons are active, which is why `model.eval()` must be called before
validation. PyTorch implements *inverted* dropout, scaling the surviving activations by
$1/(1-p)$ during training so that the expected activation is unchanged and no rescaling is
needed at inference.

##### Batch normalization

Batch normalization standardizes activations within a mini-batch:

$$
\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}
$$

$$
y = \gamma \hat{x} + \beta
$$

The learnable parameters $\gamma$ and $\beta$ allow each normalized feature to be rescaled and shifted.
The small constant $\epsilon$ avoids division by zero for features with no variation in a batch.
During training, $\mu_B$ and $\sigma_B^2$ are computed from the current mini-batch. By default,
at inference, running estimates accumulated during training are used instead, so batch
normalization behaves differently in `train()` and `eval()` modes.

Batch normalization often:

* stabilizes training,
* improves gradient flow,
* and enables larger learning rates.

#### Parameters and Hyperparameters

In machine learning, parameters are internal values that a model learns from the training
data to minimize a loss function. In neural networks, these include the weights and biases
associated with each layer. Hyperparameters are configuration settings that control the
model architecture and the learning process. They can be selected manually or optimized
systematically using validation data. For example, the amount of neurons of hidden layers 
and activation function are hyperparameters, while the weights connecting these neurons are 
parameters learned during training.

### 2.2 Full training example

**Complete Training Pipeline:**

The example below trains a feedforward network on Morgan fingerprints. The synthetic data are
constructed so that no molecule appears in more than one split; see the note following the code
for why this matters. This cell is self-contained and requires NumPy, Matplotlib, PyTorch, scikit-learn and RDKit.

??? note "Example"

    ```python
    import copy
    import numpy as np
    import matplotlib.pyplot as plt

    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator


    class MolecularFNN(nn.Module):
        """Feedforward neural network for molecular property prediction."""

        def __init__(self, input_dim=2048, hidden_dims=(512, 256, 128),
                     output_dim=1, dropout_rate=0.3):
            super().__init__()

            layers = []
            prev_dim = input_dim

            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout_rate))
                prev_dim = hidden_dim

            layers.append(nn.Linear(prev_dim, output_dim))
            self.network = nn.Sequential(*layers)

            self._initialize_weights()

        def _initialize_weights(self):
            # He (Kaiming) initialization is matched to ReLU activations.
            # Use the linear gain for the output layer, which has no ReLU.
            # The final layer is the last module in the sequential network.
            # Initialize biases to zero in both cases.
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_normal_(
                        module.weight,
                        mode="fan_in",
                        nonlinearity="linear" if module is self.network[-1] else "relu"
                    )
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        def forward(self, x):
            return self.network(x)


    class MolecularDataset(Dataset):
        """Dataset that converts SMILES strings into Morgan fingerprints."""

        def __init__(self, smiles_list, labels, radius=2, n_bits=2048):
            generator = GetMorganGenerator(radius=radius, fpSize=n_bits)
            if len(smiles_list) != len(labels):
                raise ValueError("Provide one label per molecule.")

            fingerprints = []
            valid_labels = []

            for smiles, label in zip(smiles_list, labels):
                mol = Chem.MolFromSmiles(str(smiles))

                if mol is None:
                    raise ValueError(f"Invalid SMILES: {smiles}")

                fp = generator.GetFingerprint(mol)

                array = np.zeros((n_bits,), dtype=np.float32)
                DataStructs.ConvertToNumpyArray(fp, array)

                fingerprints.append(array)
                valid_labels.append(label)

            if len(fingerprints) == 0:
                raise ValueError("No valid molecules were found in the dataset.")

            self.fingerprints = torch.tensor(
                np.asarray(fingerprints),
                dtype=torch.float32
            )

            self.labels = torch.tensor(
                np.asarray(valid_labels),
                dtype=torch.float32
            ).view(-1, 1)

        def __len__(self):
            return len(self.fingerprints)

        def __getitem__(self, idx):
            return self.fingerprints[idx], self.labels[idx]


    def train_epoch(model, train_loader, criterion, optimizer, device):
        model.train()
        total_loss = 0.0
        n_seen = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            n_seen += batch_x.size(0)

        # Normalize by samples actually seen, since drop_last=True may
        # discard a partial final batch.
        return total_loss / n_seen


    def validate(model, val_loader, criterion, device):
        model.eval()

        total_loss = 0.0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                predictions = model(batch_x)
                loss = criterion(predictions, batch_y)

                total_loss += loss.item() * batch_x.size(0)

                all_predictions.append(predictions.cpu().numpy())
                all_labels.append(batch_y.cpu().numpy())

        avg_loss = total_loss / len(val_loader.dataset)

        all_predictions = np.concatenate(all_predictions).ravel()
        all_labels = np.concatenate(all_labels).ravel()

        rmse = np.sqrt(mean_squared_error(all_labels, all_predictions))
        mae = mean_absolute_error(all_labels, all_predictions)
        r2 = r2_score(all_labels, all_predictions)

        return avg_loss, rmse, mae, r2


    def train_molecular_model(smiles_train, y_train, smiles_val, y_val, config=None):
        if config is None:
            config = {
                "input_dim": 2048,
                "hidden_dims": (512, 256, 128),
                "output_dim": 1,
                "dropout_rate": 0.3,
                "learning_rate": 1e-3,
                "batch_size": 64,
                "epochs": 100,
                "patience": 15,
                "device": "cuda" if torch.cuda.is_available() else "cpu",
            }

        device = torch.device(config["device"])
        print(f"Using device: {device}")

        train_dataset = MolecularDataset(
            smiles_train,
            y_train,
            n_bits=config["input_dim"]
        )

        val_dataset = MolecularDataset(
            smiles_val,
            y_val,
            n_bits=config["input_dim"]
        )

        # BatchNorm1d needs at least two samples per training batch.
        # Drop a partial batch only when it would contain a single observation.
        if min(len(train_dataset), config["batch_size"]) < 2:
            raise ValueError("Use at least two training samples and a batch size of at least two.")
        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            drop_last=(len(train_dataset) % config["batch_size"] == 1)
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config["batch_size"],
            shuffle=False
        )

        model = MolecularFNN(
            input_dim=config["input_dim"],
            hidden_dims=config["hidden_dims"],
            output_dim=config["output_dim"],
            dropout_rate=config["dropout_rate"]
        ).to(device)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5
        )

        history = {
            "train_loss": [],
            "val_loss": [],
            "val_rmse": [],
            "val_mae": [],
            "val_r2": [],
        }

        best_val_loss = float("inf")
        best_model_state = copy.deepcopy(model.state_dict())
        patience_counter = 0

        print("\nStarting training...")

        for epoch in range(config["epochs"]):
            train_loss = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device
            )

            val_loss, val_rmse, val_mae, val_r2 = validate(
                model,
                val_loader,
                criterion,
                device
            )

            scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_rmse"].append(float(val_rmse))
            history["val_mae"].append(float(val_mae))
            history["val_r2"].append(float(val_r2))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) % 10 == 0:
                current_lr = optimizer.param_groups[0]["lr"]
                print(f"Epoch {epoch + 1}/{config['epochs']}")
                print(f"  Train Loss: {train_loss:.4f}")
                print(
                    f"  Val Loss: {val_loss:.4f}, "
                    f"RMSE: {val_rmse:.4f}, "
                    f"MAE: {val_mae:.4f}, "
                    f"R²: {val_r2:.4f}, "
                    f"LR: {current_lr:.2e}"
                )

            if patience_counter >= config["patience"]:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

        model.load_state_dict(best_model_state)

        print("\nTraining complete.")
        print(f"Best validation loss: {best_val_loss:.4f}")

        return model, history


    def generate_synthetic_data(n_samples=1000, random_state=42):
        """
        Generate synthetic molecular data with a learnable target.

        The target is molecular weight plus Gaussian noise. Molecules are
        split into disjoint pools BEFORE sampling, so that no molecule
        appears in more than one split.
        """

        rng = np.random.default_rng(random_state)

        base_smiles = np.array([
            "CCO", "CC(C)O", "CCCO", "CC(C)CO", "CCCCO",
            "CCCCCO", "CC(C)(C)O", "OCCO", "OCCCO", "CCCCCCO",
            "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "Oc1ccccc1", "Nc1ccccc1",
            "Clc1ccccc1", "c1ccncc1", "c1ccsc1", "c1cc[nH]c1", "c1ccoc1",
            "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "CC(=O)OC", "CC(=O)OCC",
            "CCN", "CCCN", "CCNCC", "CCN(CC)CC", "NCCN",
            "CCCl", "CCBr", "CCI", "CCCCl", "CCCBr",
            "CC#N", "CCC#N", "C1CCCCC1", "C1CCCC1", "C1CCNCC1",
        ])

        # Split the unique molecules first, so the pools are disjoint
        idx = rng.permutation(len(base_smiles))
        n_train = int(0.7 * len(base_smiles))
        n_val = int(0.15 * len(base_smiles))

        pools = {
            "train": base_smiles[idx[:n_train]],
            "val": base_smiles[idx[n_train:n_train + n_val]],
            "test": base_smiles[idx[n_train + n_val:]],
        }

        splits = {}
        proportions = {"train": 0.7, "val": 0.15, "test": 0.15}

        for name, pool in pools.items():
            size = int(n_samples * proportions[name])
            sampled = rng.choice(pool, size=size)

            labels = []
            for smiles in sampled:
                mol = Chem.MolFromSmiles(smiles)
                mw = Descriptors.MolWt(mol)
                labels.append(mw + rng.normal(0, 2.0))

            splits[name] = (sampled, np.asarray(labels, dtype=np.float32))

        return splits


    torch.manual_seed(42)
    splits = generate_synthetic_data(1000)

    smiles_train, y_train = splits["train"]
    smiles_val, y_val = splits["val"]
    smiles_test, y_test = splits["test"]

    model, history = train_molecular_model(
        smiles_train,
        y_train,
        smiles_val,
        y_val
    )

    # Evaluate once on the held-out molecules after selecting the model.
    test_dataset = MolecularDataset(smiles_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    device = next(model.parameters()).device
    test_loss, test_rmse, test_mae, test_r2 = validate(
        model, test_loader, nn.MSELoss(), device
    )
    print(
        f"Held-out test results: MSE={test_loss:.3f}, "
        f"RMSE={test_rmse:.3f}, MAE={test_mae:.3f}, R²={test_r2:.3f}"
    )


    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(history["train_loss"], label="Train loss")
    plt.plot(history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.legend()
    plt.title("Training and validation loss")

    plt.subplot(1, 3, 2)
    plt.plot(history["val_rmse"], label="RMSE")
    plt.plot(history["val_mae"], label="MAE")
    plt.xlabel("Epoch")
    plt.ylabel("Error (Da)")
    plt.legend()
    plt.title("Validation errors")

    plt.subplot(1, 3, 3)
    plt.plot(history["val_r2"])
    plt.xlabel("Epoch")
    plt.ylabel("R² score")
    plt.title("Validation R²")

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150, bbox_inches="tight")
    plt.show()
    ```

**A note on this example.** The data are drawn from a small pool of molecules, so the same
structure appears many times within a split. This is fine for demonstrating the mechanics of a
training loop, but it is a poor benchmark. Only 28 distinct training molecules and six each for validation and testing
are available. A direct calculation of molecular mass from the formula is a useful baseline. Repeated molecules are not
independent observations. The code keeps the same molecule out of different partitions
to prevent molecule-identity leakage and overly optimistic validation results.
When adapting this pipeline to real data, choose a split that matches the intended use:
random splits probe a similar distribution, while scaffold splits test new structural cores.

### 2.3 Practical Recommendations and Training Guidelines

The short code snippets in this section illustrate individual practices rather than a
single executable program. Variables such as `X_train`, `X_val`, `optimizer`, and `epoch`
must be provided by the surrounding training pipeline.

Training neural networks for molecular property prediction requires more than selecting a model
architecture. Data quality, preprocessing, optimization settings, and regularization strategies
strongly influence model performance and generalization.

The following guidelines summarize common best practices for building stable and reliable
molecular deep learning models.

#### 1. Data preparation and preprocessing

Careful preprocessing is essential because neural networks are highly sensitive to inconsistent
or noisy inputs.

##### Feature scaling

Many molecular descriptors have very different numerical ranges. For example:

* molecular weight may range from $10$ to $1000$,
* partial charges may lie between $-1$ and $1$,
* counts of functional groups are often small integers.

Large scale differences can make optimization unstable.

A common solution is **standardization**:

$$
x_{\text{scaled}}
=
\frac{x - \mu}{\sigma}
$$

where:

* $\mu$ is the feature mean on the training set,
* $\sigma$ is the feature standard deviation on the training set.

For nonconstant features, the transformed training columns have zero mean and unit variance. Use the same statistics for validation and test inputs.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# Use the same statistics for validation/test data
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
```

**Important note.** Bit fingerprints, including binary Morgan fingerprints, have entries

$$
x_i \in \{0, 1\},
$$

and are typically used directly without scaling. Feature normalization matters far more for
continuous descriptors.

##### Missing values

Ordinary dense layers need finite numerical inputs. Investigate invalid values such as

```text
NaN
inf
None
```

Missing values should be:

* removed,
* imputed,
* or replaced using domain-specific rules.

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)
```

Fit the imputer on training rows only, then transform both validation and test rows before scaling. Handle infinities separately, since this imputer expects NaNs for missing entries.

##### Duplicate removal and data leakage

For prediction on unseen compounds, duplicate molecules across training and validation sets can inflate
performance estimates. Group replicate measurements of a molecule together when splitting, even when
their experimental conditions differ.

For this task, check that the sets of molecular identities satisfy

$$
\text{Train set} \cap \text{Validation set} = \emptyset
$$

and similarly for the test set.

For estimating performance on new structural families, scaffold-based splitting is often
more informative than a random split. A random split remains appropriate when deployment
primarily involves molecules similar to the training set.

##### Deduplication

Deduplication is the process of identifying and removing duplicate samples from a dataset before
training. In molecular machine learning, duplicates arise because the same compound is stored in
multiple databases or written as different SMILES strings. Investigate conflicting measurements and
distinguish exact duplicate records from independent replicates. Keep replicates together to prevent them
from inflating evaluation metrics.

??? note "Example"

    ```python
    from rdkit import Chem

    # Different SMILES representations of ethanol
    smiles_list = [
        "CCO",
        "OCC",
        "C(C)O"
    ]

    # Canonical SMILES collapse these to a single representation
    canonical_smiles = set()

    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            canonical_smiles.add(Chem.MolToSmiles(mol))

    print("Unique molecules:")
    for smiles in canonical_smiles:
        print(smiles)
    ```

Canonical SMILES handle differences in atom ordering, but they will still treat two entries as
distinct if they differ in stereochemistry annotation, protonation state, or tautomeric form.
For broader standardization, choose explicit rules for salts, protonation, stereochemistry,
and tautomers. InChIKeys can assist with identity matching, but neither a raw canonical SMILES
nor an InChIKey replaces a chemically justified standardization protocol.

```python
inchikey = Chem.MolToInchiKey(Chem.MolFromSmiles("CCO"))
```

#### 2. Choosing an Appropriate Architecture

Model complexity should match dataset size and task difficulty.

##### Start with Simple Architectures

A practical starting point is:

```text
Input → 256 → 128 → Output
```

or:

```text
Input → 512 → 256 → 128 → Output
```

Simple models are:

* easier to debug,
* faster to train,
* less prone to overfitting.

##### Increase complexity gradually

If the model underfits, complexity can be increased by:

* adding more layers,
* increasing hidden dimensions,
* using richer molecular representations.

Increasing complexity too early often leads to unstable training.

##### Detecting Overfitting

Overfitting occurs when the model memorizes training data instead of learning generalizable
patterns.

Typical behavior:

$$
L_{\text{train}} \ll L_{\text{validation}}
$$

Signs include:

* training loss continues decreasing,
* validation loss increases,
* validation metrics stagnate or worsen.

Possible solutions:

* increase dropout,
* add weight decay,
* reduce network size,
* collect more data.

#### 3. Hyperparameter Tuning

These are starting points for the examples. The priorities depend on the dataset, architecture and computing budget.

| Priority | Hyperparameter      | Typical values             | Effect                     |
| -------- | ------------------- | -------------------------- | -------------------------- |
| High     | Learning rate       | $10^{-4}$ to $10^{-2}$     | Optimization stability     |
| High     | Batch size          | 32–256                     | Speed and gradient noise   |
| Medium   | Hidden layers       | 2–5                        | Model capacity             |
| Medium   | Hidden dimension    | 64–512                     | Representation power       |
| Medium   | Dropout rate        | 0.1–0.5                    | Regularization strength    |
| Low      | Optimizer           | Adam, AdamW                | Usually less critical      |
| Low      | Activation function | ReLU, Leaky ReLU           | Small effect in most cases |

##### Learning rate

The learning rate controls the step size. For ordinary gradient descent the update is

$$
\theta
\leftarrow
\theta
-\alpha
\nabla_\theta L
$$

where $\alpha$ is the learning rate.

| Learning rate | Effect                      |
| ------------- | --------------------------- |
| Too large     | Divergence or unstable loss |
| Too small     | Very slow convergence       |
| Appropriate   | Stable optimization         |

#### 4. Regularization Techniques

Regularization helps improve generalization and reduce overfitting.

##### Coupled L2 regularization and decoupled weight decay

With coupled L2 regularization, we add a quadratic penalty to the data loss.

$$
L_{\text{total}}
=
L_{\text{data}}
+
\frac{\lambda}{2} \lVert \mathbf{W} \rVert_F^2
$$

Here $\mathbf{W}$ denotes the penalized weights, $\lVert\cdot\rVert_F$ is the Frobenius norm and $\lambda$ controls regularization strength.

```python
optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-5
)
```

By default, `optim.Adam` applies coupled L2 regularization to every parameter supplied in the group, including biases.
The gradient contribution $\lambda\mathbf{W}$ enters both moment estimates, as in Section 1.5.
Use `optim.AdamW` for the decoupled form discussed in Section 1.5, which is generally preferred.

##### Dropout

Dropout randomly disables neurons during training. With

$$
p = 0.3,
$$

each neuron is dropped with probability $30\%$ at every training step.

```python
nn.Dropout(p=0.3)
```

##### Batch normalization

Batch normalization stabilizes intermediate activations:

```python
nn.BatchNorm1d(128)  # A hidden layer with 128 features
```

Potential benefits include

* faster convergence,
* improved gradient flow,
* reduced sensitivity to initialization.

##### Early Stopping

Early stopping terminates training when validation performance stops improving.

```python
if val_loss < best_val_loss:
    best_val_loss = val_loss
    best_model_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
else:
    patience_counter += 1
```

Training stops when:

$$
\text{patience counter} \geq p,
$$

where $p$ is the patience threshold. Note that the best model state should be saved and restored
at the end of training; otherwise the final weights are those of the last, worse epoch.

#### 5. Troubleshooting common training problems

##### Problem: loss becomes NaN

Possible causes:

* learning rate too large,
* exploding gradients,
* invalid numerical inputs,
* division by zero.

Locate the first non-finite value. If gradients are large but still finite, clip them after `loss.backward()` and before `optimizer.step()`.

```python
torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0, error_if_nonfinite=True
)
```

Gradient clipping constrains:

$$
||g|| \leq c
$$

where $c$ is the clipping threshold. Clipping cannot repair gradients that already contain NaNs.

##### Problem: loss does not decrease

Possible causes:

* poor learning rate,
* incorrect labels,
* preprocessing issues,
* insufficient model capacity.

Potential fixes:

* adjust the learning rate,
* verify the labels,
* inspect feature distributions,
* try fitting a tiny subset as a debugging test; failure may indicate a code, feature,
  optimization, or capacity problem.

##### Problem: validation loss increases while training loss decreases

This is a classic sign of overfitting.

Possible solutions:

* stronger dropout,
* larger weight decay,
* smaller architecture,
* earlier stopping.

##### Problem: both training and validation loss remain high

This often indicates underfitting.

Possible solutions:

* increase model capacity,
* reduce regularization,
* train longer,
* improve molecular features.

#### 6. Monitoring the training process

Monitoring training curves helps identify optimization problems early. TensorBoard is commonly
used for real-time visualization.

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/experiment_1")

writer.add_scalar("Loss/train", train_loss, epoch)
writer.add_scalar("Loss/validation", val_loss, epoch)

writer.add_scalar("Metrics/RMSE", val_rmse, epoch)
writer.add_scalar("Metrics/R2", val_r2, epoch)
```

Launch TensorBoard with:

```text
tensorboard --logdir=runs
```

Useful plots include:

* training vs. validation loss,
* learning rate schedules,
* gradient norms,
* evaluation metrics.

#### 7. Saving and reloading models

To save the best checkpoint, insert this block in the validation-improvement branch of Section 2.2, after updating `best_val_loss`. This keeps the weights and optimizer state from the same epoch.

```python
torch.save({
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": best_val_loss,
    "scheduler_state_dict": scheduler.state_dict(),
    "history": history
}, "best_model.pth")
```

To reload, first recreate the same model, optimizer and scheduler on the intended device.

```python
# Load a trusted checkpoint while restricting deserialization to
# tensors and ordinary Python containers. A history dict of lists
# and numbers does not require unrestricted pickle loading.
checkpoint = torch.load("best_model.pth", map_location=device, weights_only=True)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

optimizer.load_state_dict(
    checkpoint["optimizer_state_dict"]
)
scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
```

For inference, you can save just the model state. Recreate the same architecture before loading the weights.

```python
torch.save(model.state_dict(), "weights.pth")
state = torch.load("weights.pth", map_location=device, weights_only=True)
model.load_state_dict(state)
model.eval()
```

For a training restart, also restore the scheduler, epoch, best loss and training history. Keep the model configuration and fingerprint settings.
Exact reproducibility may require the random number generator and data-loader states as well.

#### 8. Recommendations for molecular data

Molecular machine learning introduces additional considerations beyond standard deep learning
workflows.

##### Molecular representations

Different fingerprint types capture different chemical information.

| Fingerprint         | Characteristics                |
| ------------------- | ------------------------------ |
| Morgan fingerprints | Circular substructure encoding |
| MACCS keys          | Predefined structural patterns |
| RDKit fingerprints  | Path-based features            |

Morgan fingerprints are a useful baseline for many molecular property tasks, but other
fingerprints or physicochemical descriptors may perform better on a particular endpoint.

##### Molecular size effects

Some molecular properties scale with molecule size. In certain tasks, normalization by:

* molecular weight,
* heavy atom count,
* or molecular volume

may improve learning stability for an extensive target. Check the physical scaling and convert predictions back to the original units for evaluation.

##### Invalid SMILES strings

RDKit cannot parse malformed molecular representations. Always validate molecules before
training.

```python
smiles = 'CCO'  # replace with a SMILES 
mol = Chem.MolFromSmiles(smiles)

if mol is None:
    raise ValueError(f'Invalid SMILES: {smiles}')
```

##### SMILES enumeration for data augmentation

A molecule can have multiple equivalent SMILES representations. For example,

```text
CCO
OCC
```

represent the same molecule. SMILES randomization can augment sequence-model training; it does not create new chemical
observations and should be applied only within the training partition.

```python
from rdkit import Chem

def enumerate_smiles(smiles, n_variants=5):
    """
    Generate randomized SMILES strings for the same molecule.
    """

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    variants = set()

    for _ in range(n_variants):

        randomized = Chem.MolToSmiles(
            mol,
            doRandom=True
        )

        variants.add(randomized)

    return sorted(variants)
```

This strategy is especially useful for sequence-based models trained directly on SMILES strings.
 
## 3. Multi-Task Learning and Related Strategies (Brief Overview)

**Multi-task learning (MTL)** trains one model to predict several related properties, using a
shared representation and separate output heads. It is a training strategy rather than a
fundamentally different network architecture: a shared FNN, CNN, or RNN may all support MTL.

For example, one model could predict molecular solubility and lipophilicity while also
classifying toxicity. Its shared representation and task-specific predictions are

$$
\mathbf{h}=f_{\theta}(\mathbf{x}),
\qquad
\hat y_t=g_{\phi_t}(\mathbf{h}).
$$

A common training objective is a weighted sum of task losses:

$$
\mathcal{L}_{\mathrm{total}}
=
\sum_{t=1}^{T}
\lambda_t\mathcal{L}_t.
$$

MTL can help when tasks share useful chemical information and labels are scarce. However,
unrelated tasks may interfere with one another, a problem called **negative transfer**.
Regression targets often need appropriate scaling, and missing labels must be masked rather
than treated as zeros. Classification heads should return logits when using
`BCEWithLogitsLoss` or `CrossEntropyLoss` in PyTorch.

Other related strategies include **transfer learning**, which reuses representations learned
from a larger dataset; **self-supervised pretraining**, which learns from unlabeled molecules;
and **multi-modal learning**, which combines different input representations. These strategies
are introduced here for context rather than developed as separate practical modules.

??? info "Advanced material: A multi-task model in a few lines"

    ```python
    import torch
    import torch.nn as nn

    class MultiTaskFNN(nn.Module):
        def __init__(self, input_dim=2048):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
            )
            self.solubility = nn.Linear(128, 1)
            self.toxicity = nn.Linear(128, 1)  # Raw logit

        def forward(self, x):
            h = self.shared(x)
            return self.solubility(h), self.toxicity(h)

    model = MultiTaskFNN()
    x = torch.zeros(4, 2048)
    solubility, toxicity_logits = model(x)
    print(solubility.shape, toxicity_logits.shape)
    ```

This simple example illustrates parameter sharing but does not include a training loop or
missing-label handling. Both matter for absorption, distribution, metabolism, excretion and toxicity (ADMET) datasets.

## 4. Convolutional Neural Networks

Convolutional Neural Networks (CNNs) are deep learning models designed to learn local patterns
and hierarchical representations from structured data. In molecular machine learning, CNNs are
especially useful when molecules are represented as sequences (such as SMILES strings) or images
(such as 2D chemical diagrams). They can also analyze one-dimensional spectra,
chromatograms, and process-sensor signals or two-dimensional microscopy images.

![Convolutional network for SMILES and signal motifs](images/cnn_architecture.png)

The defining idea is **weight sharing**: the same small set of learnable parameters is applied at
every position of the input. With unit stride and ignoring boundary effects, this gives translation equivariance and
reduces the parameter count relative to a fully connected layer, allowing CNNs to detect repeated
structural motifs wherever they occur.

### 4.1 The convolution operation

#### Continuous convolution

For two functions $f$ and $g$ defined on the real line, the convolution is

$$
(f * g)(t)
=
\int_{-\infty}^{\infty}
f(\tau)\, g(t - \tau)\, \mathrm{d}\tau .
$$

The operation can be read as three steps: reflect $g$ about the origin, shift it by $t$, and
integrate its overlap with $f$. The result at each point $t$ measures how strongly the two
functions overlap at that displacement.

#### Discrete convolution

For discretely sampled signals, the integral becomes a sum:

$$
(f * g)[n]
=
\sum_{m=-\infty}^{\infty}
f[m]\, g[n - m].
$$

In practice the kernel $w$ has finite support of size $K$, so a one-dimensional convolution of an
input $x$ with a kernel $w$ and bias $b$ is

$$
y[n]
=
\sum_{k=0}^{K-1}
w[k]\, x[n - k]
+ b .
$$

In two dimensions, for an image $X$ and kernel $K$:

$$
(X * K)(i, j)
=
\sum_{m}\sum_{n}
X(m, n)\, K(i - m,\, j - n).
$$

#### Cross-correlation, and what frameworks actually compute

Closely related is the **cross-correlation**, which omits the reflection of the kernel:

$$
(x \star w)[n]
=
\sum_{k}
w[k]\,x[n+k],
$$

giving, for a finite real-valued kernel and unit stride,

$$
y[n]
=
\sum_{k=0}^{K-1}
w[k]\, x[n + k]
+ b,
\qquad
Y(i, j)
=
\sum_{m}\sum_{n}
K(m, n)\, X(i + m,\, j + n).
$$

Note the sign of the index: convolution uses $n - k$, cross-correlation uses $n + k$.

[Explore the interactive example](convolution.html)

??? info "Advanced material"

    **Deep learning frameworks implement cross-correlation but call it convolution.** PyTorch's
    `nn.Conv1d` and `nn.Conv2d`, and the equivalent operations in other libraries, compute the
    expressions above for a single input channel, with the bias added when enabled. The two operations
    have equivalent expressive power for learned kernels. Reversing the kernel and matching the indexing
    and padding converts one convention to the other. Independently trained networks need not learn
    the same filters. The distinction matters
    when a kernel is fixed in advance from a physical model, or when convolution results are compared
    against those from signal-processing software.

    #### Properties of convolution

    True convolution is commutative, associative, and distributive over addition:

    $$
    f * g = g * f,
    \qquad
    (f * g) * h = f * (g * h),
    \qquad
    f * (g + h) = f * g + f * h .
    $$

    Cross-correlation is **not** commutative, which is one reason the mathematical literature
    maintains the distinction.

    A result of particular relevance to computational chemistry is the **convolution theorem**:
    convolution in real space corresponds to pointwise multiplication in Fourier space,

    $$
    \mathcal{F}\{f * g\} = \mathcal{F}\{f\} \cdot \mathcal{F}\{g\},
    $$

    which is the basis of FFT-accelerated convolution. Related Fourier-transform ideas also
    appear in signal processing and computational physics.

    **Output Size and Receptive Field**

    In a convolutional neural network, the kernel size determines how many
    neighboring input positions are processed simultaneously. For a 1D
    convolution with unit stride, unit dilation, and no padding, the output
    length is given by

    $$
    L_{\mathrm{out}} = L_{\mathrm{in}} - K + 1,
    $$

    where $L_{\mathrm{in}}$ is the input length and $K$ is the kernel size.

    The **receptive field** describes the number of original input positions
    that can influence a particular output neuron. For $n$ consecutive
    convolutional layers with the same kernel size, it is given by

    $$
    R = 1 + n(K-1).
    $$

    For example, two consecutive convolutional layers with $K=3$ have a
    receptive field of five input positions. In molecular applications,
    increasing the receptive field allows the network to capture progressively
    longer patterns within SMILES sequences, potentially identifying more
    complex combinations of chemical features.


### 4.2 1D CNNs for SMILES strings

A SMILES string can be interpreted as a sequence of chemical tokens. Local token patterns often
correspond to chemically meaningful substructures such as aromatic rings, carbonyl groups, or
halogens.

For example:

```text
"CC(=O)O"
```

contains the substring `"(=O)"`, which marks a carbonyl oxygen attached
through a double bond. The complete string represents acetic acid. Individual
SMILES substrings do not always identify a functional group without context.

A 1D CNN learns filters that automatically detect these recurring molecular motifs.

#### Architecture overview

```text
SMILES → Tokenization → Embedding → 1D Convolutions → Pooling → Dense Layers → Prediction
```

The model pipeline is:

1. Convert SMILES tokens into integer indices.
2. Learn dense token embeddings.
3. Apply multiple convolutional filters of different sizes.
4. Use pooling to retain the strongest activations.
5. Combine extracted features for property prediction.

#### Why multiple filter sizes?

Different kernel sizes capture molecular patterns at different scales:

| Kernel size | Captures                                     |
| ----------- | -------------------------------------------- |
| 3           | Short token patterns                         |
| 5           | Broader local token combinations             |
| 7           | Longer local token patterns                  |

These correspondences are heuristic rather than exact, since a SMILES string is a linearization
of a molecular graph: atoms adjacent in the graph may be far apart in the string, particularly
across branches and ring closures.

For a single input channel and a kernel of size $K$, each output element is

$$
h_i = f\left(\sum_{j=0}^{K-1} w_j \, x_{i+j} + b\right),
$$

where $f$ is typically a ReLU activation.

#### Complete implementation

??? note "Example: run this cell, the tokenizer and the dataset definition before the training loop"

    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader


    # 1D CNN for SMILES strings

    class SMILES_CNN(nn.Module):
        """
        1D CNN for molecular property prediction from SMILES strings.
        """

        def __init__(
            self,
            vocab_size,
            embedding_dim=128,
            num_filters=128,
            filter_sizes=(3, 5, 7),
            hidden_dim=256,
            output_dim=1,
            dropout_rate=0.3
        ):
            super().__init__()

            # Token embedding layer
            self.embedding = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=embedding_dim,
                padding_idx=0
            )

            # Multiple convolution branches
            self.convs = nn.ModuleList([
                nn.Conv1d(
                    in_channels=embedding_dim,
                    out_channels=num_filters,
                    kernel_size=kernel_size
                )
                for kernel_size in filter_sizes
            ])

            # Feature dimension after concatenation
            total_filters = num_filters * len(filter_sizes)

            self.batch_norm = nn.BatchNorm1d(total_filters)

            self.fc1 = nn.Linear(total_filters, hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, output_dim)

            self.dropout = nn.Dropout(dropout_rate)

        def return_features(self, x):
            """
            Return the penultimate representation, of shape
            (batch_size, hidden_dim). Useful for hybrid models.

            x shape: (batch_size, sequence_length)
            """

            if x.size(1) < max(conv.kernel_size[0] for conv in self.convs):
                raise ValueError("Sequence is shorter than a convolution kernel.")

            # A window is valid only if all its tokens are non-padding.
            valid_tokens = (x != 0).float().unsqueeze(1)

            # (batch_size, seq_len) -> (batch_size, seq_len, embedding_dim)
            x = self.embedding(x)

            # Conv1d expects (batch_size, channels, sequence_length)
            x = x.transpose(1, 2)

            conv_outputs = []

            for conv in self.convs:

                # Convolution + ReLU
                conv_out = F.relu(conv(x))

                # Exclude convolution windows containing padding.
                width = conv.kernel_size[0]
                valid_windows = F.avg_pool1d(
                    valid_tokens, kernel_size=width, stride=1
                ) >= (1.0 - 1e-6)
                conv_out = conv_out.masked_fill(~valid_windows, float("-inf"))

                # A short molecule may have no complete window for a
                # large kernel. Set that branch's pooled features to zero.
                pooled = conv_out.amax(dim=2)
                pooled = torch.where(
                    torch.isfinite(pooled), pooled, torch.zeros_like(pooled)
                )
                conv_outputs.append(pooled)

            # Concatenate filter outputs
            x = torch.cat(conv_outputs, dim=1)

            x = self.batch_norm(x)
            x = self.dropout(x)
            x = F.relu(self.fc1(x))

            return x

        def forward(self, x):
            features = self.return_features(x)
            features = self.dropout(features)
            return self.fc2(features)
    ```

This implementation masks convolution windows containing padding so that the
network cannot mistake padding artifacts for molecular patterns. A filter wider
than a particular molecule receives an all-zero pooled representation for that
molecule. If all filters are wider than a sequence, it loses all token information. Include a width-1 filter for very short inputs. Avoid single-sample
training batches with batch normalization. Choose the batch size so that the last batch has at least two samples.

#### SMILES tokenization

Tokenization converts SMILES strings into discrete chemical tokens. For example,

```text
"CC(=O)Cl"
```

becomes:

```text
["C", "C", "(", "=", "O", ")", "Cl"]
```

Correct tokenization matters because some tokens consist of multiple characters:

* `Cl`
* `Br`
* `@@`
* bracket expressions such as `[NH4+]` (the teaching tokenizer below splits these into smaller tokens)

Matching two-character tokens before single characters is therefore essential: otherwise `Cl`
could be misread as carbon followed by an unknown token, and `@@` as two chirality marks.

#### Tokenizer implementation

??? note "Example"

    ```python
    class SMILESTokenizer:
        """
        SMILES tokenizer with support for common multi-character tokens.
        """

        def __init__(self):

            self.special_tokens = [
                "<PAD>",
                "<UNK>",
                "<START>",
                "<END>"
            ]

            self.tokens = [
                "C", "N", "O", "S", "P", "F",
                "Cl", "Br", "I", "B",
                "c", "n", "o", "s",
                "=", "#",
                "(", ")",
                "[", "]",
                "+", "-",
                "@", "@@",
                "/", "\\",
                ".", "%",
                "0", "1", "2", "3", "4", "5",
                "6", "7", "8", "9",
                "H"
            ]

            self.vocab = self.special_tokens + self.tokens

            self.token_to_idx = {
                token: idx for idx, token in enumerate(self.vocab)
            }

            self.idx_to_token = {
                idx: token for token, idx in self.token_to_idx.items()
            }

            self.pad_idx = self.token_to_idx["<PAD>"]
            self.unk_idx = self.token_to_idx["<UNK>"]

        def tokenize(self, smiles):

            tokens = []
            i = 0

            while i < len(smiles):

                # Try multi-character tokens first
                if i < len(smiles) - 1:

                    two_char = smiles[i:i+2]

                    if two_char in self.tokens:
                        tokens.append(two_char)
                        i += 2
                        continue

                token = smiles[i]

                if token in self.tokens:
                    tokens.append(token)
                else:
                    tokens.append("<UNK>")

                i += 1

            return tokens

        def encode(self, smiles, max_length=100):

            tokens = self.tokenize(smiles)

            indices = [
                self.token_to_idx.get(token, self.unk_idx)
                for token in tokens
            ]

            # Raise an error for empty or overlong inputs to avoid silently discarding tokens.
            if not 0 < len(indices) <= max_length:
                raise ValueError(f"Expected 1 to {max_length} tokens, got {len(indices)} for {smiles!r}")
            if len(indices) < max_length:
                indices += [self.pad_idx] * (max_length - len(indices))

            return indices
    ```

This teaching tokenizer recognizes `Cl`, `Br` and `@@`. It maps unsupported characters to `<UNK>` and does not treat
bracketed elements such as `[Si]` and `[Se]`, aromatic `[se]` and `[as]`, isotope
labels or multi-digit ring indices (`%10`, `%11` and so on) as single tokens. The `<START>` and
`<END>` tokens are defined but unused; they can be useful for generative models that produce
SMILES autoregressively, where the model must learn when a string terminates. For production
work, use a validated tokenizer that handles bracket atoms and multi-character ring labels.
Check for unknown tokens. If encoding fails because a string is too long, increase `max_length` consistently across splits.

#### Dataset implementation

??? note "Example"

    ```python
    class SMILESDataset(Dataset):

        def __init__(
            self,
            smiles_list,
            labels,
            tokenizer,
            max_length=100
        ):

            self.inputs = []
            self.labels = []

            if len(smiles_list) != len(labels):
                raise ValueError("Provide one label per SMILES.")
            for smiles, label in zip(smiles_list, labels):

                encoded = tokenizer.encode(
                    smiles,
                    max_length=max_length
                )

                self.inputs.append(
                    torch.LongTensor(encoded)
                )

                self.labels.append(label)

            self.labels = torch.FloatTensor(
                self.labels
            ).view(-1, 1)

        def __len__(self):
            return len(self.inputs)

        def __getitem__(self, idx):
            return self.inputs[idx], self.labels[idx]
    ```

#### Example usage

??? note "Example"

    ```python
    # Create tokenizer
    tokenizer = SMILESTokenizer()

    print("Vocabulary size:", len(tokenizer.vocab))

    # Four examples with invented regression targets for demonstration only.
    smiles_train = [
        "CCO",
        "CC(=O)O",
        "c1ccccc1",
        "CCN(CC)CC"
    ]

    labels_train = [
        1.2,
        0.8,
        2.5,
        1.9
    ]

    # Create dataset
    train_dataset = SMILESDataset(
        smiles_train,
        labels_train,
        tokenizer,
        max_length=100
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True
    )

    # Create model
    model = SMILES_CNN(
        vocab_size=len(tokenizer.vocab),
        embedding_dim=128,
        num_filters=64,
        filter_sizes=(3, 5, 7),
        hidden_dim=256,
        output_dim=1
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    criterion = nn.MSELoss()

    # Training loop
    for epoch in range(10):

        model.train()

        total_loss = 0.0
        n_batches = 0

        for batch_smiles, batch_labels in train_loader:

            optimizer.zero_grad()
            predictions = model(batch_smiles)
            loss = criterion(predictions, batch_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        print(f"Epoch {epoch+1}: Loss = {total_loss / n_batches:.4f}")
    ```

This example uses only four molecules to demonstrate the code path. Its loss values do not
provide meaningful evidence of generalization or model quality.

#### Why max pooling works well

Global max pooling extracts the strongest activation from each filter:

$$
h_k = \max_i z_{ik}.
$$

This lets the network detect whether a molecular motif exists anywhere in the sequence,
independent of position, and it produces a fixed-length representation regardless of input
length. For molecular property prediction, the presence of a functional group is often more
informative than its exact location within the SMILES string.

The trade-off is that max pooling discards positional information entirely and retains only the
single strongest response per filter, so it cannot represent how many times a motif occurs.

### 4.3 2D CNNs for molecular images

CNNs can also process molecular images such as:

* 2D chemical structure diagrams,
* electrostatic potential maps,
* electron density projections,
* molecular surface representations.

Applying the two-dimensional cross-correlation from Section 4.1,

$$
Y(i,j) =
\sum_m \sum_n
K(m,n)\, X(i+m,\, j+n),
$$

where $X$ is the input image, $K$ is the kernel, and $Y$ is the output feature map.

2D CNNs learn spatial patterns such as:

* aromatic ring arrangements,
* molecular shape and overall layout,
* relative atom positioning.

Stereochemistry is sometimes listed here as well, but this should be treated with caution:
stereochemistry may be encoded with wedge and dash bonds, but this depends on rendering choices.
Do not assume a molecular image CNN captures stereochemistry consistently or completely.

#### Molecular image CNN

??? note "Example"

    ```python
    import torch
    import torch.nn as nn

    class Molecular2DCNN(nn.Module):

        def __init__(self, output_dim=1, feature_dim=512):

            super().__init__()

            self.features = nn.Sequential(

                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2)
            )

            # Adaptive pooling makes the model independent of the input
            # image size and avoids the very large flattened layer that
            # a fixed 128 x 28 x 28 reshape would require.
            self.pool = nn.AdaptiveAvgPool2d((1, 1))

            self.projection = nn.Sequential(
                nn.Linear(128, feature_dim),
                nn.ReLU(),
                nn.Dropout(0.5)
            )

            self.head = nn.Linear(feature_dim, output_dim)

        def return_features(self, x):
            x = self.features(x)
            x = self.pool(x)
            x = torch.flatten(x, start_dim=1)
            return self.projection(x)

        def forward(self, x):
            return self.head(self.return_features(x))
    ```

#### Transfer learning with ResNet

ImageNet pretraining is an optional comparison, not a guaranteed improvement for molecular
diagrams. Loading pretrained weights may download data, and the same normalization used
for the selected weights is needed. Install a version of `torchvision` compatible with your PyTorch build.

```python
import torch.nn as nn
import torchvision.models as models
class MolecularResNet(nn.Module):

    def __init__(self, output_dim=1):

        super().__init__()

        self.backbone = models.resnet50(weights="DEFAULT")

        num_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Linear(
            num_features,
            output_dim
        )

    def forward(self, x):
        return self.backbone(x)
```

A pretrained backbone expects its inputs to be preprocessed the same way as its training data, so
images must be normalized with the ImageNet channel statistics. Omitting this step is a common
cause of disappointing transfer-learning results. It is also worth being realistic about the
domain gap: ImageNet features are learned from natural photographs, whereas molecular diagrams
are sparse line drawings on a white background. Compare pretraining with training from scratch on
the same data split before drawing conclusions.

#### Converting SMILES to images

```python
from rdkit import Chem
from rdkit.Chem import Draw
import numpy as np

# ImageNet channel statistics, required when using a pretrained backbone
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def smiles_to_image(smiles, size=(224, 224), normalize=True):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Cannot render invalid SMILES: {smiles}")

    img = Draw.MolToImage(mol, size=size)

    # Ensure three channels (MolToImage may return RGBA)
    img = np.array(img.convert("RGB")).astype(np.float32) / 255.0

    if normalize:
        img = (img - IMAGENET_MEAN) / IMAGENET_STD

    # Convert HWC -> CHW
    img = img.transpose(2, 0, 1)

    return img  # For one PyTorch input, use torch.from_numpy(img).unsqueeze(0).
```

### 4.4 Choosing the right molecular representation

Different CNN approaches are useful for different molecular learning problems.

| Method                | Advantages                       | Limitations                  | Best applications                    |
| --------------------- | -------------------------------- | ---------------------------- | ------------------------------------ |
| 1D CNN on SMILES      | Fast, simple, scalable           | Sensitive to SMILES ordering | Property prediction, screening       |
| 2D CNN on images      | Captures depiction layout        | Depends on image rendering   | Image-based molecular prediction     |
| Graph neural networks | Natural molecular representation | More computationally complex | Quantum chemistry, molecular physics |

The sensitivity of 1D CNNs to SMILES ordering can be mitigated with SMILES enumeration: training
on several randomized strings per molecule encourages the model to learn representations that do
not depend on the particular linearization. Apply augmentation only after splitting. Equivalent SMILES
generally give identical structure-based fingerprints.

#### Practical guidelines

##### Use 1D CNNs when:

* working with very large datasets,
* sequence motifs are important,
* fast training is needed,
* only SMILES strings are available.

##### Use 2D CNNs when:

* visual structure matters,
* leveraging pretrained image models,
* studying molecular shape patterns,
* using chemical diagrams or microscopy data.

##### Use graph neural networks when:

* bond connectivity is critical,
* 3D geometry matters and the graph includes geometric features,
* atom-level interactions are important,
* the prediction requires atom-level or bond-level outputs.

#### Hybrid molecular models (optional)

Hybrid architectures can combine representations such as SMILES, molecular graphs, spectra,
and physicochemical descriptors. Typically, each branch first learns a feature vector; those
vectors are concatenated and passed to a prediction head. More inputs do not guarantee better
results: compare hybrid models with strong single-representation baselines and account for
training cost and possible overfitting.

#### Exercise: CNN architecture and data representation

Using `splits["train"]` and `splits["val"]` from Section 2.2, compare kernel sizes `(3,)`, `(3, 5)`, and `(3, 5, 7)`.
Keep the optimizer, number of updates and data split fixed. Record trainable parameters and validation RMSE in Da.
Repeat with one randomized SMILES per training sample per epoch, keeping validation molecules unchanged. Explain why
a repeated SMILES for the same molecule must never appear in a different split.

## 5. Recurrent Neural Networks

Recurrent Neural Networks (RNNs) process sequential data such as SMILES strings and protein
sequences. Unlike feedforward networks,
they process one token at a time while maintaining a hidden state that carries information from
previous positions in the sequence.

For molecular machine learning, RNNs are useful when molecules are represented as **SMILES
strings**. A 1D CNN also respects token order within its receptive field. The
distinguishing strength of an RNN is that its hidden state can, in principle, carry information
across the entire sequence, letting it model dependencies between tokens that are far apart, for
example, a ring-opening digit and its matching ring-closure digit. RNNs also handle
variable-length sequences naturally. In chemical engineering, recurrent models also apply
to sensor measurements, process trajectories, and reaction time series. The same issue of
long-range context arises in both chemical strings and time-dependent process data.

![Recurrent neural network unrolled over a SMILES sequence](images/rnn_architecture.png)

A simplified recurrent update is:

$$
\mathbf{h}_t = f\left(\mathbf{W}_x \mathbf{x}_t + \mathbf{W}_h \mathbf{h}_{t-1} + \mathbf{b}\right)
$$

where:

* $\mathbf{x}_t$ is the input token at position $t$,
* $\mathbf{h}_t$ is the hidden state at position $t$,
* $\mathbf{h}_{t-1}$ is the previous hidden state.

This simple network can be difficult to train on long sequences. Repeatedly
multiplying by recurrent weights and activation derivatives during backpropagation can cause gradients to shrink toward zero or
grow without bound — the vanishing and exploding gradient problems. Gated architectures such as
the LSTM were introduced to address this.

### 5.1 LSTM for SMILES sequences

Long Short-Term Memory networks, or **LSTMs**, are gated RNNs designed to handle longer
sequences. They maintain a separate cell state and use gates to control what information is
stored, forgotten, and passed forward. The cell state provides a path along which gradients can
flow with less attenuation, which is what makes long-range dependencies learnable.

This matters for SMILES strings because chemically important relationships may span tokens that
are distant in the string.

Example architecture:

```text
SMILES string
    ↓
Tokenization
    ↓
Embedding layer
    ↓
LSTM layers
    ↓
Final hidden state
    ↓
Fully connected layers
    ↓
Molecular property prediction
```

#### LSTM model

??? note "Example"

    ```python
    import torch
    import torch.nn as nn


    class SMILES_LSTM(nn.Module):
        """
        LSTM model for molecular property prediction from SMILES strings.
        """

        def __init__(
            self,
            vocab_size,
            embedding_dim=128,
            hidden_dim=256,
            num_layers=2,
            output_dim=1,
            dropout_rate=0.3,
            bidirectional=True,
            padding_idx=0
        ):
            super().__init__()

            self.bidirectional = bidirectional
            self.num_directions = 2 if bidirectional else 1

            self.embedding = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=embedding_dim,
                padding_idx=padding_idx
            )

            self.lstm = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout_rate if num_layers > 1 else 0.0,
                bidirectional=bidirectional
            )

            lstm_output_dim = hidden_dim * self.num_directions

            self.regressor = nn.Sequential(
                nn.Linear(lstm_output_dim, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, output_dim)
            )

        def forward(self, x):
            """
            Args:
                x: Tensor of token indices with shape
                   (batch_size, sequence_length)

            Returns:
                Prediction tensor with shape (batch_size, output_dim)
            """

            # Packing prevents the recurrent layers from processing padding.
            lengths = (x != self.embedding.padding_idx).sum(dim=1).cpu()
            if (lengths == 0).any():
                raise ValueError("Each SMILES sequence needs at least one token.")

            embedded = self.embedding(x)
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False
            )
            _, (hidden, _) = self.lstm(packed)

            # hidden has shape (num_layers * num_directions, batch, hidden_dim).
            # For a bidirectional network, the last two entries are the final
            # forward and backward layer states.
            if self.bidirectional:
                forward_hidden = hidden[-2]
                backward_hidden = hidden[-1]
                final_hidden = torch.cat(
                    [forward_hidden, backward_hidden],
                    dim=1
                )
            else:
                final_hidden = hidden[-1]

            output = self.regressor(final_hidden)

            return output
    ```

This implementation uses `pack_padded_sequence` so the LSTM processes only the real SMILES
tokens. Its final hidden states therefore correspond to the ends of the unpadded sequences,
including the backward direction of a bidirectional LSTM. The tokenizer must use the same
padding index as the model (zero by default). Pad on the right and exclude empty sequences.

Example:

??? note "Example"

    ```python
    model = SMILES_LSTM(
        vocab_size=50,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        output_dim=1,
        dropout_rate=0.3,
        bidirectional=True
    )

    print(model)

    num_parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"Trainable parameters: {num_parameters:,}")
    ```

#### LSTM internal gates

An LSTM uses three main gates:

* **Forget gate:** decides what old information to remove from the cell state.
* **Input gate:** decides what new information to store.
* **Output gate:** decides what information to expose as the hidden state.

The main equations are:

$$
\mathbf{f}_t = \sigma\left(\mathbf{W}_f[\mathbf{x}_t, \mathbf{h}_{t-1}] + \mathbf{b}_f\right)
$$

$$
\mathbf{i}_t = \sigma\left(\mathbf{W}_i[\mathbf{x}_t, \mathbf{h}_{t-1}] + \mathbf{b}_i\right)
$$

$$
\tilde{\mathbf{c}}_t = \tanh\left(\mathbf{W}_c[\mathbf{x}_t, \mathbf{h}_{t-1}] + \mathbf{b}_c\right)
$$

$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t
$$

$$
\mathbf{o}_t = \sigma\left(\mathbf{W}_o[\mathbf{x}_t, \mathbf{h}_{t-1}] + \mathbf{b}_o\right)
$$

$$
\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
$$

where $\odot$ denotes element-wise multiplication and $[\mathbf{x}_t, \mathbf{h}_{t-1}]$ is the
concatenation of the current input and the previous hidden state.

#### Manual LSTM Cell

This implementation is for understanding only. In practice, use `nn.LSTM`.

??? note "Advanced: implementing one LSTM cell from its gates"

    ```python
    class LSTMCellFromScratch(nn.Module):
        """
        Single LSTM cell showing the internal gate operations.
        """

        def __init__(self, input_size, hidden_size):
            super().__init__()

            self.hidden_size = hidden_size

            self.forget_gate = nn.Linear(
                input_size + hidden_size,
                hidden_size
            )

            self.input_gate = nn.Linear(
                input_size + hidden_size,
                hidden_size
            )

            self.output_gate = nn.Linear(
                input_size + hidden_size,
                hidden_size
            )

            self.candidate_layer = nn.Linear(
                input_size + hidden_size,
                hidden_size
            )

        def forward(self, x_t, h_prev, c_prev):
            combined = torch.cat([x_t, h_prev], dim=1)

            f_t = torch.sigmoid(self.forget_gate(combined))
            i_t = torch.sigmoid(self.input_gate(combined))
            o_t = torch.sigmoid(self.output_gate(combined))

            c_candidate = torch.tanh(self.candidate_layer(combined))

            c_t = f_t * c_prev + i_t * c_candidate
            h_t = o_t * torch.tanh(c_t)

            return h_t, c_t
    ```

The three gates and the candidate cell update are written as separate linear layers to show the
correspondence with the equations. Efficient implementations such as PyTorch’s stack the four
sets of input weights and the four sets of recurrent weights so that the pre-activations can be
computed together and then split.

#### LSTM with attention

The preceding model uses only the final hidden state from each direction. For SMILES strings, useful
information may appear anywhere in the sequence, and compressing everything into one vector can
lose it. An attention mechanism instead forms a weighted combination of all positions, learning
which positions contribute most to the network's learned sequence summary. These weights
are not, by themselves, a causal explanation of the predicted molecular property.

The attention weights are:

$$
\alpha_t =
\frac{\exp(e_t)}
{\sum_j \exp(e_j)}
$$

and the sequence representation is:

$$
\mathbf{c} =
\sum_t \alpha_t \mathbf{h}_t
$$

where:

* $e_t$ is the attention score for token $t$,
* $\alpha_t$ is the normalized attention weight,
* $\mathbf{h}_t$ is the LSTM output at position $t$.

A subtle but important detail is that the softmax must be computed over the real tokens only.
Padding positions have to be masked out before normalization; otherwise they receive a share of
the attention weight and contaminate the context vector. The implementation below takes the
padding index and applies this mask.

??? note "Example"

    ```python
    class SMILES_LSTM_Attention(nn.Module):
        """
        Bidirectional LSTM with masked attention for SMILES-based prediction.
        """

        def __init__(
            self,
            vocab_size,
            embedding_dim=128,
            hidden_dim=256,
            output_dim=1,
            dropout_rate=0.3,
            padding_idx=0
        ):
            super().__init__()

            self.padding_idx = padding_idx

            self.embedding = nn.Embedding(
                vocab_size,
                embedding_dim,
                padding_idx=padding_idx
            )

            self.lstm = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                batch_first=True,
                bidirectional=True
            )

            self.attention = nn.Linear(hidden_dim * 2, 1)

            self.regressor = nn.Sequential(
                nn.Linear(hidden_dim * 2, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, output_dim)
            )

        def forward(self, x):
            # Mask marking real (non-padding) positions
            mask = (x != self.padding_idx)  # (batch, seq_len)

            lengths = mask.sum(dim=1).cpu()
            if (lengths == 0).any():
                raise ValueError("Each SMILES sequence needs at least one token.")

            embedded = self.embedding(x)
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False
            )
            packed_output, _ = self.lstm(packed)
            lstm_output, _ = nn.utils.rnn.pad_packed_sequence(
                packed_output, batch_first=True, total_length=x.size(1)
            )

            attention_scores = self.attention(lstm_output)  # (batch, seq_len, 1)

            # Set padding positions to -inf so they receive zero weight
            attention_scores = attention_scores.masked_fill(
                ~mask.unsqueeze(-1), float("-inf")
            )

            attention_weights = torch.softmax(attention_scores, dim=1)

            context = torch.sum(attention_weights * lstm_output, dim=1)

            output = self.regressor(context)

            return output, attention_weights
    ```

### 5.2 GRU model

The Gated Recurrent Unit (GRU) is a lighter gated RNN. It merges the cell and hidden states and
uses two gates (a reset gate and an update gate) instead of three, giving it fewer parameters
than an LSTM of the same hidden size while often performing comparably.

??? note "Example"

    ```python
    class SMILES_GRU(nn.Module):
        """
        GRU model for molecular property prediction from SMILES strings.
        """

        def __init__(
            self,
            vocab_size,
            embedding_dim=128,
            hidden_dim=256,
            num_layers=2,
            output_dim=1,
            dropout_rate=0.3,
            bidirectional=True,
            padding_idx=0
        ):
            super().__init__()

            self.bidirectional = bidirectional
            self.num_directions = 2 if bidirectional else 1

            self.embedding = nn.Embedding(
                vocab_size,
                embedding_dim,
                padding_idx=padding_idx
            )

            self.gru = nn.GRU(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout_rate if num_layers > 1 else 0.0,
                bidirectional=bidirectional
            )

            gru_output_dim = hidden_dim * self.num_directions

            self.regressor = nn.Sequential(
                nn.Linear(gru_output_dim, 128),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(128, output_dim)
            )

        def forward(self, x):
            lengths = (x != self.embedding.padding_idx).sum(dim=1).cpu()
            if (lengths == 0).any():
                raise ValueError("Each SMILES sequence needs at least one token.")

            embedded = self.embedding(x)
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths, batch_first=True, enforce_sorted=False
            )

            # GRU returns only a hidden state, not a cell state
            _, hidden = self.gru(packed)

            if self.bidirectional:
                final_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
            else:
                final_hidden = hidden[-1]

            return self.regressor(final_hidden)
    ```

### 5.3 Comparison with CNNs

CNNs and RNNs process SMILES strings differently. A **1D CNN** detects local token patterns, such
as short fragments and functional groups, and does so in parallel across the sequence. An **LSTM
or GRU** processes the sequence step by step and can model longer-range dependencies, at the cost
of sequential computation.

#### Conceptual comparison

| Model            | Strengths                                   | Limitations                         | Good use cases                              |
| ---------------- | ------------------------------------------- | ----------------------------------- | ------------------------------------------- |
| 1D CNN           | Fast, parallelizable, good for local motifs | Weaker long-range sequence modeling | Large-scale screening, toxicity alerts      |
| LSTM             | Captures sequential dependencies            | Slower than CNNs                    | Longer SMILES, sequence-sensitive patterns  |
| GRU              | Often fewer parameters than LSTM           | Still processes steps sequentially  | Efficient recurrent modeling                |
| LSTM + attention | Learns weights over sequence positions       | Additional pooling operations       | Sequence signals distributed across tokens     |

#### Model comparison example

This example assumes that `SMILESTokenizer`, `SMILESDataset`, `SMILES_CNN`, `SMILES_LSTM`,
`SMILES_GRU`, and `SMILES_LSTM_Attention` are already defined. To make the comparison fair, the
shared hyperparameters — embedding dimension, hidden dimension, and directionality — are set
explicitly and equally for every recurrent model, so that the table reflects architectural
differences rather than incidental configuration choices.

??? note "Example"

    ```python
    import time
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from sklearn.metrics import mean_squared_error, r2_score


    def train_one_epoch(model, loader, optimizer, criterion, device):
        model.train()

        total_loss = 0.0
        total_samples = 0

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            outputs = model(batch_x)

            # Attention models return (prediction, attention_weights)
            if isinstance(outputs, tuple):
                predictions = outputs[0]
            else:
                predictions = outputs

            loss = criterion(predictions, batch_y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )
            optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            total_samples += batch_x.size(0)

        return total_loss / total_samples


    def evaluate_sequence_model(model, loader, criterion, device):
        model.eval()

        total_loss = 0.0
        total_samples = 0

        predictions_list = []
        labels_list = []

        with torch.no_grad():
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                outputs = model(batch_x)

                if isinstance(outputs, tuple):
                    predictions = outputs[0]
                else:
                    predictions = outputs

                loss = criterion(predictions, batch_y)

                total_loss += loss.item() * batch_x.size(0)
                total_samples += batch_x.size(0)

                predictions_list.append(predictions.cpu().numpy())
                labels_list.append(batch_y.cpu().numpy())

        predictions = np.concatenate(predictions_list).ravel()
        labels = np.concatenate(labels_list).ravel()

        rmse = np.sqrt(mean_squared_error(labels, predictions))
        r2 = r2_score(labels, predictions)

        return {
            "loss": total_loss / total_samples,
            "rmse": rmse,
            "r2": r2
        }


    def compare_cnn_lstm_gru(
        smiles_train,
        y_train,
        smiles_val,
        y_val,
        epochs=20,
        batch_size=64,
        max_length=None,
        seed=42
    ):
        """
        Compare CNN, LSTM, GRU, and LSTM with attention
        on the same SMILES regression dataset.
        """

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        torch.manual_seed(seed)
        tokenizer = SMILESTokenizer()
        if min(len(smiles_train), batch_size) < 2 or len(smiles_val) < 2:
            raise ValueError("Use at least two samples per split and a batch size of at least two.")
        if max_length is None:
            max_length = max(7, max(len(tokenizer.tokenize(s)) for s in list(smiles_train) + list(smiles_val)))

        train_dataset = SMILESDataset(
            smiles_train, y_train, tokenizer, max_length=max_length
        )

        val_dataset = SMILESDataset(
            smiles_val, y_val, tokenizer, max_length=max_length
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=(len(train_dataset) % batch_size == 1),
            generator=torch.Generator().manual_seed(seed)
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )

        vocab_size = len(tokenizer.vocab)

        # Shared hyperparameters, set equally for a fair comparison
        embedding_dim = 128
        hidden_dim = 256

        models = {
            "1D CNN": SMILES_CNN(
                vocab_size=vocab_size,
                embedding_dim=embedding_dim,
                filter_sizes=(1, 3, 5, 7)  # Keep a valid window even for short SMILES.
            ),
            "LSTM": SMILES_LSTM(
                vocab_size=vocab_size,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_layers=1, bidirectional=True
            ),
            "GRU": SMILES_GRU(
                vocab_size=vocab_size,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_layers=1, bidirectional=True
            ),
            "LSTM + Attention": SMILES_LSTM_Attention(
                vocab_size=vocab_size,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                output_dim=1
            )
        }

        criterion = nn.MSELoss()

        results = {}

        for model_name, model in models.items():
            print(f"\nTraining {model_name}...")

            model = model.to(device)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-3,
                weight_decay=1e-5
            )

            train_loader.generator.manual_seed(seed)  # Same batch order for each model.
            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.perf_counter()

            for epoch in range(epochs):
                train_loss = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    criterion,
                    device
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_time = time.perf_counter() - start_time

            val_metrics = evaluate_sequence_model(
                model,
                val_loader,
                criterion,
                device
            )

            num_parameters = sum(
                p.numel() for p in model.parameters()
                if p.requires_grad
            )

            results[model_name] = {
                "RMSE": val_metrics["rmse"],
                "R2": val_metrics["r2"],
                "Parameters": num_parameters,
                "Training time": elapsed_time
            }

        print("\n" + "=" * 80)
        print("MODEL COMPARISON")
        print("=" * 80)

        print(
            f"{'Model':<20} "
            f"{'RMSE':<12} "
            f"{'R2':<12} "
            f"{'Parameters':<15} "
            f"{'Time (s)':<12}"
        )

        print("-" * 80)

        for model_name, metrics in results.items():
            print(
                f"{model_name:<20} "
                f"{metrics['RMSE']:<12.4f} "
                f"{metrics['R2']:<12.4f} "
                f"{metrics['Parameters']:<15,} "
                f"{metrics['Training time']:<12.1f}"
            )

        return results
    # After running Section 2.2, uncomment the next line to compare the models.
    # results = compare_cnn_lstm_gru(*splits["train"], *splits["val"], epochs=5)
    ```

#### Typical behavior

Performance and runtime depend on the dataset, target, sequence length, hardware,
implementation, and hyperparameters. The table below offers qualitative tendencies rather
than a measured or universally valid ranking.

| Model            | Speed   | Parameter count | Strength                                         |
| ---------------- | ------- | --------------- | ------------------------------------------------ |
| 1D CNN           | Often fast | Filter-dependent | Local SMILES motifs                             |
| GRU              | Medium  | Lower than LSTM | Efficient sequence modeling                      |
| LSTM             | Slower  | Higher          | Long-range sequence patterns                     |
| LSTM + attention | Varies  | Slightly above a matched LSTM | Flexible sequence weighting          |

#### Recommendations

Use a **1D CNN** when speed is important and local molecular motifs are sufficient.

Use a **GRU** when you want recurrent modeling with fewer parameters and faster training.

Use an **LSTM** when long-range sequence dependencies may matter.

Use an **LSTM with attention** when learned weighting of sequence positions is useful.
Attention weights should not be treated as a definitive explanation of a prediction.

Transformer architectures also model sequence dependencies using attention and allow more
parallel computation than standard RNNs. They are briefly discussed in Section 7; RNNs remain
instructive and can be practical on modest datasets or streaming process signals.

#### Exercise: sequence context

Train the CNN and LSTM using the same tokenization, data split, and target. Compare validation
error, training time, and number of parameters. Try different sequence lengths, but do not
silently truncate molecules. Report whether the recurrent model improves performance enough
to justify its additional computational cost.

## 6. Variational Autoencoders

A **Variational Autoencoder (VAE)** is a probabilistic generative model that learns a latent
representation of data. Whereas an ordinary autoencoder learns a deterministic compressed code,
a VAE learns a **distribution over latent variables** and uses it to reconstruct or generate data.
This distinction is important: simply inserting a narrow hidden layer does not make an
autoencoder a probabilistic generative model.

For chemical engineering, VAEs are useful for exploring molecular representation spaces,
proposing candidate formulations, and generating numerical descriptions of materials.
Generating a chemically valid molecular graph or 3D structure requires an appropriate
decoder and chemical constraints; a fingerprint decoder alone cannot guarantee valid molecules.

![Variational autoencoder: reconstruction and generation](images/vae_architecture.png)

### 6.1 Encoder, Latent Distribution, and Decoder

The encoder receives an input $\mathbf{x}$ (for example, a molecular fingerprint) and
predicts the mean and variance of a latent Gaussian distribution:

$$
q_{\phi}(\mathbf{z}\mid\mathbf{x})
=
\mathcal{N}\left(
\boldsymbol{\mu}_{\phi}(\mathbf{x}),
\operatorname{diag}(\boldsymbol{\sigma}_{\phi}^2(\mathbf{x}))
\right).
$$

Rather than outputting the variance directly, neural networks usually predict the
**log-variance**, $\log\boldsymbol{\sigma}^2$, which can take any real value.
A latent vector is then sampled from the predicted distribution.

The decoder receives $\mathbf{z}$ and specifies a conditional distribution over possible reconstructions,

$$
p_{\theta}(\mathbf{x}\mid\mathbf{z}).
$$

For a binary fingerprint, the decoder predicts one Bernoulli probability per bit.
For continuous molecular descriptors, a Gaussian or another suitable likelihood may be used.
The likelihood should reflect the type and units of the encoded data.

### 6.2 Reparameterization Trick

Direct random sampling would obstruct ordinary backpropagation through the encoder's
sampling operation. VAEs use the **reparameterization trick**:

$$
\boldsymbol{\epsilon}
\sim
\mathcal{N}(\mathbf{0},\mathbf{I}),
\qquad
\mathbf{z}
=
\boldsymbol{\mu}_{\phi}(\mathbf{x})
+
\boldsymbol{\sigma}_{\phi}(\mathbf{x})
\odot
\boldsymbol{\epsilon}.
$$

The random noise is sampled independently of the model parameters. Because the remaining
operations are differentiable, gradients can propagate into the encoder.

### 6.3 Training Objective: Reconstruction and Regularization

The VAE is commonly trained by maximizing the **evidence lower bound (ELBO)**:

$$
\mathcal{L}_{\mathrm{ELBO}}(\mathbf{x})
=
\mathbb{E}_{q_{\phi}(\mathbf{z}\mid\mathbf{x})}
\left[\log p_{\theta}(\mathbf{x}\mid\mathbf{z})\right]
-
D_{\mathrm{KL}}\left(
q_{\phi}(\mathbf{z}\mid\mathbf{x})
\,\middle\|\,
p(\mathbf{z})
\right).
$$

In training, the negative ELBO is minimized. The first term rewards reconstruction accuracy,
while the Kullback–Leibler (KL) term encourages the encoded distribution to resemble the prior,
usually $p(\mathbf{z})=\mathcal{N}(\mathbf{0},\mathbf{I})$.

For a diagonal Gaussian posterior with mean components $\mu_j$ and log-variance
components $\ell_j=\log\sigma_j^2$, the KL divergence to the standard normal prior has a closed form.

$$
D_{\mathrm{KL}}
=
-\frac{1}{2}
\sum_{j=1}^{d}
\left(1+\ell_j-\mu_j^2-e^{\ell_j}\right).
$$

For sparse binary molecular fingerprints, the reconstruction loss can use binary
cross-entropy, preferably with raw decoder logits and `BCEWithLogitsLoss` for numerical
stability. Some examples introduce a coefficient $\beta$ for the KL term:

$$
\mathcal{L}_{\beta\mathrm{-VAE}}
=
\mathcal{L}_{\mathrm{reconstruction}}
+
\beta D_{\mathrm{KL}}.
$$

When $\beta=1$ and the reconstruction term is the expected negative log-likelihood under the encoder,
this is the standard negative-ELBO form. Other values change the balance between fidelity
and regularization, and should not be presented as the same exact likelihood objective.

### 6.4 Practical Example: VAE for Molecular Fingerprints

The example below trains a small VAE on Morgan fingerprints calculated from the public
Delaney ESOL dataset. The goal is to demonstrate **probabilistic encoding, reconstruction,
and latent sampling**, not to produce new chemically valid molecules.

??? note "Example"

    ```python
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn

    from rdkit import Chem, DataStructs
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    # 1. Download public molecules. Only SMILES are used here.
    url = (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/"
        "datasets/delaney-processed.csv"
    )
    data = pd.read_csv(url)
    smiles_list = data["smiles"].dropna().tolist()

    generator = GetMorganGenerator(radius=2, fpSize=512)
    features = []
    seen = set()

    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        if canonical in seen:
            continue
        seen.add(canonical)
        fp = generator.GetFingerprint(mol)
        array = np.zeros(512, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, array)
        features.append(array)

    X = np.asarray(features, dtype=np.float32)
    X_train, X_val = train_test_split(
        X, test_size=0.2, random_state=42
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train)),
        batch_size=64,
        shuffle=True
    )
    val_tensor = torch.from_numpy(X_val)

    # 2. Define encoder and decoder.
    class FingerprintVAE(nn.Module):
        def __init__(self, input_dim=512, hidden_dim=256, latent_dim=16):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
            )
            self.mu = nn.Linear(hidden_dim, latent_dim)
            self.logvar = nn.Linear(hidden_dim, latent_dim)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim),
            )

        def encode(self, x):
            h = self.encoder(x)
            return self.mu(h), self.logvar(h)

        def reparameterize(self, mu, logvar):
            eps = torch.randn_like(mu)
            return mu + torch.exp(0.5 * logvar) * eps

        def forward(self, x):
            mu, logvar = self.encode(x)
            z = self.reparameterize(mu, logvar)
            logits = self.decoder(z)
            return logits, mu, logvar

    # Sum losses over bits/dimensions, then average per molecule.
    def vae_loss(logits, x, mu, logvar, beta=1.0):
        recon = nn.functional.binary_cross_entropy_with_logits(
            logits, x, reduction="sum"
        ) / x.size(0)
        kl = -0.5 * torch.sum(
            1 + logvar - mu.square() - logvar.exp()
        ) / x.size(0)
        return recon + beta * kl, recon, kl

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    latent_dim, beta, n_generate = 16, 1.0, 4
    model = FingerprintVAE(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 3. Train the VAE.
    for epoch in range(25):
        model.train()
        total = 0.0

        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, mu, logvar = model(batch)
            loss, recon, kl = vae_loss(logits, batch, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()
            total += loss.item() * batch.size(0)

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1:2d}: "
                f"loss = {total / len(X_train):.3f}"
            )

    # 4. Evaluate deterministic reconstruction on held-out molecules. Distinct molecules can share a fingerprint.
    model.eval()
    with torch.no_grad():
        batch = val_tensor.to(device)
        mu, logvar = model.encode(batch)
        logits = model.decoder(mu)  # Deterministic reconstruction
        _, recon, kl = vae_loss(logits, batch, mu, logvar, beta=beta)
        probabilities = torch.sigmoid(logits)
        reconstructed = (probabilities >= 0.5).float()
        active = batch == 1
        active_bit_recall = (
            (reconstructed[active] == 1).float().mean().item()
            if active.any() else float("nan")
        )

    print(f"Validation reconstruction BCE at the posterior mean: {recon.item():.3f}")
    print(f"Validation KL: {kl.item():.3f}")
    print(f"Recall of active fingerprint bits: {active_bit_recall:.3f}")

    # 5. Sample new bit vectors from the Gaussian prior.
    with torch.no_grad():
        z = torch.randn(n_generate, latent_dim, device=device)
        sampled_logits = model.decoder(z)
        sampled_probs = torch.sigmoid(sampled_logits)
        sampled_bits = torch.bernoulli(sampled_probs)

    print("Generated fingerprint matrix:", tuple(sampled_bits.shape))
    print("Active bits per generated sample:", sampled_bits.sum(1).tolist())
    ```

The generated bit vectors are **not guaranteed to correspond to chemically valid molecules**.
A Morgan fingerprint is a lossy and hashed description of local structure, so recovering a
unique molecular graph from an arbitrary bit vector is generally not possible. Generating
SMILES, SELFIES, molecular graphs, or atomic coordinates requires a different decoder and
suitable validity checks.

### 6.5 Exercises and Discussion

**Exercise 1: Reconstruction and regularization.** Change `latent_dim` from 16 to 2 with `beta=1.0`.
Then hold the dimension fixed and try `beta=0.1` and `beta=2.0`. Rerun the whole cell for each setting to reset the model, optimizer and seed.
Compare validation reconstruction BCE, active-bit recall and KL on the same split. Explain why a model predicting only zero bits may have high bitwise accuracy.

**Exercise 2: Sampling.** Set `n_generate=100` and rerun the sampling block. Compare the
mean fraction of active bits (`sampled_bits.mean().item()`) with `X_val.mean()`. Explain
why matching bit frequencies alone is insufficient to establish chemical validity.

**Exercise 3: Model selection.** Compare an ordinary deterministic autoencoder and a VAE
with equal input, hidden and latent dimensions. For the deterministic model, decode the encoder mean and train with reconstruction loss alone.
Compare validation reconstruction and discuss whether sampling from a standard normal distribution is justified for each model.

## 7. Other Architectures and Learning Strategies

This course focuses on four central model families: FNNs, CNNs, RNNs, and VAEs. Other methods
are important but are introduced only to show where they fit in molecular and materials ML.

### Graph Neural Networks

**Graph neural networks (GNNs)** represent molecules as graphs with atoms as nodes and bonds
as edges. Message-passing layers update an atom's representation using information from
neighboring atoms. GNNs often provide a more natural treatment of molecular connectivity
than CNNs or RNNs operating on linearized SMILES.

### Transformers

**Transformers** use self-attention to relate positions in a sequence. They are widely used
for SMILES and protein language modeling and can serve as encoders or autoregressive generators.
They generally require attention to data scale, pretraining, and computational cost.

### Transfer Learning and Self-Supervised Learning

**Transfer learning** starts with a model pre-trained on related data and adapts it to a new
task, often using fewer labeled examples. **Self-supervised learning** constructs training
signals from the input itself, such as masked-token prediction or molecular reconstruction.
Pretraining helps when its learned features transfer to the new chemical problem; the gain
must be verified experimentally rather than assumed.

??? info "Advanced: energy-based models and restricted Boltzmann machines"

    **Energy-based models** assign an energy $E_{\theta}(\mathbf{x})$ to a configuration and
    use it to describe relative probability, often through

    $$
    p_{\theta}(\mathbf{x})
    =
    \frac{e^{-E_{\theta}(\mathbf{x})}}{Z_{\theta}}.
    $$

    Here $Z_\theta$ normalizes the distribution. This learned score need not be a physical energy. A **Restricted Boltzmann Machine (RBM)** has visible and hidden units
    and no connections within either layer. RBMs help explain early probabilistic deep learning,
    although VAEs and other modern generative approaches are more suitable here for an extended
    practical exercise.

### Architectural Comparison

| Model | Input example | Main strength | Important limitation |
| --- | --- | --- | --- |
| FNN | Morgan fingerprint or descriptors | Simple property-prediction baseline | Input features fixed in advance |
| CNN | SMILES tokens, spectrum, image | Local pattern recognition and parallelization | Local receptive fields; SMILES ordering |
| RNN | SMILES, process time series | Sequential context and variable-length inputs | Sequential computation and long-range optimization |
| VAE | Fingerprint or other structured features | Probabilistic latent modeling and sampling | Decoded features may not be chemically valid |
| GNN | Atom-bond graph | Direct use of molecular connectivity | Requires graph preparation and architecture choices |
| Transformer | SMILES or protein sequence | Attention-based contextual representations | Compute and data requirements |

### Suggested Final Assignment

Choose a public molecular regression dataset, such as Delaney ESOL. Group equivalent structures before making one shared training,
validation, and test split. Train an FNN on Morgan fingerprints and one sequence model (CNN or
RNN) on SMILES. Compare with a training-mean baseline. Report MAE and RMSE in the target units
(log₁₀ solubility for ESOL), and discuss leakage, duplicate molecules, model complexity and variation across seeds. As an
optional extension, train a VAE on the training-set fingerprints and examine the learned
latent distribution. Do not select architectures or hyperparameters using the final test set.
