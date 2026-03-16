module.exports = {
  number: 7,
  title: 'Implement Logistic Regression',
  slug: 'implement-logistic-regression',
  difficulty: 'Medium',
  topics: ['Classification', 'Gradient Descent', 'Logistic Regression'],
  functionName: 'predict',
  description: `## Implement Logistic Regression

Logistic regression is a supervised learning algorithm used for **classification** tasks. In this problem, you will implement binary logistic regression from scratch using gradient descent and NumPy.

In binary logistic regression, the model converts a linear combination of features into a probability using the **sigmoid function**.

---

### Prediction Function

The model computes a linear score and passes it through the sigmoid function:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">h<sub>θ</sub>(x) = σ(w<sup>T</sup>x)</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>z = w<sup>T</sup>x</b> is the linear score, <b>σ(z)</b> is the sigmoid activation, <b>w</b> is the weights vector, <b>x</b> is the input features</span>
</div>

<span style="font-weight:700;color:var(--text,#e6edf3)">where σ(z) is defined as:</span>

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">σ(z) = <span class="math-frac"><span class="math-num">1</span><span class="math-den">1 + e<sup>−z</sup></span></span></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>z</b> = linear input (w<sup>T</sup>x), <b>e</b> = Euler's number, output is always in (0, 1)</span>
</div>

---

### Log Loss (Binary Cross-Entropy)

Logistic regression is trained by minimizing **log loss**:

<div class="math-display math-wide"><span class="math-formula-box"><span class="math-formula-text">J(w) = −<span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span><span class="math-sum-wrap"><span class="math-sum-sup">m</span><span class="math-sum-sym">Σ</span><span class="math-sum-sub">i=1</span></span><span class="math-paren">[</span>yᵢ log(h<sub>θ</sub>(xᵢ)) + (1 − yᵢ) log(1 − h<sub>θ</sub>(xᵢ))<span class="math-paren">]</span></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>m</b> = number of training samples, <b>yᵢ</b> = true label (0 or 1), <b>h<sub>θ</sub>(xᵢ)</b> = predicted probability, <b>log</b> = natural logarithm</span>
</div>

> This formula is included for your deeper understanding of how logistic regression learns. \`compute_loss\` is used to monitor training progress. The gradient used for updating weights is derived from this loss function.

---

### Gradient of the Loss

The gradient used for training is:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">∇J = <span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span> X<sup>T</sup>(h<sub>θ</sub>(X) − y)</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>X<sup>T</sup></b> = transpose of feature matrix, <b>h<sub>θ</sub>(X) − y</b> = prediction error vector, <b>m</b> = number of samples</span>
</div>

<span style="font-weight:700;color:var(--text,#e6edf3)">Weights are updated using gradient descent:</span>

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">w = w − α∇J</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>α</b> = learning rate (step size), <b>∇J</b> = gradient of the loss w.r.t. weights</span>
</div>

**Expanded form:**

<div class="math-display math-wide"><span class="math-formula-box"><span class="math-formula-text">w = w − α · <span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span> X<sup>T</sup>(h<sub>θ</sub>(X) − y)</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item">Subtract a small step in the direction of steepest loss increase, moving the weights towards a lower loss value</span>
</div>

---

### Dataset

This dataset contains **8 samples** with two features (x₁ and x₂). The task is to classify samples into two classes (0 or 1).

<div class="dataset-table-wrap">
<table class="dataset-table">
<thead><tr><th>x₁</th><th>x₂</th><th>y</th></tr></thead>
<tbody>
<tr><td>0.2</td><td>1.1</td><td>0</td></tr>
<tr><td>0.4</td><td>0.9</td><td>0</td></tr>
<tr><td>0.6</td><td>1.3</td><td>0</td></tr>
<tr><td>0.8</td><td>1.2</td><td>0</td></tr>
<tr><td>1.0</td><td>1.8</td><td>1</td></tr>
<tr><td>1.2</td><td>2.0</td><td>1</td></tr>
<tr><td>1.4</td><td>2.2</td><td>1</td></tr>
<tr><td>1.6</td><td>2.3</td><td>1</td></tr>
</tbody>
</table>
</div>

> **Note:** A bias column x₀ = 1 is prepended automatically. You do not need to add it manually; the starter code handles this for you with \`np.c_[np.ones(...), X]\`.

### Your Task

The data is already loaded. Implement the following functions:

- **\`sigmoid(z)\`** → logistic activation function
- **\`compute_loss(y, y_pred)\`** → binary cross-entropy loss
- **\`compute_gradients(X, y, y_pred)\`** → gradient of the loss
- **\`gradient_descent(X, y, learning_rate, epochs)\`** → train weights`,
  starterCode: `import numpy as np
# Dataset (do not modify)
X = np.array([
    [0.2, 1.1],
    [0.4, 0.9],
    [0.6, 1.3],
    [0.8, 1.2],
    [1.0, 1.8],
    [1.2, 2.0],
    [1.4, 2.2],
    [1.6, 2.3],
])
y = np.array([[0],[0],[0],[0],[1],[1],[1],[1]])
# Bias column is already added
X = np.c_[np.ones(X.shape[0]), X]

def sigmoid(z):
    """
    Compute the sigmoid activation.
    Args:
        z : input value
    Returns:
        sigmoid(z)
    """
    pass
def compute_loss(y, y_pred):
    """
    Compute binary cross-entropy (log loss).
    Args:
        y      : true labels
        y_pred : predicted probabilities
    Returns:
        loss value
    """
    pass
def compute_gradients(X, y, y_pred):
    """
    Compute gradient of the loss w.r.t weights.
    Args:
        X      : feature matrix
        y      : true labels
        y_pred : predicted probabilities
    Returns:
        gradient vector
    """
    pass
def gradient_descent(X, y, learning_rate=0.1, epochs=1000):
    """
    Train logistic regression using gradient descent.
    Args:
        X             : feature matrix
        y             : labels
        learning_rate : step size
        epochs        : number of iterations
    Returns:
        w      : learned weight vector
        losses : list of loss values
    """
    w = np.zeros(X.shape[1])
    losses = []
    # training loop
    pass
def predict(X, w):
    X = np.atleast_2d(X)
    X_b = np.c_[np.ones((X.shape[0],1)), X]
    result = (sigmoid(X_b @ w) >= 0.5).astype(int)
    return result.item() if result.size == 1 else result
`,
  testCases: [
    {
      input: `predict(np.array([0.5, 1.0]), _w)`,
      displayInput: 'np.array([0.5, 1.0])',
      expected: '0',
      explanation: 'After training, the learned weights produce z = w₀ + w₁·0.5 + w₂·1.0 ≈ -1.990. Then σ(-1.990) ≈ 0.120, which is below the threshold 0.5, so the predicted class is 0.',
      visible: true
    },
    {
      input: `predict(np.array([1.3, 2.1]), _w)`,
      displayInput: 'np.array([1.3, 2.1])',
      expected: '1',
      explanation: 'After training, the learned weights produce z = w₀ + w₁·1.3 + w₂·2.1 ≈ 2.402. Then σ(2.402) ≈ 0.917, which is above the threshold 0.5, so the predicted class is 1.',
      visible: true
    },
    { input: `predict(np.array([0.2, 1.1]), _w)`, expected: '0', visible: false },
    { input: `predict(np.array([1.6, 2.3]), _w)`, expected: '1', visible: false },
    { input: `predict(np.array([0.3, 1.0]), _w)`, expected: '0', visible: false },
    { input: `predict(np.array([1.4, 2.2]), _w)`, expected: '1', visible: false },
    { input: `sigmoid(0)`,                         expected: '0.5', visible: false },
  ]
};
