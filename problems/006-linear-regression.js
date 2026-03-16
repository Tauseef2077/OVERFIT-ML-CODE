module.exports = {
  number: 6,
  title: 'Implement Linear Regression',
  slug: 'implement-linear-regression',
  difficulty: 'Medium',
  topics: ['Regression', 'Gradient Descent', 'Linear Algebra'],
  functionName: 'predict',
  description: `## Implement Linear Regression from Scratch

**Linear regression** is the foundational supervised learning algorithm. Given input-output pairs it finds the straight line (or hyperplane) that minimises the average squared gap between its predictions and the true values.

<br>

You will implement multivariable linear regression's four core functions from scratch using NumPy: a prediction step, an error function (cost), a gradient calculation, and the gradient descent training loop.

<div id="viz-placeholder"></div>

### Prediction Function

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">h<sub>θ</sub>(x) = θ₀x₀ + θ₁x₁ + θ₂x₂ + ··· + θₙxₙ</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item">where <b>x₀ = 1</b> is the bias term. The feature vector therefore becomes: <b>x = [1, x₁, x₂, …, xₙ]</b>. <b>θ₀</b> is the bias weight and <b>θ₁…θₙ</b> are the feature weights.</span>
</div>

In matrix form, with X ∈ ℝ<sup>m×(n+1)</sup> and θ ∈ ℝ<sup>(n+1)×1</sup>:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">h<sub>θ</sub>(x) = θ<sup class="math-transpose">T</sup>x</span></span></div>

### Cost Function

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">J(θ) = <span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span><span class="math-sum-wrap"><span class="math-sum-sup">m</span><span class="math-sum-sym">Σ</span><span class="math-sum-sub">i=1</span></span><span class="math-paren">(</span>h<sub>θ</sub>(x<sup>(i)</sup>) − y<sup>(i)</sup><span class="math-paren">)</span><sup class="math-sq">2</sup></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>J(θ)</b> = cost (MSE loss), <b>h<sub>θ</sub>(x<sup>(i)</sup>)</b> = ŷ<sup>(i)</sup> = predicted value, <b>m</b> = number of training samples. This matches <code>np.mean((y − y_pred)²)</code> in your implementation.</span>
</div>

### Gradient of the Loss

To minimise J(θ) we compute how the loss changes w.r.t. every weight. This vector points in the direction of steepest ascent, so we step in the opposite direction:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">∇J = <span class="math-frac"><span class="math-num">−2</span><span class="math-den">m</span></span> X<sup class="math-transpose">T</sup><span class="math-paren">(</span>y − h<sub>θ</sub>(X)<span class="math-paren">)</span></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>X<sup>T</sup></b> = transpose of feature matrix, <b>(y − h<sub>θ</sub>(X))</b> = residual vector, <b>m</b> = number of training samples.<br>This returns a <b>vector of length (n+1)</b>, one ∂J/∂θⱼ per weight.</span>
</div>

### Gradient Descent

The update rule for each weight θⱼ, simultaneous update for all j = 0, …, n:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">θⱼ = θⱼ − α · <span class="math-frac"><span class="math-num">∂J</span><span class="math-den">∂θⱼ</span></span></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>α</b> = learning rate (step size), the gradient ∂J/∂θⱼ gives the direction of steepest ascent</span>
</div>

**Expanded weight update:**

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">θⱼ = θⱼ − α · <span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span><span class="math-sum-wrap"><span class="math-sum-sup">m</span><span class="math-sum-sym">Σ</span><span class="math-sum-sub">i=1</span></span><span class="math-paren">(</span>h<sub>θ</sub>(x<sup>(i)</sup>) − y<sup>(i)</sup><span class="math-paren">)</span> · xⱼ<sup>(i)</sup></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>θ₀</b> is the bias (x₀ = 1 always), <b>θ₁…θₙ</b> are the weights for each feature</span>
</div>

### Dataset

The dataset has **5 rows** and **4 features**. A bias column x₀ = 1 is automatically prepended to the feature matrix during training:

<div class="dataset-table-wrap">
<table class="dataset-table">
<thead><tr><th>x₀ (bias)</th><th>x₁</th><th>x₂</th><th>x₃</th><th>x₄</th><th>y (output)</th></tr></thead>
<tbody>
<tr><td>1</td><td>1.0</td><td>2.0</td><td>3.0</td><td>4.0</td><td>14.0</td></tr>
<tr><td>1</td><td>2.0</td><td>3.0</td><td>1.0</td><td>5.0</td><td>18.0</td></tr>
<tr><td>1</td><td>0.5</td><td>1.5</td><td>2.5</td><td>3.5</td><td>10.0</td></tr>
<tr><td>1</td><td>3.0</td><td>1.0</td><td>4.0</td><td>2.0</td><td>15.0</td></tr>
<tr><td>1</td><td>1.5</td><td>2.5</td><td>0.5</td><td>4.5</td><td>13.0</td></tr>
</tbody>
</table>
</div>

The optimal (OLS) weights for this dataset are:

<div class="math-display"><span class="math-formula-box" style="padding:14px 20px;display:inline-block;text-align:left"><table style="font-family:var(--mono);font-size:0.82rem;letter-spacing:0;border-collapse:collapse;border:none"><tr style="border:none"><td style="border:none;padding:0 0 2px 0;white-space:nowrap">w&nbsp;=&nbsp;[</td><td style="border:none;padding:0 6px 2px;text-align:center">11.4667,</td><td style="border:none;padding:0 6px 2px;text-align:center">1.3167,</td><td style="border:none;padding:0 6px 2px;text-align:center">7.9833,</td><td style="border:none;padding:0 6px 2px;text-align:center">1.8333,</td><td style="border:none;padding:0 6px 2px;text-align:center">−2.1333]</td></tr><tr style="border:none"><td style="border:none;padding:0"></td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₀(bias)</td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₁</td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₂</td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₃</td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₄</td></tr></table></span></div>

You can verify by hand: for x = [2, 3, 1, 5] with bias prepended → [**1**, 2, 3, 1, 5]:

<div class="math-display"><span class="math-formula-box" style="font-family:var(--mono);font-size:0.78rem;letter-spacing:0;padding:12px 28px;display:block;text-align:left;line-height:2;white-space:nowrap">ŷ = w<sup class="math-transpose">T</sup>x<br>= 11.4667(1) + 1.3167(2) + 7.9833(3) + 1.8333(1) − 2.1333(5) ≈ <b>17.75</b></span></div>

### Your Task

The data is already loaded. Implement the four functions:

- **\`predict(X, w)\`**: Return \`X @ w\`.
- **\`compute_error(y, y_pred)\`**: Return MSE: (1/n) · Σ(yᵢ − ŷᵢ)².
- **\`compute_gradients(X, y, y_pred)\`**: Return (−2/m) · Xᵀ(y − ŷ).
- **\`gradient_descent(X, y, learning_rate, epochs)\`**: Init w to zeros, loop: predict → error → gradients → update. Return **(w, errors)**.

### Why It Matters

Linear regression underpins almost every predictive model in science and engineering. Ridge regression, Lasso, logistic regression, and neural networks all extend its core mechanics. Understanding how the gradient update shrinks the loss teaches the intuition behind backpropagation. Every deep network applies the same chain-rule gradient flow through many stacked layers.

### Key Properties

| Property | Detail |
|---|---|
| Loss surface | Convex bowl. Gradient descent always reaches the global minimum |
| Closed-form solution | w* = (XᵀX)⁻¹Xᵀy (Normal Equation) |
| Why bias column? | Lets the hyperplane shift; without it predictions are forced through origin |
| Learning rate tip | For stable convergence on this dataset, use learning_rate = 0.001 |
| Return of gradient_descent | Tuple (w, errors): weight array and MSE history list |`,
  starterCode: `import numpy as np

# Dataset (do not modify)
X = np.array([
    [1.0, 2.0, 3.0, 4.0],
    [2.0, 3.0, 1.0, 5.0],
    [0.5, 1.5, 2.5, 3.5],
    [3.0, 1.0, 4.0, 2.0],
    [1.5, 2.5, 0.5, 4.5],
])
y = np.array([14.0, 18.0, 10.0, 15.0, 13.0])
# Bias column is already added
X = np.c_[np.ones(X.shape[0]), X]

def predict(X, w):
    """
    Compute model predictions.
    Args:
        X : numpy array of shape (n_samples, n_features)
        w : numpy array of shape (n_features,)
    Returns:
        numpy array of predicted values
    """
    pass

def compute_error(y, y_pred):
    """
    Compute the mean squared error between
    true values and predictions.
    Args:
        y      : true target values
        y_pred : predicted values
    Returns:
        float error value
    """
    pass

def compute_gradients(X, y, y_pred):
    """
    Compute the gradient of the loss with respect
    to the model weights.
    Args:
        X      : feature matrix
        y      : true values
        y_pred : predicted values
    Returns:
        gradient vector (same size as weights)
    """
    pass

def gradient_descent(X, y, learning_rate=0.001, epochs=20000):
    """
    Train the model using gradient descent.
    Args:
        X             : feature matrix
        y             : target values
        learning_rate : step size
        epochs        : number of iterations
    Returns:
        w      : learned weight vector
        errors : list of loss values during training
    """
    w = np.zeros(X.shape[1])
    errors = []
    # training loop
    pass
`,
  testCases: [
    {
      input: `np.array([1., 2., 3., 1., 5.]), _w`,
      displayInput: 'np.array([2., 3., 1., 5.])',
      expected: '17.75',
      explanation: '11.4667×1 + 1.3167×2 + 7.9833×3 + 1.8333×1 − 2.1333×5 ≈ 17.75  (x₀=1 is bias)',
      visible: true
    },
    {
      input: `np.array([1., 1.5, 2.5, 0.5, 4.5]), _w`,
      displayInput: 'np.array([1.5, 2.5, 0.5, 4.5])',
      expected: '13.25',
      explanation: '11.4667×1 + 1.3167×1.5 + 7.9833×2.5 + 1.8333×0.5 − 2.1333×4.5 ≈ 13.25  (x₀=1 is bias)',
      visible: true
    },
    { input: 'predict(np.array([1., 0., 0., 0., 0.]), np.array([5., 2., 3., 1., 4.]))',                          expected: '5.0',          visible: false },
    { input: 'predict(np.array([1., 1., 1., 1., 1.]), np.array([1., 1., 1., 1., 1.]))',                          expected: '5.0',          visible: false },
    { input: 'compute_error(np.array([10., 15.]), np.array([12., 13.]))',                                         expected: '4.0',          visible: false },
    { input: 'compute_gradients(np.array([[1.,2.],[1.,3.]]), np.array([4.,6.]), np.array([3.,5.]))',              expected: '[-2.0, -5.0]', visible: false },
    { input: 'predict(np.array([[1.,2.,3.,1.,5.],[1.,1.5,2.5,.5,4.5]]), np.array([1.,2.,3.,1.,5.]))',            expected: '[40.0, 34.5]', visible: false },
  ]
};
