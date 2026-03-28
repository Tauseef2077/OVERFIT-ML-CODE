module.exports = {
  number: 8,
  title: 'Implement K-Nearest Neighbors',
  slug: 'implement-knn',
  difficulty: 'Medium',
  topics: ['Classification', 'Supervised Learning', 'Distance Metrics'],
  functionName: 'predict',
  description: `## Implement K-Nearest Neighbors

K-Nearest Neighbors (KNN) is a simple, powerful, instance-based learning algorithm used for **classification**. Unlike parametric models such as Logistic Regression, KNN stores all training data and makes predictions by finding the most similar examples at inference time — no training phase required.

<div id="viz-placeholder"></div>

---

### Distance Metric

The similarity between two points can be measured using several distance functions:

- **Manhattan distance** ($L_1$ norm) — sum of absolute differences
- **Minkowski distance** ($p$-norm) — generalisation of $L_1$ and $L_2$
- **Euclidean distance** ($L_2$ norm) — straight-line distance ← **we use this**

In this problem we use the **Euclidean Distance**:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">d(q, p) = <span class="math-frac"><span class="math-num" style="border:none;padding:0">√&nbsp;<span style="text-decoration:overline">&nbsp;Σ(qᵢ − pᵢ)²&nbsp;</span></span></span></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>q, p</b> are two data points, <b>n</b> is the number of features, <b>d</b> is the straight-line distance between them</span>
</div>

---

### Prediction Logic

The prediction for a query point is determined by a **majority vote** of its $k$ nearest neighbors:

1. **Calculate** the Euclidean distance between the query point and every training sample
2. **Sort** distances in ascending order and pick the $k$ closest samples
3. **Vote** — assign the class label that appears most frequently among those $k$ neighbors

> Choosing an **odd value for k** (e.g., k=3) is a common practice in binary classification to prevent ties where both classes have equal votes.

---

### Dataset

The dataset consists of **8 training samples** in a 2D feature space representing two clearly separated clusters:

<div class="dataset-table-wrap">
<table class="dataset-table">
<thead><tr><th>x₁</th><th>x₂</th><th>y</th></tr></thead>
<tbody>
<tr><td>1.0</td><td>2.0</td><td>0</td></tr>
<tr><td>1.5</td><td>1.8</td><td>0</td></tr>
<tr><td>2.0</td><td>2.5</td><td>0</td></tr>
<tr><td>0.8</td><td>1.5</td><td>0</td></tr>
<tr><td>5.0</td><td>8.0</td><td>1</td></tr>
<tr><td>6.0</td><td>9.0</td><td>1</td></tr>
<tr><td>5.5</td><td>7.5</td><td>1</td></tr>
<tr><td>7.0</td><td>8.5</td><td>1</td></tr>
</tbody>
</table>
</div>

### Your Task

The training data is already loaded. Implement the following functions:

- **\`euclidean_distance(a, b)\`** → compute the Euclidean distance between two vectors
- **\`predict(X_train, y_train, X_test, k)\`** → for each test point, find the k nearest neighbors and return the majority vote label

### Why It Matters

KNN is the foundation of many similarity-based systems — recommendation engines, anomaly detection, image retrieval, and medical diagnosis all rely on finding "what is most similar to this?" KNN also underpins kernel density estimation and forms the basis of understanding more complex algorithms like Radial Basis Function networks.`,
  starterCode: `import numpy as np
from collections import Counter

# Dataset (do not modify)
X_train = np.array([
    [1.0, 2.0], [1.5, 1.8], [2.0, 2.5], [0.8, 1.5],
    [5.0, 8.0], [6.0, 9.0], [5.5, 7.5], [7.0, 8.5]
])
y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])

def euclidean_distance(a, b):
    """
    Compute the Euclidean distance between two points.
    Args:
        a, b : 1D numpy arrays
    Returns:
        float distance
    """
    pass

def predict(X_train, y_train, X_test, k=3):
    """
    Predict class labels for test samples using KNN.
    Args:
        X_train : training features (n_samples, n_features)
        y_train : training labels   (n_samples,)
        X_test  : test features     (m_samples, n_features)
        k       : number of neighbors
    Returns:
        np.array of predicted labels (length m_samples)
    """
    X_test = np.atleast_2d(X_test)
    # Your implementation here
    pass
`,
  testCases: [
    {
      input: `predict(X_train, y_train, np.array([[1.2, 1.9]]), k=3)`,
      displayInput: 'np.array([1.2, 1.9]), k=3',
      expected: '[0]',
      explanation: 'The point [1.2, 1.9] is inside the class-0 cluster. Its 3 nearest neighbors are all class 0 → majority vote = 0.',
      visible: true
    },
    {
      input: `predict(X_train, y_train, np.array([[5.8, 8.2]]), k=3)`,
      displayInput: 'np.array([5.8, 8.2]), k=3',
      expected: '[1]',
      explanation: 'The point [5.8, 8.2] is inside the class-1 cluster. Its 3 nearest neighbors are all class 1 → majority vote = 1.',
      visible: true
    },
    { input: `euclidean_distance(np.array([0.0, 0.0]), np.array([3.0, 4.0]))`, expected: '5.0',  visible: false },
    { input: `predict(X_train, y_train, np.array([[1.1, 2.1]]), k=1)`,         expected: '[0]', visible: false },
    { input: `predict(X_train, y_train, np.array([[6.5, 8.0]]), k=1)`,         expected: '[1]', visible: false },
    { input: `predict(X_train, y_train, np.array([[1.0, 2.0]]), k=3)`,         expected: '[0]', visible: false },
    { input: `predict(X_train, y_train, np.array([[7.0, 8.5]]), k=3)`,         expected: '[1]', visible: false },
  ]
};
