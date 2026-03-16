module.exports = {
  number: 1,
  title: 'Implement Sigmoid Function',
  slug: 'implement-sigmoid',
  difficulty: 'Easy',
  topics: ['Activation Functions', 'Neural Networks'],
  functionName: 'sigmoid',
  description: `## Implement the Sigmoid Function

The **sigmoid function** is the cornerstone of logistic regression and early neural networks. It "squashes" any real number into the range (0, 1), making it perfect for outputting probabilities.

### Mathematical Definition

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">σ(x) = <span class="math-frac"><span class="math-num">1</span><span class="math-den">1 + e<sup>−x</sup></span></span></span></span></div>

### Your Task

Implement \`sigmoid(x)\` using NumPy so it works on:
- A single scalar: \`sigmoid(0)\` → \`0.5\`
- A Python list: \`sigmoid([0, 1, -1])\`
- A NumPy array of any shape

### Key Properties to Verify

| Property | Value |
|---|---|
| σ(0) | 0.5 (exactly) |
| σ(+∞) | → 1.0 |
| σ(−∞) | → 0.0 |
| σ(−x) | = 1 − σ(x) |

### Numerical Stability

NumPy's \`exp\` handles large values gracefully — \`np.exp(-1000)\` returns \`0.0\` without overflow, so a straightforward implementation is already stable.

### Why It Matters

In a neural network, the sigmoid is used as an output activation for **binary classification** — the output represents P(class = 1 | input).`,
  starterCode: `import numpy as np

def sigmoid(x):
    """
    Implement the sigmoid activation function.

    Args:
        x: scalar, list, or numpy array

    Returns:
        Sigmoid of x — same shape as input, values in (0, 1)
    """
    # Your implementation here
    pass
`,
  testCases: [
    { input: '0',          expected: '0.5',                                                   explanation: 'sigmoid(0) should return exactly 0.5 — the midpoint of the function.', visible: true  },
    { input: '1',          expected: '0.7310585786300049',                                    explanation: 'sigmoid(1) ≈ 0.731 — positive inputs map above 0.5.',                  visible: true  },
    { input: '-1',         expected: '0.2689414213699951',                                    visible: false },
    { input: '100',        expected: '1.0',                                                   visible: false },
    { input: '-100',       expected: '0.0',                                                   visible: false },
    { input: '[0, 1, -1]', expected: '[0.5, 0.7310585786300049, 0.2689414213699951]',         visible: false },
    { input: '2',          expected: '0.8807970779778823',                                    visible: false },
  ]
};
