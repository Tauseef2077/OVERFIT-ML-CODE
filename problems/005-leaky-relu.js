module.exports = {
  number: 5,
  title: 'Implement Leaky ReLU',
  slug: 'implement-leaky-relu',
  difficulty: 'Easy',
  topics: ['Activation Functions', 'Neural Networks'],
  functionName: 'leaky_relu',
  description: `## Implement Leaky ReLU

Standard ReLU suffers from the **"Dying ReLU" problem** — neurons that receive consistently negative inputs output zero forever, their gradients become zero, and they stop learning entirely. **Leaky ReLU** fixes this by allowing a small, non-zero gradient for negative inputs, ensuring every neuron stays active during backpropagation.

### Mathematical Definition

<div class="math-display math-piecewise-box"><span class="math-formula-box"><span class="math-formula-text">f(x, α) = <span class="math-piecewise"><span class="math-case"><span class="math-case-expr">x</span><span class="math-case-cond">if x &gt; 0</span></span><span class="math-case"><span class="math-case-expr">αx</span><span class="math-case-cond">if x ≤ 0</span></span></span></span></span></div>

### Your Task

Implement \`leaky_relu(x, alpha)\` using NumPy so it works on:
- \`x\`: A scalar, list, or NumPy array — the input values
- \`alpha\`: A small positive scalar (the slope for negative values, e.g. \`0.01\`)

### Key Properties to Verify

| Input | Output |
|---|---|
| x > 0 | x (passes through unchanged) |
| x = 0 | 0.0 |
| x < 0 | α × x (small negative, not zero) |

### Numerical Stability

Leaky ReLU is fully stable — it is a simple piecewise linear function with no exponentials or divisions. \`np.where(x > 0, x, alpha * x)\` is the idiomatic NumPy one-liner.

### Why It Matters

Leaky ReLU is a direct upgrade to standard ReLU in architectures where dying neurons are a problem. The slope \`alpha\` is typically set to \`0.01\`. A learnable variant — **Parametric ReLU (PReLU)** — lets the network learn the best \`alpha\` for each neuron automatically.`,
  starterCode: `import numpy as np

def leaky_relu(x, alpha):
    """
    Implement the Leaky ReLU activation function.

    Args:
        x: scalar, list, or numpy array
        alpha: small positive float (slope for negative values, e.g. 0.01)

    Returns:
        Leaky ReLU of x — same shape as input
    """
    # Your implementation here
    pass
`,
  testCases: [
    { input: '-2, 0.01',     expected: '-0.02',       explanation: 'Negative input scaled by alpha instead of clamped to zero.', visible: true },
    { input: '5, 0.01',      expected: '5.0',         explanation: 'Positive input passes through unchanged.',                   visible: true },
    { input: '0, 0.1',       expected: '0.0',         visible: false },
    { input: '-1, 0.1',      expected: '-0.1',        visible: false },
    { input: '3, 0.01',      expected: '3.0',         visible: false },
    { input: '[1, -1], 0.1', expected: '[1.0, -0.1]', visible: false },
    { input: '-5, 0.2',      expected: '-1.0',        visible: false },
  ]
};
