module.exports = {
  number: 4,
  title: 'Implement Tanh Activation',
  slug: 'implement-tanh',
  difficulty: 'Easy',
  topics: ['Activation Functions', 'Neural Networks'],
  functionName: 'tanh',
  description: `## Implement Tanh Activation

The **Hyperbolic Tangent (Tanh)** activation function is similar to Sigmoid but maps input values to a range between **-1 and 1**. Because it is zero-centered, it often helps neural networks converge faster during training compared to the standard Sigmoid.

### Mathematical Definition

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">tanh(x) = <span class="math-frac"><span class="math-num">e<sup>x</sup> − e<sup>−x</sup></span><span class="math-den">e<sup>x</sup> + e<sup>−x</sup></span></span></span></span></div>

### Your Task

Implement \`tanh(x)\` using NumPy so it works on:
- A single scalar: \`tanh(0)\` → \`0.0\`
- A Python list: \`tanh([-1, 1])\`
- A NumPy array of any shape

### Key Properties to Verify

| Property | Value |
|---|---|
| tanh(0) | 0.0 (exactly) |
| tanh(+∞) | → 1.0 |
| tanh(−∞) | → −1.0 |
| tanh(−x) | = −tanh(x) |

### Numerical Stability

NumPy's \`np.exp\` handles extreme values gracefully. For very large positive x, \`e^x\` dominates both numerator and denominator and the result approaches 1.0. For very large negative x, the result approaches −1.0. No special handling required.

### Why It Matters

Tanh was the dominant activation function before ReLU. It is still widely used in **recurrent neural networks (RNNs)** and **LSTMs** because its zero-centered output helps gradients flow in both directions, improving learning in sequence models.`,
  starterCode: `import numpy as np

def tanh(x):
    """
    Implement the Tanh activation function.

    Args:
        x: scalar, list, or numpy array

    Returns:
        Tanh of x — same shape as input, values in (-1, 1)
    """
    # Your implementation here
    pass
`,
  testCases: [
    { input: '0',          expected: '0.0',                 explanation: 'tanh(0) = 0 exactly — the function is zero-centered.', visible: true },
    { input: '100',        expected: '1.0',                 explanation: 'Large positive values saturate at 1.0.',               visible: true },
    { input: '-100',       expected: '-1.0',                visible: false },
    { input: '1',          expected: '0.7615941559557649',  visible: false },
    { input: '-1',         expected: '-0.7615941559557649', visible: false },
    { input: '[-1, 0, 1]', expected: '[-0.7615941559557649, 0.0, 0.7615941559557649]', visible: false },
    { input: '0.5',        expected: '0.46211715726000974', visible: false },
  ]
};
