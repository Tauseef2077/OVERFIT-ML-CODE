module.exports = {
  number: 2,
  title: 'Implement ReLU Activation',
  slug: 'implement-relu',
  difficulty: 'Easy',
  topics: ['Activation Functions', 'Neural Networks'],
  functionName: 'relu',
  description: `## Implement ReLU Activation

The **Rectified Linear Unit (ReLU)** is the most widely used activation function in modern deep learning. It is a piecewise linear function: it passes positive values through unchanged and clamps everything negative to zero.

### Mathematical Definition

$$f(x) = max(0, x)$$

### Your Task

Implement \`relu(x)\` using NumPy so it works on:
- A single scalar: \`relu(-5)\` → \`0.0\`
- A Python list: \`relu([2, -1, 3])\`
- A NumPy array of any shape

### Key Properties to Verify

| Input | Output |
|---|---|
| x > 0 | x (passes through) |
| x = 0 | 0.0 |
| x < 0 | 0.0 (clamped) |
| f'(x) | 1 if x > 0, else 0 |

### Numerical Stability

ReLU is the most numerically stable activation function — there are no exponentials, no divisions, and no overflow risk. \`np.maximum(0, x)\` handles scalars, lists, and arrays identically.

### Why It Matters

ReLU solved the **vanishing gradient problem** that made sigmoid networks slow to train on deep architectures. Because its gradient is always 1 for positive inputs (never squashed), gradients flow cleanly through many layers — which is why it became the default activation for hidden layers in CNNs, ResNets, and transformers.`,
  starterCode: `import numpy as np

def relu(x):
    """
    Implement the ReLU activation function.

    Args:
        x: scalar, list, or numpy array

    Returns:
        ReLU of x — same shape as input, all negative values clamped to 0
    """
    # Your implementation here
    pass
`,
  testCases: [
    { input: '-10',        expected: '0.0',             explanation: 'Negative input — ReLU clamps to zero.',       visible: true  },
    { input: '5',          expected: '5.0',             explanation: 'Positive input passes through unchanged.',     visible: true  },
    { input: '0',          expected: '0.0',             visible: false },
    { input: '-1',         expected: '0.0',             visible: false },
    { input: '3.5',        expected: '3.5',             visible: false },
    { input: '[2, -1, 3]', expected: '[2.0, 0.0, 3.0]', visible: false },
    { input: '100',        expected: '100.0',           visible: false },
  ]
};
