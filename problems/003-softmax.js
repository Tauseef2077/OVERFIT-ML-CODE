module.exports = {
  number: 3,
  title: 'Implement Softmax Function',
  slug: 'implement-softmax',
  difficulty: 'Medium',
  topics: ['Activation Functions', 'Neural Networks'],
  functionName: 'softmax',
  description: `## Implement Softmax Function

The **Softmax function** is used in multi-class classification to convert a vector of K real numbers into a probability distribution. Each element in the output stays in the range (0, 1), and the sum of all elements always equals exactly 1.

### Mathematical Definition

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">σ(z)<sub>i</sub> = <span class="math-frac"><span class="math-num">e<sup>z<sub>i</sub></sup></span><span class="math-den">Σ<sub>j=1</sub><sup>K</sup> e<sup>z<sub>j</sub></sup></span></span></span></span></div>

### Your Task

Implement \`softmax(z)\` using NumPy so it works on:
- A Python list: \`softmax([1, 2, 3])\`
- A NumPy array of any shape

### Key Properties to Verify

| Property | Value |
|---|---|
| All outputs | In range (0, 1) |
| Sum of outputs | = 1.0 (exactly) |
| softmax([c, c, c]) | = [1/K, 1/K, 1/K] |
| Shift invariance | softmax(z) = softmax(z + c) |

### Numerical Stability

If \`z\` contains large values like 1000, \`np.exp(1000)\` overflows to \`inf\`. The fix: subtract the maximum value before exponentiating — \`np.exp(z - np.max(z))\`. This does not change the output (shift invariance) but prevents overflow entirely.

### Why It Matters

Softmax is the standard output activation for **multi-class classification**. In a neural network like a digit recogniser, the final layer outputs one probability per class — the highest probability is the model's prediction. It's also used inside the **attention mechanism** in transformers.`,
  starterCode: `import numpy as np

def softmax(z):
    """
    Implement the Softmax activation function.

    Args:
        z: list or numpy array of real numbers

    Returns:
        Probability distribution — same shape as input, all values in (0,1), sum = 1
    """
    # Your implementation here
    pass
`,
  testCases: [
    { input: '[1, 2, 3]',          expected: '[0.09003057317038046, 0.24472847105479767, 0.6652409557748219]', explanation: 'Standard softmax — higher inputs get higher probabilities.', visible: true },
    { input: '[1, 1, 1]',          expected: '[0.3333333333333333, 0.3333333333333333, 0.3333333333333333]',   explanation: 'Equal inputs → uniform distribution.',                  visible: true },
    { input: '[0]',                expected: '[1.0]',                                                           visible: false },
    { input: '[0, 0]',             expected: '[0.5, 0.5]',                                                      visible: false },
    { input: '[-1, 0, 1]',         expected: '[0.09003057317038046, 0.24472847105479767, 0.6652409557748219]', visible: false },
    { input: '[1000, 1001, 1002]', expected: '[0.09003057317038046, 0.24472847105479767, 0.6652409557748219]', visible: false },
    { input: '[0.5, 0.5]',         expected: '[0.5, 0.5]',                                                      visible: false },
  ]
};
