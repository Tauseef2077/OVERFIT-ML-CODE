"""
predict_digit.py
Standalone script — called by Express server for each prediction request.
Reads base64 image from stdin as JSON, outputs JSON result to stdout.
Usage: echo '{"image": "<base64>"}' | python3 predict_digit.py
"""

import sys
import json
import os
import io
import base64

def main():
    try:
        import numpy as np
        from PIL import Image
        import tensorflow as tf
    except ImportError as e:
        print(json.dumps({"error": f"Missing dependency: {e}"}))
        sys.exit(1)

    # ── Load model ────────────────────────────────────────────────────────────
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'mnist_model.keras')
    model_path = os.path.abspath(model_path)

    if not os.path.exists(model_path):
        print(json.dumps({"error": f"Model not found at {model_path}"}))
        sys.exit(1)

    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(json.dumps({"error": f"Failed to load model: {e}"}))
        sys.exit(1)

    # ── Read input ────────────────────────────────────────────────────────────
    try:
        raw = sys.stdin.read()
        data = json.loads(raw)
        image_data = data.get('image', '')
    except Exception as e:
        print(json.dumps({"error": f"Invalid input: {e}"}))
        sys.exit(1)

    # ── Preprocess ────────────────────────────────────────────────────────────
    try:
        if ',' in image_data:
            image_data = image_data.split(',')[1]

        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('L')
        image_array = np.array(image)

        threshold = 50
        rows = np.any(image_array > threshold, axis=1)
        cols = np.any(image_array > threshold, axis=0)

        if not rows.any() or not cols.any():
            # Empty canvas — return all zeros
            blank = np.zeros((1, 28, 28, 1), dtype=np.float32)
            predictions = model.predict(blank, verbose=0)
            probs = predictions[0]
            result = {
                'predicted_digit': int(np.argmax(probs)),
                'confidence': float(probs[int(np.argmax(probs))]),
                'probabilities': {str(i): float(probs[i]) for i in range(10)}
            }
            print(json.dumps(result))
            return

        # Crop tight around the digit
        ymin, ymax = np.where(rows)[0][[0, -1]]
        xmin, xmax = np.where(cols)[0][[0, -1]]

        h = ymax - ymin
        w = xmax - xmin
        py = int(h * 0.2)
        px = int(w * 0.2)

        ymin = max(0, ymin - py)
        ymax = min(image_array.shape[0], ymax + py)
        xmin = max(0, xmin - px)
        xmax = min(image_array.shape[1], xmax + px)

        cropped = image_array[ymin:ymax, xmin:xmax]

        # Pad to square
        max_dim = max(cropped.shape[0], cropped.shape[1])
        square = np.zeros((max_dim, max_dim), dtype=np.uint8)
        y_off = (max_dim - cropped.shape[0]) // 2
        x_off = (max_dim - cropped.shape[1]) // 2
        square[y_off:y_off+cropped.shape[0], x_off:x_off+cropped.shape[1]] = cropped

        # Resize to 28x28
        resized = Image.fromarray(square).resize((28, 28), Image.Resampling.LANCZOS)
        resized_array = np.array(resized).astype('float32') / 255.0

        final = resized_array.reshape(1, 28, 28, 1)

    except Exception as e:
        print(json.dumps({"error": f"Preprocessing failed: {e}"}))
        sys.exit(1)

    # ── Predict ───────────────────────────────────────────────────────────────
    try:
        predictions = model.predict(final, verbose=0)
        probs = predictions[0]
        predicted = int(np.argmax(probs))
        confidence = float(probs[predicted])

        result = {
            'predicted_digit': predicted,
            'confidence': confidence,
            'probabilities': {str(i): float(probs[i]) for i in range(10)}
        }
        print(json.dumps(result))

    except Exception as e:
        print(json.dumps({"error": f"Prediction failed: {e}"}))
        sys.exit(1)

if __name__ == '__main__':
    main()
