"""TFLite INT8 classifier — input image → Top-3 predictions."""
import os
import numpy as np
from PIL import Image

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False


class PestClassifier:
    """Loads a quantized TFLite model and classifies pest images."""

    def __init__(self, model_path: str, class_names_path: str):
        if not HAS_TF:
            raise ImportError("tensorflow-cpu is required")

        self.model_path = model_path
        with open(class_names_path, "r", encoding="utf-8") as f:
            self.class_names_zh = [line.strip() for line in f if line.strip()]

        # Load model
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        _, self.input_h, self.input_w, self.input_c = self.input_details["shape"]
        self.input_dtype = self.input_details["dtype"]  # INT8 → np.int8, FP32 → np.float32

        # Read quantization parameters (for INT8 models)
        qp = self.input_details.get("quantization_parameters", {})
        scales = qp.get("scales", [])
        zero_points = qp.get("zero_points", [])
        self.input_scale = float(scales[0]) if scales else None
        self.input_zero_point = int(zero_points[0]) if zero_points else None

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Resize and normalize image for model input."""
        img = image.convert("RGB").resize((self.input_w, self.input_h))
        arr = np.array(img, dtype=np.float32)

        if self.input_dtype == np.int8 and self.input_scale is not None:
            # Proper INT8 quantization: arr_f32 / scale + zero_point
            # arr is [0, 255] → scale to [0, 1] → quantize
            arr = arr / 255.0
            arr = (arr / self.input_scale + self.input_zero_point).astype(np.int8)
            arr = np.clip(arr, -128, 127)
        elif self.input_dtype == np.int8:
            # Fallback: assume standard INT8 range [-128, 127]
            arr = arr / 255.0
            arr = (arr * 255.0 - 128.0).astype(np.int8)
        else:
            arr = arr.astype(np.float32)
        return np.expand_dims(arr, axis=0)

    def classify(self, image: Image.Image) -> list:
        """Run inference, return Top-3 [(name_zh, confidence), ...] sorted desc."""
        inp = self.preprocess(image)
        self.interpreter.set_tensor(self.input_details["index"], inp)
        self.interpreter.invoke()
        logits = self.interpreter.get_tensor(self.output_details["index"])[0]

        # Softmax
        exp = np.exp(logits - np.max(logits))
        probs = exp / exp.sum()

        top3_idx = np.argsort(probs)[::-1][:3]
        results = [
            (self.class_names_zh[i], float(probs[i]))
            for i in top3_idx
        ]
        return results

    @property
    def num_classes(self) -> int:
        return len(self.class_names_zh)
