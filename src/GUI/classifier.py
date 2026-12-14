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
        """Resize and normalize image for model input.

        YOLO models expect pixel values in [0, 1] range (float32) or
        quantized int8/uint8 values. The key distinction:
        - float32 input: normalize [0,255] → [0,1], keep as float32
        - int8/uint8 input: normalize → quantize using scale/zero_point
        """
        img = image.convert("RGB").resize((self.input_w, self.input_h))
        # Start as float32 in [0, 255]
        arr = np.array(img, dtype=np.float32)
        # Always normalize to [0, 1] first
        arr = arr / 255.0

        if self.input_dtype in (np.int8, np.uint8) and self.input_scale is not None:
            # Full-integer quantized model — manually quantize input
            zp = self.input_zero_point
            arr = (arr / self.input_scale + zp)
            arr = np.clip(arr, -128, 127).astype(self.input_dtype)
        elif self.input_dtype in (np.int8, np.uint8):
            # Fallback: scale [0,1] → [0,255] for uint8 or [-128,127] for int8
            if self.input_dtype == np.uint8:
                arr = (arr * 255.0).astype(np.uint8)
            else:
                arr = (arr * 255.0 - 128.0).astype(np.int8)
        else:
            # float32 model — keep as normalized [0, 1]
            arr = arr.astype(np.float32)
        return np.expand_dims(arr, axis=0)

    def classify(self, image: Image.Image) -> list:
        """Run inference, return Top-3 [(name_zh, confidence), ...] sorted desc.

        NOTE: YOLO-exported TFLite classification models already include a
        softmax layer at the output.  We must NOT softmax again — double
        softmax flattens probabilities to near-uniform (~7% per class).
        """
        inp = self.preprocess(image)
        self.interpreter.set_tensor(self.input_details["index"], inp)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self.output_details["index"])[0]

        # 模型输出已经是概率分布，直接取 Top-3
        top3_idx = np.argsort(probs)[::-1][:3]
        results = [
            (self.class_names_zh[i], float(probs[i]))
            for i in top3_idx
        ]
        return results

    @property
    def num_classes(self) -> int:
        return len(self.class_names_zh)
