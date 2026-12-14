"""Build, load, run and export the leaf models (.keras and .tflite)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import agri_common as ac

AUGMENTATION_LAYERS = {"RandomFlip", "RandomRotation", "RandomZoom", "RandomTranslation",
                       "RandomBrightness", "RandomContrast", "RandomCrop", "RandomSaturation",
                       "RandomHue", "RandomColorJitter"}


def build_model(num_classes: int, weights: str | None = "imagenet", dropout: float = 0.3):
    """MobileNetV2 (ImageNet) + pooling + dropout + softmax: the design the backend runs.

    Input: 224x224x3 already scaled to -1..1. No augmentation or rescaling
    layers inside, so the saved model is exactly what runs in the app.
    """
    import tensorflow as tf

    base = tf.keras.applications.MobileNetV2(input_shape=(*ac.IMAGE_SIZE, 3), include_top=False,
                                             weights=weights)
    base.trainable = False
    inputs = tf.keras.Input((*ac.IMAGE_SIZE, 3), name="image")
    # training=False keeps BatchNormalization in inference mode even while
    # fine-tuning, which is the standard, stable way to fine-tune MobileNetV2.
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="pool")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="urban_agri_care"), base


def inference_model(model):
    """Copy of a Keras model without augmentation layers (for K-Hai's older models)."""
    import keras

    if not any(l.__class__.__name__ in AUGMENTATION_LAYERS for l in model.layers):
        return model
    inp = keras.Input((*ac.IMAGE_SIZE, 3))
    x = inp
    for layer in model.layers[1:]:
        if layer.__class__.__name__ in AUGMENTATION_LAYERS:
            continue
        x = layer(x, training=False)
    return keras.Model(inp, x)


def load_keras(path):
    import keras

    return inference_model(keras.models.load_model(path, compile=False))


class TfliteRunner:
    """Runs a .tflite file with the same runtime as the backend (ai-edge-litert),
    falling back to TensorFlow's built-in interpreter if it isn't installed."""

    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter
            self.runtime = "ai-edge-litert"
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
            self.runtime = "tf.lite"
        self.interp = Interpreter(model_path=str(path))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.num_classes = int(self.out["shape"][-1])

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        rows = []
        for x in batch:  # the backend runs one photo at a time; so do we
            self.interp.set_tensor(self.inp["index"], x[None].astype(np.float32))
            self.interp.invoke()
            rows.append(self.interp.get_tensor(self.out["index"])[0].copy())
        return np.stack(rows)


class Predictor:
    """Uniform predict(batch_of_scaled_images) -> probabilities for .keras/.h5/.tflite."""

    def __init__(self, path):
        self.path = Path(path)
        if self.path.suffix == ".tflite":
            self._run = TfliteRunner(self.path)
            self.num_classes = self._run.num_classes
            self.kind = f"tflite ({self._run.runtime})"
        else:
            model = load_keras(self.path)
            self._run = lambda b: model(b, training=False).numpy()
            self.num_classes = int(model.output_shape[-1])
            self.kind = "keras"

    def __call__(self, batch):
        return np.asarray(self._run(np.asarray(batch, dtype=np.float32)))


def export_tflite(model, dst: Path, check_images: np.ndarray | None = None) -> dict:
    """Convert a Keras model to .tflite and check it gives the same answers."""
    import tensorflow as tf

    model = inference_model(model)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):  # the converter prints hundreds of lines
        dst.write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())

    if check_images is None:
        check_images = np.random.default_rng(0).uniform(-1, 1, (4, *ac.IMAGE_SIZE, 3)).astype("float32")
    runner = TfliteRunner(dst)
    lite = runner(check_images)
    ref = model(check_images, training=False).numpy()
    diff = float(np.abs(lite - ref).max())
    same_top1 = bool((lite.argmax(1) == ref.argmax(1)).all())
    if diff > 1e-3 or not same_top1:
        raise RuntimeError(f"TFLite file disagrees with the Keras model (max diff {diff:.2e})")
    return {"path": str(dst), "kb": dst.stat().st_size // 1024, "max_diff": diff, "runtime": runner.runtime}
