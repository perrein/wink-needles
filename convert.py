"""Turns the weights of `train.py` into a `.tflite` model of whole numbers (int8), which takes pixels of 0 to 255.

    pip install tensorflow
    python convert.py images.npz weights.npz ana-wink_v1_0.tflite
"""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import Input, Model, layers

from draw import SIZE


def build(weights):
    names = list(weights)
    convolutions = [name[:-7] for name in names if name.endswith(".weight") and weights[name].ndim == 4]
    dense = next(name[:-7] for name in names if name.endswith(".weight") and weights[name].ndim == 2)
    image = x = Input((SIZE, SIZE, 3), batch_size=1)
    to_set = []
    for name in convolutions:
        kernel = weights[f"{name}.weight"]
        # The normalization that follows becomes part of the convolution.
        after = str(int(name) + 1)
        scale = weights[f"{after}.weight"] / np.sqrt(weights[f"{after}.running_var"] + 1e-5)
        bias = weights[f"{after}.bias"] - weights[f"{after}.running_mean"] * scale
        kernel = kernel.transpose(2, 3, 1, 0) * scale
        if image is x:
            kernel = kernel / 255
        filters, size = kernel.shape[3], kernel.shape[0]
        last = size == 4
        # Those that halve the image come first, third and fourth.
        step = 2 if convolutions.index(name) in (0, 2, 3) else 1
        layer = layers.Conv2D(filters, size, step, "valid" if last else "same", activation="relu")
        x = layer(x)
        to_set.append((layer, [kernel, bias]))
    x = layers.Reshape((x.shape[-1],))(x)
    layer = layers.Dense(weights[f"{dense}.weight"].shape[0])
    model = Model(image, layers.Softmax()(layer(x)))
    to_set.append((layer, [weights[f"{dense}.weight"].T, weights[f"{dense}.bias"]]))
    for layer, values in to_set:
        layer.set_weights(values)
    return model


def main():
    source, weights, target = sys.argv[1:]
    images = np.load(source)["images"]
    chosen = np.random.default_rng(2).permutation(len(images))[:1000]
    converter = tf.lite.TFLiteConverter.from_keras_model(build(np.load(weights)))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([images[i : i + 1].astype(np.float32)] for i in chosen)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    Path(target).write_bytes(converter.convert())


if __name__ == "__main__":
    main()
