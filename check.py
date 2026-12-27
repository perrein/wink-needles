"""Reads labelled photos with a `.tflite` model and tells how far it is from the labels.

    pip install ai-edge-litert numpy pillow
    python check.py <folder of photos> ana-wink_v1_0.tflite

The name of each photo starts with where the needle points, as `7.3_....jpg`.
"""

import sys
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

from images import labelled


def main():
    folder, model = map(Path, sys.argv[1:])
    interpreter = Interpreter(str(model))
    interpreter.allocate_tensors()
    source, result = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    height, width = source["shape"][1:3]
    errors = []
    for path, turn in labelled(folder):
        image = Image.open(path).convert("RGB").resize((width, height), Image.BILINEAR)
        interpreter.set_tensor(source["index"], np.asarray(image, np.float32)[None])
        interpreter.invoke()
        read = interpreter.get_tensor(result["index"])[0].argmax() / 100
        errors.append(abs((read - turn + 0.5) % 1 - 0.5) * 10)
    errors = np.array(errors)
    print(f"{len(errors)} photos, mean error {errors.mean():.3f}")
    for limit in (0.2, 0.3, 0.5):
        print(f"more than {limit}: {100 * (errors > limit + 1e-3).mean():.1f} %")


if __name__ == "__main__":
    main()
