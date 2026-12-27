# Wink Needles

A small model that tells where the needle of a dial points, from a photo of 32 x 32 pixels. It was made for
[MeterWink](https://github.com/perrein/meterwink), which reads water, gas and electricity meters on an ESP32.

`ana-wink_v1_0.tflite` is version 1.0, of December 2026.

| | |
| --- | --- |
| Input | 32 x 32 pixels, red, green and blue, 0 to 255 |
| Output | 100 numbers: how much the needle seems to be at 0.0, 0.1 … 9.9, clockwise from the top |
| Size | 114 KB, of whole numbers (int8) |
| Work | 2.7 million multiplications, five convolutions and a dense layer |

It looks at the needle, not at what is printed: a dial that counts the other way needs 10 minus the answer.

## How right it is

On 1851 photos of real dials that it did not learn from, against what a person read:

| | One look | As MeterWink does it |
| --- | --- | --- |
| Mean error, in tenths of a digit | 0.9 | 0.8 |
| Wrong by more than 0.3 of a digit | 1.2 % | 0.6 % |
| The same with moved frames | 2.2 % | 1.3 % |
| The same in a warm light | 1.5 % | 1.0 % |

MeterWink looks three times, in slightly moved frames, and nine times when these disagree. Then most win; about
one needle in 500 is refused.

Their shapes are not all unknown to it: the shapes that `draw.py` draws were chosen after seeing which of these
photos were read wrong. Expect a little less on others. Most of the errors that stay are on one dial, hidden behind
a plate and overexposed.

## What it learned from

- 4926 photos of [neural-network-analog-needle-readout](https://github.com/jomjol/neural-network-analog-needle-readout),
  turned, moved and lit in other ways. Their licence is in [LICENCE-photos.md](LICENCE-photos.md).
- Dials that `draw.py` draws, three out of four images: needles of 13 shapes, some with a plate or a weight that
  is larger than their tip.

The 1851 photos of the check were added to that project later, without a licence that allows to share them.
They are neither here nor in what the model learned from.

## Licence

Copyright 2026 Mathieu Perrein. The model and the files of this folder have a dual licence, in
[LICENSE.md](LICENSE.md): free for a noncommercial use, under the PolyForm Noncommercial licence 1.0.0, and a
commercial licence to ask the author for, to sell it or to use it in a business. The photos that it partly
learned from have their own licences, in [LICENCE-photos.md](LICENCE-photos.md).

## Training

    git clone https://github.com/jomjol/neural-network-analog-needle-readout photos
    git -C photos checkout 7ef6540f54b4a0f98920de2c2609e697688c6bb2
    python images.py photos/data_raw_all images.npz
    python train.py images.npz weights.npz
    python convert.py images.npz weights.npz new.tflite
    python check.py <folder of labelled photos> new.tflite

It takes about ten minutes on a recent graphics card. The published version learned from 1.3 million images made
in two rounds, while the shapes were being added, so a new training gives a similar model, not the same one.

| File | Role |
| --- | --- |
| `draw.py` | Draws dials, and disturbs images as a camera would |
| `images.py` | Makes the images to train with |
| `train.py` | Trains, with PyTorch |
| `convert.py` | Makes the `.tflite` file, with TensorFlow |
| `check.py` | Reads labelled photos and counts the errors |
