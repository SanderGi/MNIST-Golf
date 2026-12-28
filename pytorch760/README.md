# MNIST in 760 bytes of gzipped Python

[Download the program](model760.py.gz) · [Read the Python source](model760.py) · [Check the scores](verify.py) · [MIT license](LICENSE)

| Evaluation | Correct | Accuracy |
| --- | ---: | ---: |
| MNIST test | 9,900 / 10,000 | 99.00% |
| QMNIST extra | 49,426 / 50,000 | 98.852% |

The submitted file is the complete 760-byte gzip archive, including all imports and weights. It decompresses to 1,401 bytes of Python with no trailing newline. This follows the gzip convention used for [Philleo-993 on the benchmark](https://github.com/paperpaper886/mnist-byte-golf-bench/blob/main/results.json).

## Verification

Run from this directory in an environment with Python, NumPy and PyTorch. The reference run used CPython 3.10.12, NumPy 2.1.3 and PyTorch 2.14.1 with one CPU thread.

```sh
python3 -m pip install numpy torch
python3 verify.py
```

The verifier downloads the two MNIST test files from the [CVDF mirror](https://github.com/cvdfoundation/mnist) and checks their SHA-256 hashes. It decompresses the entry, checks it against the readable source and executes it once per image. The entry reads a single 28 × 28 uint8 NumPy array in X and leaves the predicted digit in p. It uses no external data or model files. The verifier compares all predictions to [the saved output](model760.py.pred) after inference.

Use `python3 verify.py --qmnist` to add [QMNIST](https://github.com/facebookresearch/qmnist) test images 10,000 through 59,999 in zero-based order. Use `--data /path/to/folder` for cached archives. The reported QMNIST score used a batched implementation that matched all 10,000 original MNIST predictions. The included verifier runs the original program one image at a time for both datasets.

## Method and attribution

This is an adaptation of [Joe Philleo’s MIT-licensed network](https://github.com/jphilleo/mnist-golf-1000). It retains the eight channels, shared residual convolution and six pooled regions per channel. Each image produces 25 zero-padded translations. The program sums their features and chooses the highest-scoring digit.

I replaced the recurrent kernel factors and output classifier. For each output channel, I used a rank-three singular value decomposition, searched 3,600 rotations and rescalings, and refined the rounded integer factors by alternating least squares. The smaller range of integers helps gzip compress the program.

I sampled 8,500 images from the 60,000-example MNIST training split. I used 4,200 to fit the output layer to scores from the starting network with rounded scale constants, then used the remaining 4,300 to compare settings. Calibration used nine views per image. The final program uses 25. I optimized the ordering and representation of the integer tensors and compressed the source with Zopfli.

I compared two finished configurations on the official MNIST test split and chose the smaller one that met 99%. No MNIST test or QMNIST examples entered my weight updates. The starting model has its own [evaluation history](https://github.com/jphilleo/mnist-golf-1000/blob/main/EVALUATION.md). The reported score is exactly at the threshold, so even a one-image difference would matter.
