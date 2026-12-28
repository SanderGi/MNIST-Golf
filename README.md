# MNIST in 88 and 126 bytes

Two classifiers for one raw 28 × 28 grayscale MNIST digit at a time. Both are Jelly programs. All learned parameters are inside each program.

| Program | Bytes | MNIST test | QMNIST extra |
| --- | ---: | ---: | ---: |
| model88.jelly | 88 | 9,523 / 10,000 (95.23%) | 47,225 / 50,000 (94.450%) |
| model126.jelly | 126 | 9,721 / 10,000 (97.21%) | 48,443 / 50,000 (96.886%) |

The Jelly interpreter produced all 10,000 MNIST predictions for each entry. The NumPy implementation matched every label. QMNIST scores use the NumPy implementation on examples 10,000 through 59,999 in zero-based order. The excluded first 10,000 overlap MNIST.

## Reproduce the scores

Use Python 3.12 and NumPy. The original checks used NumPy 2.3.5. Run these commands inside the repository directory.

```sh
python -m pip install numpy==2.3.5
python verify.py --qmnist
```

The script downloads public data into the data directory and checks SHA-256 hashes. To use existing .gz files, add `--data /path/to/folder`. Omit `--qmnist` for MNIST only.

To run the original Jelly source on every test image, use the reference interpreter. This takes several minutes on a typical CPU. The check runs the source code in the chosen checkout, so use a trusted copy.

```sh
git clone https://github.com/DennisMitchell/jellylanguage.git
git -C jellylanguage checkout 70c9fd93ab009c05dc396f8cc091f72b212fb188
python verify.py --jelly ./jellylanguage --workers 4
```

For a single entry, add `--model model88.jelly` or `--model model126.jelly`. Both entries take a nested list of 28 rows of 28 numbers ranging from 0 to 255. A unique maximum produces a one-element list with the predicted digit. All 10,000 predictions per entry were unique maxima.

## What counts

Only the .jelly file counts. Each uses the [Jelly code page](https://github.com/DennisMitchell/jellylanguage/wiki/Code-page) with no trailing newline. The .txt rendering uses UTF-8 and takes more bytes. The verifier checks the two representations against each other. The .pred file contains one unsigned byte per prediction in standard MNIST test order. It serves as an independent comparison after inference. Neither classifier reads it or any data other than the image. The runtime, data loader and verifier are outside the byte count.

## How the classifiers work

The programs sum neighboring pixels, compute differences along both axes and form three maps of local edge energy and direction. Sine projections turn these into a short list of features. Each stored byte b expands to ten coefficients by taking the sine of b raised to each power from 1 to 10. Each score is a dot product. The highest score determines the digit.

Both programs build on [SolsticeEm73365’s gradient and projection design](https://x.com/SolsticeEm73365/status/2137422133123063925). The 88-byte program uses 47 learned bytes and a five-frequency basis. It omits the slant correction. The 126-byte program estimates slant from image moments, shifts each row, and uses 70 learned bytes with six frequencies. It builds on [SolsticeEm73365's 128-byte classifier](https://x.com/SolsticeEm73365/status/2137422133123063925). I removed two trailing weights and changed the five zero-based weight positions 23, 28, 35, 59 and 62 to 88, 18, 74, 40 and 141 respectively.

## Search and interpretation

The search used MNIST's training split to fit weights, with 50,000 examples for initial fitting and the remaining 10,000 for validation in the main search. The small model used a continuous linear classifier as a starting point. A Gaussian approximation to the distribution of possible byte choices, followed by searches over groups of weights, produced discrete candidates. The larger model used the published starting string and a search over substitutions. Some refinements used all 60,000 training examples. No test images or test labels entered a weight update.

I compared multiple finished candidates on the standard MNIST test set and report the best observed scores for these sizes. The results are benchmark scores subject to selection bias. Differences of a few images give little evidence of a general accuracy advantage.

## References

- [Miles Cranmer's original challenge](https://x.com/MilesCranmer/status/2137236204248764563)
- [Wolfino's 128-byte entry](https://x.com/_Wolfino/status/2137360517400588661)
- [SolsticeEm73365's 89-byte and 128-byte claims](https://x.com/SolsticeEm73365/status/2137418730401599770)
- [Unofficial benchmark and scoring rules](https://github.com/paperpaper886/mnist-byte-golf-bench)
- [MNIST mirror](https://github.com/cvdfoundation/mnist) by way of the CVDF, with original data by Yann LeCun, Corinna Cortes and Christopher J. C. Burges
- [QMNIST](https://github.com/facebookresearch/qmnist) by Chhavi Yadav and Léon Bottou
