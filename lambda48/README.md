# MNIST in 48 bytes of λM

[Program](model48.lm) · [Verifier](verify.py) · [Search](search/) · [Candidate audit](search/candidates.tsv)

The program is exactly 48 printable ASCII bytes with no final newline. The first byte is the λM instruction `M` and the next 47 encode the weights. The [λM interpreter](https://github.com/Gabfuwak/lambda-m/tree/bb0a6a674c2f5fc9f206421bfd073004d4244909) implements the classifier, including deskewing and gradient histograms. This is the same language and size convention used by [csgbwk on the benchmark](https://github.com/paperpaper886/mnist-byte-golf-bench#leaderboard).

```text
McW-_J77&_8JSMZfQKv$sg=0zzMQ9~Ct1TbaAr9@2aB-,JrR
```

| Split | Correct | Accuracy |
| --- | ---: | ---: |
| MNIST test | 9,585 / 10,000 | 95.85% |
| QMNIST extra | 47,797 / 50,000 | 95.594% |
| MNIST train | 57,423 / 60,000 | 95.705% |

The SHA-256 of the program is `41691661eebb5115d579af68d19dcabbcd116e8e5d57a9d7e4929246b8a7a499`.

## Verification

Run in this folder with Python 3 and a C11 compiler. The verifier downloads the pinned upstream interpreter and the dataset archives, checks SHA-256 hashes before use and compiles the interpreter with floating-point contraction disabled. It passes the images in original order and compares all 10,000 predictions to the saved reference. The program never receives labels.

```sh
python3 verify.py
python3 verify.py --all
```

Use `--source /path/to/lambda-m.c --data /path/to/archives` for offline verification. The expected interpreter commit is `bb0a6a674c2f5fc9f206421bfd073004d4244909`.

## Where the weights came from

I started from [csgbwk’s 48-byte example](https://github.com/Gabfuwak/lambda-m/blob/bb0a6a674c2f5fc9f206421bfd073004d4244909/examples/printable.lm) and also tried random and continuous initializations. The final program changes 21 of the 47 weights. I kept the interpreter unchanged. For each feature, there are 95 legal byte values. The interpreter expands each into ten coefficients using integer powers.

I used only the 60,000 MNIST training images for my search. I refined weights on the first 50,000 using annealing, crossover and paired substitutions. I tracked accuracy on the remaining 10,000 training examples. I chose the program with the most correct answers across the two parts of the training split among the 446 distinct candidates retained in the audit file. I froze it before evaluating on MNIST test and QMNIST extra. The original example's training history belongs to its author.

## Audit the selection

Use the same pinned interpreter as above. Run the verification with `--all` first to populate the local data folder. The search requires NumPy, SciPy and a C++17 compiler. From the directory containing this README, run the following.

```sh
cd search
curl -fsSL https://raw.githubusercontent.com/Gabfuwak/lambda-m/bb0a6a674c2f5fc9f206421bfd073004d4244909/lambda-m.c -o lambda-m.c
python3 -c "from pathlib import Path;import hashlib;assert hashlib.sha256(Path('lambda-m.c').read_bytes()).hexdigest()=='8660edd90c7607cab5e1f1699c2042feb48e1fa8a09e0cbee9a19144a5efd8d8'"
cc -std=c11 -O3 -ffp-contract=off features.c -lm -o features
python3 audit.py
```

The audit extracts training features with the upstream interpreter and checks the two training counts for every retained candidate. The numerical search uses normalized features and float32 coefficients. The final scores above use the original C interpreter.

To rerun the search, continue in the same directory. Search results can vary with the numerical libraries, compiler and random distributions in the C++ standard library. The audit file preserves the original candidates independently of those differences.

```sh
c++ -std=c++17 -O3 -shared -fPIC search.cpp -o search.so
python3 prep.py 1 > a.log
python3 evolve.py 0 > evolve.log
python3 second.py > second.log
python3 freeze.py
```
