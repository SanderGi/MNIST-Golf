"""Check the shipped Jelly source on MNIST and optionally QMNIST.

NumPy is the only dependency for the fast path. The interpreter check uses
Dennis Mitchell's Jelly source, which must already be available locally.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import gzip
import hashlib
import math
import os
import sys
import urllib.request
import numpy as np

HERE = Path(__file__).resolve().parent
PAGE = (HERE / "page.txt").read_text(encoding="utf-8")
MNIST = "https://storage.googleapis.com/cvdf-datasets/mnist/"
QMNIST = "https://raw.githubusercontent.com/facebookresearch/qmnist/master/"
DIGESTS = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    "qmnist-test-images-idx3-ubyte.gz": "43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375",
    "qmnist-test-labels-idx2-int.gz": "9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06",
}


def dataset(folder, extra=False):
    def load(filename):
        path = folder / filename
        if path.exists():
            data = path.read_bytes()
        else:
            base = QMNIST if extra else MNIST
            with urllib.request.urlopen(base + filename, timeout=90) as stream:
                data = stream.read()
        if hashlib.sha256(data).hexdigest() != DIGESTS[filename]:
            raise ValueError(f"Unexpected checksum for {filename}")
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return gzip.decompress(data)

    tag = "qmnist-test" if extra else "t10k"
    x = np.frombuffer(load(tag + "-images-idx3-ubyte.gz"), "u1", offset=16)
    x = x.reshape(-1, 28, 28)
    if extra:
        y = np.frombuffer(load(tag + "-labels-idx2-int.gz"), ">i4", offset=12)
        return x[10000:], y.reshape(-1, 8)[10000:, 0]
    return x, np.frombuffer(load(tag + "-labels-idx1-ubyte.gz"), "u1", offset=8)


def source(path):
    data = path.read_bytes()
    decoded = "".join(PAGE[b] for b in data)
    if decoded != path.with_suffix(".txt").read_text(encoding="utf-8"):
        raise ValueError("Jelly file and text rendering differ")
    return decoded


def project(maps, width, divisor):
    def basis(size):
        return np.sin(np.outer(np.arange(1, width + 1), np.arange(1, size + 1)) / divisor)
    def moments(m):
        return basis(m.shape[1]) @ m @ basis(m.shape[2]).T
    return np.stack([moments(m) for m in maps], axis=2)


def predict(images, text):
    """Return one label per 28 by 28 image, starting from raw uint8 pixels."""
    prefix, rest = text.split("“")
    literal, ending = rest.split("‘")
    if ending not in ("*þ⁵ÆSḋFM’", "*þ⁵ÆCḋFM’"):
        raise ValueError("Unrecognized score rule")
    trig = math.sin if "ÆS" in ending else math.cos
    weights = np.array([[trig(PAGE.index(ch) ** k) for k in range(1, 11)]
                        for ch in literal])
    front, rule = prefix.split("µ⁹×þ")
    dims, rest = rule.split("÷")
    width = int(dims)
    divisor = int(rest.split("ÆS")[0].replace("⁵", "10"))
    if not rule.endswith("ÆSḋþµ⁺Zµ"):
        raise ValueError("Unknown projection")
    out = []
    for start in range(0, len(images), 256):
        x = np.asarray(images[start:start+256], dtype=np.float64)
        if front.startswith("14ŒR"):
            # The last shift survives as a scalar in Jelly's unequal-length zip.
            coords = np.arange(-14, 14)
            numerator = (coords @ x @ coords)[:, None] * np.arange(-14, 15)
            divisor_skew = 1048576 if "æ»20" in front else 1000000
            shifts = (numerator // divisor_skew).astype(int)
            col = (np.arange(28) + shifts[:, :28, None]) % 28
            x = np.take_along_axis(x, col, axis=2)
            last = np.broadcast_to(shifts[:, -1:, None], (len(x), 1, 28))
            x = np.concatenate([x, last], axis=1)
        if front.endswith("+ƝZ+ƝµḊ_,IŒċP€"):
            z = x[:, :-1] + x[:, 1:]
            z = (z[:, :, :-1] + z[:, :, 1:]).transpose(0, 2, 1)
            a = np.diff(z, axis=1, append=2*z[:, -1:])
            b = np.diff(z, axis=2)
            cross = a.copy()
            cross[:, :, :-1] *= b
            maps = [a*a, cross, b*b]
        elif front == ",ZḊI+Ɲ€Z¹ƭƲ€ŒċP€":
            a = x[:, 1:, 2:] - x[:, 1:, :-2]
            b = x[:, 2:, 1:] - x[:, :-2, 1:]
            cross = np.zeros((len(x), 27, 27))
            cross[:, :, :26] = a
            cross[:, :26, :] = b
            cross[:, :26, :26] = a[:, :26] * b[:, :, :26]
            maps = [m.transpose(0, 2, 1) for m in (a*a, cross, b*b)]
        else:
            raise ValueError("Unknown image transform")
        values = project(maps, width, divisor).reshape(len(x), -1)
        scores = values[:, :len(weights)] @ weights
        if np.any(np.sum(scores == scores.max(1, keepdims=True), axis=1) != 1):
            raise ValueError("Tied scores")
        out.append(scores.argmax(1))
    return np.concatenate(out).astype("u1")


def init_worker(repo, text):
    global interpreter, program
    sys.path.insert(0, str(repo))
    from jelly import interpreter
    if interpreter.code_page != PAGE:
        raise ValueError("Interpreter code page mismatch")
    program = interpreter.parse_code(text.replace("¶", "\n"))[-1]


def run_one(image):
    result = interpreter.variadic_chain(program, [image.tolist()])
    if len(result) != 1:
        raise ValueError(f"Ambiguous result {result}")
    return result[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--qmnist", action="store_true")
    parser.add_argument("--jelly", type=Path, help="Path to a checkout of jellylanguage")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--model", help="Optional single model filename")
    args = parser.parse_args()
    x, y = dataset(args.data)
    if args.qmnist:
        qx, qy = dataset(args.data, extra=True)
    paths = [HERE / args.model] if args.model else sorted(HERE.glob("*.jelly"))
    for path in paths:
        text = source(path)
        print(path.name, path.stat().st_size, "bytes", hashlib.sha256(path.read_bytes()).hexdigest())
        pred = predict(x, text)
        ref = path.with_suffix(".jelly.pred").read_bytes()
        if ref != pred.tobytes():
            raise ValueError("Prediction mismatch with saved interpreter output")
        print(f"  MNIST   {np.count_nonzero(pred == y)}/10000   {np.mean(pred == y):.2%}")
        if args.qmnist:
            other = predict(qx, text)
            print(f"  QMNIST  {np.count_nonzero(other == qy)}/50000   {np.mean(other == qy):.3%}")
        if args.jelly:
            with ProcessPoolExecutor(args.workers, initializer=init_worker,
                                     initargs=(args.jelly.resolve(), text)) as pool:
                actual = bytes(pool.map(run_one, x, chunksize=25))
            if actual != ref:
                raise ValueError("Live interpreter differs from saved predictions")
            print("  All 10,000 labels match the live Jelly interpreter.")


if __name__ == "__main__":
    main()
