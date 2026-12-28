"""Run the 760-byte gzip entry on individual MNIST images with one CPU thread."""

import argparse
import gzip
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "cd0c77215c615fc40a2389e44587c7294fd178dae767f76f6abd8b3d514c6fc8"
CHECKSUMS = {
    "qmnist-test-images-idx3-ubyte.gz": "43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375",
    "qmnist-test-labels-idx2-int.gz": "9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def dataset(folder, split):
    extra = split == "qmnist-test"
    base = (
        "https://raw.githubusercontent.com/facebookresearch/qmnist/master/"
        if extra
        else "https://storage.googleapis.com/cvdf-datasets/mnist/"
    )

    def load(filename):
        path = folder / filename
        if path.is_file():
            contents = path.read_bytes()
        else:
            with urllib.request.urlopen(base + filename, timeout=90) as f:
                contents = f.read()
        if hashlib.sha256(contents).hexdigest() != CHECKSUMS[filename]:
            raise ValueError("Incorrect checksum for " + filename)
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
        return gzip.decompress(contents)

    x = np.frombuffer(load(split + "-images-idx3-ubyte.gz"), "u1", offset=16).reshape(
        -1, 28, 28
    )
    if extra:
        y = np.frombuffer(
            load(split + "-labels-idx2-int.gz"), ">i4", offset=12
        ).reshape(-1, 8)
        return x[10000:], y[10000:, 0]
    return x, np.frombuffer(load(split + "-labels-idx1-ubyte.gz"), "u1", offset=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--qmnist", action="store_true", help="Also run the 50,000 extra images"
    )
    args = parser.parse_args()
    archive = (ROOT / "model760.py.gz").read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    if len(archive) != 760 or digest != ARCHIVE_SHA256:
        raise ValueError("Unexpected model archive")
    source = gzip.decompress(archive)
    if source != (ROOT / "model760.py").read_bytes():
        raise ValueError("The archive and readable Python source differ")
    code = compile(source, "model760.py", "exec")
    torch.set_num_threads(1)
    print(
        "Python",
        sys.version.split()[0],
        "PyTorch",
        torch.__version__,
        "NumPy",
        np.__version__,
    )
    print(len(archive), "bytes gzip,", len(source), "bytes Python")
    print("SHA-256", digest, flush=True)
    for split in (["t10k", "qmnist-test"] if args.qmnist else ["t10k"]):
        images, labels = dataset(args.data, split)
        count = 50000 if split == "qmnist-test" else 10000
        if len(images) != count or len(labels) != count:
            raise ValueError("Unexpected dataset size")
        predictions = np.empty(count, dtype=np.uint8)
        env = {}
        with torch.inference_mode():
            for i, image in enumerate(images):
                env["X"] = image.copy()
                exec(code, env)
                predictions[i] = int(env.pop("p"))
        correct = np.count_nonzero(predictions == labels)
        name = "QMNIST extra" if split == "qmnist-test" else "MNIST test"
        print(f"{name} {correct:,}/{count:,} ({correct/count:.3%})", flush=True)
        if (
            split == "t10k"
            and predictions.tobytes() != (ROOT / "model760.py.pred").read_bytes()
        ):
            raise ValueError("Predictions differ from the reference run")


if __name__ == "__main__":
    main()
