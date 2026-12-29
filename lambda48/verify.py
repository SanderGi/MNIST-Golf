"""Verify the 48-byte classifier in the original lambda-M interpreter."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PIN = 'bb0a6a674c2f5fc9f206421bfd073004d4244909'
SOURCE = f'https://raw.githubusercontent.com/Gabfuwak/lambda-m/{PIN}/lambda-m.c'
SOURCE_HASH = '8660edd90c7607cab5e1f1699c2042feb48e1fa8a09e0cbee9a19144a5efd8d8'
PROGRAM_HASH = '41691661eebb5115d579af68d19dcabbcd116e8e5d57a9d7e4929246b8a7a499'
HASHES = {f: digest for digest, f in
          (row.split() for row in (HERE / 'DATA.sha256').read_text().splitlines())}


def checked(data, digest):
    if sha256(data).hexdigest() != digest:
        raise ValueError('SHA-256 mismatch')
    return data


def read_split(folder, split):
    extra = split == 'qmnist-test'
    base = ('https://raw.githubusercontent.com/facebookresearch/qmnist/master/'
            if extra else 'https://storage.googleapis.com/cvdf-datasets/mnist/')
    def get(suffix):
        name = split + '-' + suffix + '.gz'
        path = folder / name
        if path.is_file():
            buf = checked(path.read_bytes(), HASHES[name])
        else:
            with urlopen(base + name, timeout=90) as response:
                buf = checked(response.read(), HASHES[name])
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(buf)
        return gzip.decompress(buf)
    x = get('images-idx3-ubyte')[16:]
    if extra:
        return x[10000 * 784:], get('labels-idx2-int')[12 + 10000 * 32 + 3::32]
    return x, get('labels-idx1-ubyte')[8:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Local copy of the pinned lambda-m.c')
    parser.add_argument('--data', type=Path, default=HERE / 'data')
    parser.add_argument('--all', action='store_true', help='Also verify QMNIST extra and train')
    args = parser.parse_args()
    program = HERE / 'model48.lm'
    buf = checked(program.read_bytes(), PROGRAM_HASH)
    print(len(buf), 'bytes', PROGRAM_HASH, flush=True)
    if args.source is None:
        with urlopen(SOURCE, timeout=45) as response:
            interpreter = response.read()
    else:
        interpreter = args.source.read_bytes()
    checked(interpreter, SOURCE_HASH)
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / 'lambda-m.c'
        exe = Path(tmp) / 'lambda-m'
        source.write_bytes(interpreter)
        subprocess.run(['cc', '-std=c11', '-Os', '-ffp-contract=off', str(source), '-lm',
                        '-o', str(exe)], check=True)
        for split, size, score in [('t10k',10000,9585),('qmnist-test',50000,47797),('train',60000,57423)]:
            x, y = read_split(args.data, split)
            out = subprocess.run([str(exe), '--batch', str(program)], input=x,
                                 stdout=subprocess.PIPE, check=True)
            pred = bytes(map(int, out.stdout.split()))
            if len(pred) != size or len(y) != size or len(x) != size * 784:
                raise ValueError('Unexpected data length')
            correct = sum(a == b for a, b in zip(pred, y))
            print(f'{split}  {correct:,}/{size:,}  {correct/size:.3%}', flush=True)
            if correct != score:
                raise ValueError('Unexpected accuracy')
            if split == 't10k' and pred != (HERE / 'model48.lm.pred').read_bytes():
                raise ValueError('Predictions differ from reference')
            if not args.all:
                break


if __name__ == '__main__':
    main()
