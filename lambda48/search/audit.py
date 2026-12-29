"""Recheck all 446 candidates on the two parts of the MNIST training set."""
from data import *
X, y = get()
best = (-1, b'')
rows = (here / 'candidates.tsv').read_text().splitlines()[1:]
for row in rows:
    key, train, val = row.split()
    entry = bytes.fromhex(key)
    correct = (X @ A[vec(entry)]).argmax(1) == y
    assert (correct[:50000].sum(),correct[50000:].sum()) == (int(train),int(val)), key
    if correct.sum() > best[0]:
        best = int(correct.sum()), entry
assert best[1] == (here.parent / 'model48.lm').read_bytes()
print(len(rows),'strings checked on training data. Selected',best)
