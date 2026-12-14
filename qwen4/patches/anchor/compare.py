"""Compare DFlash2 candidates in target ID order along both axes of the transition matrix."""

import sys

import numpy as np


def selector_view(x, nseq, trials, lengths=(2, 3, 4, 5, 6, 8), k=16):
    assert x.shape == (sum(lengths) * nseq * trials, 2048)
    assert np.isfinite(x).all()
    assert not np.any(x[:, k + k * k :])
    p = 0
    candidates = []
    matrices = []
    chosen = []
    raw = []
    for length in lengths:
        n = length * nseq * trials
        blocks = x[p : p + n].reshape(nseq * trials, length, -1)
        p += n
        for block in blocks:
            assert not np.any(block[0])
            prev = np.arange(k)
            idx = 0
            for row in block[1:]:
                ids = row[:k].astype(np.int32)
                assert np.all(ids == row[:k]) and 0 <= ids.min() and ids.max() < 248320
                assert len(set(ids)) == k
                scores = row[k : k + k * k].reshape(k, k)
                order = np.argsort(ids)
                raw.append(ids)
                candidates.append(ids[order])
                matrices.append(scores[prev, :][:, order])
                idx = int(scores[idx].argmax())
                chosen.append(int(ids[idx]))
                prev = order
    return tuple(np.stack(a) for a in (candidates, matrices, chosen, raw))


def parity_stats(x, y, nseq, trials):
    a = selector_view(x, nseq, trials)
    b = selector_view(y, nseq, trials)
    err = np.abs(a[1] - b[1])
    return dict(
        compared=len(a[0]),
        id_order_changes=int(np.any(a[3] != b[3], axis=1).sum()),
        candidate_set_changes=int(np.any(a[0] != b[0], axis=1).sum()),
        matrix_entries=err.size,
        greedy_changes=int(np.count_nonzero(a[2] != b[2])),
        max_abs=float(np.max(err)),
        mean_abs=float(np.mean(err)),
        above_1e5=int((err > 1e-5).sum()),
    )


if __name__ == "__main__":
    a, b = [np.fromfile(path, dtype=np.float32).reshape(-1, 2048) for path in sys.argv[2:]]
    print(parity_stats(a, b, int(sys.argv[1]), 16))
