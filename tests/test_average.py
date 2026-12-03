import numpy as np

from aodmc.correct import BinAverager


def test_bin_averager_uses_valid_frames_only_and_zeroes_empty_bins():
    frames = np.arange(10, dtype=np.uint16)[:, None, None] * np.ones((1, 2, 3), dtype=np.uint16) * 100
    valid = np.array([1, 1, 0, 1, 0, 0, 0, 0, 1, 1], dtype=bool)
    av = BinAverager(n_frames=10, nbin=4, n_tiles=2, shape=(2, 3))
    av.add(0, 0, frames[:6], valid[:6])  # blocks may split a bin
    av.add(6, 0, frames[6:], valid[6:])
    av.add(0, 1, frames[:6] * 2, valid[:6])
    av.add(6, 1, frames[6:] * 2, valid[6:])
    assert av.n_bins == 3
    assert av.count.tolist() == [3, 0, 2]  # counted once, not once per tile
    r0, r1 = av.result(0), av.result(1)
    assert r0.dtype == np.uint16 and r0.shape == (3, 2, 3)
    assert r0[0, 0, 0] == round((0 + 100 + 300) / 3) and r1[0, 0, 0] == round((0 + 200 + 600) / 3)
    assert np.all(r0[1] == 0)  # no valid frame in the middle bin
    assert r0[2, 0, 0] == (800 + 900) // 2
