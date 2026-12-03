import numpy as np
from scipy.ndimage import gaussian_filter

from aodmc.rigid import AlignedMean, Registrar, RigidParams, correct, translate


def make_templates(n_tiles=3, size=128, seed=0):
    rng = np.random.default_rng(seed)
    t = np.stack([gaussian_filter(rng.random((size, size)), 3) for _ in range(n_tiles)])
    return ((t - t.min()) / (t.max() - t.min()) * 1000).astype(np.float32)


def test_translate_sign_and_fill():
    img = np.arange(16, dtype=np.float32).reshape(4, 4)
    down = translate(img, 1, 0)
    assert np.array_equal(down[1:], img[:-1]) and np.all(down[0] == 0)
    left = translate(img, 0, -1)
    assert np.array_equal(left[:, :-1], img[:, 1:]) and np.all(left[:, -1] == 0)
    assert np.all(translate(img, 5, 0) == 0)
    assert np.array_equal(correct(translate(img, 2, -1), (2, -1))[:-2, 1:], img[:-2, 1:])


def test_recovers_known_shifts_with_a_dim_tile():
    tmpl = make_templates()
    rng = np.random.default_rng(1)
    gain = np.array([1.0, 1.0, 0.05])  # third tile is dim: signal 50 against noise 40
    truth = np.array([[[5, -7]] * 3, [[0, 0]] * 3, [[-12, 3], [-10, 4], [-12, 3]]])
    frames = np.stack(
        [
            np.stack([translate(tmpl[k] * gain[k], *s[k]) + rng.normal(0, 40, tmpl.shape[1:]) for k in range(3)])
            for s in truth
        ]
    ).astype(np.float32)
    res = Registrar(tmpl * gain[:, None, None], RigidParams(max_shift=20, refine=4, smooth_px=1.0)).register(frames)
    assert np.array_equal(res.joint[:2], truth[:2, 0])  # tiles agree: the shared shift is exact
    assert np.abs(res.joint[2] - truth[2, 0]).max() <= 2  # tiles disagree by 2 px: the shared shift is a consensus
    assert np.array_equal(
        res.shifts[:, :2], truth[:, :2]
    )  # bright tiles exact, including the tile that differs by (2, 1)
    assert np.all(np.abs(res.shifts[:, 2] - truth[:, 2]) <= 2)  # dim tile stays near the shared shift
    assert np.all(res.corr[:, :2] > 0.6) and np.all(
        res.corr[:, 2] < res.corr[:, 0]
    )  # taper lowers shifted frames' peaks
    fixed = correct(frames[2, 1], res.shifts[2, 1])
    inner = (slice(20, -20), slice(20, -20))
    before = np.corrcoef(frames[2, 1][inner].ravel(), tmpl[1][inner].ravel())[0, 1]
    after = np.corrcoef(fixed[inner].ravel(), tmpl[1][inner].ravel())[0, 1]
    assert after > 0.9 > before  # noise caps the ceiling near 0.95; the uncorrected frame is far below


def test_aligned_mean_counts_only_covered_pixels():
    tmpl = make_templates(n_tiles=1)
    shifts = np.array([[[6, -3]], [[-4, 5]]])
    frames = np.stack([translate(tmpl, *s[0]) for s in shifts]).astype(np.float32)
    am = AlignedMean(1, tmpl.shape[1:])
    am.add(frames, shifts)
    mean = am.result()[0]
    inner = (slice(10, -10), slice(10, -10))
    assert np.allclose(mean[inner], tmpl[0][inner], atol=1e-3)
    H = tmpl.shape[1]
    assert am.cnt[0, 0, 0] == 0  # the top-left corner is covered by neither corrected frame
    assert am.cnt[0, 0, 3] == 1 and am.cnt[0, H - 1, 0] == 1  # edges covered by exactly one
    assert np.all(am.cnt[0][inner] == 2)
