import numpy as np
from scipy.ndimage import gaussian_filter

from aodmc.rigid import Registrar3D, Rigid3DParams, correct3d, translate, translate3d, valid_planes

Z, SIZE, M = 16, 40, 10  # cube planes and side; margin of the world around the template, in planes and pixels


def make_world(n=3, seed=0):
    rng = np.random.default_rng(seed)
    w = np.stack(
        [gaussian_filter(rng.random((Z + 2 * M, SIZE + 2 * M, SIZE + 2 * M)), (1.0, 2.5, 2.5)) for _ in range(n)]
    )
    return ((w - w.min()) / (w.max() - w.min()) * 1000).astype(np.float32)


def crop(world, dz=0, dy=0, dx=0):
    """The template window of one world, or the same window with its content moved by (dz, dy, dx)."""
    return world[M - dz : M - dz + Z, M - dy : M - dy + SIZE, M - dx : M - dx + SIZE]


def test_translate3d_sign_fill_and_valid_planes():
    vol = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3)
    up = translate3d(vol, 1, 0, 0)
    assert np.array_equal(up[1], vol[0]) and np.all(up[0] == 0)
    assert np.array_equal(translate3d(vol, 0, 1, -1), translate(vol, 1, -1))
    assert np.all(translate3d(vol, 2, 0, 0) == 0)
    assert np.array_equal(correct3d(translate3d(vol, 1, 1, 0), (1, 1, 0))[:1, :2], vol[:1, :2])
    assert valid_planes(2, 20) == (0, 18) and valid_planes(-3, 20) == (3, 20) and valid_planes(0, 20) == (0, 20)


def test_recovers_shared_xy_and_independent_z():
    world = make_world()
    tmpl = np.stack([crop(w) for w in world])
    rng = np.random.default_rng(1)
    truth = np.array([[[2, 3, -4], [-3, 3, -4], [5, 3, -4]], [[0, 0, 0]] * 3, [[-1, -5, 2], [4, -5, 2], [0, -5, 2]]])
    vols = np.stack(
        [np.stack([crop(world[k], *s[k]) + rng.normal(0, 30, tmpl.shape[1:]) for k in range(3)]) for s in truth]
    ).astype(np.float32)
    res = Registrar3D(tmpl, Rigid3DParams(max_shift=8, max_shift_z=6, refine=2, smooth_px=1.0)).register(vols)
    assert np.array_equal(res.joint, truth[:, 0, 1:])
    assert np.array_equal(res.shifts, truth)
    assert not res.pinned.any() and np.abs(res.dz_sub - truth[:, :, 0]).max() < 0.3
    assert res.corr.min() > 0.5 and res.joint_corr.min() > 0.5


def test_window_edge_is_reported_as_pinned():
    world = make_world()
    tmpl = np.stack([crop(w) for w in world])
    vols = np.stack([crop(world[k], 6 if k == 0 else 0) for k in range(3)])[None]
    res = Registrar3D(tmpl, Rigid3DParams(max_shift=4, max_shift_z=6, refine=1, smooth_px=1.0)).register(vols)
    assert res.pinned[0, 0] and np.isnan(res.dz_sub[0, 0]) and res.shifts[0, 0, 0] == 6
    assert not res.pinned[0, 1:].any() and np.array_equal(res.shifts[0, 1:, 0], [0, 0])


def test_subplane_z_from_a_half_plane_shift():
    world = make_world(n=1)
    tmpl = crop(world[0])[None]
    half = (0.5 * (crop(world[0]) + crop(world[0], dz=-1)))[None, None]  # content that sat at z + 0.5 now sits at z
    res = Registrar3D(tmpl, Rigid3DParams(max_shift=4, max_shift_z=4, refine=1, smooth_px=1.0)).register(half)
    assert res.shifts[0, 0, 0] in (-1, 0) and abs(res.dz_sub[0, 0] + 0.5) < 0.2
