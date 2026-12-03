"""Rigid (integer translation) registration of equally sized tiles.

Convention: a shift (dy, dx) is where a frame's content sits relative to the
template, in pixels (positive = down, right). Correcting the frame moves its
content by (-dy, -dx); see `correct`.

Per frame, one joint shift is taken from the sum of all tiles' normalized
cross-correlograms, then each tile refines within a small window around it.
Dim tiles therefore borrow strength from bright ones, and no tile can wander
far from the joint estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter
from scipy.signal.windows import tukey


@dataclass(frozen=True)
class RigidParams:
    max_shift: int  # px: search radius for the joint shift
    refine: int  # px: per-tile search radius around the joint shift
    smooth_px: float = 1.5  # Gaussian smoothing before correlation; 0 disables
    taper: float = 0.25  # Tukey window alpha applied to tiles and templates


@dataclass
class RigidResult:
    shifts: np.ndarray  # (frames, tiles, 2) int: (dy, dx) per tile
    joint: np.ndarray  # (frames, 2) int: joint (dy, dx)
    corr: np.ndarray  # (frames, tiles) float32: normalized correlation at each tile's peak
    joint_corr: np.ndarray  # (frames,) float32: mean normalized correlation at the joint peak

    @classmethod
    def empty(cls, n_frames: int, n_tiles: int) -> RigidResult:
        return cls(
            shifts=np.zeros((n_frames, n_tiles, 2), dtype=int),
            joint=np.zeros((n_frames, 2), dtype=int),
            corr=np.zeros((n_frames, n_tiles), dtype=np.float32),
            joint_corr=np.zeros(n_frames, dtype=np.float32),
        )

    def put(self, i0: int, other: RigidResult) -> None:
        f = len(other.joint)
        self.shifts[i0 : i0 + f] = other.shifts
        self.joint[i0 : i0 + f] = other.joint
        self.corr[i0 : i0 + f] = other.corr
        self.joint_corr[i0 : i0 + f] = other.joint_corr


def translate(img: np.ndarray, dy: int, dx: int, fill=0) -> np.ndarray:
    """Move the content of (..., H, W) by (dy, dx) with constant fill and no wrap-around."""
    H, W = img.shape[-2:]
    out = np.full_like(img, fill)
    if abs(dy) >= H or abs(dx) >= W:
        return out
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[..., yd, xd] = img[..., ys, xs]
    return out


def correct(img: np.ndarray, shift) -> np.ndarray:
    """Undo a measured shift: move the content by (-dy, -dx)."""
    return translate(img, -int(shift[0]), -int(shift[1]))


class AlignedMean:
    """Streaming mean of corrected tiles; only pixels that received data count."""

    def __init__(self, n_tiles: int, shape: tuple[int, int]):
        self.acc = np.zeros((n_tiles, *shape), dtype=np.float64)
        self.cnt = np.zeros((n_tiles, *shape), dtype=np.float64)
        self._ones = np.ones(shape, dtype=np.float32)

    def add(self, tiles: np.ndarray, shifts: np.ndarray) -> None:
        """tiles (frames, tiles, H, W); shifts (frames, tiles, 2)."""
        for i in range(tiles.shape[0]):
            for k in range(tiles.shape[1]):
                self.acc[k] += correct(tiles[i, k], shifts[i, k])
                self.cnt[k] += correct(self._ones, shifts[i, k])

    def result(self) -> np.ndarray:
        return (self.acc / np.maximum(self.cnt, 1)).astype(np.float32)


class Registrar:
    """Registers blocks of tiles against fixed per-tile templates."""

    def __init__(self, templates: np.ndarray, params: RigidParams):
        templates = np.asarray(templates, dtype=np.float32)
        if templates.ndim != 3:
            raise ValueError(f"templates must be (tiles, H, W), got {templates.shape}")
        n, H, W = templates.shape
        R = params.max_shift
        if R < 1 or 2 * R + 1 > min(H, W):
            raise ValueError(f"max_shift {R} px does not fit {H}x{W} tiles")
        if not 0 <= params.refine <= R:
            raise ValueError(f"refine {params.refine} px must be between 0 and max_shift {R}")
        self.params = params
        self.n_tiles = n
        self.shape = (H, W)
        self.window = np.outer(tukey(H, params.taper), tukey(W, params.taper)).astype(np.float32)
        prepared = self.prep(templates)
        self.ft_conj = np.conj(sfft.rfft2(prepared, workers=-1))
        self.t_norm = np.sqrt((prepared**2).sum(axis=(-2, -1)))
        self._lags = np.arange(-R, R + 1)

    def prep(self, tiles: np.ndarray) -> np.ndarray:
        """Smooth, remove the mean, taper. Works on (..., H, W)."""
        tiles = np.asarray(tiles, dtype=np.float32)
        s = self.params.smooth_px
        out = gaussian_filter(tiles, sigma=(0,) * (tiles.ndim - 2) + (s, s)) if s > 0 else tiles.copy()
        out -= out.mean(axis=(-2, -1), keepdims=True)
        out *= self.window
        return out

    def register(self, tiles: np.ndarray) -> RigidResult:
        """tiles: (frames, tiles, H, W)."""
        tiles = np.asarray(tiles, dtype=np.float32)
        if tiles.ndim != 4 or tiles.shape[1:] != (self.n_tiles, *self.shape):
            raise ValueError(f"expected (frames, {self.n_tiles}, {self.shape[0]}, {self.shape[1]}), got {tiles.shape}")
        f, n = tiles.shape[:2]
        R, r = self.params.max_shift, self.params.refine
        m = self.prep(tiles)
        m_norm = np.sqrt((m**2).sum(axis=(-2, -1)))
        # circular cross-correlation; lag index k along each axis means shift k - R
        C = sfft.irfft2(sfft.rfft2(m, workers=-1) * self.ft_conj, s=self.shape, workers=-1)
        C = C.take(self._lags, axis=-2, mode="wrap").take(self._lags, axis=-1, mode="wrap")
        C /= (self.t_norm[None, :] * m_norm + 1e-6)[..., None, None]
        side = 2 * R + 1
        J = C.sum(axis=1)
        jk = J.reshape(f, -1).argmax(-1)
        jy, jx = np.unravel_index(jk, (side, side))
        joint = np.stack([jy, jx], axis=-1) - R
        joint_corr = (J.reshape(f, -1).max(-1) / n).astype(np.float32)
        shifts = np.empty((f, n, 2), dtype=int)
        corr = np.empty((f, n), dtype=np.float32)
        for i in range(f):
            y0, x0 = int(jy[i]), int(jx[i])
            ys, ye = max(0, y0 - r), min(side, y0 + r + 1)
            xs, xe = max(0, x0 - r), min(side, x0 + r + 1)
            sub = C[i, :, ys:ye, xs:xe].reshape(n, -1)
            ky, kx = np.unravel_index(sub.argmax(-1), (ye - ys, xe - xs))
            shifts[i, :, 0] = ys + ky - R
            shifts[i, :, 1] = xs + kx - R
            corr[i] = sub.max(-1)
        return RigidResult(shifts=shifts, joint=joint, corr=corr, joint_corr=joint_corr)


# ------------------------------------------------------------------ volumes


@dataclass(frozen=True)
class Rigid3DParams:
    max_shift: int  # px: xy search radius for the joint shift
    max_shift_z: int  # planes: per-cube z search radius
    refine: int  # px: per-cube xy search radius around the joint shift
    smooth_px: float = 1.5  # Gaussian smoothing in xy before correlation; 0 disables


@dataclass
class Rigid3DResult:
    shifts: np.ndarray  # (volumes, cubes, 3) int: (dz, dy, dx) per cube
    dz_sub: np.ndarray  # (volumes, cubes) float32: sub-plane z peak; NaN where the peak sits on the window edge
    pinned: np.ndarray  # (volumes, cubes) bool: z peak on the window edge, so the shift is a bound, not an estimate
    joint: np.ndarray  # (volumes, 2) int: joint (dy, dx)
    corr: np.ndarray  # (volumes, cubes) float32: normalized correlation at each cube's peak
    joint_corr: np.ndarray  # (volumes,) float32: mean over cubes of the correlation at the joint xy peak

    @classmethod
    def empty(cls, n_volumes: int, n_cubes: int) -> Rigid3DResult:
        return cls(
            shifts=np.zeros((n_volumes, n_cubes, 3), dtype=int),
            dz_sub=np.full((n_volumes, n_cubes), np.nan, dtype=np.float32),
            pinned=np.zeros((n_volumes, n_cubes), dtype=bool),
            joint=np.zeros((n_volumes, 2), dtype=int),
            corr=np.zeros((n_volumes, n_cubes), dtype=np.float32),
            joint_corr=np.zeros(n_volumes, dtype=np.float32),
        )

    def put(self, i0: int, other: Rigid3DResult) -> None:
        f = len(other.joint)
        for name in ("shifts", "dz_sub", "pinned", "joint", "corr", "joint_corr"):
            getattr(self, name)[i0 : i0 + f] = getattr(other, name)


def translate3d(vol: np.ndarray, dz: int, dy: int, dx: int, fill=0) -> np.ndarray:
    """Move the content of (..., Z, H, W) by (dz, dy, dx) with constant fill and no wrap-around."""
    Z = vol.shape[-3]
    out = np.full_like(vol, fill)
    if abs(dz) >= Z:
        return out
    zs, zd = (slice(0, Z - dz), slice(dz, Z)) if dz >= 0 else (slice(-dz, Z), slice(0, Z + dz))
    out[..., zd, :, :] = translate(vol[..., zs, :, :], dy, dx, fill)
    return out


def correct3d(vol: np.ndarray, shift) -> np.ndarray:
    """Undo a measured (dz, dy, dx): move the content by (-dz, -dy, -dx)."""
    return translate3d(vol, -int(shift[0]), -int(shift[1]), -int(shift[2]))


def valid_planes(dz: int, n_planes: int) -> tuple[int, int]:
    """[lo, hi) planes that still hold data after a z shift of dz has been corrected."""
    return max(0, -dz), n_planes - max(0, dz)


class AlignedMean3D:
    """Streaming mean of corrected cubes; only voxels that received data count."""

    def __init__(self, n_cubes: int, shape: tuple[int, int, int]):
        self.acc = np.zeros((n_cubes, *shape), dtype=np.float64)
        self.cnt = np.zeros((n_cubes, *shape), dtype=np.float64)
        self._ones = np.ones(shape, dtype=np.float32)

    def add(self, vols: np.ndarray, shifts: np.ndarray) -> None:
        """vols (volumes, cubes, Z, H, W); shifts (volumes, cubes, 3)."""
        for i in range(vols.shape[0]):
            for k in range(vols.shape[1]):
                self.acc[k] += correct3d(vols[i, k], shifts[i, k])
                self.cnt[k] += correct3d(self._ones, shifts[i, k])

    def result(self) -> np.ndarray:
        return (self.acc / np.maximum(self.cnt, 1)).astype(np.float32)


def _box_bounds(lags: np.ndarray, size: int, moving: bool) -> tuple[np.ndarray, np.ndarray]:
    """[lo, hi) along one axis of the region that overlaps the other volume at each lag.

    Lag k means the moving content sits k samples above the template's: template [0, size-k)
    faces moving [k, size) for k >= 0, and template [-k, size) faces moving [0, size+k) for k < 0.
    """
    lags = np.asarray(lags)
    if moving:
        return np.where(lags >= 0, lags, 0), np.where(lags >= 0, size, size + lags)
    return np.where(lags >= 0, 0, -lags), np.where(lags >= 0, size - lags, size)


def _box_energy(sq: np.ndarray, lags: tuple[np.ndarray, np.ndarray, np.ndarray], moving: bool) -> np.ndarray:
    """Sum of sq (..., Z, H, W) inside the overlap box of every (z, y, x) lag combination -> (..., Zl, Yl, Xl)."""
    S = sq.astype(np.float64)
    for ax in (-3, -2, -1):
        S = np.cumsum(S, axis=ax)
    S = np.pad(S, [(0, 0)] * (sq.ndim - 3) + [(1, 0)] * 3)  # S[..., i, j, k] = sum over z < i, y < j, x < k
    (lz, hz), (ly, hy), (lx, hx) = (_box_bounds(lag, size, moving) for lag, size in zip(lags, sq.shape[-3:]))

    def at(z, y, x):
        return S[..., z[:, None, None], y[None, :, None], x[None, None, :]]

    return (
        at(hz, hy, hx)
        - at(lz, hy, hx)
        - at(hz, ly, hx)
        - at(hz, hy, lx)
        + at(lz, ly, hx)
        + at(lz, hy, lx)
        + at(hz, ly, lx)
        - at(lz, ly, lx)
    )


class Registrar3D:
    """Registers blocks of cubes against fixed per-cube template volumes.

    xy is estimated jointly: for every candidate (dy, dx) each cube contributes its best z lag and
    the sum over cubes is maximised. z is then estimated per cube within ±max_shift_z planes, at an
    xy refined within ±refine px of the joint shift.

    The correlation is linear in all three axes (zero-padded, no wrap-around) and normalised by the
    energy of the two volumes inside the region that overlaps at each lag. Cubes are small (40 px
    in an example recording) and drift by several planes, so the circular, tapered correlation of the 2D
    registrar would bias shifts towards zero here. The volume mean is removed before correlating,
    which makes the zero padding neutral.
    """

    def __init__(self, templates: np.ndarray, params: Rigid3DParams):
        templates = np.asarray(templates, dtype=np.float32)
        if templates.ndim != 4:
            raise ValueError(f"templates must be (cubes, Z, H, W), got {templates.shape}")
        n, Z, H, W = templates.shape
        R, Rz = params.max_shift, params.max_shift_z
        if R < 1 or 2 * R + 1 > min(H, W):
            raise ValueError(f"max_shift {R} px does not fit {H}x{W} cubes")
        if Rz < 1 or Rz >= Z:
            raise ValueError(f"max_shift_z {Rz} planes does not fit {Z} planes")
        if not 0 <= params.refine <= R:
            raise ValueError(f"refine {params.refine} px must be between 0 and max_shift {R}")
        self.params = params
        self.n_cubes = n
        self.shape = (Z, H, W)
        self.padded = (Z + Rz, H + R, W + R)
        self.lags = (np.arange(-Rz, Rz + 1), np.arange(-R, R + 1), np.arange(-R, R + 1))
        prepared = self.prep(templates)
        self.ft_conj = np.conj(sfft.rfftn(prepared, s=self.padded, axes=(-3, -2, -1), workers=-1))
        self.t_energy = _box_energy(prepared**2, self.lags, moving=False)  # (cubes, Zl, Yl, Xl)

    def prep(self, vols: np.ndarray) -> np.ndarray:
        """Smooth in xy and remove the mean. Works on (..., Z, H, W)."""
        vols = np.asarray(vols, dtype=np.float32)
        s = self.params.smooth_px
        out = gaussian_filter(vols, sigma=(0,) * (vols.ndim - 2) + (s, s)) if s > 0 else vols.copy()
        out -= out.mean(axis=(-3, -2, -1), keepdims=True)
        return out

    def register(self, vols: np.ndarray) -> Rigid3DResult:
        """vols: (volumes, cubes, Z, H, W)."""
        vols = np.asarray(vols, dtype=np.float32)
        if vols.ndim != 5 or vols.shape[1:] != (self.n_cubes, *self.shape):
            raise ValueError(f"expected (volumes, {self.n_cubes}, {self.shape}), got {vols.shape}")
        B, n = vols.shape[:2]
        R, Rz, r = self.params.max_shift, self.params.max_shift_z, self.params.refine
        lz, ly, lx = self.lags
        m = self.prep(vols)
        m_energy = _box_energy(m**2, self.lags, moving=True)  # (B, cubes, Zl, Yl, Xl)
        spec = sfft.rfftn(m, s=self.padded, axes=(-3, -2, -1), workers=-1)
        spec *= self.ft_conj
        C = sfft.irfftn(spec, s=self.padded, axes=(-3, -2, -1), workers=-1)
        del spec
        C = C.take(lz, axis=-3, mode="wrap").take(ly, axis=-2, mode="wrap").take(lx, axis=-1, mode="wrap")
        C /= np.sqrt(self.t_energy[None] * m_energy) + 1e-6
        side = 2 * R + 1
        J = C.max(axis=2).sum(axis=1)  # (B, side, side): every cube at its own best z
        jk = J.reshape(B, -1).argmax(-1)
        jy, jx = np.unravel_index(jk, (side, side))
        res = Rigid3DResult.empty(B, n)
        res.joint[:] = np.stack([jy, jx], axis=-1) - R
        res.joint_corr[:] = J.reshape(B, -1).max(-1) / n
        for i in range(B):
            y0, x0 = int(jy[i]), int(jx[i])
            ys, ye = max(0, y0 - r), min(side, y0 + r + 1)
            xs, xe = max(0, x0 - r), min(side, x0 + r + 1)
            sub = C[i, :, :, ys:ye, xs:xe]  # (cubes, z lags, dy window, dx window)
            flat = sub.reshape(n, -1)
            kz, ky, kx = np.unravel_index(flat.argmax(-1), sub.shape[1:])
            res.shifts[i, :, 0] = kz - Rz
            res.shifts[i, :, 1] = ys + ky - R
            res.shifts[i, :, 2] = xs + kx - R
            res.corr[i] = flat.max(-1)
            for k in range(n):
                if 0 < kz[k] < 2 * Rz:
                    a, b, c = (
                        sub[k, kz[k] - 1, ky[k], kx[k]],
                        sub[k, kz[k], ky[k], kx[k]],
                        sub[k, kz[k] + 1, ky[k], kx[k]],
                    )
                    den = a - 2 * b + c
                    off = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0
                    res.dz_sub[i, k] = kz[k] - Rz + off
                else:
                    res.pinned[i, k] = True
        return res
