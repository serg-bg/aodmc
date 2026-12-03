"""Image outputs of `correct`: one name scheme, one writer interface, and z-projections.

Every tile or cube `NN` gets `roi_NN` (the corrected movie) and `roi_NN_mean` (the mean over valid
frames). `--avg-s` adds `roi_NN_avg`, valid frames averaged in bins. For volumes, `--z-project`
adds a z-projection of each of those: `roi_NN_zmean`, `roi_NN_avg_zmean`, `roi_NN_mean_zmean`
(or `zmax`). Movies are written block by block, in order, through objects with `write(i0, block)`
and `finish()`; stills through `write_still`; the QC figures read movies back through `read_movie`.

Two containers: OME-Zarr (`zarr`, the default; see zarrio.py) and TIFF (`tiff`). A TIFF movie is
one multipage file in ImageJ's hyperstack layout, so Fiji opens it as a single stack with z and t
sliders and the pixel size, plane spacing and frame interval set. Classic TIFF offsets are 32-bit,
so a movie larger than IMAGEJ_MAX_BYTES is written as an OME-TIFF (BigTIFF) instead, which Fiji
opens through Bio-Formats; its name ends in `.ome.tif` and the run log says so. TIFF values are
the same uint16 counts as the zarr output; the per-tile attributes that zarr keeps in the group
live in run.json only.

The mean projection of the full movie covers only the planes that still hold data in each volume
(`z_lo`..`z_hi` in shifts.csv), so a volume whose content drifted partly out of the cube is not
dimmed. The averaged and mean volumes already mix zero-filled planes into their means, so their
projections take all planes.
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import tifffile

from .mesc import MescError
from .zarrio import TileImage, VolumeImage, read_tile_image, write_plane_image, write_volume_image

FORMATS = ("zarr", "tiff")
Z_PROJECTIONS = ("mean", "max")
IMAGEJ_MAX_BYTES = 2**32 - 2**24  # ImageJ's own format uses classic 32-bit TIFF offsets; keep a margin for headers


def output_name(roi: int, kind: str, fmt: str, nbytes: int = 0) -> str:
    """`roi_NN`, `roi_NN_avg`, `roi_NN_mean`, `roi_NN_zmean`, `roi_NN_avg_zmax`, ... with the format's suffix.

    `nbytes` is the size of the uint16 data; a TIFF above IMAGEJ_MAX_BYTES becomes an OME-TIFF.
    """
    if fmt not in FORMATS:
        raise MescError(f"unknown output format {fmt!r}; choose from {', '.join(FORMATS)}")
    stem = f"roi_{roi:02d}" + (f"_{kind}" if kind else "")
    if fmt == "zarr":
        return f"{stem}.ome.zarr"
    return f"{stem}.ome.tif" if nbytes > IMAGEJ_MAX_BYTES else f"{stem}.tif"


def output_plan(
    rois: list[int], fmt: str, avg: bool, z_project: str | None, *, n: int, n_bins: int | None, shape: tuple[int, ...]
) -> dict[tuple[int, str], str]:
    """File name of every image output, keyed by (roi, kind).

    `n` frames or volumes, `n_bins` averaging bins (None without --avg-s) and the (H, W) or (Z, H, W)
    `shape` of one tile give each output's size, which decides a TIFF's container.
    """
    if z_project is not None and z_project not in Z_PROJECTIONS:
        raise MescError(f"unknown z projection {z_project!r}; choose from {', '.join(Z_PROJECTIONS)}")
    if avg and not n_bins:
        raise ValueError("avg outputs need n_bins")
    per_frame, per_plane = 2 * int(np.prod(shape)), 2 * int(np.prod(shape[-2:]))
    frames = {"": n, "mean": 1, **({"avg": n_bins} if avg else {})}
    sizes = {kind: count * per_frame for kind, count in frames.items()}
    if z_project:
        for kind, count in frames.items():
            sizes[f"{kind}_z{z_project}" if kind else f"z{z_project}"] = count * per_plane
    return {(roi, kind): output_name(roi, kind, fmt, nbytes) for roi in rois for kind, nbytes in sizes.items()}


def note_bigtiff(names: dict[tuple[int, str], str], log) -> None:
    """Announce outputs that exceed ImageJ's own TIFF format and go out as OME-TIFF instead."""
    big = sorted(v for v in names.values() if v.endswith(".ome.tif"))
    if big:
        log(
            f"NOTE: {len(big)} output(s) are larger than ImageJ's 4 GB TIFF limit and are written as OME-TIFF "
            f"(BigTIFF), e.g. {big[0]}; open those in Fiji through File > Import > Bio-Formats"
        )


def find_movie(out: Path, roi: int) -> Path:
    """The corrected movie of one tile in an output directory, whatever its format."""
    hits = [p for p in Path(out).glob(f"roi_{roi:02d}.*") if p.name.startswith(f"roi_{roi:02d}.")]
    if len(hits) != 1:
        raise MescError(f"{out}: expected one roi_{roi:02d} movie, found {[p.name for p in hits]}")
    return hits[0]


def open_movie(
    fmt: str,
    path: Path,
    n: int,
    shape: tuple[int, ...],
    interval_s: float,
    voxel_um: tuple[float, ...],
    shard: int,
    name: str,
    attrs: dict,
):
    """A (t, y, x) or (t, z, y, x) uint16 movie to fill with `write(i0, block)`, then `finish()`."""
    if fmt == "zarr":
        if len(shape) == 2:
            return TileImage(path, n, shape, interval_s, voxel_um, shard, name=name, attrs=attrs)
        return VolumeImage(path, n, shape, interval_s, voxel_um, shard, name=name, attrs=attrs)
    if fmt == "tiff":
        return TiffMovie(path, n, shape, interval_s, voxel_um)
    raise MescError(f"unknown output format {fmt!r}")


def write_still(fmt: str, path: Path, image: np.ndarray, voxel_um: tuple[float, ...], name: str, attrs: dict) -> None:
    """A single (y, x) or (z, y, x) uint16 image."""
    if fmt == "zarr":
        if image.ndim == 2:
            write_plane_image(path, image, voxel_um, name=name, attrs=attrs)
        else:
            write_volume_image(path, image, voxel_um, name=name, attrs=attrs)
        return
    if fmt == "tiff":
        if path.exists():
            raise FileExistsError(path)
        if image.dtype != np.uint16 or image.ndim not in (2, 3):
            raise TypeError(f"expected a uint16 (y, x) or (z, y, x) image, got {image.dtype} {image.shape}")
        metadata = {"unit": "um"}
        if image.ndim == 3:
            metadata.update(axes="ZYX", spacing=voxel_um[2])
        tifffile.imwrite(
            path,
            image,
            imagej=True,
            photometric="minisblack",
            resolution=(1 / voxel_um[0], 1 / voxel_um[1]),
            metadata=metadata,
        )
        return
    raise MescError(f"unknown output format {fmt!r}")


class TiffMovie:
    """A (t, y, x) or (t, z, y, x) uint16 TIFF, filled in order with `write(i0, block)`, then `finish()`.

    tifffile writes a hyperstack in one call from an iterator of pages, so a worker thread runs
    that call and pulls pages from a queue that `write` feeds. The producer validates every block
    first; every wait is bounded and re-checks for a worker failure, so a failed write surfaces in
    `write` or `finish` instead of hanging.
    """

    def __init__(self, path: Path, n: int, shape: tuple[int, ...], interval_s: float, voxel_um: tuple[float, ...]):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        if len(shape) not in (2, 3):
            raise ValueError(f"expected a (H, W) or (Z, H, W) frame shape, got {shape}")
        self.path, self.n, self.shape = path, n, tuple(int(s) for s in shape)
        volumes = len(shape) == 3
        self.ome = 2 * n * int(np.prod(shape)) > IMAGEJ_MAX_BYTES
        px, py = voxel_um[0], voxel_um[1]
        if self.ome:
            metadata = {
                "axes": "TZYX" if volumes else "TYX",
                "PhysicalSizeX": px,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": py,
                "PhysicalSizeYUnit": "µm",
                "TimeIncrement": interval_s,
                "TimeIncrementUnit": "s",
            }
            if volumes:
                metadata.update(PhysicalSizeZ=voxel_um[2], PhysicalSizeZUnit="µm")
        else:
            metadata = {"axes": "TZYX" if volumes else "TYX", "unit": "um", "finterval": interval_s}
            if volumes:
                metadata["spacing"] = voxel_um[2]
        self._write_kw = {
            "shape": (n, *self.shape),
            "dtype": np.uint16,
            "photometric": "minisblack",  # stated, so a 3 or 4 pixel wide frame is not taken for RGB samples
            "resolution": (1 / px, 1 / py),
            "metadata": metadata,
        }
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._error: Exception | None = None
        self._written = 0
        self._thread = threading.Thread(target=self._run, name=f"tiff-writer:{path.name}", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            with tifffile.TiffWriter(self.path, bigtiff=self.ome, imagej=not self.ome, ome=self.ome) as w:
                w.write(self._pages(), **self._write_kw)
        except Exception as e:  # noqa: BLE001 - any failure in the worker must reach the producer
            self._error = e

    def _pages(self):
        while True:
            pages = self._queue.get()
            if pages is None:
                return
            yield from pages

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"writing {self.path.name} failed: {self._error}") from self._error

    def _put(self, item) -> None:
        while True:
            self._check()
            try:
                self._queue.put(item, timeout=1.0)
                return
            except queue.Full:
                continue

    def write(self, i0: int, block: np.ndarray) -> None:
        block = np.asarray(block)
        if block.dtype != np.uint16:
            raise TypeError(f"expected uint16 frames, got {block.dtype}")
        if block.shape[1:] != self.shape:
            raise ValueError(f"{self.path.name}: expected frames of shape {self.shape}, got {block.shape[1:]}")
        if i0 != self._written:
            raise ValueError(f"{self.path.name}: frames must arrive in order; expected frame {self._written}, got {i0}")
        if self._written + len(block) > self.n:
            raise ValueError(f"{self.path.name}: {self._written + len(block)} frames for a movie of {self.n}")
        self._written += len(block)
        self._put(np.ascontiguousarray(block.reshape(-1, *self.shape[-2:])))

    def finish(self) -> None:
        self._put(None)
        while self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._written != self.n:  # the worker then fails on the short page count; the cause is this
            raise ValueError(f"{self.path.name}: {self._written} of {self.n} frames were written")
        self._check()


class ZarrMovieReader:
    """Frames of a zarr movie by index array, as the QC figures read them."""

    def __init__(self, path: Path):
        self._data = read_tile_image(path)[0]
        self.shape = tuple(int(s) for s in self._data.shape)

    def __getitem__(self, idx) -> np.ndarray:
        return np.asarray(self._data[idx])

    def close(self) -> None:
        pass


class TiffMovieReader:
    """Frames of a TIFF movie by index array; one frame is one page, or Z pages for a volume."""

    def __init__(self, path: Path):
        self._tif = tifffile.TiffFile(path)
        s = self._tif.series[0]
        if s.axes not in ("TYX", "TZYX", "QYX"):
            self._tif.close()
            raise MescError(f"{path}: expected a (t, y, x) or (t, z, y, x) movie, found axes {s.axes}")
        self.shape = tuple(int(d) for d in s.shape)
        self._per_frame = int(np.prod(self.shape[1:-2]))

    def __getitem__(self, idx) -> np.ndarray:
        idx = np.atleast_1d(np.asarray(idx, dtype=int))
        keys = [int(i) * self._per_frame + j for i in idx for j in range(self._per_frame)]
        return self._tif.asarray(key=keys, series=0).reshape(len(idx), *self.shape[1:])

    def close(self) -> None:
        self._tif.close()


def read_movie(path: Path):
    """A reader with `.shape`, `reader[idx]` for an index array, and `.close()`, for either format."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        return TiffMovieReader(path)
    return ZarrMovieReader(path)


def project(block: np.ndarray, mode: str, z_range: np.ndarray | None = None) -> np.ndarray:
    """(n, Z, H, W) uint16 volumes to (n, H, W) uint16 along z.

    `mean` averages planes `z_range[i, 0]:z_range[i, 1]` of volume i when `z_range` is given, else
    all planes; `max` takes the maximum over all planes.
    """
    if block.ndim != 4:
        raise ValueError(f"expected (n, Z, H, W) volumes, got shape {block.shape}")
    if mode == "max":
        return block.max(axis=1)
    if mode != "mean":
        raise ValueError(f"unknown projection {mode!r}")
    if z_range is None:
        mean = block.mean(axis=1, dtype=np.float64)
    else:
        z = np.arange(block.shape[1])
        keep = (z[None, :] >= z_range[:, :1]) & (z[None, :] < z_range[:, 1:])  # (n, Z)
        count = np.maximum(keep.sum(axis=1), 1)
        mean = (block * keep[:, :, None, None]).sum(axis=1, dtype=np.float64) / count[:, None, None]
    return np.clip(np.rint(mean), 0, 65535).astype(np.uint16)


class ZProjected:
    """Writes the z-projection of every (n, Z, H, W) block it receives to a (t, y, x) movie."""

    def __init__(self, movie, mode: str, z_range: np.ndarray | None = None):
        self.movie, self.mode, self.z_range = movie, mode, z_range

    def write(self, i0: int, block: np.ndarray) -> None:
        ranges = None if self.z_range is None else self.z_range[i0 : i0 + len(block)]
        self.movie.write(i0, project(block, self.mode, ranges))

    def finish(self) -> None:
        self.movie.finish()


class Fanout:
    """Forwards every block to several movies, e.g. a volume movie and its z-projection."""

    def __init__(self, *movies):
        self.movies = movies

    def write(self, i0: int, block: np.ndarray) -> None:
        for m in self.movies:
            m.write(i0, block)

    def finish(self) -> None:
        for m in self.movies:
            m.finish()
