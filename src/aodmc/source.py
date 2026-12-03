"""Where frames come from: a MESc unit or a TIFF stack, behind one interface.

`open_source` yields the unit description (a UnitInfo) and a frame array indexed along its first
axis like an h5py dataset: `frames[i]` is one stored frame (H, W) and `frames[a:b]` a block
(n, H, W). The pipeline, the QC figures and the CLI read frames only through this seam.

A TIFF stack carries no scan geometry, so the caller states it in a TiffGeometry: the pixel size,
the interval between stored frames, the number of equal tiles side by side along x and, for
volumes, the planes per volume and their spacing. The stack must be a grayscale series whose
last two axes are y and x; every other axis is flattened into the frame axis, so an ImageJ
hyperstack (t, z, y, x) reads as t x z planes, plane-major, like a MESc multi-cube unit. Values
are used as stored (conversion scale 1, offset 0) and must be whole numbers: an integer type, or
a float type holding whole counts, as MESc exports are. A TIFF carries no stimulation record, so
every frame is treated as unstimulated; it also has no acquisition date, no stage coordinates and
no unit comment, and those fields stay empty.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import h5py
import numpy as np
import tifffile

from .mesc import (
    CHESSBOARD,
    MULTICUBE,
    Channel,
    MescError,
    Tile,
    UnitInfo,
    channel_dataset,
    open_mesc,
    read_unit,
    unit_group,
)

TIFF_SUFFIXES = (".tif", ".tiff")


def is_tiff(path: str | Path) -> bool:
    return Path(path).suffix.lower() in TIFF_SUFFIXES


@dataclass(frozen=True)
class TiffGeometry:
    """What a TIFF stack cannot say about itself."""

    pixel_um: float  # pixel size along x and y
    frame_s: float  # interval between stored frames; between planes, for volumes
    tiles: int = 1  # equal tiles side by side along x
    slices: int | None = None  # planes per volume; None reads the stack as a 2D movie
    z_step_um: float | None = None  # plane spacing of a volume

    def validate(self) -> None:
        if not self.pixel_um > 0:
            raise MescError(f"--pixel-um must be positive, got {self.pixel_um}")
        if not self.frame_s > 0:
            raise MescError(f"--frame-s must be positive, got {self.frame_s}")
        if self.tiles < 1:
            raise MescError(f"--tiles must be at least 1, got {self.tiles}")
        if (self.slices is None) != (self.z_step_um is None):
            raise MescError("--slices and --z-step-um go together: planes per volume and their spacing")
        if self.slices is not None and self.slices < 2:
            raise MescError(f"--slices must be at least 2 for a volume, got {self.slices}")
        if self.z_step_um is not None and not self.z_step_um > 0:
            raise MescError(f"--z-step-um must be positive, got {self.z_step_um}")


class TiffFrames:
    """A TIFF stack as (frames, H, W), indexed along the first axis like an h5py dataset."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._tif = tifffile.TiffFile(self.path)
        try:
            s = self._tif.series[0]
            if s.ndim < 3 or not s.axes.endswith("YX") or "S" in s.axes:
                raise MescError(
                    f"{self.path.name}: expected a grayscale stack of frames, found axes {s.axes} of shape {s.shape}"
                )
            if s.dtype.kind not in "uif":
                raise MescError(
                    f"{self.path.name}: {s.dtype} pixels; aodmc reads whole-number counts, integer or float typed"
                )
            n = int(np.prod(s.shape[:-2]))
            if len(s.pages) != n:
                raise MescError(
                    f"{self.path.name}: {len(s.pages)} pages hold {n} frames; one frame per page is required"
                )
        except Exception:
            self._tif.close()
            raise
        self.shape = (n, int(s.shape[-2]), int(s.shape[-1]))
        self.dtype = s.dtype
        self.axes = s.axes
        self._floats = s.dtype.kind == "f"  # MESc exports whole counts as float32; fractional values are refused
        self.planes_in_file: int | None = int(s.shape[s.axes.index("Z")]) if "Z" in s.axes else None

    def __len__(self) -> int:
        return self.shape[0]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _whole(self, a: np.ndarray) -> np.ndarray:
        if self._floats and not np.array_equal(a, np.trunc(a)):
            raise MescError(f"{self.path.name} holds fractional pixel values; aodmc registers and writes whole counts")
        return a

    def __getitem__(self, key: int | slice) -> np.ndarray:
        n = self.shape[0]
        if isinstance(key, (int, np.integer)):
            i = int(key) + n if key < 0 else int(key)
            if not 0 <= i < n:
                raise IndexError(f"frame {key} out of range for {n} frames")
            return self._whole(self._tif.asarray(key=i, series=0))
        if isinstance(key, slice):
            start, stop, step = key.indices(n)
            if step != 1:
                raise IndexError("only contiguous frame ranges can be read")
            if stop <= start:
                return np.empty((0, *self.shape[1:]), dtype=self.dtype)
            out = self._tif.asarray(key=range(start, stop), series=0)
            return self._whole(out.reshape(stop - start, *self.shape[1:]))  # a single page comes back as (H, W)
        raise IndexError(f"frames are indexed by an int or a slice, not {key!r}")

    def close(self) -> None:
        self._tif.close()


Frames = h5py.Dataset | TiffFrames


def tiff_summary(path: str | Path) -> dict:
    """What the file says about itself, for `aodmc info`: no validation."""
    with tifffile.TiffFile(path) as tif:
        s = tif.series[0]
        return {
            "shape": list(s.shape),
            "axes": s.axes,
            "dtype": str(s.dtype),
            "pages": len(s.pages),
            "imagej": bool(tif.is_imagej),
            "ome": bool(tif.is_ome),
        }


def open_tiff(path: str | Path, g: TiffGeometry) -> tuple[UnitInfo, TiffFrames]:
    g.validate()
    path = Path(path)
    frames = TiffFrames(path)
    try:
        n, h, w = frames.shape
        if frames.planes_in_file is not None and frames.planes_in_file != (g.slices or 1):
            raise MescError(
                f"{path.name} is a hyperstack with {frames.planes_in_file} planes per volume; "
                f"pass --slices {frames.planes_in_file} and --z-step-um"
            )
        if w % g.tiles:
            raise MescError(f"{path.name}: {w} px wide does not split into {g.tiles} equal tiles")
        if g.slices is not None and n % g.slices:
            raise MescError(f"{path.name}: {n} frames do not divide into volumes of {g.slices} planes")
    except Exception:
        frames.close()
        raise
    tw = w // g.tiles
    tiles = [Tile(roi=k + 1, rows=(0, h), cols=(k * tw, (k + 1) * tw)) for k in range(g.tiles)]
    volumes = g.slices is not None
    n_vol = n // g.slices if volumes else None
    vol_dt = g.slices * g.frame_s if volumes else None
    u = UnitInfo(
        session=0,
        unit=0,
        path=path.name,
        method=MULTICUBE if volumes else CHESSBOARD,
        role="",
        comment="",
        date_utc="",
        n_frames=n,
        height=h,
        width=w,
        channels=[Channel(index=0, name="tiff", offset=0.0, scale=1.0)],
        curves=[],
        frame_interval_s=g.frame_s,
        t0_s=0.0,
        duration_s=n_vol * vol_dt if volumes else n * g.frame_s,
        pixel_size_um=(g.pixel_um, g.pixel_um),
        z_range_um=None,
        z_step_um=g.z_step_um,
        slices=g.slices,
        n_volumes=n_vol,
        volume_interval_s=vol_dt,
        tiles=tiles,
        stim_runs=None,
    )
    return u, frames


@contextmanager
def open_source(
    file: str | Path,
    *,
    session: int = 0,
    unit: int = 0,
    channel: int = 0,
    stim_curve: str = "OptoLED",
    tiff: TiffGeometry | None = None,
) -> Iterator[tuple[UnitInfo, Frames]]:
    """The unit and its frames: a TIFF stack with its geometry, or one channel of a MESc unit."""
    file = Path(file)
    if is_tiff(file):
        if tiff is None:
            raise MescError(
                f"{file.name} is a TIFF stack; give its geometry with --pixel-um and --frame-s, "
                "plus --tiles for tiles side by side and --slices with --z-step-um for volumes"
            )
        u, frames = open_tiff(file, tiff)
        try:
            yield u, frames
        finally:
            frames.close()
        return
    if tiff is not None:
        raise MescError(f"{file.name} is read as a MESc file; the TIFF geometry options do not apply")
    with open_mesc(file) as f:
        u = read_unit(f, session, unit, stim_curve)
        yield u, channel_dataset(unit_group(f, session, unit), channel)


def open_recorded_source(file: str | Path, rec: dict):
    """Reopen the input of an earlier run from its run.json record, with `file` as the raw file."""
    inp = rec["input"]
    if inp.get("tiff"):
        return open_source(file, tiff=TiffGeometry(**inp["tiff"]))
    session, unit = (int(s.split("_")[1]) for s in inp["unit"].strip("/").split("/"))
    return open_source(file, session=session, unit=unit, channel=int(rec["params"]["channel"]))
