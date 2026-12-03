"""Reader for Femtonics MESc (HDF5) measurement files.

Exposes only what the pipeline needs: the unit list, per-channel detector
offsets, chessboard tile boundaries, the stimulation curve as per-frame runs,
and frame timing. Anything the pipeline needs but cannot find raises
MescError instead of guessing.

Conventions verified on MESc 4.6.1 files (October 2026):
- strings are null-terminated uint8 arrays
- displayed value = raw * ConversionLinearScale + ConversionLinearOffset, per channel
- BreakViewJSON describes tiles 1-based and inclusive: [x0, y0] .. [x1, y1]
- MultiROIProtocolJSON.protocol.scanners.mainPatternIndex is 1-based
- RLE curves: value k holds for samples [idx[k-1], idx[k]); sample period
  CurveDataXRawDelta equals the frame interval divided by the frame width
- multiROIMultiCube units store ZDim = volumes x Slices planes, plane-major: every
  cube at plane k precedes any cube at plane k+1 (seen from the warm-up ramp of the
  first volume of an example recording); TStepInMs is the volume interval; the main scan
  pattern carries xySize, zSize and voxelSizeZ instead of edgeSize
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

CHESSBOARD = "multiROIChessBoard"
MULTICUBE = "multiROIMultiCube"


class MescError(RuntimeError):
    """The file lacks something the pipeline needs."""


# ----------------------------------------------------------------- attributes


def attr_str(attrs: h5py.AttributeManager, key: str) -> str:
    if key not in attrs:
        raise MescError(f"missing attribute {key!r}")
    v = attrs[key]
    if isinstance(v, bytes):
        return v.decode("utf-8")
    if isinstance(v, str):
        return v
    v = np.asarray(v)
    if v.dtype.kind in "iu":
        return v.astype(np.uint8).tobytes().rstrip(b"\x00").decode("utf-8")
    raise MescError(f"attribute {key!r} is not a string (dtype {v.dtype})")


def attr_json(attrs: h5py.AttributeManager, key: str) -> dict:
    text = attr_str(attrs, key)
    if not text:
        raise MescError(f"attribute {key!r} is empty")
    return json.loads(text)


def attr_num(attrs: h5py.AttributeManager, key: str) -> float:
    if key not in attrs:
        raise MescError(f"missing attribute {key!r}")
    v = np.asarray(attrs[key]).reshape(-1)
    if v.size != 1:
        raise MescError(f"attribute {key!r} is not a scalar (size {v.size})")
    return float(v[0])


def attr_num_or_none(attrs: h5py.AttributeManager, key: str) -> float | None:
    return attr_num(attrs, key) if key in attrs else None


def _iso_utc(posix: float) -> str:
    return dt.datetime.fromtimestamp(posix, tz=dt.timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------- data model


@dataclass(frozen=True)
class Channel:
    index: int
    name: str
    offset: float  # displayed value = raw * scale + offset
    scale: float

    def convert(self, raw: np.ndarray) -> np.ndarray:
        """Detector counts as MESc displays them, as float32."""
        return raw.astype(np.float32) * np.float32(self.scale) + np.float32(self.offset)


@dataclass(frozen=True)
class Tile:
    roi: int  # ROI number as MESc labels it (1-based)
    rows: tuple[int, int]  # frame rows [y0, y1)
    cols: tuple[int, int]  # frame columns [x0, x1)
    corners_um: tuple[tuple[float, float, float], ...] | None = None  # 4 x (x, y, z), stage µm

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows[1] - self.rows[0], self.cols[1] - self.cols[0])

    @property
    def center_um(self) -> tuple[float, float, float] | None:
        if self.corners_um is None:
            return None
        c = np.mean(self.corners_um, axis=0)
        return (float(c[0]), float(c[1]), float(c[2]))

    def crop(self, frames: np.ndarray) -> np.ndarray:
        """Cut this tile out of frames shaped (..., H, W)."""
        return frames[..., self.rows[0] : self.rows[1], self.cols[0] : self.cols[1]]


@dataclass(frozen=True)
class StimRun:
    """One run of non-zero stimulation value. Frames are inclusive and include partial overlap."""

    value: float
    start_s: float
    end_s: float
    first_frame: int
    last_frame: int


@dataclass
class UnitInfo:
    session: int
    unit: int
    path: str
    method: str
    role: str
    comment: str
    date_utc: str
    n_frames: int  # stored frames: frames of a time series, planes of a z-stack, volumes x slices of a multi-cube unit
    height: int
    width: int
    channels: list[Channel]
    curves: list[str]  # names of the unit's Curve_* groups
    frame_interval_s: float | None  # between stored frames; the plane interval of a multi-cube unit
    t0_s: float | None
    duration_s: float | None
    pixel_size_um: tuple[float, float] | None  # (x, y)
    z_range_um: tuple[float, float] | None  # z-stacks: stage range; multi-cube: cube extent about its center
    z_step_um: float | None  # plane spacing of a z-stack or of a multi-cube volume
    slices: int | None  # planes per volume, multi-cube units only
    n_volumes: int | None  # multi-cube units only
    volume_interval_s: float | None  # multi-cube units only
    tiles: list[Tile] | None  # chessboard tiles or multi-cube cubes
    stim_runs: list[StimRun] | None  # None when the unit has no stimulation curve; [] when the curve is flat

    @property
    def is_chessboard(self) -> bool:
        return self.method == CHESSBOARD

    @property
    def is_multicube(self) -> bool:
        return self.method == MULTICUBE

    def frame_times_s(self) -> np.ndarray:
        """Start time of every stored frame; for a multi-cube unit, of every plane in scan order."""
        if self.frame_interval_s is None:
            raise MescError(f"unit {self.path} has no frame interval (not a time series)")
        return (self.t0_s or 0.0) + np.arange(self.n_frames) * self.frame_interval_s

    def volume_times_s(self) -> np.ndarray:
        if self.volume_interval_s is None or self.n_volumes is None:
            raise MescError(f"unit {self.path} is not a multi-cube unit")
        return (self.t0_s or 0.0) + np.arange(self.n_volumes) * self.volume_interval_s

    def stim_mask(self) -> np.ndarray:
        """True for every frame that overlaps a stimulation run."""
        if self.stim_runs is None:
            raise MescError(f"unit {self.path} has no stimulation curve")
        mask = np.zeros(self.n_frames, dtype=bool)
        for run in self.stim_runs:
            mask[run.first_frame : run.last_frame + 1] = True
        return mask


# --------------------------------------------------------------------- file


def open_mesc(path: str | Path) -> h5py.File:
    path = Path(path)
    if not path.is_file():
        raise MescError(f"not a file: {path}")
    try:
        f = h5py.File(path, "r")
    except OSError as e:
        raise MescError(f"cannot open {path} as HDF5: {e}") from e
    if "Vendor" not in f.attrs or "Femtonics" not in attr_str(f.attrs, "Vendor"):
        f.close()
        raise MescError(f"{path} is not a Femtonics MESc file (no Femtonics vendor attribute)")
    return f


def unit_paths(f: h5py.File) -> list[tuple[int, int, str]]:
    """(session, unit, hdf5 path) for every measurement unit, sorted."""
    out = []
    for sname in f:
        if not sname.startswith("MSession_"):
            continue
        session = int(sname.split("_")[1])
        for uname in f[sname]:
            if uname.startswith("MUnit_"):
                out.append((session, int(uname.split("_")[1]), f"/{sname}/{uname}"))
    return sorted(out)


def unit_group(f: h5py.File, session: int, unit: int) -> h5py.Group:
    path = f"/MSession_{session}/MUnit_{unit}"
    if path not in f:
        raise MescError(f"no unit {path} in {f.filename} (use `aodmc info` to list units)")
    return f[path]


def file_header(f: h5py.File) -> dict:
    paths = unit_paths(f)
    first = f[paths[0][2]].attrs if paths else None

    def opt(key: str) -> str:
        return attr_str(first, key) if first is not None and key in first else ""

    return {
        "vendor": attr_str(f.attrs, "Vendor"),
        "created_utc": _iso_utc(attr_num(f.attrs, "CreationTime")),
        "n_sessions": int(attr_num(f.attrs, "VecMSessionsSize")),
        "creator": opt("FileCreator"),
        "setup": opt("ExperimenterSetupID"),
        "profile": opt("ExperimenterProfilename"),
        "host": opt("ExperimenterHostname"),
    }


# -------------------------------------------------------------------- units


def channels(attrs: h5py.AttributeManager) -> list[Channel]:
    n = int(attr_num(attrs, "VecChannelsSize"))
    return [
        Channel(
            index=i,
            name=attr_str(attrs, f"Channel_{i}_Name"),
            offset=attr_num(attrs, f"Channel_{i}_Conversion_ConversionLinearOffset"),
            scale=attr_num(attrs, f"Channel_{i}_Conversion_ConversionLinearScale"),
        )
        for i in range(n)
    ]


def channel_dataset(g: h5py.Group, channel: int) -> h5py.Dataset:
    name = f"Channel_{channel}"
    if name not in g:
        raise MescError(f"{g.name} has no dataset {name}")
    return g[name]


def tiles(attrs: h5py.AttributeManager, height: int, width: int) -> list[Tile]:
    """Tile (chessboard) or cube (multi-cube) boxes from BreakViewJSON, with stage-space corners when available."""
    breakview = attr_json(attrs, "BreakViewJSON")
    maps = breakview.get("measurementROIMaps")
    if not maps:
        raise MescError("BreakViewJSON lists no measurementROIMaps")
    contours = None
    if "CoordinateMapJSON" in attrs and attr_str(attrs, "CoordinateMapJSON"):
        cmap = attr_json(attrs, "CoordinateMapJSON")
        try:
            contours = cmap["maps"][int(cmap["mainPatternMapIdx"]) - 1]["contours"]
        except (KeyError, IndexError, TypeError) as e:
            raise MescError(f"CoordinateMapJSON has no usable contours: {e}") from e
    out = []
    for m in maps:
        try:
            roi = int(m["roiIndex"])
            x0, y0 = m["lowerLeftFramePix"]
            x1, y1 = m["upperRightFramePix"]
        except (KeyError, ValueError, TypeError) as e:
            raise MescError(f"malformed ROI entry in BreakViewJSON: {m}") from e
        rows, cols = (int(y0) - 1, int(y1)), (int(x0) - 1, int(x1))
        if not (0 <= rows[0] < rows[1] <= height and 0 <= cols[0] < cols[1] <= width):
            raise MescError(f"ROI {roi} box rows {rows} cols {cols} falls outside the {height}x{width} frame")
        corners = None
        if contours is not None:
            if len(contours) < roi:
                raise MescError(f"CoordinateMapJSON has {len(contours)} contours but ROI {roi} is referenced")
            c = np.asarray(contours[roi - 1], dtype=float)
            if c.shape != (3, 4):
                raise MescError(f"ROI {roi} contour has shape {c.shape}, expected (3, 4)")
            corners = tuple(tuple(float(v) for v in p) for p in c.T)
        out.append(Tile(roi=roi, rows=rows, cols=cols, corners_um=corners))
    out.sort(key=lambda t: t.roi)
    if len({t.roi for t in out}) != len(out):
        raise MescError("duplicate ROI indices in BreakViewJSON")
    return out


def main_pattern(attrs: h5py.AttributeManager) -> tuple[int, dict]:
    """(1-based index, definition) of the main scan pattern in MultiROIProtocolJSON."""
    proto = attr_json(attrs, "MultiROIProtocolJSON")
    try:
        idx = int(proto["protocol"]["scanners"]["mainPatternIndex"])
        return idx, proto["scanPatterns"]["patterns"][idx - 1]
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise MescError(f"cannot read the main scan pattern from MultiROIProtocolJSON: {e}") from e


def _check_edge(idx: int, shape: tuple[int, int], px: float, py: float, edge: float, what: str) -> None:
    h, w = shape
    if abs(w * px - edge) > 0.01 * edge or abs(h * py - edge) > 0.01 * edge:
        raise MescError(
            f"scan pattern {idx}: {what} {w}x{h} px at ({px}, {py}) µm/px does not match its {edge} µm edge; "
            "the 1-based mainPatternIndex assumption may not hold for this file"
        )


def chessboard_pixel_size(attrs: h5py.AttributeManager, tile_shape: tuple[int, int]) -> tuple[float, float]:
    """(x, y) µm per pixel of the main scan pattern, cross-checked against the tile size."""
    idx, pat = main_pattern(attrs)
    try:
        px, py, edge = float(pat["pixelSizeX"]), float(pat["pixelSizeY"]), float(pat["edgeSize"])
    except (KeyError, TypeError, ValueError) as e:
        raise MescError(f"scan pattern {idx} lacks a pixel size or edgeSize: {e}") from e
    _check_edge(idx, tile_shape, px, py, edge, "tile")
    return px, py


def multicube_geometry(
    attrs: h5py.AttributeManager, cube_shape: tuple[int, int], slices: int
) -> tuple[float, float, float]:
    """(x, y, z) µm per voxel of the main scan pattern, cross-checked against the cube size."""
    idx, pat = main_pattern(attrs)
    try:
        px, py = float(pat["pixelSizeX"]), float(pat["pixelSizeY"])
        xy, depth, dz = float(pat["xySize"]), float(pat["zSize"]), float(pat["voxelSizeZ"])
    except (KeyError, TypeError, ValueError) as e:
        raise MescError(f"scan pattern {idx} lacks a pixel size, xySize, zSize or voxelSizeZ: {e}") from e
    _check_edge(idx, cube_shape, px, py, xy, "cube")
    if abs(slices * dz - depth) > 0.01 * depth:
        raise MescError(f"scan pattern {idx}: {slices} slices of {dz} µm do not match the {depth} µm cube depth")
    return px, py, dz


def viewport_pixel_size(attrs: h5py.AttributeManager, height: int, width: int) -> tuple[float, float]:
    viewports = attr_json(attrs, "ReferenceViewportJSON").get("viewports") or []
    if len(viewports) != 1:
        raise MescError(f"expected one reference viewport, found {len(viewports)}")
    return float(viewports[0]["width"]) / width, float(viewports[0]["height"]) / height


# ------------------------------------------------------------------- curves


def curve_groups(g: h5py.Group) -> list[tuple[str, h5py.Group]]:
    """(name, group) of every named Curve_* group of a unit."""
    return [
        (attr_str(obj.attrs, "Name"), obj)
        for key, obj in g.items()
        if key.startswith("Curve_") and isinstance(obj, h5py.Group) and "Name" in obj.attrs
    ]


def find_curve(g: h5py.Group, name: str) -> h5py.Group | None:
    return next((obj for n, obj in curve_groups(g) if n == name), None)


def stim_runs(g: h5py.Group, frame_interval_s: float, name: str) -> list[StimRun]:
    """Non-zero runs of a run-length-encoded curve, mapped to frame indices."""
    c = find_curve(g, name)
    if c is None:
        raise MescError(f"{g.name}: no curve named {name!r}")
    kind = attr_str(c.attrs, "CurveDataYTypeDebugString")
    if kind != "YLocationRLE":
        raise MescError(f"curve {name!r} is {kind}, expected YLocationRLE")
    delta_ms = attr_num(c.attrs, "CurveDataXRawDelta")
    x0_ms = attr_num(c.attrs, "CurveDataXRawX0")
    spf = frame_interval_s * 1000.0 / delta_ms
    if abs(spf - round(spf)) > 1e-3:
        raise MescError(f"curve {name!r}: {spf:.4f} samples per frame is not an integer")
    spf = int(round(spf))
    idx = np.asarray(c["CurveDataYIdxNextSample"][()], dtype=np.int64)
    val = np.asarray(c["CurveDataYRawData"][()], dtype=float)
    if idx.shape != val.shape:
        raise MescError(f"curve {name!r}: {idx.shape} sample indices for {val.shape} values")
    starts = np.concatenate([[0], idx[:-1]])
    runs = []
    for s, e, v in zip(starts, idx, val):
        if v == 0 or e <= s:
            continue
        runs.append(
            StimRun(
                value=float(v),
                start_s=(x0_ms + s * delta_ms) / 1000.0,
                end_s=(x0_ms + e * delta_ms) / 1000.0,
                first_frame=int(s // spf),
                last_frame=int(-(-e // spf)) - 1,
            )
        )
    return runs


# ------------------------------------------------------------------- read


def read_unit(f: h5py.File, session: int, unit: int, stim_curve: str = "OptoLED") -> UnitInfo:
    g = unit_group(f, session, unit)
    a = g.attrs
    method = attr_str(a, "MethodTypeDebugString")
    n, h, w = (int(attr_num(a, k)) for k in ("ZDim", "YDim", "XDim"))
    chans = channels(a)
    for ch in chans:
        ds = channel_dataset(g, ch.index)
        if ds.shape != (n, h, w):
            raise MescError(f"{ds.name} has shape {ds.shape}, attributes say ({n}, {h}, {w})")

    def ms(key: str) -> float | None:
        v = attr_num_or_none(a, key)
        return None if v is None else v / 1000.0

    dt_s = ms("TStepInMs")
    tl = px = zr = runs = dz = slices = n_vol = vol_dt = None
    if method in (CHESSBOARD, MULTICUBE):
        tl = tiles(a, h, w)
        shapes = {t.shape for t in tl}
        if len(shapes) != 1:
            raise MescError(f"tiles differ in size: {sorted(shapes)}")
    if method == CHESSBOARD:
        px = chessboard_pixel_size(a, tl[0].shape)
    elif method == MULTICUBE:
        slices = int(attr_num(a, "Slices"))
        if slices < 1 or n % slices:
            raise MescError(f"{g.name}: {n} stored planes do not divide into volumes of {slices} slices")
        if dt_s is None:
            raise MescError(f"{g.name} has no TStepInMs")
        n_vol = n // slices
        x_um, y_um, dz = multicube_geometry(a, tl[0].shape, slices)
        px = (x_um, y_um)
        zr = (attr_num(a, "MinZ"), attr_num(a, "MaxZ"))
        vol_dt, dt_s = dt_s, dt_s / slices  # TStepInMs is per volume; planes are evenly spaced within it
    elif "ReferenceViewportJSON" in a:
        px = viewport_pixel_size(a, h, w)
    if method == "zStack":
        zr = (attr_num(a, "MinZ"), attr_num(a, "MaxZ"))
        dz = (zr[1] - zr[0]) / (n - 1) if n > 1 else None
    if dt_s is not None and find_curve(g, stim_curve) is not None:
        runs = stim_runs(g, dt_s, stim_curve)
    return UnitInfo(
        session=session,
        unit=unit,
        path=g.name,
        method=method,
        role=attr_str(a, "ImageRoleDebugString"),
        comment=attr_str(a, "Comment"),
        date_utc=_iso_utc(attr_num(a, "MeasurementDatePosix")),
        n_frames=n,
        height=h,
        width=w,
        channels=chans,
        curves=[name for name, _ in curve_groups(g)],
        frame_interval_s=dt_s,
        t0_s=ms("T0InMs"),
        duration_s=ms("MeasurementLengthInMs"),
        pixel_size_um=px,
        z_range_um=zr,
        z_step_um=dz,
        slices=slices,
        n_volumes=n_vol,
        volume_interval_s=vol_dt,
        tiles=tl,
        stim_runs=runs,
    )


def read_all_units(f: h5py.File, stim_curve: str = "OptoLED") -> list[UnitInfo]:
    return [read_unit(f, s, u, stim_curve) for s, u, _ in unit_paths(f)]
