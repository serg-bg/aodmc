"""The `correct` pipeline: rigid shifts per tile, corrected tiles as OME-Zarr or TIFF, tables and a run record.

Multi-cube (volumetric) units take the same passes in correct3d.py.

Passes over the input, a MESc unit or a TIFF stack (memory stays flat regardless of recording length):
  0. initial per-tile templates: mean of the first unstimulated frames
  1. register every frame against them
  2. rebuild templates from the aligned, best-correlated unstimulated frames
  3. register every frame against the rebuilt templates (final shifts)
  4. apply the shifts and write the tiles

Besides the full-rate tiles, each tile gets a mean image over all valid frames,
so the structure is visible in a viewer, and, with `avg_s`, a time-averaged
movie (valid frames averaged in bins of `avg_s` seconds; bins without valid
frames are zero and listed in bins.csv). Output names and formats: output.py.

Stimulated frames keep their pixels but receive the shift of the nearest
unstimulated frame (`shift_source = held`) and are marked invalid. Frames whose
joint shift jumps by more than `fast_motion_um` from the previous estimated
frame are flagged `fast_motion`, a proxy for within-frame shear, and marked
invalid too. Shifted-in edges are zero-filled; the valid region of any frame
follows from shifts.csv.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .mesc import Channel, MescError, Tile, UnitInfo
from .output import note_bigtiff, open_movie, output_plan, write_still
from .rigid import AlignedMean, Registrar, RigidParams, RigidResult, correct
from .source import Frames, TiffGeometry, open_source


@dataclass
class CorrectParams:
    file: Path
    out: Path
    unit: int
    session: int = 0
    channel: int = 0
    max_shift_um: float | None = (
        None  # search radius for the joint shift; None: 15 um for tiles, a quarter of the cube edge
    )
    refine_um: float = 1.0
    template_frames: int = 500
    smooth_px: float = 1.5
    fast_motion_um: float = 2.0
    max_shift_z_um: float | None = None  # multi-cube units: per-cube z search radius; None: half the cube depth
    z_smooth_s: float = 5.0  # multi-cube units: median window over each cube's z shift
    stim_curve: str = "OptoLED"
    stim_margin_frames: int = 0
    no_stim_mask: bool = False
    shard_frames: int = 100
    block: int | None = None  # frames per block; None means 256 frames, or volumes by memory for multi-cube units
    overwrite: bool = False
    avg_s: float | None = None  # bin length of the averaged movies in seconds; None writes none
    no_qc: bool = False
    z_project: str | None = None  # multi-cube units: "mean" or "max" projections along z
    format: str = "zarr"  # container of the image outputs
    tiff: TiffGeometry | None = None  # geometry of a TIFF stack; None for a MESc unit


TABLE_NAMES = ("shifts.csv", "frames.csv", "tile_means.csv", "bins.csv", "templates.npz", "run.json", "qc.png")
PACKAGES = ("aodmc", "numpy", "scipy", "h5py", "tifffile", "zarr", "ome-zarr")


class BinAverager:
    """Mean of valid frames in consecutive, non-overlapping bins of `nbin` frames, per tile."""

    def __init__(self, n_frames: int, nbin: int, n_tiles: int, shape: tuple[int, int]):
        if nbin < 1:
            raise ValueError("nbin must be >= 1")
        self.nbin = nbin
        self.n_bins = -(-n_frames // nbin)
        self.sum = np.zeros((n_tiles, self.n_bins, *shape), dtype=np.float32)
        self.count = np.zeros(self.n_bins, dtype=int)

    def add(self, i0: int, tile: int, block: np.ndarray, valid: np.ndarray) -> None:
        """block (frames, H, W) starting at frame i0; valid (frames,) bool. Counts are kept once, on tile 0."""
        bins = (i0 + np.arange(len(block))) // self.nbin
        for b in np.unique(bins[valid]):
            sel = valid & (bins == b)
            self.sum[tile, b] += block[sel].astype(np.float32).sum(axis=0)
            if tile == 0:
                self.count[b] += int(sel.sum())

    def result(self, tile: int) -> np.ndarray:
        """uint16 (bins, H, W); bins without valid frames are zero."""
        mean = self.sum[tile] / np.maximum(self.count, 1)[:, None, None]
        return np.clip(np.rint(mean), 0, 65535).astype(np.uint16)


def _prepare_out_dir(out: Path, names: list[str], overwrite: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    existing = [p for p in (out / n for n in names) if p.exists()]
    if existing and not overwrite:
        raise MescError(
            f"{out} already holds {len(existing)} output(s), e.g. {existing[0].name}; pass --overwrite to replace them"
        )
    for p in existing:
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def _stim_mask(u: UnitInfo, p: CorrectParams, log=print) -> tuple[np.ndarray, str]:
    """Per-frame stimulation mask and a one-line record of where it came from.

    A recording without a usable stimulation curve is corrected with every frame
    treated as unstimulated. That is announced in the log and kept in run.json.
    """
    none = np.zeros(u.n_frames, dtype=bool)
    if p.no_stim_mask:
        return none, "--no-stim-mask: every frame treated as unstimulated"
    if u.stim_runs is None:
        if p.tiff is not None:
            note = "WARNING: a TIFF stack carries no stimulation record; every frame is treated as unstimulated."
            log(note)
            return none, note
        note = (
            f"WARNING: {u.path} has no curve named {p.stim_curve!r}; every frame is treated as unstimulated. "
            f"If the recording was stimulated, pass --stim-curve NAME; curves in this unit: {', '.join(u.curves) or 'none'}."
        )
        log(note)
        return none, note
    if not u.stim_runs:
        note = f"WARNING: curve {p.stim_curve!r} is flat (no pulses); every frame is treated as unstimulated."
        log(note)
        return none, note
    mask = u.stim_mask()
    if p.stim_margin_frames > 0:
        k = np.ones(2 * p.stim_margin_frames + 1)
        mask = np.convolve(mask.astype(float), k, mode="same") > 0
    return mask, f"curve {p.stim_curve!r}: {len(u.stim_runs)} runs, {int(mask.sum())} frames masked"


def _blocks(ds: Frames, block: int):
    for i0 in range(0, ds.shape[0], block):
        yield i0, ds[i0 : i0 + block]


def _to_tiles(raw: np.ndarray, tiles: list[Tile], offset: float) -> np.ndarray:
    """(frames, tiles, H, W) float32 in display units."""
    return np.stack([t.crop(raw) for t in tiles], axis=1).astype(np.float32) + np.float32(offset)


def _to_uint16(raw_tile: np.ndarray, offset: int) -> np.ndarray:
    return np.clip(raw_tile.astype(np.int32) + offset, 0, 65535).astype(np.uint16)


def _hold_rows(a: np.ndarray, estimated: np.ndarray) -> np.ndarray:
    """Rows without an estimate take the nearest preceding estimated row, else the first estimated row."""
    idx = np.where(estimated)[0]
    pos = np.searchsorted(idx, np.arange(len(estimated)), side="right") - 1
    src = np.where(pos < 0, idx[0], idx[np.clip(pos, 0, len(idx) - 1)])
    out = a.copy()
    out[~estimated] = a[src[~estimated]]
    return out


def _held_shifts(res: RigidResult, estimated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shifts for frames without an estimate: nearest preceding estimated frame, else nearest following."""
    return _hold_rows(res.shifts, estimated), _hold_rows(res.joint, estimated)


def _select_channel(u: UnitInfo, p: CorrectParams) -> Channel:
    chan = next((c for c in u.channels if c.index == p.channel), None)
    if chan is None:
        raise MescError(f"{u.path} has no channel {p.channel}; channels: {[c.index for c in u.channels]}")
    if chan.scale != 1.0 or chan.offset != int(chan.offset):
        raise MescError(
            f"uint16 output needs scale 1 and an integer offset; channel {chan.name} has scale {chan.scale}, offset {chan.offset}"
        )
    return chan


def _versions() -> dict:
    return {name: importlib.metadata.version(name) for name in PACKAGES}


def run_correct(p: CorrectParams, log=print) -> dict:
    t_start = time.time()
    timings: dict[str, float] = {}

    def mark(stage: str, t0: float) -> None:
        timings[stage] = round(time.time() - t0, 1)
        log(f"  {stage}: {timings[stage]} s")

    with open_source(
        p.file, session=p.session, unit=p.unit, channel=p.channel, stim_curve=p.stim_curve, tiff=p.tiff
    ) as (u, ds):
        if u.is_multicube:
            from .correct3d import correct_volumes

            return correct_volumes(p, ds, u, log)
        if not u.is_chessboard:
            raise MescError(
                f"{u.path} is a {u.method} unit; correct handles multiROIChessBoard and multiROIMultiCube units only"
            )
        if p.z_project:
            raise MescError("--z-project applies to multi-cube units; a chessboard tile has no z axis")
        chan = _select_channel(u, p)
        offset = int(chan.offset)
        block = p.block or 256
        tiles = u.tiles
        n, (H, W), T = len(tiles), tiles[0].shape, u.n_frames
        px, py = u.pixel_size_um
        if abs(px - py) > 1e-6 * px:
            raise MescError(f"anisotropic pixels ({px} x {py} um) are not supported")
        dt = u.frame_interval_s
        stim, stim_note = _stim_mask(u, p, log)
        estimated = ~stim
        if estimated.sum() < 10:
            raise MescError(f"only {int(estimated.sum())} unstimulated frames; nothing to register against")
        max_shift_um = 15.0 if p.max_shift_um is None else p.max_shift_um
        rp = RigidParams(
            max_shift=max(1, round(max_shift_um / px)), refine=round(p.refine_um / px), smooth_px=p.smooth_px
        )
        fast_px = p.fast_motion_um / px
        log(
            f"{u.path}: {T} frames, {n} tiles of {H}x{W} px at {px:.4g} um/px, {int(stim.sum())} stimulated frames; "
            f"max shift {rp.max_shift} px, refine {rp.refine} px, fast-motion threshold {fast_px:.1f} px/frame"
        )
        nbin = max(1, round(p.avg_s / dt)) if p.avg_s else None
        names = output_plan(
            [t.roi for t in tiles],
            p.format,
            nbin is not None,
            None,
            n=T,
            n_bins=-(-T // nbin) if nbin else None,
            shape=(H, W),
        )
        _prepare_out_dir(p.out, list(names.values()) + list(TABLE_NAMES), p.overwrite)
        note_bigtiff(names, log)

        # pass 0: initial templates
        t0 = time.time()
        acc = np.zeros((n, H, W), dtype=np.float64)
        count = 0
        for i0, raw in _blocks(ds, block):
            sel = estimated[i0 : i0 + len(raw)]
            take = min(int(sel.sum()), p.template_frames - count)
            if take > 0:
                acc += _to_tiles(raw[sel][:take], tiles, offset).sum(axis=0)
                count += take
            if count >= p.template_frames:
                break
        template0 = (acc / count).astype(np.float32)
        mark("pass0_initial_template", t0)

        # pass 1: register against the initial templates
        t0 = time.time()
        reg = Registrar(template0, rp)
        res1 = RigidResult.empty(T, n)
        for i0, raw in _blocks(ds, block):
            res1.put(i0, reg.register(_to_tiles(raw, tiles, offset)))
        mark("pass1_register", t0)

        # pass 2: rebuild templates from the aligned best unstimulated frames
        t0 = time.time()
        score = res1.corr.mean(axis=1)
        cand = np.where(estimated & (score >= np.median(score[estimated])))[0]
        if len(cand) > p.template_frames:
            cand = cand[np.linspace(0, len(cand) - 1, p.template_frames).round().astype(int)]
        am = AlignedMean(n, (H, W))
        for i in cand:
            am.add(_to_tiles(ds[i][None], tiles, offset), res1.shifts[i][None])
        template1 = am.result()
        mark("pass2_rebuild_template", t0)

        # pass 3: final registration
        t0 = time.time()
        reg = Registrar(template1, rp)
        res = RigidResult.empty(T, n)
        for i0, raw in _blocks(ds, block):
            res.put(i0, reg.register(_to_tiles(raw, tiles, offset)))
        mark("pass3_register", t0)

        # flags and held shifts
        shifts, joint = _held_shifts(res, estimated)
        speed_um = np.full(T, np.nan)
        est_idx = np.where(estimated)[0]
        speed_um[est_idx[1:]] = np.hypot(*np.diff(joint[est_idx], axis=0).T) * px
        fast = np.zeros(T, dtype=bool)
        fast[est_idx[1:]] = speed_um[est_idx[1:]] > p.fast_motion_um
        valid = estimated & ~fast
        times = u.frame_times_s()

        # pass 4: apply and write
        t0 = time.time()
        run_attrs = {
            "source_file": str(p.file.resolve()),
            "unit_path": u.path,
            "channel": chan.name,
            "offset_removed": offset,
            "shift_convention": "frame content position relative to template; content moved by -shift",
        }
        images = [
            open_movie(
                p.format,
                p.out / names[(t.roi, "")],
                T,
                (H, W),
                dt,
                (px, py),
                p.shard_frames,
                name=f"roi_{t.roi:02d}",
                attrs={
                    **run_attrs,
                    "roi": t.roi,
                    "frame_cols": list(t.cols),
                    "frame_rows": list(t.rows),
                    "center_um": t.center_um,
                },
            )
            for t in tiles
        ]
        averager = BinAverager(T, nbin, n, (H, W)) if nbin else None
        mean_sum = np.zeros((n, H, W), dtype=np.float64)
        tile_means = np.zeros((T, n), dtype=np.float32)
        for i0, raw in _blocks(ds, block):
            vb = valid[i0 : i0 + len(raw)]
            for k, t in enumerate(tiles):
                data = _to_uint16(t.crop(raw), offset)
                tile_means[i0 : i0 + len(raw), k] = data.mean(axis=(1, 2))
                fixed = np.stack([correct(data[j], shifts[i0 + j, k]) for j in range(len(raw))])
                images[k].write(i0, fixed)
                if averager:
                    averager.add(i0, k, fixed, vb)
                mean_sum[k] += fixed[vb].sum(axis=0, dtype=np.float64)
        for img in images:
            img.finish()
        mark("pass4_apply_write", t0)

        t0 = time.time()
        n_valid = int(valid.sum())
        for k, t in enumerate(tiles):
            if averager:
                avg_attrs = {
                    **run_attrs,
                    "roi": t.roi,
                    "avg_frames": nbin,
                    "avg_s": nbin * dt,
                    "valid_frames_only": True,
                }
                avg = open_movie(
                    p.format,
                    p.out / names[(t.roi, "avg")],
                    averager.n_bins,
                    (H, W),
                    dt * nbin,
                    (px, py),
                    p.shard_frames,
                    f"roi_{t.roi:02d}_avg",
                    avg_attrs,
                )
                avg.write(0, averager.result(k))
                avg.finish()
            mean_img = np.clip(np.rint(mean_sum[k] / max(n_valid, 1)), 0, 65535).astype(np.uint16)
            write_still(
                p.format,
                p.out / names[(t.roi, "mean")],
                mean_img,
                (px, py),
                f"roi_{t.roi:02d}_mean",
                {**run_attrs, "roi": t.roi, "n_valid_frames": n_valid},
            )
        mark("pass5_averages", t0)

    # tables
    with open(p.out / "shifts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["frame", "t_s", "joint_dy", "joint_dx", "joint_corr"]
            + [f"roi{t.roi:02d}_{c}" for t in tiles for c in ("dy", "dx", "corr")]
        )
        for i in range(T):
            w.writerow(
                [i, f"{times[i]:.6f}", joint[i, 0], joint[i, 1], f"{res.joint_corr[i]:.4f}"]
                + [v for k in range(n) for v in (shifts[i, k, 0], shifts[i, k, 1], f"{res.corr[i, k]:.4f}")]
            )
    with open(p.out / "frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t_s", "stim", "fast_motion", "valid", "shift_source", "speed_um"])
        for i in range(T):
            w.writerow(
                [
                    i,
                    f"{times[i]:.6f}",
                    int(stim[i]),
                    int(fast[i]),
                    int(valid[i]),
                    "estimated" if estimated[i] else "held",
                    "" if np.isnan(speed_um[i]) else f"{speed_um[i]:.3f}",
                ]
            )
    with open(p.out / "tile_means.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t_s"] + [f"roi{t.roi:02d}_mean" for t in tiles])
        for i in range(T):
            w.writerow([i, f"{times[i]:.6f}"] + [f"{tile_means[i, k]:.3f}" for k in range(n)])
    if averager:
        with open(p.out / "bins.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["bin", "first_frame", "last_frame", "t_start_s", "t_end_s", "n_valid"])
            for b in range(averager.n_bins):
                f0, f1 = b * nbin, min((b + 1) * nbin, T) - 1
                w.writerow([b, f0, f1, f"{times[f0]:.6f}", f"{times[f1] + dt:.6f}", averager.count[b]])
    np.savez(p.out / "templates.npz", initial=template0, final=template1, roi=np.array([t.roi for t in tiles]))

    mag = np.hypot(joint[valid, 0], joint[valid, 1]) * px
    summary = {
        "n_frames": T,
        "n_tiles": n,
        "n_stim": int(stim.sum()),
        "n_fast_motion": int(fast.sum()),
        "n_valid": int(valid.sum()),
        "joint_shift_um_median": round(float(np.median(mag)), 3),
        "joint_shift_um_p95": round(float(np.percentile(mag, 95)), 3),
        "joint_shift_um_max": round(float(mag.max()), 3),
        "tile_corr_median": [round(float(np.median(res.corr[valid, k])), 3) for k in range(n)],
        "tile_corr_first_last_minute": [
            [
                round(float(np.median(res.corr[valid & (times < 60), k])), 3),
                round(float(np.median(res.corr[valid & (times > times[-1] - 60), k])), 3),
            ]
            for k in range(n)
        ],
        "elapsed_s": round(time.time() - t_start, 1),
    }
    record = {
        "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(p).items()},
        "pixel_params": {
            "max_shift_um": max_shift_um,
            "max_shift_px": rp.max_shift,
            "refine_px": rp.refine,
            "fast_motion_px": round(fast_px, 2),
            "smooth_px": p.smooth_px,
        },
        "input": {
            "file": str(p.file.resolve()),
            "size_bytes": p.file.stat().st_size,
            "mtime": p.file.stat().st_mtime,
            "unit": u.path,
            "tiff": asdict(p.tiff) if p.tiff else None,
            "method": u.method,
            "date_utc": u.date_utc,
            "channel_name": chan.name,
            "pixel_size_um": [px, py],
            "frame_interval_s": dt,
        },
        "stimulation": stim_note,
        "tiles": [{"roi": t.roi, "rows": t.rows, "cols": t.cols, "center_um": t.center_um} for t in tiles],
        "outputs": sorted(names.values()) + [t for t in TABLE_NAMES if t != "bins.csv" or averager],
        "averaging": {
            "avg_frames": nbin,
            "avg_s": nbin * dt,
            "n_bins": averager.n_bins,
            "empty_bins": int((averager.count == 0).sum()),
        }
        if averager
        else None,
        "versions": _versions(),
        "timings_s": timings,
        "summary": summary,
    }
    (p.out / "run.json").write_text(json.dumps(record, indent=1))
    if not p.no_qc:
        from .qc import make_qc

        t0 = time.time()
        make_qc(p.out, raw=p.file)
        mark("qc", t0)
    return summary
