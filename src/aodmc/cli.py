"""Command-line interface.

aodmc info FILE [--unit N] [--json]            list units, show one in detail, or describe a TIFF stack
aodmc correct FILE [--unit N] --out DIR [...]  motion-correct one chessboard or multi-cube unit, or a TIFF stack
aodmc qc DIR [--raw FILE]                      regenerate the QC figure of a correct output
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .correct import CorrectParams, run_correct
from .mesc import MescError, UnitInfo, file_header, open_mesc, read_all_units, read_unit
from .source import TiffGeometry, is_tiff, tiff_summary


def _fmt(x: float | None, nd: int = 2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _table(header: list[str], rows: list[list[object]]) -> str:
    cells = [[str(c) for c in r] for r in rows]
    widths = [max([len(h)] + [r[i] and len(r[i]) or 0 for r in cells]) for i, h in enumerate(header)]

    def line(r: list[str]) -> str:
        return "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip()

    return "\n".join([line(header)] + [line(r) for r in cells])


def print_header(path: Path, h: dict) -> None:
    print(path)
    print(
        f"  {h['vendor']}; {h['creator']}; setup {h['setup']}; profile {h['profile']}; "
        f"host {h['host']}; created {h['created_utc']}; sessions {h['n_sessions']}"
    )


def print_unit_table(units: list[UnitInfo]) -> None:
    header = ["S/U", "method", "role", "frames", "HxW", "channels", "dt ms", "dur s", "tiles", "um/px", "dz um"]
    header += ["stim", "comment"]
    rows = []
    for u in units:
        dt = u.volume_interval_s if u.is_multicube else u.frame_interval_s
        rows.append(
            [
                f"{u.session}/{u.unit}",
                u.method,
                u.role,
                f"{u.n_volumes}x{u.slices}" if u.is_multicube else u.n_frames,
                f"{u.height}x{u.width}",
                ",".join(c.name for c in u.channels),
                _fmt(None if dt is None else dt * 1000),
                _fmt(u.duration_s, 1),
                len(u.tiles) if u.tiles else "-",
                _fmt(u.pixel_size_um[0], 3) if u.pixel_size_um else "-",
                _fmt(u.z_step_um, 3),
                f"{len(u.stim_runs)} runs" if u.stim_runs is not None else "-",
                u.comment,
            ]
        )
    print(_table(header, rows))


def print_unit_detail(u: UnitInfo) -> None:
    print(f"unit {u.session}/{u.unit} ({u.path}): {u.method}, role {u.role}, measured {u.date_utc}")
    chans = ", ".join(f"{c.name} (value = raw*{c.scale:g} + {c.offset:g})" for c in u.channels)
    timing = f"t0 {_fmt(u.t0_s, 3)} s, duration {_fmt(u.duration_s, 3)} s"
    if u.is_multicube:
        print(
            f"  volumes {u.n_volumes} x {u.slices} planes, stored as {u.n_frames} planes of {u.height}x{u.width} px "
            f"({len(u.tiles)} cubes side by side), channels: {chans}"
        )
        print(
            f"  volume interval {u.volume_interval_s * 1000:.4f} ms ({1 / u.volume_interval_s:.3f} Hz), "
            f"plane interval {u.frame_interval_s * 1000:.4f} ms, {timing}"
        )
    else:
        print(f"  frames {u.n_frames}, {u.height}x{u.width} px, channels: {chans}")
        if u.frame_interval_s is not None:
            print(f"  frame interval {u.frame_interval_s * 1000:.4f} ms ({1 / u.frame_interval_s:.3f} Hz), {timing}")
    if u.pixel_size_um is not None:
        print(f"  pixel size {u.pixel_size_um[0]:.4f} x {u.pixel_size_um[1]:.4f} um")
    if u.z_range_um is not None:
        lo, hi = u.z_range_um
        step = "" if u.z_step_um is None else f" ({u.z_step_um:.3f} um per plane)"
        print(f"  {'cube z extent' if u.is_multicube else 'z range'} {lo:g} to {hi:g} um{step}")
    if u.comment:
        print(f"  comment: {u.comment}")
    if u.tiles:
        rows = []
        for t in u.tiles:
            c = t.center_um
            cen = [f"{v:.2f}" for v in c] if c else ["-"] * 3
            rows.append(
                [t.roi, f"{t.rows[0]}:{t.rows[1]}", f"{t.cols[0]}:{t.cols[1]}", f"{t.shape[0]}x{t.shape[1]}", *cen]
            )
        print(f"  {'cubes' if u.is_multicube else 'tiles'} ({len(u.tiles)}):")
        print(
            "    "
            + _table(["roi", "rows", "cols", "HxW", "center x um", "center y um", "center z um"], rows).replace(
                "\n", "\n    "
            )
        )
    if u.stim_runs is not None:
        runs = u.stim_runs
        print(f"  stimulation runs: {len(runs)}", end="")
        if runs:
            on = [r.end_s - r.start_s for r in runs]
            print(
                f"; values {sorted({r.value for r in runs})}; first on {runs[0].start_s:.3f} s, "
                f"last off {runs[-1].end_s:.3f} s; on-duration {min(on):.3f} to {max(on):.3f} s; "
                f"{int(u.stim_mask().sum())} frames overlap stimulation"
            )
            rows = [
                [i + 1, f"{r.start_s:.3f}", f"{r.end_s:.3f}", r.first_frame, r.last_frame, r.value]
                for i, r in enumerate(runs)
            ]
            print(
                "    "
                + _table(["run", "start s", "end s", "first frame", "last frame", "value"], rows).replace(
                    "\n", "\n    "
                )
            )
        else:
            print()
    else:
        print(f"  stimulation: no curve with the requested name; curves in this unit: {', '.join(u.curves) or 'none'}")


def print_tiff_info(path: Path, as_json: bool) -> int:
    s = tiff_summary(path)
    if as_json:
        json.dump({"file": str(path), "tiff": s}, sys.stdout, indent=1)
        print()
        return 0
    shape = "x".join(str(d) for d in s["shape"])
    print(f"{path}: TIFF stack, shape {shape} (axes {s['axes']}), {s['dtype']}, {s['pages']} pages")
    print("  a TIFF carries no scan geometry; give it to `aodmc correct` with --pixel-um and --frame-s,")
    print("  plus --tiles for tiles side by side along x, and --slices with --z-step-um for volumes")
    return 0


TIFF_OPTIONS = ("pixel_um", "frame_s", "tiles", "slices", "z_step_um")


def _tiff_geometry(args: argparse.Namespace) -> TiffGeometry | None:
    """The TIFF geometry from the command line, or None for a MESc file. Mismatched options raise."""
    given = [f"--{k.replace('_', '-')}" for k in TIFF_OPTIONS if getattr(args, k) is not None]
    if not is_tiff(args.file):
        if given:
            raise MescError(f"{', '.join(given)} apply to TIFF stacks; {args.file.name} is read as a MESc file")
        if args.unit is None:
            raise MescError("--unit N is required for a MESc file; list the units with `aodmc info FILE`")
        return None
    if args.unit is not None:
        raise MescError("--unit applies to MESc files; a TIFF stack is one recording")
    missing = [name for name, v in (("--pixel-um", args.pixel_um), ("--frame-s", args.frame_s)) if v is None]
    if missing:
        raise MescError(
            f"a TIFF stack needs {' and '.join(missing)}: the pixel size in um and the seconds between stored frames"
        )
    return TiffGeometry(
        pixel_um=args.pixel_um,
        frame_s=args.frame_s,
        tiles=1 if args.tiles is None else args.tiles,
        slices=args.slices,
        z_step_um=args.z_step_um,
    )


def cmd_info(args: argparse.Namespace) -> int:
    if is_tiff(args.file):
        return print_tiff_info(args.file, args.json)
    with open_mesc(args.file) as f:
        header = file_header(f)
        if args.unit is None:
            units = read_all_units(f, args.stim_curve)
        else:
            units = [read_unit(f, args.session, args.unit, args.stim_curve)]
    if args.json:
        json.dump({"file": str(args.file), **header, "units": [asdict(u) for u in units]}, sys.stdout, indent=1)
        print()
        return 0
    print_header(args.file, header)
    if args.unit is None:
        print_unit_table(units)
    else:
        print_unit_detail(units[0])
    return 0


def cmd_correct(args: argparse.Namespace) -> int:
    tiff = _tiff_geometry(args)
    params = CorrectParams(
        file=args.file,
        out=args.out,
        unit=args.unit if args.unit is not None else 0,
        session=args.session,
        channel=args.channel,
        max_shift_um=args.max_shift_um,
        refine_um=args.refine_um,
        template_frames=args.template_frames,
        smooth_px=args.smooth_px,
        fast_motion_um=args.fast_motion_um,
        max_shift_z_um=args.max_shift_z_um,
        z_smooth_s=args.z_smooth_s,
        stim_curve=args.stim_curve,
        stim_margin_frames=args.stim_margin_frames,
        no_stim_mask=args.no_stim_mask,
        shard_frames=args.shard_frames,
        block=args.block,
        overwrite=args.overwrite,
        avg_s=args.avg_s,
        z_project=args.z_project,
        format=args.format,
        no_qc=args.no_qc,
        tiff=tiff,
    )
    summary = run_correct(params, log=print)
    print(f"done in {summary['elapsed_s']} s -> {args.out}")
    if "n_volumes" in summary:
        print(
            f"  volumes {summary['n_volumes']} x {summary['n_planes']} planes: valid {summary['n_valid']}, "
            f"stimulated {summary['n_stim']}, warm-up {summary['n_warmup']}, fast motion {summary['n_fast_motion']}, "
            f"with a cube pinned at the z window edge {summary['n_pinned']}"
        )
    else:
        print(
            f"  frames {summary['n_frames']}: valid {summary['n_valid']}, stimulated {summary['n_stim']}, fast motion {summary['n_fast_motion']}"
        )
    print(
        f"  joint shift (valid frames): median {summary['joint_shift_um_median']} um, "
        f"p95 {summary['joint_shift_um_p95']} um, max {summary['joint_shift_um_max']} um"
    )
    if "n_volumes" in summary:
        print(
            "  cube correlation to template, median: "
            + ", ".join(f"roi{k + 1}={c}" for k, c in enumerate(summary["cube_corr_median"]))
        )
        print(
            "  cube z shift, first -> last minute (planes): "
            + ", ".join(f"roi{k + 1}={a}->{b}" for k, (a, b) in enumerate(summary["cube_dz_planes_first_last_minute"]))
        )
    else:
        print(
            "  tile correlation to template, median: "
            + ", ".join(f"roi{k + 1}={c}" for k, c in enumerate(summary["tile_corr_median"]))
        )
    return 0


def cmd_qc(args: argparse.Namespace) -> int:
    from .qc import make_qc

    path = make_qc(args.dir, raw=args.raw, n_sample=args.frames)
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aodmc",
        description="Motion correction for Femtonics AOD multi-ROI (chessboard and multi-cube) recordings, "
        "read from MESc files or TIFF stacks",
    )
    p.add_argument("--version", action="version", version=f"aodmc {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("info", help="list the units in a MESc file, detail one unit, or describe a TIFF stack")
    pi.add_argument("file", type=Path, help="MESc file (HDF5) or TIFF stack (.tif, .tiff)")
    pi.add_argument("--unit", type=int, help="show details for this unit index")
    pi.add_argument("--session", type=int, default=0, help="session index for --unit (default 0)")
    pi.add_argument("--stim-curve", default="OptoLED", help="name of the stimulation curve (default OptoLED)")
    pi.add_argument("--json", action="store_true", help="machine-readable output")
    pi.set_defaults(func=cmd_info)

    pc = sub.add_parser(
        "correct", help="motion-correct one chessboard or multi-cube unit into per-tile OME-Zarr images"
    )
    pc.add_argument("file", type=Path, help="MESc file (HDF5) or TIFF stack (.tif, .tiff)")
    pc.add_argument("--unit", type=int, help="unit index (MESc files)")
    pc.add_argument(
        "--out", type=Path, required=True, help="output directory (created; a movie and a mean image per tile)"
    )
    pc.add_argument("--session", type=int, default=0, help="session index (default 0)")
    pc.add_argument("--channel", type=int, default=0, help="channel index (default 0)")
    pc.add_argument(
        "--max-shift-um",
        type=float,
        help="search radius for the joint shift (default 15 for chessboard tiles, a quarter of the cube edge for volumes)",
    )
    pc.add_argument(
        "--refine-um", type=float, default=1.0, help="per-tile search radius around the joint shift (default 1)"
    )
    pc.add_argument("--template-frames", type=int, default=500, help="frames averaged into each template (default 500)")
    pc.add_argument(
        "--smooth-px", type=float, default=1.5, help="Gaussian smoothing before correlation, 0 disables (default 1.5)"
    )
    pc.add_argument(
        "--fast-motion-um", type=float, default=2.0, help="flag frames whose shift jumps more than this (default 2)"
    )
    pc.add_argument(
        "--max-shift-z-um", type=float, help="multi-cube units: per-cube z search radius (default: half the cube depth)"
    )
    pc.add_argument(
        "--z-smooth-s",
        type=float,
        default=5.0,
        help="multi-cube units: median window over each cube's z shift, in seconds (default 5)",
    )
    pc.add_argument("--stim-curve", default="OptoLED", help="name of the stimulation curve (default OptoLED)")
    pc.add_argument(
        "--stim-margin-frames", type=int, default=0, help="extra frames masked on each side of a run (default 0)"
    )
    pc.add_argument("--no-stim-mask", action="store_true", help="treat every frame as unstimulated")
    pc.add_argument("--shard-frames", type=int, default=100, help="frames per zarr shard (default 100)")
    pc.add_argument(
        "--block",
        type=int,
        default=None,
        help="frames per processing block (default 256; for multi-cube units, volumes per block, chosen by memory)",
    )
    pc.add_argument("--overwrite", action="store_true", help="replace existing outputs in --out")
    pc.add_argument(
        "--avg-s", type=float, help="also write movies of the valid frames averaged in bins of this many seconds"
    )
    pc.add_argument(
        "--z-project",
        choices=("mean", "max"),
        help="multi-cube units: also write z-projections of the movies and the mean volume",
    )
    pc.add_argument(
        "--format",
        choices=("zarr", "tiff"),
        default="zarr",
        help="image outputs as OME-Zarr folders (default) or multipage TIFF files that open in ImageJ as one stack",
    )
    pc.add_argument("--no-qc", action="store_true", help="skip the QC figure at the end")
    pt = pc.add_argument_group(
        "TIFF stacks", "a TIFF carries no scan geometry, so state it here; MESc files carry their own"
    )
    pt.add_argument("--pixel-um", type=float, help="pixel size in micrometers (required for a TIFF)")
    pt.add_argument(
        "--frame-s",
        type=float,
        help="seconds between stored frames, or between planes of a volume (required for a TIFF)",
    )
    pt.add_argument("--tiles", type=int, help="equal tiles side by side along x (default 1)")
    pt.add_argument("--slices", type=int, help="planes per volume; the stack is then read as volumes")
    pt.add_argument("--z-step-um", type=float, help="plane spacing in micrometers (with --slices)")
    pc.set_defaults(func=cmd_correct)

    pq = sub.add_parser("qc", help="regenerate qc.png for a correct output directory")
    pq.add_argument("dir", type=Path, help="output directory of a previous `aodmc correct`")
    pq.add_argument(
        "--raw",
        "--mesc",
        dest="raw",
        type=Path,
        help="raw MESc file or TIFF stack for the uncorrected means (default: the path in run.json)",
    )
    pq.add_argument(
        "--frames", type=int, default=400, help="valid frames averaged for the before/after means (default 400)"
    )
    pq.set_defaults(func=cmd_qc)
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # `aodmc ... | head` exits quietly
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except MescError as e:
        print(f"aodmc: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
