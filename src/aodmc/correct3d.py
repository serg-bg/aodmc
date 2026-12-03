"""`correct` for multi-cube (volumetric) units: one rigid 3D shift per volume and cube.

xy is estimated jointly across cubes and refined per cube; z is estimated per cube, because the
cubes of a recording drift in z by different amounts (on an example recording, 0.7 to more than 5 planes
over ten minutes, growing with each cube's depth). Shifts are applied as whole planes and pixels,
so every output voxel is a raw detector count. Planes that left the cube are zero-filled, and the
plane range that still holds data is listed per cube and volume in shifts.csv.

The passes mirror correct.py: initial templates from the first unstimulated volumes, register,
rebuild templates from the best-correlated aligned volumes, register again, apply and write.
Differences from the 2D pipeline:
  - the first volume of a unit is a warm-up ramp (seen on every example multi-cube recording); it is flagged
    `warmup`, left out of templates and averages, and given the shift of the next volume;
  - each cube's sub-plane z estimate is median-filtered over `z_smooth_s` seconds before it is
    rounded to planes, because the drift is slow; the raw estimate stays in shifts.csv as `dz_sub`;
  - a cube whose z peak sits on the search-window edge is `pinned`: that shift is a bound, not an
    estimate, and the summary counts the valid volumes with a pinned cube.

Outputs per cube: roi_NN (t, z, y, x) and roi_NN_mean (z, y, x); with `avg_s`, roi_NN_avg (valid
volumes averaged in bins of `avg_s` seconds); with `z_project`, a z-projection of each of those
(see output.py). Tables: shifts.csv, volumes.csv, planes.csv (the start time of every stored
plane), cube_means.csv and, with `avg_s`, bins.csv; templates.npz, run.json and qc.png.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from .correct import (
    CorrectParams,
    _hold_rows,
    _prepare_out_dir,
    _select_channel,
    _stim_mask,
    _to_uint16,
    _versions,
)
from .mesc import MescError, Tile, UnitInfo
from .output import Fanout, ZProjected, note_bigtiff, open_movie, output_plan, project, write_still
from .rigid import AlignedMean3D, Registrar3D, Rigid3DParams, Rigid3DResult, correct3d, valid_planes
from .source import Frames

TABLE_NAMES = (
    "shifts.csv",
    "volumes.csv",
    "planes.csv",
    "cube_means.csv",
    "bins.csv",
    "templates.npz",
    "run.json",
    "qc.png",
)
BLOCK_BYTES = 1.5e9  # working memory of one registration block, about six float32 copies of its cubes
AVG_BUFFER_BYTES = 5e8  # completed averaging bins held before they are written


def _to_cubes(raw: np.ndarray, cubes: list[Tile], slices: int, offset: float) -> np.ndarray:
    """raw (volumes*slices, H, W) -> (volumes, cubes, slices, h, w) float32 in display units."""
    vols = raw.reshape(-1, slices, *raw.shape[-2:])
    return np.stack([t.crop(vols) for t in cubes], axis=1).astype(np.float32) + np.float32(offset)


def _smooth_z(res: Rigid3DResult, estimated: np.ndarray, window: int) -> np.ndarray:
    """Per cube: the sub-plane z of the estimated volumes (the integer where pinned), median-filtered
    over `window` volumes and rounded to planes. Other volumes keep their raw integer."""
    dz = res.shifts[:, :, 0].copy()
    idx = np.where(estimated)[0]
    for k in range(dz.shape[1]):
        s = np.where(np.isnan(res.dz_sub[idx, k]), dz[idx, k], res.dz_sub[idx, k]).astype(np.float64)
        if window > 1 and len(s) > 1:
            s = median_filter(s, size=min(window, len(s)), mode="nearest")
        dz[idx, k] = np.rint(s).astype(int)
    return dz


class StreamingBins:
    """Mean of valid volumes in consecutive bins of `nbin` volumes, per cube, written to the averaged
    images in groups of `group` bins as they complete. Volumes must arrive in order."""

    def __init__(self, n_volumes: int, nbin: int, images: list, shape: tuple[int, int, int], group: int):
        if nbin < 1:
            raise ValueError("nbin must be >= 1")
        self.nbin, self.n_bins = nbin, -(-n_volumes // nbin)
        self.images, self.group = images, max(1, group)
        self.count = np.zeros(self.n_bins, dtype=int)
        self.sum = np.zeros((len(images), *shape), dtype=np.float32)
        self.buf = np.zeros((len(images), self.group, *shape), dtype=np.uint16)
        self.open, self.buffered, self.first = 0, 0, 0

    def add(self, v0: int, fixed: np.ndarray, valid: np.ndarray) -> None:
        """fixed (volumes, cubes, Z, H, W) uint16 starting at volume v0; valid (volumes,) bool."""
        for j in range(len(fixed)):
            b = (v0 + j) // self.nbin
            while self.open < b:
                self._close()
            if valid[j]:
                self.sum += fixed[j]
                self.count[b] += 1

    def _close(self) -> None:
        mean = self.sum / max(self.count[self.open], 1)
        self.buf[:, self.buffered] = np.clip(np.rint(mean), 0, 65535).astype(np.uint16)
        self.sum[:] = 0
        self.buffered += 1
        self.open += 1
        if self.buffered == self.group:
            self._flush()

    def _flush(self) -> None:
        for k, img in enumerate(self.images):
            img.write(self.first, self.buf[k, : self.buffered])
        self.first += self.buffered
        self.buffered = 0

    def finish(self) -> None:
        while self.open < self.n_bins:
            self._close()
        self._flush()


def _median(a: np.ndarray) -> float | None:
    return None if a.size == 0 else round(float(np.median(a)), 3)


def correct_volumes(p: CorrectParams, ds: Frames, u: UnitInfo, log=print) -> dict:
    t_start = time.time()
    timings: dict[str, float] = {}

    def mark(stage: str, t0: float) -> None:
        timings[stage] = round(time.time() - t0, 1)
        log(f"  {stage}: {timings[stage]} s")

    chan = _select_channel(u, p)
    offset = int(chan.offset)
    cubes = u.tiles
    n, (H, W), Z, V = len(cubes), cubes[0].shape, u.slices, u.n_volumes
    px, py = u.pixel_size_um
    if abs(px - py) > 1e-6 * px:
        raise MescError(f"anisotropic pixels ({px} x {py} um) are not supported")
    dz_um, dt = u.z_step_um, u.volume_interval_s
    stim_planes, stim_note = _stim_mask(u, p, log)
    stim = stim_planes.reshape(V, Z).any(axis=1)
    warmup = np.zeros(V, dtype=bool)
    warmup[0] = True
    estimated = ~stim & ~warmup
    if estimated.sum() < 10:
        raise MescError(f"only {int(estimated.sum())} unstimulated volumes; nothing to register against")
    # Without flags the search range follows the cube: a quarter of its edge sideways, half its depth in z.
    derived = p.max_shift_um is None or p.max_shift_z_um is None
    max_shift_um = (min(H, W) // 4) * px if p.max_shift_um is None else p.max_shift_um
    max_shift_z_um = (Z // 2) * dz_um if p.max_shift_z_um is None else p.max_shift_z_um
    rp = Rigid3DParams(
        max_shift=max(1, round(max_shift_um / px)),
        max_shift_z=max(1, round(max_shift_z_um / dz_um)),
        refine=round(p.refine_um / px),
        smooth_px=p.smooth_px,
    )
    if 2 * rp.max_shift + 1 > min(H, W):
        raise MescError(
            f"--max-shift-um {max_shift_um:g} is {rp.max_shift} px, which does not fit {H}x{W} px cubes; "
            f"pass at most {((min(H, W) - 1) // 2) * px:.3g}, or leave it out"
        )
    if rp.max_shift_z >= Z:
        raise MescError(
            f"--max-shift-z-um {max_shift_z_um:g} is {rp.max_shift_z} planes, which does not fit {Z}-plane cubes; "
            f"pass less than {Z * dz_um:g}, or leave it out"
        )
    if rp.refine > rp.max_shift:
        raise MescError(f"--refine-um {p.refine_um:g} is {rp.refine} px, more than the {rp.max_shift} px search radius")
    fast_px = p.fast_motion_um / px
    z_window = max(1, round(p.z_smooth_s / dt)) | 1
    cube_bytes = n * Z * H * W * 4
    block = p.block or max(1, min(256, int(BLOCK_BYTES / (6 * cube_bytes))))
    nbin = max(1, round(p.avg_s / dt)) if p.avg_s else None
    n_bins = -(-V // nbin) if nbin else None
    avg_group = max(1, min(p.shard_frames, int(AVG_BUFFER_BYTES / (cube_bytes / 2))))
    log(
        f"{u.path}: {V} volumes of {Z} planes, {n} cubes of {H}x{W} px at {px:.4g} um/px and {dz_um:g} um/plane, "
        f"{int(stim.sum())} stimulated volumes; max shift {rp.max_shift} px and {rp.max_shift_z} planes"
        f"{' (from the cube size)' if derived else ''}, "
        f"refine {rp.refine} px, z median over {z_window} volumes, fast-motion threshold {fast_px:.1f} px/volume, "
        f"{block} volumes per block"
    )
    zp = p.z_project
    names = output_plan([t.roi for t in cubes], p.format, nbin is not None, zp, n=V, n_bins=n_bins, shape=(Z, H, W))
    _prepare_out_dir(p.out, list(names.values()) + list(TABLE_NAMES), p.overwrite)
    note_bigtiff(names, log)

    def blocks():
        for v0 in range(0, V, block):
            yield v0, ds[v0 * Z : min(V, v0 + block) * Z]

    # pass 0: initial templates
    t0 = time.time()
    acc = np.zeros((n, Z, H, W), dtype=np.float64)
    count = 0
    for v0, raw in blocks():
        vols = _to_cubes(raw, cubes, Z, offset)
        sel = estimated[v0 : v0 + len(vols)]
        take = min(int(sel.sum()), p.template_frames - count)
        if take > 0:
            acc += vols[sel][:take].sum(axis=0)
            count += take
        if count >= p.template_frames:
            break
    template0 = (acc / count).astype(np.float32)
    mark("pass0_initial_template", t0)

    # pass 1: register against the initial templates
    t0 = time.time()
    reg = Registrar3D(template0, rp)
    res1 = Rigid3DResult.empty(V, n)
    for v0, raw in blocks():
        res1.put(v0, reg.register(_to_cubes(raw, cubes, Z, offset)))
    mark("pass1_register", t0)

    # pass 2: rebuild templates from the aligned best unstimulated volumes
    t0 = time.time()
    score = res1.corr.mean(axis=1)
    cand = np.where(estimated & (score >= np.median(score[estimated])))[0]
    if len(cand) > p.template_frames:
        cand = cand[np.linspace(0, len(cand) - 1, p.template_frames).round().astype(int)]
    am = AlignedMean3D(n, (Z, H, W))
    for v in cand:
        am.add(_to_cubes(ds[v * Z : (v + 1) * Z], cubes, Z, offset), res1.shifts[v][None])
    template1 = am.result()
    mark("pass2_rebuild_template", t0)

    # pass 3: final registration
    t0 = time.time()
    reg = Registrar3D(template1, rp)
    res = Rigid3DResult.empty(V, n)
    for v0, raw in blocks():
        res.put(v0, reg.register(_to_cubes(raw, cubes, Z, offset)))
    mark("pass3_register", t0)

    # shifts to apply, flags
    dz_applied = _smooth_z(res, estimated, z_window)
    shifts = _hold_rows(np.concatenate([dz_applied[:, :, None], res.shifts[:, :, 1:]], axis=2), estimated)
    joint = _hold_rows(res.joint, estimated)
    speed_um = np.full(V, np.nan)
    est_idx = np.where(estimated)[0]
    speed_um[est_idx[1:]] = np.hypot(*np.diff(joint[est_idx], axis=0).T) * px
    fast = np.zeros(V, dtype=bool)
    fast[est_idx[1:]] = speed_um[est_idx[1:]] > p.fast_motion_um
    valid = estimated & ~fast
    times = u.volume_times_s()
    plane_times = u.frame_times_s()
    z_range = np.array([[valid_planes(int(shifts[v, k, 0]), Z) for k in range(n)] for v in range(V)])

    # pass 4: apply and write
    t0 = time.time()
    run_attrs = {
        "source_file": str(p.file.resolve()),
        "unit_path": u.path,
        "channel": chan.name,
        "offset_removed": offset,
        "shift_convention": "content position relative to template as (dz, dy, dx); content moved by -shift",
    }
    voxel = (px, py, dz_um)
    images = [
        open_movie(
            p.format,
            p.out / names[(t.roi, "")],
            V,
            (Z, H, W),
            dt,
            voxel,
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
        for t in cubes
    ]

    def z_movie(t: Tile, kind: str, n_t: int, interval: float, planes: str):
        attrs = {**run_attrs, "roi": t.roi, "z_projection": zp, "planes": planes}
        name = f"roi_{t.roi:02d}_{kind}z{zp}"
        return open_movie(
            p.format,
            p.out / names[(t.roi, f"{kind}z{zp}")],
            n_t,
            (H, W),
            interval,
            (px, py),
            p.shard_frames,
            name,
            attrs,
        )

    # every block of corrected volumes goes to the movie and, with --z-project, to its projection
    sinks = [
        Fanout(
            img,
            ZProjected(
                z_movie(t, "", V, dt, "z_lo..z_hi of each volume" if zp == "mean" else "all"), zp, z_range[:, k]
            ),
        )
        if zp
        else img
        for k, (t, img) in enumerate(zip(cubes, images))
    ]
    bins = None
    if nbin:
        avg_sinks = []
        for t in cubes:
            avg_attrs = {**run_attrs, "roi": t.roi, "avg_volumes": nbin, "avg_s": nbin * dt, "valid_volumes_only": True}
            avg = open_movie(
                p.format,
                p.out / names[(t.roi, "avg")],
                n_bins,
                (Z, H, W),
                dt * nbin,
                voxel,
                avg_group,
                f"roi_{t.roi:02d}_avg",
                avg_attrs,
            )
            avg_sinks.append(Fanout(avg, ZProjected(z_movie(t, "avg_", n_bins, dt * nbin, "all"), zp)) if zp else avg)
        bins = StreamingBins(V, nbin, avg_sinks, (Z, H, W), avg_group)
    mean_sum = np.zeros((n, Z, H, W), dtype=np.float64)
    cube_means = np.zeros((V, n), dtype=np.float32)
    for v0, raw in blocks():
        vols = raw.reshape(-1, Z, *raw.shape[-2:])
        nv = len(vols)
        vb = valid[v0 : v0 + nv]
        fixed = np.empty((nv, n, Z, H, W), dtype=np.uint16)
        for k, t in enumerate(cubes):
            data = _to_uint16(t.crop(vols), offset)
            cube_means[v0 : v0 + nv, k] = data.mean(axis=(1, 2, 3))
            for j in range(nv):
                fixed[j, k] = correct3d(data[j], shifts[v0 + j, k])
            sinks[k].write(v0, np.ascontiguousarray(fixed[:, k]))
            mean_sum[k] += fixed[vb, k].sum(axis=0, dtype=np.float64)
        if bins:
            bins.add(v0, fixed, vb)
    if bins:
        bins.finish()
        for s in avg_sinks:
            s.finish()
    for s in sinks:
        s.finish()
    mark("pass4_apply_write", t0)

    t0 = time.time()
    n_valid = int(valid.sum())
    for k, t in enumerate(cubes):
        mean_img = np.clip(np.rint(mean_sum[k] / max(n_valid, 1)), 0, 65535).astype(np.uint16)
        write_still(
            p.format,
            p.out / names[(t.roi, "mean")],
            mean_img,
            voxel,
            f"roi_{t.roi:02d}_mean",
            {**run_attrs, "roi": t.roi, "n_valid_volumes": n_valid},
        )
        if zp:
            write_still(
                p.format,
                p.out / names[(t.roi, f"mean_z{zp}")],
                project(mean_img[None], zp)[0],
                (px, py),
                f"roi_{t.roi:02d}_mean_z{zp}",
                {**run_attrs, "roi": t.roi, "n_valid_volumes": n_valid, "z_projection": zp, "planes": "all"},
            )
    mark("pass5_means", t0)

    # tables
    per_cube = ("dz", "dz_raw", "dz_sub", "dy", "dx", "corr", "pinned", "z_lo", "z_hi")
    with open(p.out / "shifts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["volume", "t_s", "joint_dy", "joint_dx", "joint_corr"]
            + [f"roi{t.roi:02d}_{c}" for t in cubes for c in per_cube]
        )
        for v in range(V):
            row = [v, f"{times[v]:.6f}", joint[v, 0], joint[v, 1], f"{res.joint_corr[v]:.4f}"]
            for k in range(n):
                row += [
                    shifts[v, k, 0],
                    res.shifts[v, k, 0],
                    "" if np.isnan(res.dz_sub[v, k]) else f"{res.dz_sub[v, k]:.3f}",
                    shifts[v, k, 1],
                    shifts[v, k, 2],
                    f"{res.corr[v, k]:.4f}",
                    int(res.pinned[v, k]),
                    z_range[v, k, 0],
                    z_range[v, k, 1],
                ]
            w.writerow(row)
    with open(p.out / "volumes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["volume", "t_s", "stim", "warmup", "fast_motion", "valid", "shift_source", "speed_um"])
        for v in range(V):
            w.writerow(
                [
                    v,
                    f"{times[v]:.6f}",
                    int(stim[v]),
                    int(warmup[v]),
                    int(fast[v]),
                    int(valid[v]),
                    "estimated" if estimated[v] else "held",
                    "" if np.isnan(speed_um[v]) else f"{speed_um[v]:.3f}",
                ]
            )
    with open(p.out / "planes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["plane", "volume", "slice", "t_s"])
        for i in range(V * Z):
            w.writerow([i, i // Z, i % Z, f"{plane_times[i]:.6f}"])
    with open(p.out / "cube_means.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["volume", "t_s"] + [f"roi{t.roi:02d}_mean" for t in cubes])
        for v in range(V):
            w.writerow([v, f"{times[v]:.6f}"] + [f"{cube_means[v, k]:.3f}" for k in range(n)])
    if bins:
        with open(p.out / "bins.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["bin", "first_volume", "last_volume", "t_start_s", "t_end_s", "n_valid"])
            for b in range(n_bins):
                v0, v1 = b * nbin, min((b + 1) * nbin, V) - 1
                w.writerow([b, v0, v1, f"{times[v0]:.6f}", f"{times[v1] + dt:.6f}", bins.count[b]])
    np.savez(p.out / "templates.npz", initial=template0, final=template1, roi=np.array([t.roi for t in cubes]))

    mag = np.hypot(joint[valid, 0], joint[valid, 1]) * px
    first, last = valid & (times < 60), valid & (times > times[-1] - 60)
    dz_est = np.where(np.isnan(res.dz_sub), res.shifts[:, :, 0], res.dz_sub)
    summary = {
        "n_volumes": V,
        "n_planes": Z,
        "n_cubes": n,
        "n_stim": int(stim.sum()),
        "n_warmup": int(warmup.sum()),
        "n_fast_motion": int(fast.sum()),
        "n_valid": n_valid,
        "n_pinned": int(res.pinned[valid].any(axis=1).sum()),
        "joint_shift_um_median": round(float(np.median(mag)), 3),
        "joint_shift_um_p95": round(float(np.percentile(mag, 95)), 3),
        "joint_shift_um_max": round(float(mag.max()), 3),
        "cube_corr_median": [_median(res.corr[valid, k]) for k in range(n)],
        "cube_corr_first_last_minute": [[_median(res.corr[first, k]), _median(res.corr[last, k])] for k in range(n)],
        "cube_dz_planes_first_last_minute": [[_median(dz_est[first, k]), _median(dz_est[last, k])] for k in range(n)],
        "elapsed_s": round(time.time() - t_start, 1),
    }
    record = {
        "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(p).items()},
        "pixel_params": {
            "max_shift_um": max_shift_um,
            "max_shift_z_um": max_shift_z_um,
            "max_shift_px": rp.max_shift,
            "max_shift_z_planes": rp.max_shift_z,
            "refine_px": rp.refine,
            "fast_motion_px": round(fast_px, 2),
            "smooth_px": p.smooth_px,
            "z_smooth_volumes": z_window,
            "block_volumes": block,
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
            "z_step_um": dz_um,
            "slices": Z,
            "n_volumes": V,
            "volume_interval_s": dt,
            "plane_interval_s": u.frame_interval_s,
        },
        "stimulation": stim_note,
        "tiles": [{"roi": t.roi, "rows": t.rows, "cols": t.cols, "center_um": t.center_um} for t in cubes],
        "outputs": sorted(names.values()) + [t for t in TABLE_NAMES if t != "bins.csv" or bins],
        "averaging": {
            "avg_volumes": nbin,
            "avg_s": nbin * dt,
            "n_bins": n_bins,
            "empty_bins": int((bins.count == 0).sum()),
        }
        if bins
        else None,
        "versions": _versions(),
        "timings_s": timings,
        "summary": summary,
    }
    (p.out / "run.json").write_text(json.dumps(record, indent=1))
    if not p.no_qc:
        from .qc3d import make_qc_volumes

        t0 = time.time()
        make_qc_volumes(p.out, raw=p.file)
        mark("qc", t0)
    return summary
