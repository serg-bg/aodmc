"""QC figure for a `correct` output directory.

Row 1: joint shift over time (stimulation shaded, fast-motion frames ticked), its histogram,
per-tile correlation to the template over time (the z-drift and bleaching indicator), and the
whole-tile mean intensity of valid frames. Row 2: uncorrected mean of every tile over a sample of
valid frames, read from the raw file named in run.json. Row 3: corrected mean of the same
frames from the zarr tiles. Without the raw file the figure says so and keeps the corrected row.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .mesc import MescError  # noqa: E402
from .source import open_recorded_source  # noqa: E402
from .output import find_movie, read_movie  # noqa: E402


def _read_csv(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise MescError(f"{path} is missing; re-run `aodmc correct` to produce it")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise MescError(f"{path} is empty")
    out = {}
    for key in rows[0]:
        col = [r[key] for r in rows]
        try:
            out[key] = np.array([float(v) if v != "" else np.nan for v in col])
        except ValueError:
            out[key] = np.array(col)
    return out


def _spans(mask: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return [(t[s], t[e - 1]) for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0])]


def load_output(out: Path) -> dict:
    rec_path = out / "run.json"
    if not rec_path.is_file():
        raise MescError(f"{out} has no run.json; is it a `correct` output directory?")
    rec = json.loads(rec_path.read_text())
    frames = _read_csv(out / "frames.csv")
    shifts = _read_csv(out / "shifts.csv")
    means = _read_csv(out / "tile_means.csv")
    rois = [t["roi"] for t in rec["tiles"]]
    return {
        "rec": rec,
        "rois": rois,
        "t": frames["t_s"],
        "stim": frames["stim"] > 0,
        "fast": frames["fast_motion"] > 0,
        "valid": frames["valid"] > 0,
        "joint": np.stack([shifts["joint_dy"], shifts["joint_dx"]], axis=1),
        "corr": np.stack([shifts[f"roi{r:02d}_corr"] for r in rois], axis=1),
        "tile_means": np.stack([means[f"roi{r:02d}_mean"] for r in rois], axis=1),
    }


def _uncorrected_means(raw: Path, rec: dict, idx: np.ndarray) -> np.ndarray | None:
    if not raw.is_file():
        return None
    with open_recorded_source(raw, rec) as (u, ds):
        chan = next(c for c in u.channels if c.index == int(rec["params"]["channel"]))
        acc = np.zeros((len(u.tiles), *u.tiles[0].shape), dtype=np.float64)
        for i in idx:
            raw = ds[int(i)]
            for k, t in enumerate(u.tiles):
                acc[k] += t.crop(raw)
        return (acc / len(idx) + chan.offset).astype(np.float32)


def make_qc(out: Path, raw: Path | None = None, n_sample: int = 400) -> Path:
    rec_path = Path(out) / "run.json"
    if rec_path.is_file() and json.loads(rec_path.read_text()).get("input", {}).get("method") == "multiROIMultiCube":
        from .qc3d import make_qc_volumes

        return make_qc_volumes(out, raw=raw, n_sample=n_sample)
    d = load_output(out)
    rec, rois, t = d["rec"], d["rois"], d["t"]
    n = len(rois)
    valid, stim, fast = d["valid"], d["stim"], d["fast"]
    tiles = [read_movie(find_movie(out, r)) for r in rois]
    px = float(rec["input"]["pixel_size_um"][0])
    idx = np.where(valid)[0]
    idx = idx[np.linspace(0, len(idx) - 1, min(n_sample, len(idx))).round().astype(int)]
    corrected = np.stack([m[idx].astype(np.float32).mean(axis=0) for m in tiles])
    for m in tiles:
        m.close()
    raw_file = Path(raw) if raw else Path(rec["input"]["file"])
    uncorrected = _uncorrected_means(raw_file, rec, idx)

    fig = plt.figure(figsize=(max(16.0, 3.2 * n), 11))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.1, 1, 1], hspace=0.35)
    top = gs[0].subgridspec(1, 4, wspace=0.25).subplots()
    gs_u, gs_c = gs[1].subgridspec(1, n), gs[2].subgridspec(1, n)
    jm = d["joint"] * px
    top[0].plot(t, jm[:, 1], lw=0.6, label="dx")
    top[0].plot(t, jm[:, 0], lw=0.6, label="dy")
    for s0, s1 in _spans(stim, t):
        top[0].axvspan(s0, s1, color="orange", alpha=0.25, lw=0)
    if fast.any():
        top[0].plot(
            t[fast],
            np.full(fast.sum(), jm.min() - 0.5),
            "|",
            color="red",
            ms=6,
            label=f"fast motion ({int(fast.sum())})",
        )
    top[0].set_title("joint shift (um); stimulation shaded", fontsize=10)
    top[0].set_xlabel("time (s)")
    top[0].legend(fontsize=8, loc="upper right")
    mag = np.hypot(jm[valid, 0], jm[valid, 1])
    top[1].hist(mag, bins=50, color="gray")
    top[1].set_title(
        f"|joint shift|, valid frames (um)\nmedian {np.median(mag):.2f}, p95 {np.percentile(mag, 95):.2f}", fontsize=10
    )
    top[1].set_xlabel("um")
    first, last = (t < 60) & valid, (t > t[-1] - 60) & valid
    for k, r in enumerate(rois):
        c = np.where(valid, d["corr"][:, k], np.nan)
        top[2].plot(t, c, lw=0.5, label=f"roi{r:02d}: {np.nanmedian(c[first]):.2f} -> {np.nanmedian(c[last]):.2f}")
    top[2].set_ylim(0, 1)
    top[2].set_title("tile correlation to template, valid frames\nlegend: first -> last minute median", fontsize=10)
    top[2].set_xlabel("time (s)")
    top[2].legend(fontsize=7, ncol=2)
    for k, r in enumerate(rois):
        top[3].plot(t[valid], d["tile_means"][valid, k], lw=0.5, label=f"roi{r:02d}")
    for s0, s1 in _spans(stim, t):
        top[3].axvspan(s0, s1, color="orange", alpha=0.25, lw=0)
    top[3].set_title("whole-tile mean intensity, valid frames", fontsize=10)
    top[3].set_xlabel("time (s)")
    top[3].legend(fontsize=7, ncol=2)

    for k, r in enumerate(rois):
        lo, hi = np.percentile(corrected[k], [1, 99.8])
        ax_u, ax_c = fig.add_subplot(gs_u[0, k]), fig.add_subplot(gs_c[0, k])
        if uncorrected is not None:
            ax_u.imshow(uncorrected[k], cmap="gray", vmin=lo, vmax=hi)
            ax_u.set_title(f"roi{r:02d} uncorrected mean", fontsize=9)
        else:
            ax_u.text(0.5, 0.5, "raw file not reachable:\nno uncorrected mean", ha="center", va="center", fontsize=9)
            ax_u.set_title(f"roi{r:02d} uncorrected mean", fontsize=9)
        ax_c.imshow(corrected[k], cmap="gray", vmin=lo, vmax=hi)
        ax_c.set_title(f"roi{r:02d} corrected mean", fontsize=9)
        for ax in (ax_u, ax_c):
            ax.set_xticks([])
            ax.set_yticks([])
    s = rec["summary"]
    note = "" if uncorrected is not None else f"  [raw file {raw_file} not reachable]"
    fig.suptitle(
        f"{out.name}: {rec['input']['unit']} of {Path(rec['input']['file']).name}; {s['n_frames']} frames, "
        f"{s['n_valid']} valid, {s['n_stim']} stimulated, {s['n_fast_motion']} fast motion; means over {len(idx)} valid frames{note}",
        fontsize=11,
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.05)
    path = out / "qc.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
