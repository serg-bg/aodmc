"""QC figure for a multi-cube `correct` output directory.

Row 1: joint xy shift over time, every cube's z shift over time (the drift the correction removes),
every cube's correlation to its template, and the whole-cube mean intensity. Rows 2 and 3: the
central plane of every cube's mean over a sample of valid volumes, uncorrected (read from the raw
input file) and corrected. Rows 4 and 5: the same means seen from the side, averaged along y, where
blur along z before and layered structure after show whether the z correction worked.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .output import find_movie, read_movie
from .qc import _read_csv, _spans
from .source import open_recorded_source


def _uncorrected_mean_volumes(raw: Path, rec: dict, idx: np.ndarray) -> np.ndarray | None:
    if not raw.is_file():
        return None
    with open_recorded_source(raw, rec) as (u, ds):
        chan = next(c for c in u.channels if c.index == int(rec["params"]["channel"]))
        Z = u.slices
        acc = np.zeros((len(u.tiles), Z, *u.tiles[0].shape), dtype=np.float64)
        for v in idx:
            raw = ds[int(v) * Z : (int(v) + 1) * Z]
            for k, t in enumerate(u.tiles):
                acc[k] += t.crop(raw)
        return (acc / len(idx) + chan.offset).astype(np.float32)


def make_qc_volumes(out: Path, raw: Path | None = None, n_sample: int = 400, max_bytes: float = 1e9) -> Path:
    rec = json.loads((out / "run.json").read_text())
    vols = _read_csv(out / "volumes.csv")
    shifts = _read_csv(out / "shifts.csv")
    means = _read_csv(out / "cube_means.csv")
    rois = [t["roi"] for t in rec["tiles"]]
    n = len(rois)
    t = vols["t_s"]
    stim, fast, valid = (vols[k] > 0 for k in ("stim", "fast_motion", "valid"))
    images = [read_movie(find_movie(out, r)) for r in rois]
    dz_um, px = float(rec["input"]["z_step_um"]), float(rec["input"]["pixel_size_um"][0])
    Z = images[0].shape[1]
    bytes_per_volume = sum(int(np.prod(m.shape[1:])) for m in images) * 2
    idx = np.where(valid)[0]
    k_max = max(1, min(n_sample, int(max_bytes // bytes_per_volume)))
    idx = idx[np.linspace(0, len(idx) - 1, min(k_max, len(idx))).round().astype(int)]
    corrected = np.stack([m[idx].astype(np.float32).mean(axis=0) for m in images])
    for m in images:
        m.close()
    raw_file = Path(raw) if raw else Path(rec["input"]["file"])
    uncorrected = _uncorrected_mean_volumes(raw_file, rec, idx)

    joint = np.stack([shifts["joint_dy"], shifts["joint_dx"]], axis=1) * px
    dz_sub = np.stack([shifts[f"roi{r:02d}_dz_sub"] for r in rois], axis=1)  # NaN where pinned
    dz_app = np.stack([shifts[f"roi{r:02d}_dz"] for r in rois], axis=1)
    corr = np.stack([shifts[f"roi{r:02d}_corr"] for r in rois], axis=1)
    pinned = np.stack([shifts[f"roi{r:02d}_pinned"] for r in rois], axis=1) > 0
    cube_means = np.stack([means[f"roi{r:02d}_mean"] for r in rois], axis=1)

    fig = plt.figure(figsize=(max(16.0, 3.2 * n), 16))
    gs = fig.add_gridspec(5, 1, height_ratios=[1.2, 1, 1, 0.75, 0.75], hspace=0.45)
    top = gs[0].subgridspec(1, 4, wspace=0.25).subplots()
    panels = [gs[i].subgridspec(1, n) for i in range(1, 5)]
    top[0].plot(t, joint[:, 1], lw=0.6, label="dx")
    top[0].plot(t, joint[:, 0], lw=0.6, label="dy")
    for s0, s1 in _spans(stim, t):
        top[0].axvspan(s0, s1, color="orange", alpha=0.25, lw=0)
    if fast.any():
        top[0].plot(
            t[fast],
            np.full(fast.sum(), joint.min() - 0.5),
            "|",
            color="red",
            ms=6,
            label=f"fast motion ({int(fast.sum())})",
        )
    top[0].set_title("joint xy shift (um); stimulation shaded", fontsize=10)
    top[0].set_xlabel("time (s)")
    top[0].legend(fontsize=8, loc="upper right")
    first, last = (t < 60) & valid, (t > t[-1] - 60) & valid
    for k, r in enumerate(rois):
        z = np.where(np.isnan(dz_sub[:, k]), dz_app[:, k], dz_sub[:, k]) * dz_um
        z = np.where(valid, z, np.nan)
        top[1].plot(t, z, lw=0.5, label=f"roi{r:02d}: {np.nanmedian(z[first]):.1f} -> {np.nanmedian(z[last]):.1f}")
        if (pinned[:, k] & valid).any():
            top[1].plot(t[pinned[:, k] & valid], z[pinned[:, k] & valid], ".", color="red", ms=2)
    top[1].set_title(
        "z shift per cube (um), valid volumes; red: pinned at the window edge\nlegend: first -> last minute median",
        fontsize=10,
    )
    top[1].set_xlabel("time (s)")
    top[1].legend(fontsize=7, ncol=2)
    for k, r in enumerate(rois):
        c = np.where(valid, corr[:, k], np.nan)
        top[2].plot(t, c, lw=0.5, label=f"roi{r:02d}: {np.nanmedian(c[first]):.2f} -> {np.nanmedian(c[last]):.2f}")
    top[2].set_ylim(0, 1)
    top[2].set_title("cube correlation to template, valid volumes\nlegend: first -> last minute median", fontsize=10)
    top[2].set_xlabel("time (s)")
    top[2].legend(fontsize=7, ncol=2)
    for k, r in enumerate(rois):
        top[3].plot(t[valid], cube_means[valid, k], lw=0.5, label=f"roi{r:02d}")
    for s0, s1 in _spans(stim, t):
        top[3].axvspan(s0, s1, color="orange", alpha=0.25, lw=0)
    top[3].set_title("whole-cube mean intensity, valid volumes", fontsize=10)
    top[3].set_xlabel("time (s)")
    top[3].legend(fontsize=7, ncol=2)

    mid = Z // 2
    for k, r in enumerate(rois):
        axes = [fig.add_subplot(panels[i][0, k]) for i in range(4)]
        lo, hi = np.percentile(corrected[k, mid], [1, 99.8])
        side = corrected[k].mean(axis=1)
        lo2, hi2 = np.percentile(side, [1, 99.8])
        if uncorrected is not None:
            axes[0].imshow(uncorrected[k, mid], cmap="gray", vmin=lo, vmax=hi)
            axes[2].imshow(uncorrected[k].mean(axis=1), cmap="gray", vmin=lo2, vmax=hi2, aspect=dz_um / px)
        else:
            for ax in (axes[0], axes[2]):
                ax.text(0.5, 0.5, "raw file not reachable:\nno uncorrected mean", ha="center", va="center", fontsize=9)
        axes[1].imshow(corrected[k, mid], cmap="gray", vmin=lo, vmax=hi)
        axes[3].imshow(side, cmap="gray", vmin=lo2, vmax=hi2, aspect=dz_um / px)
        axes[0].set_title(f"roi{r:02d} plane {mid}, uncorrected mean", fontsize=9)
        axes[1].set_title(f"roi{r:02d} plane {mid}, corrected mean", fontsize=9)
        axes[2].set_title(f"roi{r:02d} side view (z down, mean over y), uncorrected", fontsize=9)
        axes[3].set_title(f"roi{r:02d} side view, corrected", fontsize=9)
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
    s = rec["summary"]
    note = "" if uncorrected is not None else f"  [raw file {raw_file} not reachable]"
    fig.suptitle(
        f"{out.name}: {rec['input']['unit']} of {Path(rec['input']['file']).name}; {s['n_volumes']} volumes x {s['n_planes']} planes, "
        f"{s['n_valid']} valid, {s['n_stim']} stimulated, {s['n_warmup']} warm-up, {s['n_fast_motion']} fast motion, "
        f"{s['n_pinned']} with a pinned cube; means over {len(idx)} valid volumes{note}",
        fontsize=11,
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.93, bottom=0.03)
    path = out / "qc.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
