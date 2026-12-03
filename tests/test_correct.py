"""The correct pipeline end to end on the synthetic chessboard unit, which has no stimulation curve."""

import csv
import json

import numpy as np
import pytest

from aodmc.correct import CorrectParams, run_correct
from aodmc.mesc import MescError
from aodmc.zarrio import read_tile_image


def test_correct_runs_without_a_stim_curve(mesc, tmp_path):
    logs = []
    out = tmp_path / "out"
    p = CorrectParams(file=mesc, out=out, unit=0, max_shift_um=0.3, refine_um=0.1, template_frames=4, no_qc=True)
    summary = run_correct(p, log=logs.append)
    assert summary["n_frames"] == 10 and summary["n_stim"] == 0 and summary["n_valid"] + summary["n_fast_motion"] == 10
    (warning,) = [line for line in logs if line.startswith("WARNING")]
    assert "no curve named 'OptoLED'" in warning and "curves in this unit: none" in warning
    record = json.loads((out / "run.json").read_text())
    assert record["stimulation"] == warning
    assert (out / "roi_01.ome.zarr").is_dir() and (out / "roi_02_mean.ome.zarr").is_dir()
    assert not (out / "roi_02_avg.ome.zarr").exists() and not (out / "bins.csv").exists()  # averaging is opt-in
    assert record["averaging"] is None and "bins.csv" not in record["outputs"]
    assert "roi_02_mean.ome.zarr" in record["outputs"]
    assert (out / "frames.csv").read_text().count("\n") == 11  # header plus 10 frames


def test_averaged_movie_is_opt_in(mesc, tmp_path):
    out = tmp_path / "avg"
    p = CorrectParams(
        file=mesc, out=out, unit=0, max_shift_um=0.3, refine_um=0.1, template_frames=4, avg_s=0.16, no_qc=True
    )
    run_correct(p, log=lambda line: None)
    avg, meta, attrs = read_tile_image(out / "roi_01_avg.ome.zarr")
    assert avg.shape == (5, 8, 8) and attrs["avg_frames"] == 2
    assert np.allclose(meta["coordinateTransformations"][0][0]["scale"], [0.16, 0.1, 0.1])
    assert (out / "bins.csv").read_text().count("\n") == 6
    record = json.loads((out / "run.json").read_text())
    assert record["averaging"]["n_bins"] == 5 and "bins.csv" in record["outputs"]


def test_z_project_needs_volumes(mesc, tmp_path):
    p = CorrectParams(file=mesc, out=tmp_path / "x", unit=0, z_project="mean", no_qc=True)
    with pytest.raises(MescError, match="--z-project applies to multi-cube units"):
        run_correct(p, log=lambda line: None)


def test_volumes_z_projection(mesc, tmp_path):
    out = tmp_path / "zp"
    p = CorrectParams(
        file=mesc,
        out=out,
        unit=3,
        max_shift_um=0.5,
        refine_um=0.5,
        max_shift_z_um=1.0,
        template_frames=5,
        z_smooth_s=0.1,
        avg_s=0.1,
        z_project="mean",
        no_qc=True,
    )
    run_correct(p, log=lambda line: None)
    movie = np.asarray(read_tile_image(out / "roi_01.ome.zarr")[0])  # (16, 4, 8, 8)
    zmean, meta, attrs = read_tile_image(out / "roi_01_zmean.ome.zarr")
    zmean = np.asarray(zmean)
    assert zmean.shape == (16, 8, 8) and attrs["z_projection"] == "mean"
    assert np.allclose(meta["coordinateTransformations"][0][0]["scale"], [0.05, 0.5, 0.5])
    with open(out / "shifts.csv") as fh:
        rows = list(csv.DictReader(fh))
    lo = np.array([int(r["roi01_z_lo"]) for r in rows])
    hi = np.array([int(r["roi01_z_hi"]) for r in rows])
    expected = np.stack([movie[v, lo[v] : hi[v]].mean(axis=0) for v in range(16)])  # only the planes that hold data
    assert np.array_equal(zmean, np.rint(expected).astype(np.uint16))
    avg = np.asarray(read_tile_image(out / "roi_01_avg.ome.zarr")[0])  # (8, 4, 8, 8)
    avg_z = np.asarray(read_tile_image(out / "roi_01_avg_zmean.ome.zarr")[0])
    assert avg_z.shape == (8, 8, 8) and np.array_equal(avg_z, np.rint(avg.mean(axis=1)).astype(np.uint16))
    mean = np.asarray(read_tile_image(out / "roi_02_mean.ome.zarr")[0])
    mean_z = np.asarray(read_tile_image(out / "roi_02_mean_zmean.ome.zarr")[0])
    assert mean_z.shape == (8, 8) and np.array_equal(mean_z, np.rint(mean.mean(axis=0)).astype(np.uint16))
    record = json.loads((out / "run.json").read_text())
    assert "roi_01_zmean.ome.zarr" in record["outputs"] and record["averaging"]["n_bins"] == 8


def test_volume_search_radius_defaults_follow_the_cube(mesc, tmp_path):
    out = tmp_path / "defaults"
    logs = []
    run_correct(
        CorrectParams(file=mesc, out=out, unit=3, template_frames=5, z_smooth_s=0.1, no_qc=True), log=logs.append
    )
    record = json.loads((out / "run.json").read_text())
    pp = record["pixel_params"]
    assert (pp["max_shift_px"], pp["max_shift_z_planes"]) == (2, 2)  # 8 px cubes: 8 // 4; 4 planes: 4 // 2
    assert (pp["max_shift_um"], pp["max_shift_z_um"]) == (1.0, 2.0) and record["params"]["max_shift_um"] is None
    assert any("(from the cube size)" in line for line in logs)


def test_correct_volumes_end_to_end(mesc, tmp_path):
    out = tmp_path / "cubes"
    p = CorrectParams(
        file=mesc,
        out=out,
        unit=3,
        max_shift_um=0.5,
        refine_um=0.5,
        max_shift_z_um=1.0,
        template_frames=5,
        z_smooth_s=0.1,
        avg_s=0.1,
    )
    logs = []
    summary = run_correct(p, log=logs.append)
    assert (summary["n_volumes"], summary["n_planes"], summary["n_cubes"], summary["n_warmup"]) == (16, 4, 2, 1)
    assert summary["n_valid"] + summary["n_fast_motion"] == 15
    data, meta, attrs = read_tile_image(out / "roi_01.ome.zarr")
    assert data.shape == (16, 4, 8, 8) and [a["name"] for a in meta["axes"]] == ["t", "z", "y", "x"]
    assert meta["coordinateTransformations"][0][0]["scale"] == [0.05, 1.0, 0.5, 0.5] and attrs["roi"] == 1
    assert read_tile_image(out / "roi_02_avg.ome.zarr")[0].shape == (8, 4, 8, 8)
    assert read_tile_image(out / "roi_02_mean.ome.zarr")[0].shape == (4, 8, 8)
    record = json.loads((out / "run.json").read_text())
    assert record["input"]["method"] == "multiROIMultiCube" and record["stimulation"].startswith("WARNING")
    volumes = (out / "volumes.csv").read_text().splitlines()
    assert len(volumes) == 17 and volumes[1].split(",")[3] == "1" and volumes[2].split(",")[3] == "0"
    assert (out / "planes.csv").read_text().count("\n") == 65
    assert (out / "qc.png").is_file()
