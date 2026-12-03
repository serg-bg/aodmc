"""--format tiff: the same corrected data as the zarr output, in ImageJ hyperstack TIFFs that the QC can read."""

import json

import numpy as np
import tifffile

from aodmc.cli import main
from aodmc.correct import CorrectParams, run_correct
from aodmc.output import read_movie
from aodmc.zarrio import read_tile_image


def _run(mesc, out, fmt, **kw):
    params = {"max_shift_um": 0.3, "refine_um": 0.1, "template_frames": 4}
    params.update(kw)
    return run_correct(CorrectParams(file=mesc, out=out, format=fmt, **params), log=lambda line: None)


def _zarr(path):
    return np.asarray(read_tile_image(path)[0])


def test_tiff_output_matches_zarr_for_tiles(mesc, tmp_path):
    _run(mesc, tmp_path / "z", "zarr", unit=0, avg_s=0.16, no_qc=True)
    _run(mesc, tmp_path / "t", "tiff", unit=0, avg_s=0.16)  # the QC figure reads the TIFF outputs
    for kind in ("", "_avg"):
        with tifffile.TiffFile(tmp_path / "t" / f"roi_01{kind}.tif") as t:
            assert t.is_imagej and t.series[0].axes == "TYX"
            assert np.array_equal(t.asarray(), _zarr(tmp_path / "z" / f"roi_01{kind}.ome.zarr"))
    mean = tifffile.imread(tmp_path / "t" / "roi_02_mean.tif")
    assert mean.shape == (8, 8) and np.array_equal(mean, _zarr(tmp_path / "z" / "roi_02_mean.ome.zarr"))
    record = json.loads((tmp_path / "t" / "run.json").read_text())
    assert record["params"]["format"] == "tiff" and {"roi_01.tif", "roi_01_avg.tif", "roi_02_mean.tif"} <= set(
        record["outputs"]
    )
    assert (tmp_path / "t" / "qc.png").is_file()
    (tmp_path / "t" / "qc.png").unlink()
    assert main(["qc", str(tmp_path / "t")]) == 0 and (tmp_path / "t" / "qc.png").is_file()


def test_tiff_output_for_volumes_with_projection(mesc, tmp_path):
    kw = {
        "unit": 3,
        "max_shift_um": 0.5,
        "refine_um": 0.5,
        "max_shift_z_um": 1.0,
        "template_frames": 5,
        "z_smooth_s": 0.1,
        "avg_s": 0.1,
        "z_project": "max",
    }
    _run(mesc, tmp_path / "z", "zarr", no_qc=True, **kw)
    _run(mesc, tmp_path / "t", "tiff", **kw)
    with tifffile.TiffFile(tmp_path / "t" / "roi_01.tif") as t:
        ij = t.imagej_metadata
        assert t.series[0].axes == "TZYX" and (ij["frames"], ij["slices"], ij["spacing"]) == (16, 4, 1.0)
        assert abs(ij["finterval"] - 0.05) < 1e-9
        assert np.array_equal(t.asarray(), _zarr(tmp_path / "z" / "roi_01.ome.zarr"))
    for name in ("roi_01_zmax", "roi_01_avg_zmax", "roi_02_mean_zmax", "roi_02_mean", "roi_02_avg"):
        assert np.array_equal(
            tifffile.imread(tmp_path / "t" / f"{name}.tif"), _zarr(tmp_path / "z" / f"{name}.ome.zarr")
        ), name
    assert (tmp_path / "t" / "qc.png").is_file()
    r = read_movie(tmp_path / "t" / "roi_01.tif")
    assert r.shape == (16, 4, 8, 8)
    r.close()


def test_cli_format_flag(mesc, tmp_path):
    out = tmp_path / "cli"
    args = ["correct", str(mesc), "--unit", "0", "--out", str(out), "--format", "tiff", "--no-qc"]
    assert main(args + ["--max-shift-um", "0.3", "--refine-um", "0.1", "--template-frames", "4"]) == 0
    assert (
        (out / "roi_01.tif").is_file() and (out / "roi_01_mean.tif").is_file() and not (out / "roi_01_avg.tif").exists()
    )
