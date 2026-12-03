"""TIFF stacks as input: the frame reader, the geometry checks, and both pipelines end to end."""

import json

import numpy as np
import pytest
import tifffile

from aodmc.cli import main
from aodmc.correct import CorrectParams, run_correct
from aodmc.mesc import MescError
from aodmc.source import TiffFrames, TiffGeometry, open_source
from aodmc.zarrio import read_tile_image


def _counts(rng, shape):
    return (rng.poisson(50, size=shape) + 300).astype(np.uint16)


@pytest.fixture
def movie(tmp_path):
    """12 frames of 8x16 px: two 8x8 tiles side by side."""
    data = _counts(np.random.default_rng(1), (12, 8, 16))
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, data)
    return path, data


@pytest.fixture
def hyperstack(tmp_path):
    """ImageJ hyperstack of 16 volumes x 4 planes of 8x16 px: two 8x8 cubes side by side."""
    data = _counts(np.random.default_rng(2), (16, 4, 8, 16))
    path = tmp_path / "volumes.tif"
    tifffile.imwrite(path, data, imagej=True, metadata={"axes": "TZYX"})
    return path, data


def test_tiff_frames_index_like_a_dataset(movie, hyperstack):
    path, data = movie
    with TiffFrames(path) as f:
        assert f.shape == (12, 8, 16) and len(f) == 12 and f.dtype == np.uint16 and f.planes_in_file is None
        assert np.array_equal(f[3], data[3]) and np.array_equal(f[-1], data[-1])
        assert np.array_equal(f[2:7], data[2:7]) and np.array_equal(f[10:20], data[10:])  # past the end clamps
        assert f[5:6].shape == (1, 8, 16) and f[7:7].shape == (0, 8, 16)
        with pytest.raises(IndexError):
            f[12]
    path, data = hyperstack
    with TiffFrames(path) as f:
        assert f.shape == (64, 8, 16) and f.planes_in_file == 4
        assert np.array_equal(f[10:14], data.reshape(64, 8, 16)[10:14])


def test_tiff_rejects_what_it_cannot_use(tmp_path, movie, hyperstack):
    rng = np.random.default_rng(3)
    tifffile.imwrite(tmp_path / "f32.tif", rng.random((4, 8, 16), dtype=np.float32), photometric="minisblack")
    with TiffFrames(tmp_path / "f32.tif") as f, pytest.raises(MescError, match="fractional"):
        f[0:2]
    whole = _counts(rng, (4, 8, 16)).astype(np.float32)  # MESc exports counts as float32
    tifffile.imwrite(tmp_path / "whole.tif", whole, photometric="minisblack")
    with TiffFrames(tmp_path / "whole.tif") as f:
        assert np.array_equal(f[1:3], whole[1:3]) and f[0].dtype == np.float32
    tifffile.imwrite(tmp_path / "cplx.tif", np.zeros((4, 8, 16), dtype=np.complex64), photometric="minisblack")
    with pytest.raises(MescError, match="complex64"):
        TiffFrames(tmp_path / "cplx.tif")
    tifffile.imwrite(tmp_path / "rgb.tif", rng.integers(0, 255, (3, 8, 16, 3), dtype=np.uint8), photometric="rgb")
    with pytest.raises(MescError, match="grayscale"):
        TiffFrames(tmp_path / "rgb.tif")
    tifffile.imwrite(tmp_path / "one.tif", _counts(rng, (8, 16)))
    with pytest.raises(MescError, match="stack of frames"):
        TiffFrames(tmp_path / "one.tif")
    g = TiffGeometry(pixel_um=0.1, frame_s=0.08)
    three = TiffGeometry(pixel_um=0.1, frame_s=0.08, tiles=3)
    with pytest.raises(MescError, match="does not split into 3 equal tiles"), open_source(movie[0], tiff=three):
        pass
    five = TiffGeometry(pixel_um=0.1, frame_s=0.08, slices=5, z_step_um=1.0)
    with pytest.raises(MescError, match="do not divide into volumes of 5 planes"), open_source(movie[0], tiff=five):
        pass
    unpaired = TiffGeometry(pixel_um=0.1, frame_s=0.08, slices=4)
    with pytest.raises(MescError, match="go together"), open_source(movie[0], tiff=unpaired):
        pass
    with pytest.raises(MescError, match="pass --slices 4"), open_source(hyperstack[0], tiff=g):
        pass
    with pytest.raises(MescError, match="give its geometry"), open_source(movie[0]):
        pass


def test_mesc_file_rejects_tiff_geometry(mesc):
    plain = TiffGeometry(pixel_um=0.1, frame_s=0.08)
    with pytest.raises(MescError, match="TIFF geometry options do not apply"), open_source(mesc, unit=0, tiff=plain):
        pass


def test_correct_tiff_movie_end_to_end(movie, tmp_path):
    path, _ = movie
    out = tmp_path / "out"
    geometry = TiffGeometry(pixel_um=0.1, frame_s=0.08, tiles=2)
    p = CorrectParams(file=path, out=out, unit=0, max_shift_um=0.3, refine_um=0.1, template_frames=4, tiff=geometry)
    logs = []
    summary = run_correct(p, log=logs.append)
    assert summary["n_frames"] == 12 and summary["n_stim"] == 0 and summary["n_valid"] + summary["n_fast_motion"] == 12
    (warning,) = [line for line in logs if line.startswith("WARNING")]
    assert "TIFF stack carries no stimulation record" in warning
    record = json.loads((out / "run.json").read_text())
    assert record["input"]["tiff"] == {"pixel_um": 0.1, "frame_s": 0.08, "tiles": 2, "slices": None, "z_step_um": None}
    assert record["input"]["unit"] == "movie.tif" and record["input"]["method"] == "multiROIChessBoard"
    assert record["stimulation"] == warning and record["input"]["date_utc"] == ""
    assert [t["cols"] for t in record["tiles"]] == [[0, 8], [8, 16]] and record["tiles"][0]["center_um"] is None
    tile, meta, _ = read_tile_image(out / "roi_02.ome.zarr")
    assert tile.shape == (12, 8, 8) and meta["coordinateTransformations"][0][0]["scale"] == [0.08, 0.1, 0.1]
    assert (out / "qc.png").is_file()  # the QC figure reopened the TIFF for the uncorrected means
    assert "tifffile" in record["versions"]


def test_correct_tiff_volumes_end_to_end(hyperstack, tmp_path):
    path, _ = hyperstack
    out = tmp_path / "cubes"
    geometry = TiffGeometry(pixel_um=0.5, frame_s=0.0125, tiles=2, slices=4, z_step_um=1.0)
    p = CorrectParams(
        file=path,
        out=out,
        unit=0,
        max_shift_um=0.5,
        refine_um=0.5,
        max_shift_z_um=1.0,
        template_frames=5,
        z_smooth_s=0.1,
        avg_s=0.1,
        tiff=geometry,
    )
    summary = run_correct(p, log=lambda line: None)
    assert (summary["n_volumes"], summary["n_planes"], summary["n_cubes"], summary["n_warmup"]) == (16, 4, 2, 1)
    volume, meta, _ = read_tile_image(out / "roi_01.ome.zarr")
    assert volume.shape == (16, 4, 8, 8) and meta["coordinateTransformations"][0][0]["scale"] == [0.05, 1.0, 0.5, 0.5]
    record = json.loads((out / "run.json").read_text())
    assert record["input"]["method"] == "multiROIMultiCube" and record["input"]["tiff"]["slices"] == 4
    assert record["input"]["volume_interval_s"] == 0.05 and record["input"]["plane_interval_s"] == 0.0125
    assert (out / "qc.png").is_file()


def test_cli_tiff_options(movie, tmp_path, capsys):
    path, _ = movie
    assert main(["info", str(path)]) == 0
    assert "shape 12x8x16" in capsys.readouterr().out
    base = [
        "correct",
        str(path),
        "--out",
        str(tmp_path / "cli"),
        "--no-qc",
        "--max-shift-um",
        "0.3",
        "--refine-um",
        "0.1",
    ]
    assert main(base) == 2
    assert "needs --pixel-um and --frame-s" in capsys.readouterr().err
    assert main(base + ["--pixel-um", "0.1", "--frame-s", "0.08", "--tiles", "2", "--template-frames", "4"]) == 0
    assert (tmp_path / "cli" / "roi_02.ome.zarr").is_dir()
    assert main(base + ["--pixel-um", "0.1", "--frame-s", "0.08", "--unit", "3", "--overwrite"]) == 2
    assert "--unit applies to MESc files" in capsys.readouterr().err
    assert main(base + ["--pixel-um", "0.1", "--frame-s", "0.08", "--tiles", "0", "--overwrite"]) == 2
    assert "--tiles must be at least 1" in capsys.readouterr().err


def test_cli_mesc_still_needs_a_unit(mesc, tmp_path, capsys):
    assert main(["correct", str(mesc), "--out", str(tmp_path / "x"), "--no-qc"]) == 2
    assert "--unit N is required" in capsys.readouterr().err
    assert main(["correct", str(mesc), "--out", str(tmp_path / "x"), "--unit", "0", "--tiles", "2"]) == 2
    assert "--tiles apply to TIFF stacks" in capsys.readouterr().err
