"""Output names, z-projections and the block fan-out adapters."""

import numpy as np
import pytest
import tifffile

import aodmc.output as output_mod
from aodmc.mesc import MescError
from aodmc.output import Fanout, TiffMovie, ZProjected, output_plan, project, read_movie, write_still


def test_project_mean_uses_the_valid_plane_range_and_max_all_planes():
    block = np.zeros((2, 4, 1, 1), np.uint16)
    block[0, :, 0, 0] = [100, 200, 300, 0]  # plane 3 left the cube
    block[1, :, 0, 0] = [0, 10, 20, 30]  # plane 0 left the cube
    z_range = np.array([[0, 3], [1, 4]])
    assert project(block, "mean", z_range)[:, 0, 0].tolist() == [200, 20]
    assert project(block, "mean")[:, 0, 0].tolist() == [150, 15]
    assert project(block, "max")[:, 0, 0].tolist() == [300, 30]
    assert project(block, "mean").dtype == np.uint16
    with pytest.raises(ValueError, match="expected"):
        project(block[0], "mean")
    with pytest.raises(ValueError, match="unknown projection"):
        project(block, "median")


def test_output_plan_names():
    plan = output_plan([1, 2], "zarr", avg=False, z_project=None, n=10, n_bins=None, shape=(8, 8))
    assert sorted(plan.values()) == [
        "roi_01.ome.zarr",
        "roi_01_mean.ome.zarr",
        "roi_02.ome.zarr",
        "roi_02_mean.ome.zarr",
    ]
    plan = output_plan([3], "zarr", avg=True, z_project="max", n=16, n_bins=8, shape=(4, 8, 8))
    assert plan[(3, "avg_zmax")] == "roi_03_avg_zmax.ome.zarr" and plan[(3, "zmax")] == "roi_03_zmax.ome.zarr"
    assert len(plan) == 6
    with pytest.raises(MescError, match="unknown z projection"):
        output_plan([1], "zarr", False, "median", n=1, n_bins=None, shape=(8, 8))
    with pytest.raises(MescError, match="unknown output format"):
        output_plan([1], "hdf5", False, None, n=1, n_bins=None, shape=(8, 8))


def test_tiff_names_follow_the_size(monkeypatch):
    plan = output_plan([1], "tiff", avg=True, z_project="mean", n=16, n_bins=8, shape=(4, 8, 8))
    assert plan[(1, "")] == "roi_01.tif" and plan[(1, "avg_zmean")] == "roi_01_avg_zmean.tif"
    monkeypatch.setattr(output_mod, "IMAGEJ_MAX_BYTES", 16 * 4 * 8 * 8 * 2 - 1)  # only the full movie exceeds it
    plan = output_plan([1], "tiff", avg=True, z_project="mean", n=16, n_bins=8, shape=(4, 8, 8))
    assert plan[(1, "")] == "roi_01.ome.tif" and plan[(1, "avg")] == "roi_01_avg.tif"
    assert plan[(1, "zmean")] == "roi_01_zmean.tif"


def test_tiff_movie_is_an_imagej_hyperstack(tmp_path):
    data = np.random.default_rng(0).integers(0, 4000, (7, 4, 8, 16), dtype=np.uint16)
    m = TiffMovie(tmp_path / "v.tif", 7, (4, 8, 16), 0.05, (0.5, 0.5, 2.0))
    for v0 in range(0, 7, 3):
        m.write(v0, data[v0 : v0 + 3])
    m.finish()
    with tifffile.TiffFile(tmp_path / "v.tif") as t:
        s, ij = t.series[0], t.imagej_metadata
        assert t.is_imagej and s.axes == "TZYX" and s.shape == (7, 4, 8, 16) and np.array_equal(t.asarray(), data)
        assert (ij["frames"], ij["slices"], ij["finterval"], ij["spacing"], ij["unit"]) == (7, 4, 0.05, 2.0, "um")
        assert t.pages[0].tags["XResolution"].value == (2, 1)  # 1 / 0.5 px per um
    d2 = data.reshape(-1, 8, 16)[:10]
    m = TiffMovie(tmp_path / "m.tif", 10, (8, 16), 0.08, (0.1, 0.1))
    m.write(0, d2[:4])
    m.write(4, d2[4:])
    m.finish()
    with tifffile.TiffFile(tmp_path / "m.tif") as t:
        ij = t.imagej_metadata
        assert t.series[0].axes == "TYX" and ij["frames"] == 10 and ij.get("slices") is None
        assert ij["finterval"] == 0.08 and np.array_equal(t.asarray(), d2)
        num, den = t.pages[0].tags["XResolution"].value
        assert abs(num / den - 10) < 1e-6
    r = read_movie(tmp_path / "v.tif")
    assert r.shape == (7, 4, 8, 16) and np.array_equal(r[np.array([1, 6])], data[[1, 6]])
    r.close()
    r = read_movie(tmp_path / "m.tif")
    assert r.shape == (10, 8, 16) and np.array_equal(r[np.array([0, 9])], d2[[0, 9]])
    r.close()


def test_tiff_movie_falls_back_to_ome_bigtiff(tmp_path, monkeypatch):
    monkeypatch.setattr(output_mod, "IMAGEJ_MAX_BYTES", 0)
    data = np.arange(3 * 2 * 4 * 4, dtype=np.uint16).reshape(3, 2, 4, 4)
    m = TiffMovie(tmp_path / "v.ome.tif", 3, (2, 4, 4), 0.5, (1.0, 1.0, 3.0))
    assert m.ome
    m.write(0, data[:2])
    m.write(2, data[2:])
    m.finish()
    with tifffile.TiffFile(tmp_path / "v.ome.tif") as t:
        assert t.is_ome and t.is_bigtiff and t.series[0].axes == "TZYX" and np.array_equal(t.asarray(), data)
        assert 'PhysicalSizeZ="3' in t.ome_metadata and 'TimeIncrement="0.5' in t.ome_metadata
    r = read_movie(tmp_path / "v.ome.tif")
    assert np.array_equal(r[np.array([2])], data[2:])
    r.close()


def test_tiff_movie_rejects_bad_blocks(tmp_path):
    m = TiffMovie(tmp_path / "a.tif", 4, (8, 8), 0.1, (1.0, 1.0))
    with pytest.raises(ValueError, match="in order"):
        m.write(2, np.zeros((2, 8, 8), np.uint16))
    with pytest.raises(ValueError, match="shape"):
        m.write(0, np.zeros((2, 8, 4), np.uint16))
    with pytest.raises(TypeError):
        m.write(0, np.zeros((2, 8, 8), np.float32))
    m.write(0, np.zeros((2, 8, 8), np.uint16))
    with pytest.raises(ValueError, match="2 of 4 frames were written"):
        m.finish()
    with pytest.raises(FileExistsError):
        TiffMovie(tmp_path / "a.tif", 4, (8, 8), 0.1, (1.0, 1.0))


def test_write_still_tiff(tmp_path):
    img = np.arange(64, dtype=np.uint16).reshape(8, 8)
    write_still("tiff", tmp_path / "m.tif", img, (0.5, 0.5), "m", {})
    with tifffile.TiffFile(tmp_path / "m.tif") as t:
        assert t.is_imagej and np.array_equal(t.asarray(), img) and t.imagej_metadata["unit"] == "um"
    vol = np.arange(128, dtype=np.uint16).reshape(2, 8, 8)
    write_still("tiff", tmp_path / "v.tif", vol, (0.5, 0.5, 2.0), "v", {})
    with tifffile.TiffFile(tmp_path / "v.tif") as t:
        assert t.series[0].axes == "ZYX" and t.imagej_metadata["spacing"] == 2.0 and t.imagej_metadata["slices"] == 2
    with pytest.raises(FileExistsError):
        write_still("tiff", tmp_path / "v.tif", vol, (0.5, 0.5, 2.0), "v", {})


def test_fanout_and_zprojected_forward_blocks():
    class Sink:
        def __init__(self):
            self.calls, self.done = [], False

        def write(self, i0, block):
            self.calls.append((i0, block.shape))

        def finish(self):
            self.done = True

    a, b = Sink(), Sink()
    fan = Fanout(a, ZProjected(b, "max"))
    fan.write(4, np.zeros((3, 2, 5, 6), np.uint16))
    fan.finish()
    assert a.calls == [(4, (3, 2, 5, 6))] and b.calls == [(4, (3, 5, 6))] and a.done and b.done
