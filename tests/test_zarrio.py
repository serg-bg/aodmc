import os

import numpy as np

from aodmc.zarrio import TileImage, read_tile_image


def test_tile_image_round_trip(tmp_path):
    frames = np.random.default_rng(0).integers(0, 4000, size=(25, 16, 12)).astype(np.uint16)
    path = tmp_path / "roi_01.ome.zarr"
    img = TileImage(path, 25, (16, 12), 0.08, (0.1, 0.1), shard_frames=10, name="roi_01", attrs={"roi": 1})
    img.write(10, frames[10:20])
    img.write(0, frames[:10])
    img.write(20, frames[20:])
    data, meta, attrs = read_tile_image(path)
    assert data.shape == (25, 16, 12) and data.dtype == np.uint16
    assert np.array_equal(np.asarray(data), frames)
    assert [a["name"] for a in meta["axes"]] == ["t", "y", "x"]
    assert meta["coordinateTransformations"][0][0]["scale"] == [0.08, 0.1, 0.1]
    assert attrs == {"roi": 1}
    assert sum(len(fs) for _, _, fs in os.walk(path)) <= 6  # 3 shards plus metadata, not 25 chunk files


def test_plane_image_round_trip(tmp_path):
    from aodmc.zarrio import write_plane_image

    img = np.random.default_rng(1).integers(0, 4000, size=(16, 12)).astype(np.uint16)
    path = tmp_path / "roi_01_mean.ome.zarr"
    write_plane_image(path, img, (0.1, 0.13), name="roi_01_mean", attrs={"roi": 1})
    data, meta, attrs = read_tile_image(path)
    assert np.array_equal(np.asarray(data), img)
    assert [a["name"] for a in meta["axes"]] == ["y", "x"]
    assert meta["coordinateTransformations"][0][0]["scale"] == [0.13, 0.1]
    assert attrs == {"roi": 1}
