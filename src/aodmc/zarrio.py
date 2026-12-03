"""OME-Zarr output (NGFF 0.5 on zarr v3): one (t, y, x) image per tile, filled block by block.

Frames are chunked one per chunk and grouped into shards so that a 10-minute
recording produces a few hundred files instead of tens of thousands.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr
from ome_zarr.io import parse_url
from ome_zarr.reader import Reader
from ome_zarr.writer import write_multiscales_metadata

AXES = "tyx"
UNITS = {"t": "second", "y": "micrometer", "x": "micrometer"}


class TileImage:
    """A uint16 (t, y, x) OME-Zarr image; create, then `write` frame blocks in any order."""

    def __init__(
        self,
        path: Path,
        n_frames: int,
        shape: tuple[int, int],
        frame_interval_s: float,
        pixel_size_um: tuple[float, float],
        shard_frames: int,
        name: str,
        attrs: dict,
    ):
        if path.exists():
            raise FileExistsError(path)
        if shard_frames < 1:
            raise ValueError("shard_frames must be >= 1")
        self.path = path
        H, W = shape
        loc = parse_url(str(path), mode="w")
        self.group = zarr.group(store=loc.store)
        px, py = pixel_size_um
        write_multiscales_metadata(
            self.group,
            datasets=[
                {"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [frame_interval_s, py, px]}]}
            ],
            axes=AXES,
            axes_units=UNITS,
            name=name,
        )
        self.group.attrs["aodmc"] = attrs
        self.array = self.group.create_array(
            "s0",
            shape=(n_frames, H, W),
            chunks=(1, H, W),
            shards=(min(shard_frames, n_frames), H, W),
            dtype="uint16",
        )

    def write(self, i0: int, block: np.ndarray) -> None:
        if block.dtype != np.uint16:
            raise TypeError(f"expected uint16 frames, got {block.dtype}")
        self.array[i0 : i0 + len(block)] = block

    def finish(self) -> None:
        pass


def write_plane_image(
    path: Path, image: np.ndarray, pixel_size_um: tuple[float, float], name: str, attrs: dict
) -> None:
    """A single uint16 (y, x) OME-Zarr image, e.g. a mean over the recording."""
    if path.exists():
        raise FileExistsError(path)
    if image.ndim != 2 or image.dtype != np.uint16:
        raise TypeError(f"expected a uint16 (y, x) image, got {image.dtype} {image.shape}")
    loc = parse_url(str(path), mode="w")
    group = zarr.group(store=loc.store)
    px, py = pixel_size_um
    write_multiscales_metadata(
        group,
        datasets=[{"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [py, px]}]}],
        axes="yx",
        axes_units={"y": "micrometer", "x": "micrometer"},
        name=name,
    )
    group.attrs["aodmc"] = attrs
    group.create_array("s0", shape=image.shape, chunks=image.shape, dtype="uint16")[:] = image


def read_tile_image(path: Path) -> tuple[np.ndarray, dict, dict]:
    """(data as a lazy dask array, OME multiscales metadata, aodmc attrs) via the ome-zarr reader."""
    nodes = list(Reader(parse_url(str(path), mode="r"))())
    if not nodes:
        raise ValueError(f"{path} holds no OME-Zarr image")
    node = nodes[0]
    attrs = dict(zarr.open_group(str(path), mode="r").attrs).get("aodmc", {})
    return node.data[0], node.metadata, attrs


# ------------------------------------------------------------------ volumes

VOLUME_AXES = "tzyx"
VOLUME_UNITS = {"t": "second", "z": "micrometer", "y": "micrometer", "x": "micrometer"}


class VolumeImage:
    """A uint16 (t, z, y, x) OME-Zarr image; create, then `write` volume blocks in any order."""

    def __init__(
        self,
        path: Path,
        n_volumes: int,
        shape: tuple[int, int, int],
        volume_interval_s: float,
        voxel_size_um: tuple[float, float, float],
        shard_volumes: int,
        name: str,
        attrs: dict,
    ):
        if path.exists():
            raise FileExistsError(path)
        if shard_volumes < 1:
            raise ValueError("shard_volumes must be >= 1")
        self.path = path
        Z, H, W = shape
        px, py, pz = voxel_size_um
        loc = parse_url(str(path), mode="w")
        self.group = zarr.group(store=loc.store)
        write_multiscales_metadata(
            self.group,
            datasets=[
                {
                    "path": "s0",
                    "coordinateTransformations": [{"type": "scale", "scale": [volume_interval_s, pz, py, px]}],
                }
            ],
            axes=VOLUME_AXES,
            axes_units=VOLUME_UNITS,
            name=name,
        )
        self.group.attrs["aodmc"] = attrs
        self.array = self.group.create_array(
            "s0",
            shape=(n_volumes, Z, H, W),
            chunks=(1, Z, H, W),
            shards=(min(shard_volumes, n_volumes), Z, H, W),
            dtype="uint16",
        )

    def write(self, i0: int, block: np.ndarray) -> None:
        if block.dtype != np.uint16:
            raise TypeError(f"expected uint16 volumes, got {block.dtype}")
        self.array[i0 : i0 + len(block)] = block

    def finish(self) -> None:
        pass


def write_volume_image(
    path: Path, image: np.ndarray, voxel_size_um: tuple[float, float, float], name: str, attrs: dict
) -> None:
    """A single uint16 (z, y, x) OME-Zarr image, e.g. a mean volume over the recording."""
    if path.exists():
        raise FileExistsError(path)
    if image.ndim != 3 or image.dtype != np.uint16:
        raise TypeError(f"expected a uint16 (z, y, x) image, got {image.dtype} {image.shape}")
    px, py, pz = voxel_size_um
    loc = parse_url(str(path), mode="w")
    group = zarr.group(store=loc.store)
    write_multiscales_metadata(
        group,
        datasets=[{"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [pz, py, px]}]}],
        axes="zyx",
        axes_units={"z": "micrometer", "y": "micrometer", "x": "micrometer"},
        name=name,
    )
    group.attrs["aodmc"] = attrs
    group.create_array("s0", shape=image.shape, chunks=image.shape, dtype="uint16")[:] = image
