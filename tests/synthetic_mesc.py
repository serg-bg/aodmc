"""A small MESc-like HDF5 file with the attributes the reader relies on."""

import json
from pathlib import Path

import h5py
import numpy as np


def _s(text: str) -> np.ndarray:
    """MESc stores strings as null-terminated uint8 arrays."""
    return np.frombuffer(text.encode() + b"\x00", dtype=np.uint8)


def new_mesc(path: Path) -> h5py.File:
    f = h5py.File(path, "w")
    f.attrs["Vendor"] = _s("Femtonics Ltd.")
    f.attrs["CreationTime"], f.attrs["VecMSessionsSize"] = np.array([1791759208.0]), np.array([1], np.uint64)
    return f


def write_unit(f, unit, method, n, h, w, *, cubes, edge_px, px, slices=None, dz=1.0, tstep_ms=100.0, curve=None):
    """One multi-ROI unit: `cubes` boxes of edge_px side by side along x, filled with noise around the offset.

    `curve` = (name, delta_ms, idx_next_sample, values) adds one run-length-encoded curve.
    """
    g = f.create_group(f"/MSession_0/MUnit_{unit}")
    a = g.attrs
    a["MethodTypeDebugString"], a["ImageRoleDebugString"], a["Comment"] = _s(method), _s("measurement"), _s("")
    a["ZDim"], a["YDim"], a["XDim"] = (np.array([v], np.uint64) for v in (n, h, w))
    a["VecChannelsSize"], a["Channel_0_Name"] = np.array([1], np.uint64), _s("UG")
    a["Channel_0_Conversion_ConversionLinearOffset"] = np.array([-1666.0])
    a["Channel_0_Conversion_ConversionLinearScale"] = np.array([1.0])
    a["MeasurementDatePosix"] = np.array([1791759208], np.uint64)
    a["TStepInMs"], a["T0InMs"] = np.array([tstep_ms]), np.array([0.0])
    a["MeasurementLengthInMs"] = np.array([tstep_ms * (n if slices is None else n // slices)])
    rng = np.random.default_rng(unit)
    g.create_dataset("Channel_0", data=rng.integers(1666, 2200, size=(n, h, w)).astype(np.uint16))
    maps = [
        {
            "roiIndex": i + 1,
            "lowerLeftFramePix": [i * edge_px + 1, 1],
            "upperRightFramePix": [(i + 1) * edge_px, edge_px],
        }
        for i in range(cubes)
    ]
    a["BreakViewJSON"] = _s(json.dumps({"measurementROIMaps": maps}))
    contours = [[[10 * i, 10 * i + 20, 10 * i + 20, 10 * i], [0, 0, 20, 20], [-100.0 * i] * 4] for i in range(cubes)]
    a["CoordinateMapJSON"] = _s(json.dumps({"maps": [{"contours": contours}], "mainPatternMapIdx": 1}))
    pat = {"pixelSizeX": px, "pixelSizeY": px}
    if slices is None:
        pat["edgeSize"] = edge_px * px
    else:
        pat.update(xySize=edge_px * px, zSize=slices * dz, voxelSizeZ=dz)
        a["Slices"] = np.array([slices], np.uint16)
        a["MinZ"], a["MaxZ"] = np.array([-slices * dz / 2]), np.array([slices * dz / 2])
    proto = {"protocol": {"scanners": {"mainPatternIndex": 2}}, "scanPatterns": {"patterns": [{}, pat]}}
    a["MultiROIProtocolJSON"] = _s(json.dumps(proto))
    if curve is not None:
        name, delta, idx, val = curve
        c = g.create_group("Curve_0")
        c.attrs["Name"], c.attrs["CurveDataYTypeDebugString"] = _s(name), _s("YLocationRLE")
        c.attrs["CurveDataXRawDelta"], c.attrs["CurveDataXRawX0"] = np.array([delta]), np.array([0.0])
        c.create_dataset("CurveDataYIdxNextSample", data=np.array(idx, np.int64))
        c.create_dataset("CurveDataYRawData", data=np.array(val, float))
