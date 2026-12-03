"""MESc reader on the synthetic file, plus a real multi-cube recording when AODMC_REAL_MESC points to it."""

import os
from pathlib import Path

import numpy as np
import pytest
from synthetic_mesc import new_mesc, write_unit

from aodmc.cli import main
from aodmc.correct import CorrectParams, _stim_mask
from aodmc.mesc import MescError, open_mesc, read_unit

REAL = Path(os.environ.get("AODMC_REAL_MESC", "real_multicube.mesc"))


def test_chessboard_unit_reads_as_before(mesc):
    with open_mesc(mesc) as f:
        u = read_unit(f, 0, 0)
    assert u.is_chessboard and not u.is_multicube
    assert (u.slices, u.n_volumes, u.volume_interval_s, u.z_step_um, u.z_range_um) == (None,) * 5
    assert u.n_frames == 10 and u.frame_interval_s == pytest.approx(0.08) and u.pixel_size_um == (0.1, 0.1)
    assert [t.shape for t in u.tiles] == [(8, 8), (8, 8)] and u.stim_runs is None and u.curves == []
    with pytest.raises(MescError, match="not a multi-cube unit"):
        u.volume_times_s()


def test_multicube_unit_geometry_and_timing(mesc):
    with open_mesc(mesc) as f:
        u = read_unit(f, 0, 1, stim_curve="DiI1")
    assert u.is_multicube and (u.n_frames, u.slices, u.n_volumes) == (12, 3, 4)
    assert u.volume_interval_s == pytest.approx(0.03) and u.frame_interval_s == pytest.approx(0.01)
    assert u.pixel_size_um == (0.5, 0.5) and u.z_step_um == 1.0 and u.z_range_um == (-1.5, 1.5)
    assert [t.cols for t in u.tiles] == [(0, 6), (6, 12)] and [t.rows for t in u.tiles] == [(0, 6), (0, 6)]
    assert [t.center_um[2] for t in u.tiles] == [0.0, -100.0]
    assert np.allclose(u.frame_times_s(), np.arange(12) * 0.01)
    assert np.allclose(u.volume_times_s(), [0.0, 0.03, 0.06, 0.09])
    assert u.curves == ["DiI1"] and u.stim_runs == []  # the curve exists but never leaves zero


def test_missing_curve_gives_none(mesc):
    with open_mesc(mesc) as f:
        assert read_unit(f, 0, 1).stim_runs is None  # default name OptoLED is absent in unit 1


def test_pulses_map_to_planes(mesc):
    with open_mesc(mesc) as f:
        u = read_unit(f, 0, 2)
    (run,) = u.stim_runs
    assert (run.first_frame, run.last_frame) == (2, 4)  # planes 2..4 overlap 25 to 45 ms at 10 ms per plane
    assert run.start_s == pytest.approx(0.025) and run.end_s == pytest.approx(0.045)
    assert int(u.stim_mask().sum()) == 3


def test_bad_multicube_geometry_is_refused(tmp_path):
    with new_mesc(tmp_path / "bad.mesc") as f:
        write_unit(f, 0, "multiROIMultiCube", 10, 6, 12, cubes=2, edge_px=6, px=0.5, slices=3)  # 10 planes / 3
        write_unit(f, 1, "multiROIMultiCube", 12, 6, 12, cubes=2, edge_px=6, px=0.5, slices=3)
        f["/MSession_0/MUnit_1"].attrs["Slices"] = np.array([4], np.uint16)  # 4 x 1 um != zSize 3 um
    with open_mesc(tmp_path / "bad.mesc") as f:
        with pytest.raises(MescError, match="do not divide into volumes"):
            read_unit(f, 0, 0)
        with pytest.raises(MescError, match="do not match the 3.0 µm cube depth"):
            read_unit(f, 0, 1)


def test_stim_mask_falls_back_with_a_warning(mesc, tmp_path):
    with open_mesc(mesc) as f:
        absent, flat, pulsed = read_unit(f, 0, 1), read_unit(f, 0, 1, "DiI1"), read_unit(f, 0, 2)
    logs = []
    mask, note = _stim_mask(absent, CorrectParams(file=mesc, out=tmp_path, unit=1), logs.append)
    assert not mask.any() and logs == [note] and note.startswith("WARNING")
    assert "no curve named 'OptoLED'" in note and "curves in this unit: DiI1" in note
    mask, note = _stim_mask(flat, CorrectParams(file=mesc, out=tmp_path, unit=1, stim_curve="DiI1"), logs.append)
    assert not mask.any() and "flat" in note and len(logs) == 2
    mask, note = _stim_mask(pulsed, CorrectParams(file=mesc, out=tmp_path, unit=2), logs.append)
    assert int(mask.sum()) == 3 and note == "curve 'OptoLED': 1 runs, 3 frames masked" and len(logs) == 2
    mask, note = _stim_mask(pulsed, CorrectParams(file=mesc, out=tmp_path, unit=2, no_stim_mask=True), logs.append)
    assert not mask.any() and "--no-stim-mask" in note and len(logs) == 2


def test_info_table_shows_volumes_and_z_step(mesc, capsys):
    assert main(["info", str(mesc)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "dz um" in next(line for line in lines if line.startswith("S/U"))
    row = next(line for line in lines if line.startswith("0/1 ")).split()
    assert row[1] == "multiROIMultiCube" and row[3] == "4x3" and row[6] == "30.00"
    assert row[8:11] == ["2", "0.500", "1.000"]
    assert next(line for line in lines if line.startswith("0/0 ")).split()[3] == "10"
    assert next(line for line in lines if line.startswith("0/2 ")).split()[11:13] == ["1", "runs"]


def test_info_detail_describes_cubes_and_curves(mesc, capsys):
    assert main(["info", str(mesc), "--unit", "1", "--stim-curve", "DiI1"]) == 0
    out = capsys.readouterr().out
    assert "volumes 4 x 3 planes, stored as 12 planes of 6x12 px (2 cubes side by side)" in out
    assert "volume interval 30.0000 ms (33.333 Hz), plane interval 10.0000 ms" in out
    assert "cube z extent -1.5 to 1.5 um (1.000 um per plane)" in out
    assert "cubes (2):" in out and "stimulation runs: 0" in out
    assert main(["info", str(mesc), "--unit", "1"]) == 0
    assert "no curve with the requested name; curves in this unit: DiI1" in capsys.readouterr().out


@pytest.mark.skipif(not REAL.is_file(), reason="needs a real multi-cube recording; set AODMC_REAL_MESC to its path")
def test_real_multicube_recording():
    """The 40-pixel example multi-cube recording described in docs/method.md."""
    with open_mesc(REAL) as f:
        u = read_unit(f, 0, 11, stim_curve="DiI1")
    assert (u.n_volumes, u.slices, u.n_frames, len(u.tiles)) == (4167, 20, 83340, 6)
    assert u.pixel_size_um == (0.5, 0.5) and u.z_step_um == 1.0 and u.z_range_um == (-10.0, 10.0)
    assert u.volume_interval_s == pytest.approx(0.144) and u.frame_interval_s == pytest.approx(0.0072)
    assert all(t.shape == (40, 40) for t in u.tiles) and u.stim_runs == []
    assert u.curves == ["PatternSeq_AO1", "disUG", "enUG", "DiI1"]
