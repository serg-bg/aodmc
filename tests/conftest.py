import pytest
from synthetic_mesc import new_mesc, write_unit


@pytest.fixture
def mesc(tmp_path):
    """Unit 0: chessboard, 2 tiles of 8x8 px at 0.1 um, 10 frames of 80 ms, no curve.
    Unit 1: multi-cube, 2 cubes of 6x6 px at 0.5 um, 4 volumes of 3 slices every 30 ms, flat DiI1 curve.
    Unit 2: same geometry, OptoLED on for samples [25, 45) of 1 ms.
    Unit 3: multi-cube, 2 cubes of 8x8 px at 0.5 um, 16 volumes of 4 slices every 50 ms, no curve."""
    path = tmp_path / "synthetic.mesc"
    with new_mesc(path) as f:
        write_unit(f, 0, "multiROIChessBoard", 10, 8, 16, cubes=2, edge_px=8, px=0.1, tstep_ms=80.0)
        flat = ("DiI1", 0.1, [1200], [0.0])
        write_unit(
            f, 1, "multiROIMultiCube", 12, 6, 12, cubes=2, edge_px=6, px=0.5, slices=3, tstep_ms=30.0, curve=flat
        )
        pulse = ("OptoLED", 1.0, [25, 45, 120], [0.0, 1.0, 0.0])
        write_unit(
            f, 2, "multiROIMultiCube", 12, 6, 12, cubes=2, edge_px=6, px=0.5, slices=3, tstep_ms=30.0, curve=pulse
        )
        # unit 3: multi-cube, 2 cubes of 8x8 px at 0.5 um, 16 volumes of 4 slices every 50 ms, no curve
        write_unit(f, 3, "multiROIMultiCube", 64, 8, 16, cubes=2, edge_px=8, px=0.5, slices=4, tstep_ms=50.0)
    return path
