# aodmc reference

Facts for lookup: commands, options, output files, columns, and the MESc conventions
the reader relies on. For steps, see the [README](../README.md). For the reasoning,
see [method.md](method.md).

## Commands

`aodmc` exits with code 0 on success and 2 on a `MescError` or a usage error. A
`MescError` prints one line starting with `aodmc: error:`.

### aodmc info

```
aodmc info FILE [--unit N] [--session S] [--stim-curve NAME] [--json]
```

Lists the measurement units of a MESc file, one row each, with these columns:

| column | content |
|---|---|
| `S/U` | session index and unit index |
| `method` | `MethodTypeDebugString`, for example `zStack`, `timeSeries`, `multiROIChessBoard`, `multiROIMultiCube` |
| `role` | `ImageRoleDebugString`, `measurement` or `background` |
| `frames` | frames of a time series, planes of a z-stack, `volumes x planes` of a multi-cube unit |
| `HxW` | frame height and width in pixels |
| `channels` | channel names |
| `dt ms` | frame interval, or the volume interval of a multi-cube unit |
| `dur s` | measurement length |
| `tiles` | number of chessboard tiles or multi-cube cubes, or `-` |
| `um/px` | pixel size along x |
| `dz um` | plane spacing of a z-stack or of a multi-cube volume, or `-` |
| `stim` | number of stimulation runs (`0 runs` for a curve that never leaves zero), or `-` when the unit has no curve with the stimulation name |
| `comment` | the unit comment |

`--unit N` prints one unit in detail: channels with their conversion, frame interval,
pixel size, z range, the tile table with pixel boxes and stage-space centers, and every
stimulation run with its frame range. A multi-cube unit shows its volume and plane
intervals, the cube z extent and its cube table instead; its stimulation runs are given
in planes. `--json` prints the same data as JSON.

For a TIFF stack (`.tif`, `.tiff`), `info` prints the shape and axes of the file's first
series, its pixel type and page count, and names the geometry options `correct` needs.
`--json` prints the same under `tiff`.

### aodmc correct

```
aodmc correct FILE.mesc --unit N --out DIR [options]
aodmc correct FILE.tif --out DIR --pixel-um X --frame-s T [--tiles N] [--slices Z --z-step-um D] [options]
```

Motion-corrects one `multiROIChessBoard` unit, or one `multiROIMultiCube` unit (see
[Multi-cube units](#multi-cube-units) below), of a MESc file; or a TIFF stack read with
the geometry given on the command line (see [TIFF stacks](#tiff-stacks)). A MESc
channel must have conversion scale 1 and an integer offset. Every channel of the
example recordings in [method.md](method.md) satisfies this.

| option | default | meaning |
|---|---|---|
| `--session S` | 0 | session index |
| `--channel C` | 0 | channel index |
| `--max-shift-um X` | 15 for chessboard tiles; a quarter of the cube edge for multi-cube units | search radius for the joint shift; twice the radius plus one must fit in the tile, so 40 px cubes take at most 9.5 µm at 0.5 µm/px |
| `--refine-um X` | 1 | per-tile search radius around the joint shift |
| `--template-frames N` | 500 | frames (volumes, for a multi-cube unit) averaged into each template |
| `--smooth-px X` | 1.5 | Gaussian smoothing before correlation; 0 disables it |
| `--fast-motion-um X` | 2 | a frame whose joint shift jumps more than this from the previous estimated frame is flagged `fast_motion` |
| `--max-shift-z-um X` | half the cube depth | multi-cube units: per-cube z search radius; it must be smaller than the cube depth |
| `--z-smooth-s X` | 5 | multi-cube units: length of the median filter applied to each cube's z shift, in seconds |
| `--stim-curve NAME` | `OptoLED` | name of the stimulation curve |
| `--stim-margin-frames N` | 0 | extra frames marked stimulated on each side of a run |
| `--no-stim-mask` | off | treat every frame as unstimulated |
| `--shard-frames N` | 100 | frames per zarr shard |
| `--block N` | 256 | frames per processing block; for a multi-cube unit, volumes per block, by default as many as fit in about 1.5 GB |
| `--avg-s X` | none | also write `roi_NN_avg`, the valid frames averaged in bins of X seconds |
| `--z-project P` | none | multi-cube units: also write z-projections, `mean` or `max`, of the movie, the averaged movie and the mean volume |
| `--format F` | `zarr` | container of the image outputs: `zarr` (OME-Zarr folders) or `tiff` (multipage TIFF files), see [Output formats](#output-formats) |
| `--overwrite` | off | replace existing outputs in `--out` |
| `--no-qc` | off | skip the QC figure |
| `--pixel-um X` | required for a TIFF | TIFF stacks: pixel size along x and y |
| `--frame-s T` | required for a TIFF | TIFF stacks: seconds between stored frames; between planes, for volumes |
| `--tiles N` | 1 | TIFF stacks: equal tiles side by side along x |
| `--slices Z` | none | TIFF stacks: planes per volume; the stack is then read as volumes |
| `--z-step-um D` | none | TIFF stacks: plane spacing, with `--slices` |

Micrometer options are converted to pixels with the tile's pixel size and rounded.
The search radii a run used, given or derived, are recorded under `pixel_params` in
`run.json`, in micrometers and in pixels or planes.
If the unit has no curve with the stimulation name, or that curve never leaves zero, the
command prints a `WARNING` line, treats every frame as unstimulated, and records that
under `stimulation` in `run.json`.

#### Multi-cube units

A `multiROIMultiCube` unit is a time series of volumes: every cube is scanned plane by
plane, and the file holds `volumes x planes` frames. `correct` registers each volume in
3D. The xy shift is estimated jointly across cubes and refined per cube, as for
chessboard tiles. The z shift is estimated per cube, within `--max-shift-z-um`, because
cubes drift in z by different amounts. Each cube's sub-plane z estimate is median
filtered over `--z-smooth-s` and rounded to whole planes before it is applied; the raw
estimate stays in `shifts.csv`. Shifts are applied as whole planes and pixels, so every
output voxel is a raw count; planes that left the cube are zero.

Three flags are specific to volumes. The first volume of every unit is a warm-up ramp
and is marked `warmup` in `volumes.csv`: it keeps its pixels, takes the shift of the
next volume, and is left out of templates and averages. A volume with any stimulated
plane counts as stimulated. A cube whose z peak sits on the edge of the search window
is marked `pinned` in `shifts.csv`: that shift is a bound, not an estimate, and the
run summary counts the valid volumes with a pinned cube. Widen `--max-shift-z-um` if
there are many.

Stimulation runs are mapped to planes, and the time of every plane is listed in
`planes.csv`: plane `k` of volume `v` starts at `t0 + (v + k / planes) x interval`.

#### TIFF stacks

A file whose name ends in `.tif` or `.tiff` is read with tifffile. Its first series must
be a grayscale stack whose last two axes are y and x, holding whole-number pixels: an
integer type, or a float type whose values are whole counts, as MESc exports are; a float
stack with fractional values is refused. Every other axis is flattened into the frame
axis, so an ImageJ hyperstack `(t, z, y, x)` reads as
`t x z` planes, plane-major, like a multi-cube unit; `--slices` must then equal the z
size, and `correct` stops if it does not. One page per frame is required. Values are
used as stored, with conversion scale 1 and offset 0, and written as uint16 clipped to
0..65535.

The geometry options stand in for what a MESc unit says about itself. `--tiles` splits
every frame into equal tiles side by side along x, numbered 1 to N from the left;
`--pixel-um` applies to both axes; `--frame-s` is the interval between stored frames.
With `--slices` and `--z-step-um` the stack is read as a `multiROIMultiCube` unit whose
volume interval is `slices x frame-s`; the first volume is marked `warmup` like any
volumetric input. `run.json` records `multiROIChessBoard` or `multiROIMultiCube` under
`input.method` accordingly, and the geometry under `input.tiff`.

A TIFF has no stimulation curve, so every frame is treated as unstimulated, and
`stimulation` in `run.json` records the warning. The acquisition date, the unit comment,
the stage coordinates (`center_um`) and the z range stay empty. `aodmc qc` reopens the
stack with the geometry in `run.json`.

### aodmc qc

```
aodmc qc DIR [--raw FILE] [--frames N]
```

Rewrites `qc.png` in a `correct` output directory. `--raw` names the raw MESc file or
TIFF stack for the uncorrected means (`--mesc` is the same option). The default is the
path in `run.json`. `--frames` is the number
of valid frames averaged for the before-and-after means. The default is 400.

## Output files

`correct` writes these files into `--out`. `NN` is the tile's ROI number as MESc
labels it, two digits. Image names are given for `--format zarr`; with `--format tiff`
the suffix is `.tif`, or `.ome.tif` for a movie above 4 GB (see
[Output formats](#output-formats)).

| file | content |
|---|---|
| `roi_NN.ome.zarr` | the corrected tile at full frame rate; for a multi-cube unit, the corrected cube as a (t, z, y, x) movie |
| `roi_NN_avg.ome.zarr` | with `--avg-s`: the corrected tile averaged over valid frames in bins of `--avg-s`; a bin without valid frames is all zeros |
| `roi_NN_mean.ome.zarr` | the mean of all valid frames (a (z, y, x) volume for a cube) |
| `roi_NN_zmean.ome.zarr`, `roi_NN_avg_zmean.ome.zarr`, `roi_NN_mean_zmean.ome.zarr` | with `--z-project mean` (`zmax` for `max`): z-projections of the movie, the averaged movie and the mean volume. The movie's mean projection covers only the planes that hold data in each volume (`z_lo`..`z_hi` in `shifts.csv`), so drift out of the cube does not dim it; the averaged and mean volumes already mix zero-filled planes into their means, so their projections take all planes |
| `shifts.csv` | shifts and correlations per frame, or per volume and cube |
| `frames.csv` | flags per frame (chessboard units) |
| `volumes.csv` | flags per volume (multi-cube units) |
| `planes.csv` | start time of every stored plane (multi-cube units) |
| `tile_means.csv` | whole-tile mean intensity per frame, measured before shifting (chessboard units) |
| `cube_means.csv` | whole-cube mean intensity per volume, measured before shifting (multi-cube units) |
| `bins.csv` | with `--avg-s`: frame range, time range, and valid-frame count per averaging bin |
| `templates.npz` | arrays `initial` and `final`, each (tiles, H, W) float32, or (cubes, Z, H, W) for a multi-cube unit, and `roi` with the tile numbers |
| `run.json` | parameters, pixel-space parameters, input file (with the TIFF geometry under `input.tiff`, `null` for a MESc unit), stimulation source, tiles, outputs, averaging (`null` without `--avg-s`), package versions, timings, summary |
| `qc.png` | the QC figure |

### Zarr images

All images are OME-NGFF 0.5 on zarr v3, dtype uint16, one resolution level named
`s0`. Movies have axes `t, y, x` with scales in seconds and micrometers, one frame
per chunk, and `--shard-frames` frames per shard. Mean images have axes `y, x`. For a
multi-cube unit the movies have axes `t, z, y, x` with scales (volume interval, plane
spacing, pixel sizes), one volume per chunk, and `--shard-frames` volumes per shard;
the mean image has axes `z, y, x`. napari shows a z slider for them.

Pixel values are detector counts with the channel offset removed, clipped to 0. Where
the correction moved content out of the tile, the vacated edge is zero.

Each image group carries an `aodmc` attribute with `source_file`, `unit_path`,
`channel`, `offset_removed`, `shift_convention`, and `roi`. Full-rate movies add
`frame_cols`, `frame_rows`, and `center_um`. Averaged movies add `avg_frames`,
`avg_s`, and `valid_frames_only`. Mean images add `n_valid_frames`. Multi-cube outputs
name these `avg_volumes`, `valid_volumes_only`, and `n_valid_volumes`.

### Output formats

`--format zarr` (the default) writes every image as an OME-Zarr folder, described under
[Zarr images](#zarr-images). `--format tiff` writes every movie as one multipage TIFF in
ImageJ's hyperstack layout, axes `(t, y, x)` or `(t, z, y, x)`, and every still as a
TIFF, with the pixel size (`XResolution`, `YResolution`, unit µm), the plane spacing
(`spacing`) and the frame interval (`finterval`) in the ImageJ header. Pixel values are
the same uint16 counts in both formats. The per-image attributes that zarr keeps in the
group (`roi`, `frame_rows`, `frame_cols`, `center_um`, averaging parameters) are in
`run.json` only for TIFF.

ImageJ's format uses classic 32-bit TIFF offsets. A movie whose data exceeds about 4 GB
is written as an OME-TIFF (BigTIFF) named `roi_NN.ome.tif`, with the scales in its
OME-XML (`PhysicalSizeX`, `PhysicalSizeY`, `PhysicalSizeZ`, `TimeIncrement`); `correct`
prints a `NOTE` naming such files, and Fiji opens them through Bio-Formats. `aodmc qc`
reads both kinds. Movies are written in frame order, block by block, as the correction
proceeds.

### shifts.csv

| column | content |
|---|---|
| `frame` | frame index |
| `t_s` | frame time in seconds |
| `joint_dy`, `joint_dx` | the joint shift in pixels, estimated from all tiles together |
| `joint_corr` | mean normalized correlation at the joint peak |
| `roiNN_dy`, `roiNN_dx` | the tile's shift in pixels |
| `roiNN_corr` | the tile's normalized correlation at its peak |

A shift is where the frame content sits relative to the template, positive down and
right. The correction moves the content by minus the shift.

### frames.csv

| column | content |
|---|---|
| `frame`, `t_s` | as in `shifts.csv` |
| `stim` | 1 if the frame overlaps a stimulation run, widened by `--stim-margin-frames` |
| `fast_motion` | 1 if the joint shift jumped more than `--fast-motion-um` from the previous estimated frame |
| `valid` | 1 if `stim` and `fast_motion` are both 0 |
| `shift_source` | `estimated`, or `held` for a stimulated frame that took the shift of the nearest earlier unstimulated frame |
| `speed_um` | shift change from the previous estimated frame in micrometers; empty for stimulated frames and the first estimated frame |

A stimulated frame before the first unstimulated frame takes the shift of the first
unstimulated frame after it.

### tile_means.csv

`frame`, `t_s`, then one `roiNN_mean` column per tile with the mean of the tile's
pixels before shifting, offset removed.

### bins.csv

`bin`, `first_frame`, `last_frame`, `t_start_s`, `t_end_s`, `n_valid`. The averaged
movie's frame `bin` is the mean of the `n_valid` valid frames in that range.

### Tables of multi-cube units

`shifts.csv` has one row per volume: `volume`, `t_s`, `joint_dy`, `joint_dx`,
`joint_corr`, then for every cube:

| column | content |
|---|---|
| `roiNN_dz` | the z shift applied, in planes: the median-filtered sub-plane estimate, rounded |
| `roiNN_dz_raw` | the integer z peak of this volume alone |
| `roiNN_dz_sub` | the sub-plane z peak from a parabola through the three planes around it; empty when pinned |
| `roiNN_dy`, `roiNN_dx` | the cube's xy shift in pixels, refined around the joint shift |
| `roiNN_corr` | normalized correlation at the cube's peak |
| `roiNN_pinned` | 1 if the z peak sits on the search-window edge |
| `roiNN_z_lo`, `roiNN_z_hi` | planes `[z_lo, z_hi)` of the corrected cube that hold data; the rest is zero |

`volumes.csv` has `volume`, `t_s`, `stim`, `warmup`, `fast_motion`, `valid`,
`shift_source`, `speed_um`, with the meanings of `frames.csv`; `valid` is 1 when
`stim`, `warmup`, and `fast_motion` are all 0. `planes.csv` has `plane`, `volume`,
`slice`, `t_s`. `cube_means.csv` and `bins.csv` match `tile_means.csv` and `bins.csv`
with volumes in place of frames. `run.json` adds `slices`, `n_volumes`,
`volume_interval_s`, `plane_interval_s`, and `z_step_um` under `input`,
`max_shift_um`, `max_shift_z_um`, `max_shift_z_planes`, `z_smooth_volumes`, and `block_volumes` under `pixel_params`,
and a summary with `n_warmup`, `n_pinned`, `cube_corr_median`, and
`cube_dz_planes_first_last_minute`.

## MESc conventions the reader relies on

Verified on MESc 4.6.1 files in October 2026.

- Strings are null-terminated uint8 attribute arrays.
- Displayed value = raw × `ConversionLinearScale` + `ConversionLinearOffset`, per
  channel. On the example chessboard recordings in [method.md](method.md), the offset
  is -1666 for UG and -1665 for UR.
- Tile boxes come from `BreakViewJSON`, where `lowerLeftFramePix` and
  `upperRightFramePix` are 1-based and inclusive.
- Tile corners in stage micrometers come from `CoordinateMapJSON`, map
  `mainPatternMapIdx` (1-based), as `contours` of shape (3, 4).
- The pixel size comes from `MultiROIProtocolJSON`, scan pattern
  `protocol.scanners.mainPatternIndex` (1-based). The reader checks that tile width
  times pixel size equals the pattern's `edgeSize` within 1%. A multi-cube pattern
  has `xySize`, `zSize`, and `voxelSizeZ` instead; the reader checks the cube edge
  against `xySize` and `Slices x voxelSizeZ` against `zSize`.
- A `multiROIMultiCube` unit stores `volumes x Slices` planes, plane-major: every cube
  at plane k precedes any cube at plane k+1. `TStepInMs` is the volume interval; planes
  are evenly spaced within it. Verified on an example multi-cube recording from the
  warm-up ramp of the first volume, which dims every cube at the same plane index.
- Stimulation timing comes from the curve whose `Name` attribute matches
  `--stim-curve`. The curve is run-length encoded: value `k` holds for samples
  `[idx[k-1], idx[k])`, and one frame spans frame-width samples.
- Anything missing raises `MescError`. The reader never guesses.

## Package layout

```
src/aodmc/mesc.py     MESc reader: units, channels, tiles, stimulation runs, timing
src/aodmc/source.py   frame source: a MESc unit or a TIFF stack behind one interface, for correct, qc and the CLI
src/aodmc/rigid.py    joint-shift rigid registration (2D tiles) and the per-cube 3D registrar
src/aodmc/zarrio.py   OME-Zarr writers and reader, for (t, y, x) and (t, z, y, x) images
src/aodmc/output.py   output names, movie and still writers and readers for zarr and TIFF, z-projections
src/aodmc/correct.py  the correct pipeline: passes, flags, averaging, tables, run record
src/aodmc/correct3d.py  the same passes for multi-cube units
src/aodmc/qc.py       the QC figure
src/aodmc/qc3d.py     the QC figure of a multi-cube output
src/aodmc/cli.py      argparse entry point
tests/                synthetic registration, bin averaging, zarr round-trip, reader, and end-to-end tests
```
