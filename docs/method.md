# How aodmc corrects motion, and why

This page explains the design. The numbers come from two example chessboard
recordings, measured while the tool was built. The section on volumes adds two
example multi-cube recordings. For commands and columns, see [reference.md](reference.md).

## The data moves as one block

A chessboard recording is a mosaic of 40 µm tiles placed tens of micrometers apart,
each scanned at its own depth. The sample moves, but it moves as one block at this
scale. On both recordings the per-tile shifts agreed with a single joint shift to
within 1 to 3 pixels, apart from constant per-tile offsets of up to 5 pixels. The joint motion itself was a slow drift
of 1 to 2 µm with occasional jumps to 9 to 12 µm, almost all of it rigid.

That is why `correct` estimates one shift per frame from all tiles together. It sums
the tiles' normalized cross-correlograms and takes the peak. Some tiles correlate with
their template at 0.7 to 0.8 and dominate the sum. Others sit at 0.3 to 0.6 and
would wander on their own, but they cannot wander here. Each tile then refines within
`--refine-um` of the joint shift. The refinement absorbs the constant offsets and the
small differences that come from tiles being scanned one after another within a frame.

## Integer shifts are enough

The tiles are sampled at 0.1 to 0.13 µm per pixel, below the lateral resolution of
two-photon microscopy, roughly 0.4 µm. A subpixel shift would move content by less than the
resolution and would interpolate detector counts into non-integers. Integer shifts keep
every output pixel an exact count from the raw frame. The cost is zero-filled edges
where content moved out of the tile. That cost is the same for any shift method.

## Two templates, not one

The first template is the plain mean of the first 500 unstimulated frames. Motion blurs
it. That blur is fine for a first estimate. `correct` registers every frame against it,
keeps the unstimulated frames whose correlation is at or above the median, spreads 500
of them over the recording, and averages them after correction. That second template
is sharper, and the final shifts come from it. There is no third pass. Two were enough
to resolve fine structure on these recordings, and a third was not tested.

## Stimulated frames are kept but never trusted

During a stimulation pulse, the whole tile is 1.4 to 1.9 times brighter than baseline. The
correlogram of such a frame is noise, so its shift cannot be estimated. `correct` keeps
the frame's pixels, gives it the shift of the nearest earlier unstimulated frame, marks
it `shift_source = held` and `valid = 0`, and leaves it out of every template, average,
and mean. Dropping the frame instead would break the time axis.

The frame right after each pulse is back at baseline, measured as a ratio of 1.00
against the pre-pulse frames on both recordings. `--stim-margin-frames` therefore
defaults to 0.

## fast_motion is a proxy, and dropping those frames is cheap

A tile takes 10 to 16 ms to scan, so a fast jerk shears the frame: the top of a tile
sits in one place and the bottom in another. On the 1.3% of frames where the joint
shift jumped more than 2 µm, the two halves of a tile that correlates at 0.7 to 0.8
disagreed by 1 µm at the median and by 3 µm at the 90th percentile. Calm frames put
the noise floor of that measurement at 0.2 µm. Rigid correction cannot fix that. The
tool flags those frames by the jump itself and marks them invalid. The jump is a proxy
for the shear. For a signal that changes over seconds, losing 1% of frames costs
nothing. Line-by-line correction would recover them and is not worth its complexity yet.

## What the QC figure can and cannot tell you

The correlation traces are the panel to read first. A steady fall on one tile means
that tile is drifting in z or bleaching. On one of the two recordings, tiles 5 and 7
fell from 0.40 to 0.25 over ten minutes. No 2D correction fixes that, and a slow
intensity change on such a tile can look like a real response. The before-and-after
means show whether the correction worked. Blur that turns into sharp structure is the sign.

Two things the figure does not show. The mean and averaged images include the
zero-filled edges in their averages, so intensities within a shift's width of a tile
edge read low. And bins of the averaged movie inside the stimulation window hold only
2 to 6 valid frames and are noisy. `bins.csv` lists the count per bin.

## Why not elastix

ITKElastix is a strong tool for deformable registration, and it installs cleanly. It is
the wrong tool for this job. Checked on 2026-10-09 against itk-elastix 0.25.4: there is
no batched call, the parameter object cannot be pickled across worker processes, and
no one documents frame-by-frame two-photon correction with it. A recording here means
38,000 to 62,000 registrations. More important than speed, deformable registration of
sparse, noisy frames can warp signal into alignment, and the measured motion is rigid.
Elastix fits a different job here: aligning templates across sessions or days. That
is a later, separate step.

## Limits and likely next steps

- The averaging buffers are the only memory that grows with recording length: float32,
  tiles × bins × H × W, about 2 GB for ten minutes at `--avg-s 1`.
- Coverage-normalized means would remove the edge bias. For the mean image it is a
  small change. For the averaged movie it needs a per-bin count array.
- `correct` handles `multiROIChessBoard` and `multiROIMultiCube` units of a MESc file,
  and TIFF stacks. It stops on any other MESc unit, such as a plain `timeSeries`. A
  plain time series saved as a TIFF stack is corrected as one tile, the default of
  `--tiles`.
- The constant per-tile offsets are harmless for analysis but mean that two tiles'
  shifts are not comparable to the pixel.

## Volumes: cubes that drift in z

The two example multi-cube recordings each hold six cubes of 20 µm, 20 planes 1 µm
apart, scanned plane by plane. One runs at 7 volumes per second at 0.5 µm per pixel,
so its cubes are 40 pixels wide. The other runs at 1.4 volumes per second at 0.1 µm
per pixel, with cubes 200 pixels wide. Two things measured on the 40-pixel recording
shape the volumetric pipeline in `correct3d.py`.

Sideways, the cubes still move as one block: per-cube xy shifts stay within a pixel of
the joint shift, and the joint shift stays under 3 µm. So xy is estimated jointly and
refined per cube, exactly as for chessboard tiles.

In z they do not. Over ten minutes every cube drifted towards higher plane numbers, by
5 to 7 planes between the first and the last minute, cube 2 the most and cube 4 the
least, fast in the first two minutes and with jumps at 210 and 540 s. The amount
differs per cube, so z is estimated per cube. The drift is slow, a tenth of a plane per 10 s, so each cube's sub-plane z
estimate is median filtered over 5 s before it is rounded; that keeps a dim cube from
jumping a plane on noise. The correction is applied as whole planes, which keeps raw
counts, and the sub-plane value is kept in `shifts.csv` for analyses that want it.

By the end of the recording 4 to 9 of the 20 planes of template content had left each
cube, the cubes having started one or two planes below the template position. Nothing recovers that; the corrected movie is zero there, and `shifts.csv` lists
the plane range that holds data for every cube and volume. Online z correction in
MESc was off for these recordings. For ten-minute recordings, turning it on, or
scanning taller cubes, would avoid the loss.

Two choices in the registrar follow from the drift. A circular cross-correlation with
a taper, which serves 400-pixel chessboard tiles well, underestimated the drift on
40-pixel cubes by 1.5 to 5 planes: content wrapping around the small cube and the
shrinking overlap at large z lags both pull the peak towards zero. The 3D
registrar therefore zero-pads all three axes, so the correlation is linear, and
divides every lag by the energy of the two volumes inside the region that overlaps at
that lag. An independent check, correlating every plane of the late-recording mean
against every template plane, agrees with it to within a plane on the 40-pixel
recording and on the 200-pixel recording, where the cubes drifted 3 to 5 planes. The
z search window must also exceed the drift: with ±8 planes, 159 volumes of the
40-pixel recording had a cube pinned at the window edge; with ±10 planes, 9 did. The summary counts them.

The first volume of every multi-cube unit is a warm-up ramp lasting 50 to 70 ms,
during which the signal rises from near zero. It is flagged `warmup` and treated like
a stimulated volume. Since every cube dims at the same plane index in that volume,
the scan order is plane-major, and `planes.csv` gives each plane its own time.

Not done yet: the planes of a volume are scanned up to 0.7 s apart on the 200-pixel
recording, and a jump within a volume shears it; a per-plane xy refinement would turn the fast-motion
proxy into a measurement and recover those volumes. Sub-plane z interpolation would
remove the one-plane steps when a cube's rounded shift flips, at the cost of mixing
counts between planes; summing each structure over its planes in the analysis is the
simpler cure.
