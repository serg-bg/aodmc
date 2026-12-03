# aodmc

Motion correction for Femtonics AOD two-photon recordings, chessboard tiles and
multi-cube volumes, read from MESc files or TIFF stacks. One command writes the
corrected movies, a mean image per tile, a table of shifts, and a QC figure.

This page gets you from an empty computer to a corrected recording.
[docs/reference.md](docs/reference.md) lists every option and output file.
[docs/method.md](docs/method.md) explains how the correction works and what it
cannot fix.

## Install

You need a terminal, such as Terminal on a Mac or PowerShell on Windows. You do
not need Python. uv, installed in step 1, downloads it for you.

1. Install uv. On a Mac or on Linux:

    ```sh
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

    On Windows, in PowerShell:

    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

    Then open a new terminal, so that the shell finds `uv`.

2. Get the code:

    ```sh
    git clone https://github.com/serg-bg/aodmc
    ```

    Without git, click **Code > Download ZIP** on the repository page and unzip
    the file.

3. Move into the folder, install the package, and check it:

    ```sh
    cd aodmc
    uv sync
    uv run aodmc --version
    ```

    The last command prints `aodmc 0.1.0`. If you downloaded the ZIP, move into
    the unzipped folder instead: type `cd `, drag the folder into the terminal
    window, and press Enter.

Run the `uv run` commands on this page from inside that folder. To update, run
`git pull` or download the ZIP again. Then run `uv sync`. If the folder is on a
network share, set `UV_PROJECT_ENVIRONMENT` to a folder on a local disk before you
run uv, so that uv creates the environment on the local disk.

## Correct a recording

Replace the paths below with your own. Quote a path that contains spaces.

1. List the units in the file:

    ```sh
    uv run aodmc info /path/to/recording.mesc
    ```

    Find your recording in the `method` column: `multiROIChessBoard` for tiles,
    `multiROIMultiCube` for volumes. Its unit number is the second number in the
    `S/U` column.

2. Correct the unit into a new folder:

    ```sh
    uv run aodmc correct /path/to/recording.mesc --unit 7 --out /path/to/processed/example_u07
    ```

    For volumes, the search range follows the cube: a quarter of its edge
    sideways and half its depth in z. To set the range yourself, pass
    `--max-shift-um` and `--max-shift-z-um`.

3. Open `qc.png` in the output folder. The lower rows show the mean of each tile
   before and after correction. If blur turns into sharp structure, the
   correction worked. On a chessboard recording, a correlation trace that falls
   steadily means that the tile drifted in z or bleached. A 2D correction fixes
   neither.

For every tile, the output folder holds the corrected movie, `roi_NN.ome.zarr`,
and its mean image, `roi_NN_mean.ome.zarr`, where `NN` is the tile's ROI number.
`shifts.csv` holds the shift of every frame, and `frames.csv` holds its flags.
Frames that overlap a stimulation run stay in the movie with `valid = 0`, and
`correct` leaves them out of every average.

For a multi-cube recording, the movies are volumes, and every cube gets its own z
shift. `volumes.csv` holds the flags in place of `frames.csv` and marks the first
volume `warmup`. Planes that drifted out of the cube are zero.

### Common options

These options cover the usual cases. [docs/reference.md](docs/reference.md) lists
all of them.

- To also write the valid frames averaged in 20-second bins, as
  `roi_NN_avg.ome.zarr`, add `--avg-s 20`.
- To also write flat z-projections of every movie and mean of a multi-cube
  recording, add `--z-project mean` or `--z-project max`.
- To open the results in ImageJ, add `--format tiff`. `correct` then writes TIFF
  files instead of OME-Zarr folders.
- If the stimulation curve has a name other than `OptoLED`, pass the name with
  `--stim-curve NAME`.
- To replace results already in the `--out` folder, add `--overwrite`.

### If `correct` warns about the stimulation curve

`WARNING: ... has no curve named 'OptoLED'` means that the unit has no
stimulation curve under that name. `correct` then treats every frame as
unstimulated. For a recording without stimulation, the result is right.

If the recording was stimulated, find the curve's name. The warning lists the
curves in the unit, and so does `aodmc info FILE --unit N`. Then run `correct`
again with `--stim-curve NAME` and `--overwrite`.

## Look at the results

### Open the results in napari

Install napari once, with the plugin that reads OME-Zarr:

```sh
uv tool install "napari[all]" --with napari-ome-zarr
```

Then open a mean image, or drag its folder into the napari window:

```sh
napari /path/to/processed/example_u07/roi_01_mean.ome.zarr
```

Start with `roi_01_mean.ome.zarr` to see the structure. `roi_01.ome.zarr` is the
full-rate movie and is noisy. The files store their scales in seconds and
micrometers.

### Open the results in ImageJ or Fiji

Run `correct` with `--format tiff`. Each movie is one TIFF file, `roi_NN.tif`.
**File > Open** opens it as one stack with a time slider, plus a z slider for
volumes. **Image > Properties** shows the scales.

`correct` writes a movie larger than 4 GB as `roi_NN.ome.tif` instead and prints a
`NOTE`. To open such a file, use **File > Import > Bio-Formats**.

## Correct a TIFF stack

`correct` also reads a TIFF stack, for example one exported from MESc. A TIFF
holds only pixels, so you give the geometry on the command line:

```sh
uv run aodmc correct /path/to/movie.tif --out /path/to/processed/movie --pixel-um 0.1 --frame-s 0.079 --tiles 5
```

`--pixel-um` and `--frame-s` are required. `--tiles N` splits every frame into N
equal tiles side by side along x. For a single field of view, leave it out. For
volumes, add `--slices Z --z-step-um D`. `--frame-s` is then the time between
planes.

The stack must be grayscale with whole-number values. To see its shape, run
`uv run aodmc info /path/to/movie.tif`. A TIFF has no stimulation record, so
`correct` treats every frame as unstimulated. If the recording was stimulated,
correct the MESc file instead.

## If `correct` stops with an error

- `correct handles multiROIChessBoard and multiROIMultiCube units only`. The unit
  is another kind, such as a `zStack` or a `timeSeries`. Pick another unit from
  the `aodmc info` table.
- `--max-shift-um 15 is 30 px, which does not fit 40x40 px cubes`. The value you
  passed is larger than the cube allows. Use a smaller one, or leave it out.
- `already holds N output(s)`. To replace those outputs, add `--overwrite`. To
  keep them, choose another `--out` folder.
- `a TIFF stack needs --pixel-um and --frame-s`. See
  [Correct a TIFF stack](#correct-a-tiff-stack).

## Redraw the QC figure

To redraw `qc.png`, for example after a run with `--no-qc`, run:

```sh
uv run aodmc qc /path/to/processed/example_u07 --raw /path/to/recording.mesc
```

`--raw` names the original MESc file or TIFF stack. Without `--raw`, `qc` uses the
path stored in `run.json`. If that file is missing, the figure shows only the
corrected means and says so.

## Run the tests

```sh
uv run pytest -q tests
```

The command prints `42 passed, 1 skipped`. The skipped test checks the MESc reader
against a real multi-cube recording, which is not part of the repository. It runs
when the environment variable `AODMC_REAL_MESC` holds the path to that file.
GitHub Actions runs the same tests on Linux, macOS, and Windows for every push to
`main` and every pull request.

## License

aodmc is free software under the GNU General Public License, version 3. See
[LICENSE](LICENSE).
