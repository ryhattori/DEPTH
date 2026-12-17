# Installing

## Windows: the installer

Download `DEPTH-Setup-<version>.exe` from the [Releases](https://github.com/ryhattori/DEPTH/releases) page and run
it. It needs no administrator rights and nothing installed first: it sets up its own Python in
`%LOCALAPPDATA%\Programs\DEPTH` (it downloads about 1 GB, so keep the computer online) and adds DEPTH to the Start
menu and, if you like, the desktop. The **Updates** button in DEPTH installs newer versions; uninstall it from
Settings > Apps.

The installer is not signed with a code-signing certificate, so Windows and your browser treat it with caution:

- **The browser may hold the download.** Chrome and Edge keep a program that few people have downloaded under a
  name like `Unconfirmed 123456.crdownload` until you confirm it. Open the downloads list (**Ctrl+J**) and choose
  **Keep**, then **Keep anyway**; the file then gets its own name.
- **Windows may warn about an unknown publisher** when you run it: **More info > Run anyway**.

To add packages to that copy (the graphics-card ones below, for example), use its own Python:
`"%LOCALAPPDATA%\Programs\DEPTH\env\python.exe" -m pip install ...`.

## With Python

DEPTH needs Python 3.10 or newer, on Windows, macOS or Linux. In a fresh environment:

```bash
conda create -n depth python=3.10 -y
conda activate depth
pip install "depth-registration[all] @ git+https://github.com/ryhattori/DEPTH.git"
```

On a Mac with an Apple chip, the networks' results depend slightly on how many CPU threads share the
work, so the same images can be placed a little differently on Macs with different numbers of cores
(on Intel and AMD processors they are placed the same, to the last bit). Use `--threads` (or the same
computer) when placements must match exactly.

`[all]` installs the application and the readers of microscope file formats. `[gui]` installs the
application alone (TIFF, OME-TIFF, PNG and JPEG are read without the extra readers), and without
either you get the library alone.

Both networks are part of the package and are copied into `.depth/models` in your home folder the
first time they are needed. Set the environment variable `DEPTH_MODELS` to keep them elsewhere.

## An NVIDIA graphics card (optional)

DEPTH needs no graphics card. With an NVIDIA card it can run its two networks and the 3D rebuild on the card:

```
pip uninstall -y onnxruntime
pip install onnxruntime-gpu onnx "cupy-cuda12x[ctk]"
```

`onnxruntime-gpu` needs CUDA 12 and cuDNN 9 on the computer (an installed PyTorch brings them). Then set the
environment variable `DEPTH_DEVICE` to `cuda` (an error if the card cannot be used) or `auto` (the card when it
can be used, else the processor) before starting DEPTH; from the command line, `--device cuda`.

| step | on the card | result |
|---|---|---|
| reading sections (the section network) | yes, with `DEPTH_DEVICE` | close to the processor's, not identical |
| grouping a slide's pieces (the slide network) | yes, with `DEPTH_DEVICE` | close to the processor's |
| the brain in 3D | yes, whenever CuPy finds a card | identical to the processor's, to the bit |
| fitting, snapping to the tissue, measuring | no: on the processor, in several processes | |

The section network is shipped with 8-bit layers, which the card cannot run. On the first run on a card DEPTH
writes a float copy of it beside the model (`float_stage_a.onnx`, 110 MB, the same weights; nothing is downloaded).
Its readings differ from the processor's by a few micrometers, and the placements fitted from them by a few tens
of micrometers. The processor stays the default, and a placement written by the command line or the library
records which device read its sections (`depth.device`). Readings kept on disk are kept apart for the two.

## Starting it


```bash
depth
```

or `python -m depth_gui`. Image files, folders or an `atlas_series.json` can be given on the command
line and are opened straight away: `depth C:\images\slide1.czi C:\images\slide2.czi`.

**The first run** is slower than later ones: DEPTH's inner loops are compiled once (kept
afterwards), the atlas is downloaded the first time it is chosen
([The atlas](atlas.md)), and the atlas masks are unpacked into `.depth/models` (156 MB).

## Updating

The **Updates** button looks for a newer version on GitHub when DEPTH starts (at most once a day, in the
background) and reads **Update available** when there is one. Click it to see what is installed and what
is new, and press **Update and restart**: DEPTH closes, the update runs in a window of its own,
and DEPTH starts again. *Check again* looks at once.

How it updates follows how it was installed: a copy installed with pip from the repository's address is
upgraded by pip, with the extras it has now; a clone of the repository is updated with
`git pull --ff-only`. A clone with changes of its own is reported and left alone: update it with git.

By hand, the install command again with `--upgrade` does the same:

```bash
pip install --upgrade "depth-registration[all] @ git+https://github.com/ryhattori/DEPTH.git"
```
