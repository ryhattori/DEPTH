<p align="center">
  <img src="docs/banner.png" width="820"
       alt="DEPTH - Damage-robust Estimation of Placement in Three-dimensional Histology">
</p>

**Brain sections into the 3D mouse brain atlas - automatically, even when they are damaged.**

Automatic registration has assumed that every image holds one intact section, cut in one plane. Real
sections tear, lose parts, split into hemispheres and olfactory bulbs, and land face down on the slide,
so they are corrected by hand or left out. DEPTH drops the assumption. Its network reads where in the
atlas every part of the tissue lies, and how sure it is, and the section's place is worked out from
those readings, piece by piece. From slide images of any microscope or slide scanner, one click places
every section in the Allen CCFv3 atlas; you can then check and correct each placement, measure by brain
region, and see the brain rebuilt in 3D. It runs on an ordinary computer: no graphics card is needed.

<img src="docs/figures/workflow.png" width="100%" alt="From images to a measured brain in five steps: open, place, check, measure, 3D">

**The full manual is [online](https://ryhattori.github.io/DEPTH/)** (the same pages are in [docs](docs/MANUAL.md)), and in the window: the *Manual* button, or F1.

## Why DEPTH

- **It reads the tissue itself, not one plane per image.** For every part of a section the network
  predicts its coordinate in the atlas, with an uncertainty. The cutting plane is then fitted to those
  coordinates, so a part that is torn away or missing takes readings away without misleading the rest.
- **Damaged sections are registered, not discarded.** A section in pieces is placed piece by piece -
  hemispheres apart, olfactory bulbs apart, fragments turned or moved - each piece with a plane of its
  own, and the atlas's outline is then bent onto the tissue's edge.
- **It learned from damage that nobody can label.** A torn section cannot be aligned by hand well enough
  to teach a network, so DEPTH was trained on sections cut from the atlas itself and damaged the way
  real ones are, where every pixel's true coordinate is known.
- **Closer to each expert than the experts are to each other.** On sections aligned independently by
  two expert anatomists, intact and damaged, DEPTH agreed more closely with each expert than the two
  experts agreed with each other ([preprint](https://www.biorxiv.org/content/10.64898/2026.12.12.773439v1); see [Citation](#citation)).
- **Whole slides in, with nothing cropped by hand.** A second network finds the sections on a slide,
  puts the pieces of one section together and numbers them in order. Sections mounted face down are
  found and turned over, and a series is lined up on one cutting angle.
- **Automatic, and still yours to check.** Every placement is shown with the atlas's regions over the
  tissue and can be corrected with numbers, by dragging or with landmarks. Nothing is hidden in a batch
  job.
- **It works with images from any microscope.** Files from Zeiss, Nikon, Leica, Olympus, Hamamatsu and
  Aperio instruments, and plain TIFF, PNG and JPEG images, are opened directly, with no conversion.
- **Its results open in other programs.** Measurements are saved as tables, sections as pictures, the
  rebuilt brain as a 3D volume, and placements as QuickNII / VisuAlign files. The placement is also
  available as a Python library.

## What it does

**1. Open your images.** Slide images with many sections, or one image per section. Zeiss CZI, Nikon
ND2, Leica LIF and SCN, Olympus VSI, Hamamatsu NDPI, Aperio SVS, OME-TIFF, TIFF, PNG and JPEG are read
directly. You choose which channels to keep and which one shows the tissue. Keep the images on the
computer's internal SSD while you work: from a USB hard drive or a network share, opening them is much
slower. ([Opening your images](docs/opening_images.md))

> **The sections must be in the order they were cut**, starting from either end of the brain. DEPTH uses this order to
> place them.
> - **Several sections on a slide:** mount them in rows, left to right and then the next row, or in columns. They may
>   lie at any angle. See [Mounting the sections](https://ryhattori.github.io/DEPTH/sections.html).
> - **One section per image:** number the files in cutting order (`brain_s001.tif`, `brain_s002.tif`, …). See
>   [Numbering the files](https://ryhattori.github.io/DEPTH/opening_images.html#one-section-per-image-number-the-files-in-cutting-order).

> **The pixel size must be right.** DEPTH takes it from the image's metadata, and the placement and every measured area depend
> on it. Check the µm/pixel shown beside each image when you open it. If the metadata has none, or a wrong one (some programs
> leave the old value when they stitch or shrink an image), type the right one in the same dialog. See
> [Pixel size](https://ryhattori.github.io/DEPTH/opening_images.html#pixel-size).

<img src="docs/shots/open.png" width="70%" alt="The opening dialog: the image files with their size, pixel size and channels, and the choices for channels and import size">

**2. Place the sections.** One click finds the sections and places each in the atlas: its position
along the brain, the cutting angle, its rotation and its size. Sections may lie at any angle on the
slide, be torn, have parts missing, or be in pieces - hemispheres and olfactory bulbs apart, some face
down. ([Placing the sections](docs/placing.md))

<img src="docs/figures/placing.png" width="100%" alt="How a section is placed: read by the network, a cutting plane fitted, the series lined up, the outline snapped to the tissue; sections in pieces placed piece by piece">

**3. Check and correct.** The atlas's regions are drawn over every section. Step through them and
correct what is off by typing numbers, dragging, or setting landmarks.
([Checking and correcting](docs/checking.md))

<img src="docs/shots/atlas.png" width="100%" alt="The DEPTH window: the slides and sections on the left, a section with the atlas's region outlines over it in the middle, and the three steps of the work on the right">

<img src="docs/shots/regions.png" width="70%" alt="A coronal section with the atlas's regions filled in their colors and named">

**4. Measure and export.** Region areas, intensities, cell counts and co-labeled cells in each
channel, per section and for the whole brain, as tables; sections with the atlas over them as
pictures; placements as QuickNII / VisuAlign files.
([Measuring and exporting](docs/measuring.md))

**5. See the brain in 3D.** The brain is rebuilt from its sections in the atlas's space, to explore in
coronal, sagittal and horizontal views and in 3D, and to save as a volume.
([The brain in 3D](docs/brain_3d.md))

<img src="docs/shots/atlas3d.png" width="100%" alt="The 3D explorer: an original section, sagittal and horizontal slices through the rebuilt brain, and the brain in 3D with a region picked out">

## Install

On Windows the simplest way is the installer: `DEPTH-Setup-<version>.exe` from
[Releases](https://github.com/ryhattori/DEPTH/releases), which sets up its own Python and DEPTH (no administrator
rights, nothing installed first). See [Installing](docs/installation.md#windows-the-installer).

With Python 3.10 or newer, on Windows, macOS or Linux:

```bash
pip install "depth-registration[all] @ git+https://github.com/ryhattori/DEPTH.git"
```

`[all]` is the application with the readers of microscope file formats. The two networks DEPTH uses
come with the package; nothing else is downloaded except the atlas, the first time it is chosen.
More in [Installing](docs/installation.md).

## Start

```bash
depth
```

DEPTH asks for your images and opens its window. The manual is in the window too: the *Manual* button, or F1. Images or folders can also be given on the command
line: `depth slide1.czi slide2.czi`.

**Example data to try it on:** four whole-slide images of serial coronal sections of one mouse brain (DAPI and
tdTomato, 4×), on Zenodo: [doi:10.5281/zenodo.24963340](https://doi.org/10.5281/zenodo.24963340) (3.9 GB). Unzip it
and open the `DEPTH_example_brain` folder.

## From Python

The placement itself is a library, `depth_registration`, for batch jobs and for use inside other
programs:

```python
from depth_registration import place_folder

res = place_folder("sections/", um_per_px=1.689)     # one image per section, files named ..._s012.png
```

It writes QuickNII / VisuAlign placements. See [The Python library](docs/python_library.md).

## With FathomScan

[FathomScan](https://github.com/ryhattori/FathomScan), a whole-slide scanning program, installs DEPTH
and opens this same window straight after a scan.

## Retraining the networks

The training code, the synthetic-section and synthetic-slide generators and the training configurations of the
networks DEPTH ships are in [DEPTH-training](https://github.com/ryhattori/DEPTH-training). Placing sections needs
none of it.

## Licences

- **Code:** GPL-3.0-or-later (`LICENSE`).
- **Section network** (`stage_a.onnx`, in `depth_registration/weights`): **Built with DINOv3**. Its
  weights derive from Meta's DINOv3 and are distributed under the DINOv3 License (`DINOv3_LICENSE.md`,
  beside them). Anything that ships them must include that license and say "Built with DINOv3" in its
  documentation.
- **Slide network** (`slide_seg.onnx`): trained from scratch, distributed under the code's license.
- **Atlas masks** (`masks_25.npz`) and the atlases: derived from the Allen Mouse Brain Common
  Coordinate Framework v3 (© Allen Institute for Brain Science), under the Allen Institute's terms.
  See [The atlas](docs/atlas.md).

## Citation

If you use DEPTH in your research, please cite the following paper:

Zamudio F\*, Lekah E\*, Sohn K\*, Amrein Almira A\*, Hattori R. From slides to atlas in minutes: adaptive slide scanning and damage-robust 3D brain registration. *bioRxiv* (2026).
[doi:10.64898/2026.12.12.773439](https://www.biorxiv.org/content/10.64898/2026.12.12.773439v1)

\* These authors contributed equally.
