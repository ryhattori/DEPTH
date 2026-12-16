---
hide:
  - toc
---

# DEPTH

<div class="docs-hero" markdown>
DEPTH (Damage-robust Estimation of Placement in Three-dimensional Histology) places images of mouse brain sections in the 3D brain atlas, lets you check and correct every
placement, measures by brain region, and puts the brain back together in 3D. It works on images from
any microscope or slide scanner, on sections that are torn, incomplete or in pieces, and on an
ordinary computer: no graphics card is needed.
</div>

<div class="docs-steps">
<a class="docs-step" href="sections.html#mounting-the-sections"><span class="n">1</span><span class="t">Mount the sections</span><span class="d">In the order they were cut, by rows or by columns, at any angle</span></a>
<a class="docs-step" href="installation.html"><span class="n">2</span><span class="t">Install</span><span class="d">An installer on Windows, or one pip command on Windows, macOS or Linux</span></a>
<a class="docs-step" href="opening_images.html"><span class="n">3</span><span class="t">Open your images</span><span class="d">Slides with many sections, or one image per section</span></a>
<a class="docs-step" href="placing.html"><span class="n">4</span><span class="t">Place the sections</span><span class="d">One click, then check each section</span></a>
</div>

!!! tip "No images of your own yet?"
    Try DEPTH on the example data: four whole-slide images of serial coronal sections of one mouse brain
    (DAPI and tdTomato, 4×), on Zenodo: [doi:10.5281/zenodo.24963340](https://doi.org/10.5281/zenodo.24963340)
    (3.9 GB). Unzip it and open the `DEPTH_example_brain` folder.

![From images to a measured brain in five steps: open the images, place the sections, check them, measure, and see the brain in 3D](figures/workflow.png){ .diagram }

![The brain in 3D: an original coronal section with the atlas's outlines over a labeled injection, sagittal and horizontal slices through the rebuilt brain, and the brain in 3D with the injected areas picked out in color](shots/atlas3d.png){ .screenshot }

## What do you want to do?

<div class="grid cards" markdown>

-   :material-folder-open-outline:{ .lg .middle } __Open images from my microscope__

    ---

    CZI, ND2, LIF, VSI, NDPI, SVS, OME-TIFF and more; channels and pixel size.

    [:octicons-arrow-right-24: Opening your images](opening_images.md)

-   :material-brain:{ .lg .middle } __Place sections in the atlas__

    ---

    Position, cutting angle, rotation and size of every section, automatically.

    [:octicons-arrow-right-24: Placing the sections](placing.md)

-   :material-puzzle-outline:{ .lg .middle } __Work with torn sections or pieces__

    ---

    Hemispheres apart, bulbs apart, sections face down or out of line.

    [:octicons-arrow-right-24: Sections in pieces](placing.md#sections-in-pieces)

-   :material-cursor-move:{ .lg .middle } __Correct a placement by hand__

    ---

    Type numbers, drag, or set landmarks; snap the outline to the tissue.

    [:octicons-arrow-right-24: Checking and correcting](checking.md)

-   :material-table-large:{ .lg .middle } __Measure by brain region__

    ---

    Areas, intensities, cell counts and co-labeled cells, as tables.

    [:octicons-arrow-right-24: Measuring and exporting](measuring.md)

-   :material-cube-scan:{ .lg .middle } __See the brain in 3D__

    ---

    The brain rebuilt from its sections, in three slice views and in 3D.

    [:octicons-arrow-right-24: The brain in 3D](brain_3d.md)

-   :material-palette-outline:{ .lg .middle } __Remove bleed-through__

    ---

    A fluorophore that shows in a channel not meant for it.

    [:octicons-arrow-right-24: Bleed-through](bleed_through.md)

-   :material-map-outline:{ .lg .middle } __Choose the atlas__

    ---

    The atlases, their names for the regions, and their terms.

    [:octicons-arrow-right-24: The atlas](atlas.md)

-   :material-language-python:{ .lg .middle } __Use DEPTH from Python__

    ---

    The placement as a library, for batch jobs and other programs.

    [:octicons-arrow-right-24: The Python library](python_library.md)

</div>

!!! note "About this manual"
    The **Manual** button in DEPTH's window (or F1) opens the copy installed with your version; it
    works offline, search included.

## Citation

If you use DEPTH in your research, please cite the following paper:

Zamudio F\*, Lekah E\*, Sohn K\*, Amrein Almira A\*, Hattori R. From slides to atlas in minutes: adaptive slide scanning and damage-robust 3D brain registration. *bioRxiv* (2026).
[doi:10.64898/2026.12.12.773439](https://www.biorxiv.org/content/10.64898/2026.12.12.773439v1)

\* These authors contributed equally.
