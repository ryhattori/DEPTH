# The brain in 3D

*Explore in 3D…* rebuilds the brain from every placed section of the series in the atlas's space, on
a grid of 10-, 20- (the default), 25- or 50-µm cubes, and shows it in the window's *Brain in 3D* tab.
A series opened again with every section placed opens on that tab by itself.

![The 3D explorer: an original coronal section with the atlas's outlines over a labeled injection, sagittal and horizontal slices through the rebuilt brain, and the brain in 3D with the injected areas picked out in color](shots/atlas3d.png){ .screenshot }

## How it is rebuilt

Each voxel is filled from the section nearest to it - measured along that
section's own tilted plane - with what the section shows there.

| *Between sections* | meaning |
|---|---|
| *Nearest section* | each section fills the space halfway to its neighbors. Nothing is made up; along the series the resolution is the spacing between sections |
| *Blended between sections* | the two sections either side are mixed by distance. Smoother, but the space between them is invented |

Either way a section reaches no further than half a spacing past the ends of the series, and a gap of
more than two spacings (lost sections) is left partly empty. A whole brain at 20 µm takes about
300 MB a channel; at 10 µm, several times that.

## Exploring

Coronal, sagittal and horizontal views meet at the crosshair: click in any of them to
move it, and the other two follow. The view in the plane the series was cut in shows the original
sections themselves - full resolution as you zoom in, with the atlas as registered - and its slider
steps from section to section. The other two are slices through the rebuilt brain; their sliders (or
Page Up / Page Down, or Shift and the wheel) move them along. The letters at each view's edges are
its sides: D and V, A and P, R and L for the animal's right and left.

## Regions

Hovering names the region, reads each channel and says which section filled that point.
A right-click picks the region out in every view and in 3D; *Region* finds one by name or acronym and
moves the crosshair into it. Ctrl+right-click (or *Pick several*, ticked) adds a region to those
picked out - the layers of an area, or CA1, CA3 and the dentate gyrus - and they are shown together.
The list under it names them: double-click one to go to it, *Take out* drops those selected, *Let go*
drops them all. *Names* writes the regions' acronyms over every view.

## Regions colored by a measure

![The 3D tab colored by a measure: labeled % in 568, dark to bright, in the coronal, sagittal and horizontal views, with the measure's list, its color scale, Measure again and Plots and summary under Atlas](shots/brain3d_measure.png){ .screenshot }

*Draw* > *By a measure* colors every region by what was measured in it over the whole series, as set
under *Measurement options*: cells or positive cells per mm², the share positive, labeled %, a mean
intensity, an area or a volume. The list under *Draw* chooses the measure. The colors run from dark
to bright (viridis), from the 2nd to the 98th percentile of the regions' values, and the scale under the
list gives the two ends. A region not measured is gray. Hovering gives the region's value. The regions
are as measured: at a coarser level of the atlas, a region's subregions take its color. *Measure
again* measures anew after the options or a placement change. The numbers are those of
[Plots and summary](measuring.md#plots-and-summary), with both hemispheres together.

*Plots and summary…* under *Atlas* opens the same plots and summary table as the button in step
3, in a Plots tab beside this one. Numbers already measured here are used as they are; otherwise the
sections are measured first.

## Positive cells

*Positive cells* marks the positive cells as dots on the views, found and scored as *Cells in* and
*Positive in* are set under [Measuring and exporting](measuring.md). The list beside it chooses the
channel: *As ticked* shows the cells positive in all the channels ticked under *Positive in*; a
channel's name shows the cells positive in that channel alone, whether it is ticked or not.

## Projections

*Views* shows, instead of a slice through the crosshair, every slice along each
view's axis at once - their mean or their brightest - so an injection's extent shows in all three
directions. A range for each axis (AP, DV, ML, in the atlas's millimeters) limits the projections to
a box - one hemisphere, or the slices around an injection. *Whole brain* sets them back.

## The 3D view

The fourth view draws the rebuilt brain on the graphics card: each voxel as opaque
as it is bright above the *Threshold*, the brain's outline faintly, the regions picked out each in a
color, and frames where the three slices are. Drag to turn it and scroll to zoom; *Reset the view*
goes back. Where 3D cannot be drawn (a remote session without a graphics card, say), the view says so
and *Open in napari* does it instead.

## Saving


| button | what is saved |
|---|---|
| *Save view…* (in each view's title row) | that view as shown - zoom, colors, outlines, names, regions picked out, scale bar - as PNG or TIFF, drawn again at *'Save view…' size* (by default four times the screen's); a slice view also as PDF or SVG, the atlas's outlines, names and scale bar as lines and text. The crosshair and the 3D view's slice frames are left out |
| *Save full resolution…* (the original section's view) | the part of the section on screen at the scan's own pixels, as PNG, TIFF, PDF or SVG |
| *Save all sections with atlas overlay…* | every section (or those named, such as `1-5, 8`), each as cut, with the channels chosen (all by default) and the atlas drawn over it as the original-section view draws it, the regions' names on it if asked (their size adjustable): at low resolution (the view's pixels, about 8 µm, drawn 4× larger) or the scans' own; PNG, TIFF, PDF or SVG |
| *Save the volume…* | a 16-bit TIFF stack per channel (ImageJ's format, with the voxel size, so Fiji opens it to scale), the atlas's labels on the same grid, `volume.json` and `open_in_napari.py` |
| *Open in napari* | saves the volume to a scratch folder and opens it in napari, run in a Python of its own |

*'Save view…' size* (at the bottom of *Export*) is only for the views' own *Save view…* buttons.

For napari, a `napari-venv` in your home folder is found by itself (or choose its `python` with
*napari's Python…*). To make one:

```bash
python -m venv %USERPROFILE%\napari-venv
%USERPROFILE%\napari-venv\Scripts\pip install "napari[all]" tifffile
```
