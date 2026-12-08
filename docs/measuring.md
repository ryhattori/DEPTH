# Measuring and exporting

Choose what to measure under *3 Results* and *Measurement options*:

![Step 3, Results, with its options open: Explore in 3D, Measure and export, Export images; the 3D grid; and what to measure - region areas, intensities, cells and positive cells with the threshold's histogram, how regions are counted, and which files to write](shots/step3_options.png){ .screenshot style="width:70%" }

| | |
|---|---|
| *Region areas* | mm² of each region in each section |
| *Intensity* | the mean, median, sum or 95th percentile of any channel, over every full-resolution pixel of the region; or *labelled %*, the share of the region's tissue labelled in the channel |
| *Cells in* | the cells of one channel. *Nuclei* (the default): blobs of a nucleus's size (8 µm, adjustable) standing well above the tissue's own variation. *Spots*: every local maximum above the pixel noise. *Cellpose*: single cells found by Cellpose, where it is installed (below). *show* marks what is counted in the section shown |
| *Positive in* | of those cells, the ones positive in other channels - a reporter or marker in a nuclear stain's cells |

## Labelled %

The channel is averaged over a cell body (12 µm) at each pixel and compared with the
section's dimmest tissue. The threshold is taken, in this order, from the cells' signals where they
part in two groups, from the pixels' own two humps, or from the *Positive in* threshold; the table
says which. It counts labelled neuropil and fibre tracts too, so a region can be mostly labelled with
few labelled cell bodies. With coarse pixels (about 1.7 µm, a 4x objective), where single cells
cannot be told apart, this is the reliable measure for a reporter in many cells.

## Cell counts and pixel size

With coarse pixels the nuclei through a section's depth overlap: the
count is then a density to compare between regions and animals imaged the same way, not every cell.

## Cellpose

[Cellpose](https://www.cellpose.org) finds single cells with a neural network. Choose it where cells
are resolved (a 10x or 20x objective and finer); with coarse pixels it has little to work on, and
*Nuclei* is the better choice.

Cellpose is a separate program by its own authors and is not installed with DEPTH. Choosing
*Cellpose* in the list shows an *Install Cellpose...* button, which says what will be fetched and
installs it into DEPTH's Python:

- *Cellpose 4* (Cellpose-SAM): one large model for nuclei and cell bodies. It needs an NVIDIA GPU to
  be practical.
- *Cellpose 3*: its nuclei and cell-body models. Lighter, and usable without a GPU, at minutes a
  section.

A Cellpose already installed in DEPTH's Python is used as it is. Its models are downloaded from its
authors' servers the first time it runs. See Cellpose's own site for its licence and the terms of
its models.

With Cellpose chosen, the list beside it sets what to find - *nuclei* (a nuclear stain) or *cell
bodies* (a marker that fills the cell) - and the size is their typical diameter. What Cellpose finds
in a section is kept, so it is run once for each section and setting. *Positive in*, the thresholds,
the tables and the 3D view work on Cellpose's cells as on DEPTH's own.

Cellpose gives each cell's mask, not only its position, and DEPTH keeps it:

- With *show* ticked and the view zoomed in, each cell is drawn by its outline.
- *Cell mask* is offered in the list of marker measures, and is chosen (below).
- The cells table has each cell's area, and each section's masks are saved with it.

## Positive cells

How a cell is called positive:

- *Cell body* (the default): the marker's mean over a cell body round each cell, in units of the
  section's dimmest tissue (×1 is unlabelled tissue). For markers that fill the cell (tdTomato,
  GCaMP).
- *brighter than surroundings* (offered where the pixels are 1 µm or finer) also asks the cell's body
  to be at least as bright as the tissue 9-18 µm round it, so unlabelled cells among labelled ones are
  negative. With coarser pixels it is not offered: *positive* then means *in labelled tissue*, and
  *labelled %* is the measure to use.
- *At nucleus*: how far the marker stands above its surroundings at the nucleus, for a nuclear marker
  (c-Fos).
- *Cell mask* (with Cellpose's cells): the marker's mean inside each cell's own mask, in *Cell body*'s
  units, and with *brighter than surroundings* as there. With masks of nuclei and a marker that
  stays out of the nucleus, *Cell body* is the better choice.

With *from the data* (the default), each section's threshold in each channel is where its cells'
signals part in two - the dip between two humps of the histogram shown. Where they form one hump there
is no positive group to tell apart: the window says so and the threshold beside is used. Dragging the
line in the histogram sets the threshold by hand. *Review cells…* shows the calls near the threshold.

## How regions are counted

The hemispheres separately or together; the finest regions the atlas
draws, regions merged to a level of its ontology, or every structure with its subregions included;
and only pixels with tissue (leaving out tears, empty ventricles and bare glass) or everything inside
the outline.

## Measure and export…

writes, into a folder you choose:

| file | contents |
|---|---|
| `atlas_regions.csv` | a row per section and region (and hemisphere): the slide, the section's number, the atlas point under its centre (CCFv3 µm from the atlas's front, top and right edges, not from bregma), the region's id, acronym and name, and what was measured, with the thresholds used |
| `atlas_regions_totals.csv` | each region (and hemisphere) over the whole series: the number of sections it is in, its areas summed, its volume from the spacing between sections, the cells counted, and each channel's mean and sum |
| `atlas_cells.csv` | every cell counted (*Cells table*): its section, its place on the section and in the atlas, its region and side, its signal in each *Positive in* channel and whether it is positive; with Cellpose's cells, each cell's area |
| `section_NNN_cell_masks.tif` | with Cellpose's cells and the *Cells table*: each section's masks at the scan's pixels - 0 where there is no cell, else the cell's number in the section |
| `section_NNN_labels.tif` | each section's map of structure ids, 32-bit, 5 µm pixels (*Label maps*) |
| `section_NNN_overlay.png` | each section with the atlas outlines over it, for checking (*Overlays*) |
| `atlas_registration.json` | every section's box, number and placement, the atlas and the measurement settings |
| `atlas_registration_quicknii.json` | the placements for QuickNII and VisuAlign |

The spacing between sections is *Spacing*, or, left at 0, the median distance between consecutive
placed sections.

## Pictures

*Export images…* saves each placed section (or the one shown) with the atlas over it as
on screen - outlines or regions, at the opacity and colour set above the section - at 1 to 20 µm a
pixel, as PNG or TIFF with the pixel size written in, with the section's number and position on it if
you like. The channels are merged in their colours as shown, or the *Show* channel alone in grey.
