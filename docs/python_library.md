# The Python library

The application is built on `depth_registration`, which can be used on its own from Python or the
command line - for batch jobs, or to put DEPTH's placements into your own pipeline. It takes one image
per section and writes QuickNII / VisuAlign placements.

```bash
python -m depth_registration FOLDER --out placements.json --um-per-px 1.689
```

```python
from depth_registration import place_images, place_folder

res = place_folder("sections/", um_per_px=1.689)                       # files named ..._s012.png
res = place_images({12: img12, 13: img13, 14: img14}, um_per_px=10.0)  # 2-D arrays, by section number
```

## Input

One image per section, any size, 8/16-bit or float, fluorescence or bright field (bright
field is inverted automatically). Files are numbered by `_sNNN` in their names. Give the pixel size
(`um_per_px`, in µm per pixel of the image as it is in the file): the library does not read it from the
file. Without it the scale is estimated from the tissue, which is less certain.

Number the sections in the order they were cut, from either end of the brain, and keep the true
numbers where a section is missing, so that the gap is kept. If the order is not known, use
`series="none"`. If any file has no `_sNNN` number, or two have the same one, `place_folder` places
every section on its own.

## Options


| option | meaning |
|---|---|
| `series="rules"` (default) | one cutting angle for the series, positions on a robust line through the section numbers |
| `series="none"` | each section placed on its own |
| `direction=+1` / `-1` | the numbers are known to run toward posterior (+1) or anterior (-1) |
| `spacing_um` | the known distance between consecutive numbers |

## Reading and placing in two steps

The network's reading of a section is the slow part; placing a
series from readings is fast. To read each section once and place (or re-place) the series later:

```python
from depth_registration import read_image, place_readings

r12 = read_image(img12, um_per_px=10.0)        # thread-safe; a dict of arrays that can be kept
res = place_readings({12: r12, 13: r13, 14: r14}, series="rules", direction=1)
```

A reading is only valid for the DEPTH version and network that made it.

## Which pieces belong to which section

The slide network reads a whole slide overview (one
nuclear-stain channel, block-averaged to about 10 µm a pixel) and gives each tissue pixel its section:

```python
from depth_registration import slides

sec = slides.section_map(overview, um_per_px=10.0)   # int16: -1 glass, 0, 1, ... sections
```

## Output

QuickNII / VisuAlign JSON: `{"slices": [{"filename", "nr", "width", "height", "anchoring", ...}]}`.

| field | meaning |
|---|---|
| `anchoring` | QuickNII's O, U, V for the image as given, in 25-µm CCFv3 voxels. Always the face-up reading, seen from the anterior face |
| `plane` | `ap_c` (the CCF AP in µm where the plane crosses the brain's center line), `ml_tilt` and `dv_tilt` (degrees) |
| `pieces` | one entry per piece of tissue, each with its own `anchoring` (use it for that piece's pixels), its `side`, `part` (olfactory or brain) and `completeness` |
| `series_outlier` | set on a section whose own reading lies far from the series line; `alternative` holds its own reading |
| `halves_of` | two adjacent numbers read as the two hemispheres of one section |
| `missing_before` | sections estimated missing just before this one |
| `depth` | the model version and its weights' checksum, so every placement records what made it |

A section whose pieces lie apart has no single plane that fits them all: draw each piece's pixels with
its own `pieces[].anchoring`. Whether a section lies face down is decided from its neighbors, which
the application does and the library alone does not.
