# Opening your images

When DEPTH starts it asks for the images. The same dialog opens from *Add slides…* in the window.

![The opening dialog: the list of image files with their size, pixel size and channels; what each image is; the channel table; the channel to find and place the sections by; the import size; and how color images are read](shots/open.png){ .screenshot style="width:80%" }

## Where the images are

Keep the images on the computer's internal SSD while you work on them. DEPTH reads the slides when
they open and reads each section again as you move through them, and it writes its registration
beside the images. From a USB hard drive or a network share, all of this is much slower: copy the
slides to the SSD first, and move them back when you are done.

## Adding images

*Add images…* takes image files; *Add a folder…* lists every image in a folder;
files and folders can also be dropped on the list. Each line shows the image's size, its pixel size
and its channels as the file gives them. Check the pixel size here: it [must be right](#pixel-size). A file that holds several images - the scenes of a slide
scanner's file, the positions of an acquisition - is listed image by image. A file that cannot be
read is reported and left out.

## Order

The list's order is the order the sections were cut in. Files are sorted the way people
number them (`s2` before `s10`); *Up* and *Down* move the selected line. Untick what you do not want.

### One section per image: number the files in cutting order

With one section in each image, give the files numbers in the order the sections were cut, for example
`brain_s001.tif`, `brain_s002.tif`, `brain_s003.tif`:

- **Either end can come first.** Section 1 can be the front (anterior) or the back (posterior) of the
  brain. DEPTH finds out which way the numbers go; if you know, set [*Numbers run*](placing.md) under
  *Options* in step 1.
- **The order matters.** By default DEPTH lays the series on a smooth curve through the section
  numbers, which corrects sections it misreads. Files in a mixed-up order work against that.
- **If the order is not known**, set *Series* to *Each section on its own* under *Options* in step 1.
- **A missing section leaves no gap here.** The window numbers the images by their place in the list.
  The numbers in the file names only sort them. (The [Python library](python_library.md#input) keeps
  the numbers in the names, and so the gaps.)

For slides with several sections, the order comes from where each section lies on the slide: see
[Mounting the sections](sections.md#mounting-the-sections).

## Each image is…

![Two kinds of image: a slide with several sections, which are found, numbered and put together from their pieces; and one section per image, where the files' order is the sections' order](figures/inputs.png){ .diagram }

Choose what one image holds. This applies to every image in the dialog.

| choice | what DEPTH does |
|---|---|
| *a slide with several sections* | finds the sections on the slide (see [Mounting the sections](sections.md#mounting-the-sections)), numbers them in reading order (*by rows*: rows from the top, left to right; or *by columns*: columns from the left, top to bottom), and puts together the pieces of sections that came apart on the glass, using the slide network |
| *one section* | takes all the tissue in the image as one section; the images' order is the sections' order. The slide network is not used |

## One file per channel

Some microscopes save each channel of an image as a file of its own, for example `slide1_DAPI.tif`,
`slide1_GFP.tif` and `slide1_tdTom.tif`. DEPTH lists files like these as one image, `slide1`, with
the channels DAPI, GFP and tdTom, when *Files named alike apart from a channel are the channels of one
image* is ticked (the default). The files must be in the same folder, and their names must be the same
apart from one part, set off by `_`, `-`, `.` or a space, that names a channel. These name a channel:

- a stain, fluorescent protein or dye: DAPI, Hoechst, Nissl, GFP, YFP, tdTom, mCherry, Cy3, AF647, and
  others like them;
- a wavelength from 350 to 799, with or without `nm`: `488`, `561nm`;
- a channel number: `ch1`, `c2`, `w1`.

Other numbers do not name a channel, so `slide_s01.tif` and `slide_s02.tif` stay two slides. The files
of one image must have the same size and pixel size and hold one channel each; a channel saved as a
color picture counts as one channel. Files named as one image that do not meet this are listed one by
one, and DEPTH says why. The slide is made in a folder `<name>_channels_atlas` beside the files.
Untick the box to list every file on its own.

## Channels

The table lists the channels by their names in the file. Untick a channel to leave it
out. Type a new name in *Name to give it* to rename one; a name that is a wavelength (`488`) is shown
in that color's usual display color.

## Find and place the sections by

One channel is used to find the sections and place them in the
atlas. Choose a nuclear stain (DAPI, Hoechst, Nissl, NeuroTrace) if there is one - DEPTH picks it by
its name when it can - or otherwise the channel that shows the most of the tissue. The other
channels are what you measure.

## Multi-dimensional files

A Z-stack is projected to one image (the brightest value through the
stack). A time series gives its first frame.

## Import the pixels

A whole-slide file from a 20x or 40x scanner is far finer than the atlas needs
and can be tens of gigabytes. *Import the pixels* offers each side halved, quartered or an eighth, and
says what the result takes on disk. DEPTH suggests a size for very large images. The pixel size is
scaled with it, so measurements stay in true units. Cell counts need the cells resolved: for counting,
keep about 2 µm a pixel or finer.

## Color images are…

A color (RGB) image may be bright field (dark tissue on a bright ground) or
fluorescence photographed in color. *judged from each image* decides from the image's ground. A
bright-field image is given one more channel, `tissue` - its gray, inverted, so tissue is bright - and
is found and placed by that. Parts a slide scanner did not image (pure black in the file) are treated
as no image.

## Pixel size

**Check the pixel size of every image before opening it.** The placement and all measured areas depend on
it, and DEPTH cannot tell that the value in an image's metadata is wrong.

The pixel size is taken from the image's metadata. *Pixel size of the images that do not say it*
appears only when an image does not carry one (most PNG and JPEG files): type it in micrometers per
pixel.

The pixel size in the metadata can be wrong: some programs keep the old value when they stitch or shrink an
image. Compare the value on each line with what your microscope gives. To correct it, tick *Use this
pixel size instead of the files' own* and type the right one. It is used for every ticked line that has
a pixel size of its own, and the line then shows both, such as `0.65 µm/pixel (file says 1.3)`. Files that
need different values are corrected one at a time, with the others unticked: open them, then open the
set together. DEPTH remembers the correction for each image, and the image files are not changed.

The areas of a FathomScan scan carry the pixel size of the microscope's calibration. If that was off when
the scan was made, correct it here in the same way. Measure the right value first, with *Check geometry* in
FathomScan. The stitched files keep their old value, so other programs still read that one.

If an image was already registered at another pixel size, DEPTH asks first, then finds and places its
sections again. The earlier registration is kept as `atlas_registration_at_<pixel size>um.json`, in the image's `_atlas` folder
or the scanned area's own. Close the window that shows an image before correcting it.

## File formats


| format | read by |
|---|---|
| TIFF, OME-TIFF (pyramids too), ImageJ stacks, BigTIFF, Hamamatsu NDPI, Aperio SVS, Leica SCN, PerkinElmer/Akoya QPTIFF, Zeiss LSM | tifffile |
| PNG, JPEG, BMP | Pillow |
| Zeiss CZI (scenes, mosaics) | pylibCZIrw, or czifile |
| Nikon ND2 (positions) | nd2 |
| Leica LIF | readlif |
| Olympus/Evident VSI, Zeiss ZVI | slideio |
| anything else Bio-Formats reads (Olympus OIR/OIB, Imaris IMS, ...) | bioio with bioio-bioformats (needs Java) |

All but Zeiss LSM and the Bio-Formats route have been run on real files from the instruments. If a
file needs a reader that is not installed, DEPTH names the package to install. If your format is not
listed, export OME-TIFF from the microscope's software: it carries the channel names and pixel size.

## What happens on Open

Each image is read once and written as a *slide folder* beside it, named
`<image name>_atlas` (a second image of the same file: `<image name>_scene2_atlas`). The folder holds
one 16-bit TIFF per channel and, later, the registration. The same image opened again is not read
again unless the file or your choices changed. Everything you do is saved in that folder as you go:
open the images again and you carry on where you left off.
