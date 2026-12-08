# Opening your images

When DEPTH starts it asks for the images. The same dialog opens from *Add slides…* in the window.

![The opening dialog: the list of image files with their size, pixel size and channels; what each image is; the channel table; the channel to find and place the sections by; the import size; and how colour images are read](shots/open.png){ .screenshot style="width:80%" }

## Where the images are

Keep the images on the computer's internal SSD while you work on them. DEPTH reads the slides when
they open and reads each section again as you move through them, and it writes its registration
beside the images. From a USB hard drive or a network share, all of this is much slower: copy the
slides to the SSD first, and move them back when you are done.

## Adding images

*Add images…* takes image files; *Add a folder…* lists every image in a folder;
files and folders can also be dropped on the list. Each line shows the image's size, its pixel size
and its channels as the file gives them. A file that holds several images - the scenes of a slide
scanner's file, the positions of an acquisition - is listed image by image. A file that cannot be
read is reported and left out.

## Order

The list's order is the order the sections were cut in. Files are sorted the way people
number them (`s2` before `s10`); *Up* and *Down* move the selected line. Untick what you do not want.

## Each image is…

![Two kinds of image: a slide with several sections, which are found, numbered and put together from their pieces; and one section per image, where the files' order is the sections' order](figures/inputs.png){ .diagram }

Choose what one image holds. This applies to every image in the dialog.

| choice | what DEPTH does |
|---|---|
| *a slide with several sections* | finds the sections on the slide, numbers them in reading order (rows from the top, left to right), and puts together the pieces of sections that came apart on the glass, using the slide network |
| *one section* | takes all the tissue in the image as one section; the images' order is the sections' order. The slide network is not used |

## Channels

The table lists the channels by their names in the file. Untick a channel to leave it
out. Type a new name in *Name to give it* to rename one; a name that is a wavelength (`488`) is shown
in that colour's usual display colour.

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

## Colour images are…

A colour (RGB) image may be bright field (dark tissue on a bright ground) or
fluorescence photographed in colour. *judged from each image* decides from the image's ground. A
bright-field image is given one more channel, `tissue` - its grey, inverted, so tissue is bright - and
is found and placed by that. Parts a slide scanner did not image (pure black in the file) are treated
as no image.

## Pixel size

The pixel size is taken from the file. *Pixel size of the images that do not say it*
appears only when an image does not carry one (most PNG and JPEG files): type it in micrometres per
pixel. A file's own pixel size is always used when it has one.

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
