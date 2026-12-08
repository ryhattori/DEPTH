# Files and settings

**Beside each image**, in its slide folder `<image name>_atlas`:

| file | contents |
|---|---|
| `stitched_ch<name>.tif` | one 16-bit TIFF per channel, with the pixel size (`tissue` for a bright-field image) |
| `imported.json` | which image the folder was made from and how (size, channels, one section or a slide) |
| `atlas_registration.json` | every section's box, number, placement and landmarks; the atlas; the measurement settings. Saved as you work |
| `atlas_registration_quicknii.json` | the same placements for QuickNII and VisuAlign |
| `atlas_series.json` | in the first slide's folder: the slides of the series, in order |
| `bleedthrough.json` | the bleed-through rule, if one is set |
| `atlas_cache/` | what is kept to open the series again quickly (shrunk images, DEPTH's readings). Safe to delete: it is made again |

To start a slide over, delete `atlas_registration.json` (and `atlas_cache/`). To free disk space
after a project, the whole `_atlas` folder can be deleted once the tables are exported; opening the
image again makes it anew, without your corrections.

## In your home folder

`.depth/models` (the networks and atlas masks; `DEPTH_MODELS` moves it) and
`.brainglobe` (the atlases).

## Settings

The window remembers its choices (the atlas, channels, options, last folder) in the
system's settings store under *DEPTH*. Setting the environment variable `DEPTH_SETTINGS_FILE` to a
file's path keeps them in that file instead.
