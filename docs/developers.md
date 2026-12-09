# For developers

## Code layout


| package | contents |
|---|---|
| `depth_registration/` | the library: `place.py` (reading and placing sections), `refine.py`, `slides.py` (the slide network), `models.py` (the model files), `weights/` (the networks) |
| `depth_gui/` | the application: `app.py` (start), `manual.py` (opens this manual), `picker.py` (the opening dialog), `readers.py` (file formats), `importing.py` (image to slide folder), `atlas.py` (sections, placements, measuring, rebuilding), `atlaswindow.py` (the window), `atlas3d.py` (the 3D explorer), `_atlas_kernel.py` (compiled loops) |

## Adding a file format

A reader is two functions in `readers.py`: one that lists a file's images
without reading pixels (`Scene`: size, channels, pixel size) and one that reads an image as
`{channel: 2-D array}`. Add them to `backends()` for the file's suffix.

## The networks

`stage_a.onnx` (the section network) is a ConvNeXt-Tiny encoder with a
feature-pyramid decoder. For every 100-µm cell of the image it predicts the CCFv3 coordinate, an
uncertainty, a tissue mask and which side of the midline the tissue lies on; planes are robust fits to
those coordinates. Its encoder started from Meta's DINOv3 ConvNeXt-Tiny. It was trained on synthetic
sections cut from the CCFv3 at random planes, with realistic damage and mounting, and on Allen ISH and
connectivity sections at their registered positions. `slide_seg.onnx` (the slide network) is a
separate, smaller residual U-Net trained from scratch on synthetic slides and real slides: per pixel it
gives tissue, a heatmap of section centers and the offset to the pixel's section center, so a
section's pieces vote for one center however far apart they lie.

The code that trained both networks, their synthetic-section and synthetic-slide generators and the
training configurations are in [DEPTH-training](https://github.com/ryhattori/DEPTH-training), for
retraining or extending them.

## Releasing a model (maintainers)

The current weights are in the repository
(`depth_registration/weights/model-v<version>`, only the current version's) and are assets of a GitHub
release tagged `model-v<version>`. `depth_registration/models.py` pins their sizes and SHA-256s, and
`download_model()` refuses anything else. For a new model: put the files in
`depth_registration/weights/model-v<version>/` (removing the version before it), update
`MODEL_VERSION` and `FILES`, publish the release, and tag the code.
`python -m depth_registration --download --from FOLDER` installs from a local copy, for computers
offline.

**Tests** are plain scripts that exit non-zero on failure:

```bash
set QT_QPA_PLATFORM=offscreen
python tests/test_import.py
```

The application holds numpy below 2: under numpy 2 the compiled loops differ from numpy's own in the
last bit, and `tests/test_atlas_fast.py` fails.

## The pictures in this manual

The drawn figures (`docs/figures`) are written in code in
`tools/make_docs_figures.py`. The screenshots (`docs/shots`) are made by `tools/make_docs_shots.py`: the
opening dialog from made-up files, the windows from one slide's folder. Run it again after changing the window, rather
than editing the pictures.
