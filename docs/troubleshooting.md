# Troubleshooting

| what you see | what to do |
|---|---|
| "reading .czi files needs a package that is not installed" (or .nd2, .lif, .vsi) | install the package the message names, or `pip install "depth-registration[all] @ git+https://github.com/ryhattori/DEPTH.git"` |
| the dialog asks for a pixel size | the file does not carry one: type it (µm per pixel). The placements' size and all areas depend on it |
| areas or sizes are wrong by a constant factor | the image's metadata (or a scan's calibration) has a wrong pixel size: open it again with [*Use this pixel size instead of the files' own*](opening_images.md#pixel-size) |
| the channels are named c1, c2, ... | the file has no channel names: rename them in the dialog |
| no sections are found, or the whole image is one section | the wrong channel is chosen under *Find and place the sections by*, or a bright-field image was read as fluorescence: set *Color images are* to *bright field* and open again |
| two sections are joined, or one is split | select them and use *Split* or *Join*, or *Draw one…* |
| a section is placed far from its neighbors | try *DEPTH's other reading*; otherwise set its position under *Adjust by hand* |
| left and right are swapped on one section | tick *Mounted face down* for it; for the whole series, *Swap left and right* |
| opening a whole-slide file takes very long or fills the disk | choose a smaller size under *Import the pixels* |
| opening the slides, or moving between sections, is slow | copy the images to the computer's internal SSD: a USB hard drive or a network share is much slower |
| the 3D view is empty or says it cannot draw | the session has no graphics card (remote desktop): use *Open in napari*, or the three slice views |
| the first start is slow | the inner loops are compiled once; later starts are fast |
| a step is far slower than usual, or seems stuck | close other programs that use much memory and check the computer's memory in Task Manager; to see where DEPTH waits, start it with the environment variable `DEPTH_STACKS` set to a file (see below) and send that file with your report |
| an atlas download fails | check the connection and choose the atlas again; a partial download in `.brainglobe` can be deleted |

## Where DEPTH waits

When a step is much slower than usual, DEPTH can write what each of its threads is doing to a file every few
seconds. Start it from a terminal where its environment is active, with `DEPTH_STACKS` set to the file:

```powershell
$env:DEPTH_STACKS = "$HOME\DEPTH_stacks.txt"
python -m depth_gui
```

Let the slow step run for a minute, then close DEPTH and send the file with your report. `DEPTH_STACKS_EVERY`
sets the seconds between writes (5 by default). Without `DEPTH_STACKS` nothing is written.
