# The window

![The atlas window: the slides of the series, one slide with its numbered sections, one section with the atlas's region outlines over it and a region picked out, and its place in the atlas](shots/atlas.png){ .screenshot }

On the left are the slides and the sections of the one chosen. In the middle is the section with the
atlas over it. On the right is the work in three steps, each with its main button: *1 Place the
sections*, *2 Check each section*, *3 Results*. What is set once or rarely is folded away under
*Options*, *Adjust by hand*, *3D options* and *Measurement options*.

Above the section: the channel shown, the atlas as *Outlines*, *Regions* or *Off*, its *Opacity*, the
outlines' colour (the coloured button: on screen and in exported images), *Names*, the pixel size
drawn and *Landmarks*.

![The left side of the window: the slides of the series, the slide chosen with its sections boxed and numbered, the buttons to turn it and find or draw sections, and the list of sections with where each was placed](shots/slides.png){ .screenshot style="width:36%" }

## A series of slides

Sections of one brain usually fill several slides or many images. Everything
opened together is one series. *Open other slides…* leaves these and opens another set (this series is saved, and opens again when its
slides are chosen). *Add slides…* adds more and numbers their sections on from the last
one's: with 12 sections on each, slide 2 holds sections 13-24. *Up* and *Down* put the slides in the
order they were cut, and *Remove* leaves one out (its images and its own registration are kept). The
series is saved in `atlas_series.json`, beside the first slide's images: opening that slide opens the
whole series, and opening another of its slides asks whether to. Placing, *Previous* and *Next*,
measuring and 3D all work on the whole series.

## Keys

Page Up / Page Down: the previous and next section. L: landmarks on and off. F: hide and
show the marker channels. The mouse wheel zooms; drag to move the image.

## Manual and updates

**This manual** opens in your web browser from the *Manual* button at the right-hand end of the tabs,
or with F1, and from the opening dialog's *Manual* button. It is the manual of the version you are
running, with search, and needs no network.

The **Updates** button, beside *Manual*, looks for a newer version on GitHub when DEPTH starts (at most once a day, in the
background) and reads **Update available** when there is one. Click it to see what is installed and what
is new, and press **Update and restart**: DEPTH closes, the update runs in a console window of its own,
and DEPTH starts again. *Check again* looks at once.

How it updates follows how it was installed: a copy installed with pip from the repository's address is
upgraded by pip, with the extras it has now; a clone of the repository is updated with
`git pull --ff-only`. A clone with changes of its own is reported and left alone: update it with git.

Opened from FathomScan, the window has no *Updates* button: FathomScan's own updates both.
