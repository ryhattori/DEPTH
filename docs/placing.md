# Placing the sections

![How a section is placed: the image, the network reading where each part lies in the atlas, a cutting plane fitted, the series lined up, and the outline snapped to the tissue; sections in pieces are placed piece by piece](figures/placing.png){ .diagram }

*Place all sections* places every ticked section of every slide, then finds the ones mounted face
down and snaps the outlines to the tissue. Each of these can be turned off under *Options*.

![Step 1, Place the sections, with its Options open: the atlas, the plane the sections were cut in, the channel, Place all sections, and the options for the series, the spacing, which way the numbers run, sections face down and the snap to the tissue](shots/step1_options.png){ .screenshot style="width:60%" }

Above the button: the *Atlas*, the plane the *Sections* were *cut* in, and the *Channel* the sections are
found and placed by (the one chosen when opening).

## Coronal series: DEPTH's network

The network reads, for every part of a section, where in the
atlas it lies, and the section's place, cutting angle, rotation and size are fitted from that. A
section may lie at any angle, in pieces, torn or with parts missing; pieces that touch are cut apart
where the network reads two places. Each placement is then nudged so the atlas outline matches the
tissue's edge.

The series can be kept three ways:

| *Series* | meaning |
|---|---|
| *In section order* (default) | one cutting angle for the series, positions on a smooth curve through the section numbers; two hemispheres numbered apart are taken as one section, and a lost section as a gap |
| *In order, evenly spaced* | as above, with the distance between consecutive section numbers given by you |
| *Each section on its own* | each section placed by itself |

Set *Numbers run* if you know which way the numbers go (toward posterior or anterior): a few misread
sections then cannot turn the series round.

## Sagittal and horizontal series: the search

Each section is matched against the atlas's planes:
a position along the series, but no tilt or rotation. Check every section. Sagittal sections are
searched in one hemisphere (the two are mirror images, so no image can tell them apart). With *Find
how each section lies (any angle)* ticked, each section is stood upright first, from its mirror axis
and from its neighbours in the series; untick it if every section is already upright.

## Sections to check

With the series kept in order, DEPTH also reads each section on its own. A
section whose own reading lies more than 0.5 mm from the series line is named in the short message
after placing. It may have been mounted out of order, be a piece that came off another section, or be
misread. It stays on the line, unless the line contradicts its anatomy; then it stays where it reads.
Either way, on that section *DEPTH's other reading* switches between the two placements, and back.

## Sections in pieces

DEPTH also reads each piece of a section on its own: a hemisphere or bulb
that came off, turned, face down, or pushed against another. Where a piece reads more than 0.2 mm
from where the section's largest piece puts it, every piece is placed by its own reading and set into
the section's frame where DEPTH read it, so the frame shows the section put back together as it lay
in the brain. Such sections are noted "pieces set as DEPTH read them" in the list. A section whose
pieces read apart but cannot be set apart is "placed by its largest piece"; check its other pieces by
eye.

## Sections out of line

A series is mounted alike and cut from one brain. A section that reads
turned more than 90° from the sections either side of it, or set more than 1 mm off the midline they
share, was misread - most often a bulb section. It is set from its neighbours' poses instead ("out of
line with the series"), unless its own reading fits the atlas clearly better. Every section is kept
inside the atlas along the series ("moved inside the atlas's brain").

## Sections mounted face down

A coronal or horizontal section mounted face down looks almost the
same, because the brain is nearly symmetric; the atlas fits it as well as ever, but with its
hemispheres swapped. Its neighbours can tell. With *Find sections mounted face down* ticked, each
placed section is compared with the sections up to three places along the series, and one whose
left-right differences are the mirror image of its neighbours' is turned over. A section is turned
only when its neighbours say so well beyond chance; the rest are left and named, so you can check
them by eye. *Faces judged in* compares in all channels, or in the one that shows something one-sided
best. *Check faces* does the same for sections already placed.

What the images cannot tell is which way round the whole series is: if every section were face down,
they would all agree. If you know which side an injection or a mark is on, check it. If it is on the
wrong side, *Swap left and right* turns every section over at once. *Mounted face down* turns one
section over by hand.

## Snapping the outlines to the tissue

A section shrinks or swells a little when it is cut and
mounted, so even a well-placed atlas sits a little off its edge. *Snap to tissue* (this section) and
*Snap all sections* bend the atlas's outline onto the tissue's edge, its inside following; *Place all
sections* does it as it places them. Each point of the outline moves to a clean edge (tissue on one
side, glass on the other): outward up to 0.6 mm, inward up to 0.2 mm. A point moving unlike its
neighbours is dropped, the outline at the image's edge is left alone, and nothing is bent so far that
part of the brain is stretched or squeezed more than twofold. Where the hemispheres lie apart, each
side is bent by itself and the gap between them stays empty. A piece torn partly off and bent where
it lies is found by its cracks and fitted by itself; the cracks stay empty. A section is snapped only
where it then fits its tissue better; the rest are left as placed and listed. The snap is made of
landmarks like any others: move or remove them, or snap again.
