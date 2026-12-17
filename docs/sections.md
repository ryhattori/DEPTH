# The sections

## Mounting the sections

![Mounting the sections: numbered by rows (rows from the top, left to right) or by columns (columns from the left, top to bottom), each section at any angle; what matters is the order they were cut in, rows kept level](figures/mounting.png){ .diagram }

What matters on the slides is the **order** of the sections, not their angle: a section may lie at any angle, sideways or upside down. The series may start at either end. Section 1 can be the front (anterior, olfactory bulbs) or the back (posterior, cerebellum): with *Numbers run* (under *Options* in step 1) left at *Found from the sections*, DEPTH works out which way the numbers go. If you know, choose *1 is the front (anterior)* or *1 is the back (posterior)*, so that a few misread sections cannot turn the series round.

DEPTH numbers the sections on a slide in reading order, rows from the top and left to right within a
row, as the slide appears in its image. Placing uses this order, since by default it lays the series
on a smooth curve through the section numbers. Mounting the sections in this pattern, in the order
they were cut, lets DEPTH take the cutting order straight from the slides. Start at the top left of
the first slide, fill each row from left to right before starting the next, and fill the slides one
after another. Keep each row level, because a section whose center lies more than half a section's
height above or below the rest of its row is read as the start of a new row. The pieces of a torn
section stay together in that section's place.

Sections mounted in columns (top to bottom, then the next column to the right) are numbered that way
when *by columns* is chosen, either when the slides are opened (*Each image is a slide with several
sections, numbered by columns*) or beside *Reading order* in the window. In FathomScan the same choice
is also under *Then register the brain sections to an atlas* (*Sections mounted*), so that slides
registered straight after a scan are numbered that way too. It is one setting wherever it is changed,
kept on the computer for the next time. Each column is then kept
straight in the same way, within half a section's width. Sections mounted in any other pattern (back
and forth along the rows, for example) can be put in order in the list before they are placed. The
list is described under [Changing what was found](#changing-what-was-found).

## Slides with several sections

Tissue brighter than the glass is found on the slide. Torn pieces
of one section are joined: halves side by side, bulbs under their hemispheres, and a curved flap of
cortex or cerebellum lying beside the section it came off. Strips along an edge are ignored. Two
pieces matched as halves that DEPTH reads as each crossing the midline are two whole sections side by
side, and are kept apart. The sections are numbered in reading order: rows from the top, left to
right within a row, or, with *by columns*, columns from the left, top to bottom within a column.

## Images of one section

All the tissue found in the image is the one section. If nothing is found,
the whole image is taken.

*Put sections that came apart back together* (under the slide) turns the joining of pieces on and off.

## Changing what was found

In the list of sections:

- Untick a section to leave it out. It keeps its number, so the spacing of the others stays right.
- Drag a section to another place, or use *Reading order* and *Reverse*. The choice beside *Reading
  order* (*by rows* or *by columns*) numbers this slide's sections that way, and the slides found after
  it too.
- *Draw one…* adds a section that was missed, or one that was joined to a neighbor (untick the
  joined one).
- Select sections (Ctrl- or Shift-click) and *Join* makes them one section; *Split* takes a section
  apart into the pieces it was made of. Either discards their placements: place them again.
- *Find again* finds this slide's sections afresh. *Find sections again…* under *1 Place the
  sections* does it on every slide of the series and then places them - use it after an update so that a series registered with an earlier version is
  found again with the current one. Both discard placements, landmarks, Joins and
  Splits.
- A registration saved by an earlier version is checked when it is opened: if the current version would
  find different sections on a slide (two pieces of one section that were kept as two sections, for
  example), the window says so and offers *Find and place*. *Keep as saved* leaves everything as it is;
  the question is asked once.

*Turn left / Turn right* turns the slide on screen; the files are not changed. Sections may lie at
any angle.

## The plane they were cut in

*Sections cut* is coronal by default; sagittal and horizontal series
are taken too. For each, the section's axes and tilts are the plane's own, and the slider *Along the
series* moves it along the axis the series runs along. Changing the plane keeps every placement where
it is, described in the new plane's terms. DEPTH's networks are for coronal sections; sagittal and
horizontal series are placed by a search (below).
