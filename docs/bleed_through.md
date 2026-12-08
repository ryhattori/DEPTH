# Bleed-through

A fluorophore can show in a channel not meant for it - through a multiband filter, tdTomato shows in
the green channel, for example. It shows there as a fixed fraction of its own channel's signal, so
*Bleed-through…* (under *Display*) takes that fraction off:

1. *Take off*: the channel the unwanted signal shows in.
2. *a fraction of*: the fluorophore's own channel.
3. The fraction: type it, or press *Measure*.

*Measure* finds how far the target channel rises with the source's brightest 0.5 % against the tissue
at large. Only what the source has above the tissue at large counts as the fluorophore's, so the
tissue's own glow is kept in both channels. Measure on a brain with that fluorophore alone. Where a
real label shows in both channels in the same cells, type the fraction measured on such a brain.

The rule is kept beside each slide's images (`bleedthrough.json`) and applies to the whole series.
Everything sees the corrected channel: the view, measurements, cells, exported images and the 3D
brain. The image files are never changed. *No correction* takes it off again.
