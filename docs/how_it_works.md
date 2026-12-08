# How DEPTH works

![From images to a measured brain in five steps: open the images, place the sections, check them, measure, and see the brain in 3D](figures/workflow.png){ .diagram }

After the images are opened, the window lays the work out in three numbered steps:

1. **Place the sections.** DEPTH finds the sections in your images and places each one in the atlas:
   its position along the brain, the cutting angle, its rotation and its size. Sections may lie at any
   angle, be torn, or be in pieces.
2. **Check each section.** The atlas's region outlines are drawn over each section. You step through
   them and correct what is off, by typing numbers, dragging, or setting landmarks.
3. **Results.** Region areas, intensities and cell counts are written as tables; sections are exported
   as pictures with the atlas over them; and the brain is rebuilt in 3D from its sections.

![A coronal section with the atlas's regions filled in their colours and named](shots/regions.png){ .screenshot style="width:70%" }

Two networks do the automatic part. Both come with the package and run on the computer's processor;
no graphics card is needed.

| network | what it does |
|---|---|
| the section network (39 MB) | reads, for every part of a section, where in the atlas it lies; the section's place is fitted from that |
| the slide network (51 MB) | reads a whole slide and says which pieces of tissue belong to the same section |

Nothing is uploaded anywhere. Your image files are never changed: DEPTH writes a folder beside each
image and works there (see [Files and settings](files.md)).
