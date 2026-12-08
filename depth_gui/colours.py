"""Composite colours for channels."""
from __future__ import annotations

# Conventional composite colours, not the physical colour of the excitation light: a DAPI-like channel is read as
# cyan, and the two longer wavelengths as green and red, whatever wavelength happens to excite them.
DISPLAY_COLOURS = {
    "385": (0, 255, 255),
    "473": (0, 255, 0),
    "568": (255, 0, 0),
}
# Used when a channel is not one of the three above, so an unfamiliar channel still gets a distinguishable colour
# rather than white.
_FALLBACK_COLOURS = [(0, 255, 255), (0, 255, 0), (255, 0, 0),
                     (255, 0, 255), (255, 255, 0), (120, 160, 255)]


def display_colour(name: str, index: int = 0) -> tuple[int, int, int]:
    """The composite colour for a channel."""
    if name in DISPLAY_COLOURS:
        return DISPLAY_COLOURS[name]
    return _FALLBACK_COLOURS[index % len(_FALLBACK_COLOURS)]
