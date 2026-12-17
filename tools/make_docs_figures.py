"""The drawn figures of the manual and the README (docs/figures/): written as SVG, rendered to PNG.

    python tools/make_docs_figures.py            # all of them
    python tools/make_docs_figures.py workflow   # just this one

The figures are drawn here in code (one function each), so their layout is changed by editing numbers, not by
dragging shapes. The pages point at the PNGs: an SVG is drawn by whoever reads it, with whatever fonts they have,
and the labels would land differently on every machine. Drawn at 2x for high-DPI screens. Same look as
FathomScan's figures (its palette and type).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"
SCALE = 2
W = 1200

INK, DIM, CARD, EDGE, ACCENT, LIGHT = "#e6edf3", "#8b949e", "#101821", "#2b3847", "#4a9eff", "#7dc0ff"
TISSUE, TISSUE_EDGE, OUTLINE, GOOD, MARK = "#5b6878", "#8fa0b3", "#ffd21f", "#4ade80", "#ff6b6b"
FONT = "Segoe UI, Inter, system-ui, Helvetica Neue, Arial, sans-serif"


def page(height: int, title: str, sub: str, body: str) -> str:
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}">
  <defs>
    <linearGradient id="ground" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1d2a3a"/><stop offset="1" stop-color="#0b1118"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{height}" rx="20" fill="url(#ground)"/>
  <g font-family="{FONT}">
    <text x="40" y="54" font-size="26" font-weight="700" fill="{INK}">{title}</text>
    <text x="40" y="80" font-size="15" fill="{DIM}">{sub}</text>
{body}
  </g>
</svg>
'''


def text(x, y, s, size=12, fill=DIM, anchor="middle", weight="400") -> str:
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>'


def lines(x, y, rows, size=12, fill=DIM, step=17) -> str:
    return "\n".join(text(x, y + i * step, r, size, fill) for i, r in enumerate(rows))


def card(x, y, w, h, number=None, title="") -> str:
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{CARD}" stroke="{EDGE}"/>']
    if number is not None:
        out.append(f'<circle cx="{x + 28}" cy="{y + 30}" r="15" fill="{ACCENT}"/>')
        out.append(text(x + 28, y + 35, str(number), 14, "#0b1118", weight="700"))
        out.append(text(x + 52, y + 36, title, 16, INK, "start", "700"))
    elif title:
        out.append(text(x + 20, y + 34, title, 16, INK, "start", "700"))
    return "\n".join(out)


def arrow(x, y) -> str:
    """A small arrowhead pointing right, its tip at (x, y)."""
    return f'<polygon points="{x},{y} {x - 12},{y - 7} {x - 12},{y + 7}" fill="{ACCENT}"/>'


def brain(cx, cy, r, fill=TISSUE, stroke=TISSUE_EDGE, inner=True, width=1.5, dash="") -> str:
    """A coronal section, drawn simply: two lobes meeting at the midline, with a few structures inside."""
    ry = r * 0.66
    d = (f"M {cx},{cy - ry * 0.80} C {cx - r * 0.35},{cy - ry * 1.25} {cx - r * 1.05},{cy - ry * 0.95} {cx - r},{cy} "
         f"C {cx - r * 0.98},{cy + ry * 0.85} {cx - r * 0.30},{cy + ry * 1.10} {cx},{cy + ry * 0.82} "
         f"C {cx + r * 0.30},{cy + ry * 1.10} {cx + r * 0.98},{cy + ry * 0.85} {cx + r},{cy} "
         f"C {cx + r * 1.05},{cy - ry * 0.95} {cx + r * 0.35},{cy - ry * 1.25} {cx},{cy - ry * 0.80} Z")
    da = f' stroke-dasharray="{dash}"' if dash else ""
    out = [f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"{da}/>']
    if inner:
        s = f'fill="none" stroke="{stroke}" stroke-width="1" opacity="0.7"'
        out.append(f'<path d="M {cx - r * 0.62},{cy - ry * 0.15} Q {cx},{cy - ry * 0.75} {cx + r * 0.62},{cy - ry * 0.15}" {s}/>')
        out.append(f'<ellipse cx="{cx - r * 0.30}" cy="{cy + ry * 0.25}" rx="{r * 0.22}" ry="{ry * 0.26}" {s}/>')
        out.append(f'<ellipse cx="{cx + r * 0.30}" cy="{cy + ry * 0.25}" rx="{r * 0.22}" ry="{ry * 0.26}" {s}/>')
    return "\n".join(out)


def half(cx, cy, r, side=-1, turn=0.0, fill=TISSUE, stroke=TISSUE_EDGE) -> str:
    """One hemisphere of brain(), turned by `turn` degrees about its center."""
    ry = r * 0.66
    s = side
    d = (f"M {cx},{cy - ry * 0.80} C {cx + s * r * 0.35},{cy - ry * 1.25} {cx + s * r * 1.05},{cy - ry * 0.95} {cx + s * r},{cy} "
         f"C {cx + s * r * 0.98},{cy + ry * 0.85} {cx + s * r * 0.30},{cy + ry * 1.10} {cx},{cy + ry * 0.82} Z")
    return (f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="1.5" '
            f'transform="rotate({turn} {cx + s * r * 0.5} {cy})"/>')


# a mouse brain along its length (0 front - 1 back): half its width, half its height, how far it sits low (mm)
BRAIN_PROFILE = [(0.00, 0.9, 0.8, -1.1), (0.06, 1.6, 1.3, -1.0), (0.14, 2.0, 1.6, -0.9), (0.19, 3.0, 2.1, -0.4),
                 (0.27, 4.1, 2.7, -0.1), (0.38, 4.8, 3.0, 0.0), (0.50, 5.2, 3.1, 0.0), (0.61, 5.0, 3.0, 0.0),
                 (0.68, 4.3, 2.6, -0.2), (0.72, 3.9, 2.3, -0.5), (0.78, 4.3, 2.5, -0.5), (0.86, 4.0, 2.3, -0.6),
                 (0.93, 2.9, 1.8, -0.9), (1.00, 1.5, 1.1, -1.4)]
BRAIN_MM = 13.0


def brain3d(cx, cy, scale, slices=44, yaw=56.0, pitch=24.0) -> str:
    """A mouse brain rebuilt from its sections, seen from the front, the side and above: each section an outline at
    its place along the brain, the far ones drawn first, and the three cutting planes of the 3D explorer."""
    cy_, sy_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))

    def at(px, py, pz):                                          # width, height (up), length (front negative)
        u, far = px * cy_ + pz * sy_, -px * sy_ + pz * cy_
        return cx + scale * u, cy - scale * (py * cp + far * sp)

    def profile(t):
        for (t0, a0, b0, y0), (t1, a1, b1, y1) in zip(BRAIN_PROFILE, BRAIN_PROFILE[1:]):
            if t <= t1:
                f = (t - t0) / (t1 - t0)
                f = f * f * (3 - 2 * f)
                return a0 + (a1 - a0) * f, b0 + (b1 - b0) * f, y0 + (y1 - y0) * f
        return BRAIN_PROFILE[-1][1:]

    out = []
    for k in range(slices - 1, -1, -1):                          # the back first
        t = k / (slices - 1)
        a, bb, low = profile(t)
        pz = (t - 0.5) * BRAIN_MM
        pts = []
        for i in range(28):
            ang = 2 * math.pi * i / 28
            flat = 0.86 if math.sin(ang) < 0 else 1.0            # flatter underneath
            pts.append(at(a * math.cos(ang), low + bb * flat * math.sin(ang), pz))
        shade = 0.5 + 0.5 * math.sin(k * 2.4) * math.sin(k * 0.7 + 1.0)      # sections differ in brightness
        lum = 0.80 + 0.30 * shade
        fill = "#%02x%02x%02x" % tuple(min(255, int(v * lum)) for v in (0x5b, 0x68, 0x78))
        d = "M " + " L ".join(f"{px:.1f},{py:.1f}" for px, py in pts) + " Z"
        out.append(f'<path d="{d}" fill="{fill}" stroke="#2f3a48" stroke-width="0.6"/>')
    hw, hh, hl = 5.9, 3.9, 7.2                                   # the cutting planes' half sizes (mm)
    planes = [[(-hw, -hh, -0.6), (hw, -hh, -0.6), (hw, hh, -0.6), (-hw, hh, -0.6)],          # coronal
              [(-hw, 0.2, -hl), (hw, 0.2, -hl), (hw, 0.2, hl), (-hw, 0.2, hl)],              # horizontal
              [(0.9, -hh, -hl), (0.9, hh, -hl), (0.9, hh, hl), (0.9, -hh, hl)]]              # sagittal
    for corners in planes:
        pts = " ".join("%.1f,%.1f" % at(*c) for c in corners)
        out.append(f'<polygon points="{pts}" fill="{ACCENT}" fill-opacity="0.07" stroke="{ACCENT}" '
                   f'stroke-width="1.4" stroke-linejoin="round"/>')
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ the figures

def workflow() -> tuple:
    xs = [40 + i * 228 for i in range(5)]
    y, w, h = 110, 208, 262
    b = []
    for i, (x, title) in enumerate(zip(xs, ["Open", "Place", "Check", "Measure", "3D"])):
        b.append(card(x, y, w, h, i + 1, title))
        if i:
            b.append(arrow(x - 4, y + 130))
    cy = y + 125
    # 1 open: a slide with many sections on it, or image files of one section each
    x = xs[0] + w / 2
    sx, sy = x - 88, cy - 62
    b.append(f'<rect x="{sx}" y="{sy}" width="62" height="124" rx="5" fill="#15283f" stroke="#2b4563"/>')
    b.append(f'<rect x="{sx}" y="{sy}" width="62" height="20" rx="5" fill="#22384f" stroke="#2b4563"/>')
    b.append(text(sx + 31, sy + 14, "slide", 10, LIGHT))
    for r in range(4):
        for c in range(2):
            b.append(brain(sx + 17 + c * 28, sy + 36 + r * 25, 11, inner=False, width=1))
    for k, name in enumerate(["CZI", "ND2", "VSI", "+ more"]):      # the formats: Opening your images
        fx, fy = x - 16 + k * 17, cy - 52 + k * 15
        b.append(f'<rect x="{fx}" y="{fy}" width="58" height="56" rx="6" fill="#15283f" stroke="#2b4563"/>')
        b.append(text(fx + 7, fy + 14, name, 10, LIGHT, "start"))
        b.append(brain(fx + 29, fy + 35, 16, inner=False, width=1))
    b.append(lines(x, y + 208, ["Slide images or one image", "per section, from any", "microscope or scanner"]))
    # 2 place: a section, the atlas outline arriving
    x = xs[1] + w / 2
    b.append(brain(x, cy, 62))
    b.append(brain(x + 9, cy - 7, 66, fill="none", stroke=OUTLINE, inner=True, width=1.6, dash="5,4"))
    b.append(lines(x, y + 208, ["One click: each section's", "position, angle, rotation", "and size in the atlas"]))
    # 3 check: outline on, a landmark being dragged
    x = xs[2] + w / 2
    b.append(brain(x, cy, 62))
    b.append(brain(x, cy, 62, fill="none", stroke=OUTLINE, inner=True, width=1.6))
    b.append(f'<line x1="{x + 30}" y1="{cy - 52}" x2="{x + 48}" y2="{cy - 34}" stroke="{MARK}" stroke-width="2"/>')
    b.append(f'<circle cx="{x + 48}" cy="{cy - 34}" r="5" fill="{MARK}"/>')
    b.append(lines(x, y + 208, ["Step through the sections;", "correct with numbers,", "dragging or landmarks"]))
    # 4 measure: a table
    x = xs[3] + w / 2
    tx, ty = x - 70, cy - 48
    b.append(f'<rect x="{tx}" y="{ty}" width="140" height="96" rx="6" fill="#0b1118" stroke="#2b4563"/>')
    for r in range(1, 4):
        b.append(f'<line x1="{tx}" y1="{ty + r * 24}" x2="{tx + 140}" y2="{ty + r * 24}" stroke="#2b4563"/>')
    b.append(f'<line x1="{tx + 52}" y1="{ty}" x2="{tx + 52}" y2="{ty + 96}" stroke="#2b4563"/>')
    b.append(text(tx + 26, ty + 16, "region", 10, DIM))
    b.append(text(tx + 96, ty + 16, "area · signal · cells", 10, DIM))
    for r, (name, wd) in enumerate([("CA1", 62), ("VPM", 38), ("S1", 74)]):
        b.append(text(tx + 26, ty + 41 + r * 24, name, 11, INK))
        b.append(f'<rect x="{tx + 60}" y="{ty + 31 + r * 24}" width="{wd}" height="10" rx="3" fill="{ACCENT}"/>')
    b.append(lines(x, y + 208, ["Areas, intensities and cell", "counts by region, as tables", "and pictures"]))
    # 5 3D: the brain rebuilt from its sections, with the explorer's three cutting planes
    x = xs[4] + w / 2
    b.append(brain3d(x + 2, cy, 10.5))
    b.append(lines(x, y + 208, ["The brain rebuilt from its", "sections, to explore and", "save as a volume"]))
    return 400, "From images to a measured brain", \
        "Five steps, in the order the window lays them out. Every step can be repeated; nothing changes your image files.", "\n".join(b)


def placing() -> tuple:
    xs = [40 + i * 228 for i in range(5)]
    y, w, h = 110, 208, 250
    titles = ["The image", "Read", "Fit", "Line up", "Snap"]
    b = []
    for i, (x, title) in enumerate(zip(xs, titles)):
        b.append(card(x, y, w, h, i + 1, title))
        if i:
            b.append(arrow(x - 4, y + 125))
    cy = y + 122
    x = xs[0] + w / 2
    b.append(brain(x, cy, 60))
    b.append(lines(x, y + 206, ["One section, at any angle,", "whole or damaged"]))
    # 2 read: every part of the section given its place in the atlas (color = place)
    x = xs[1] + w / 2
    b.append(brain(x, cy, 60, fill="#27313d", inner=False))
    cols = ["#4a9eff", "#49c5b6", "#4ade80", "#d4d44a", "#ffa94d"]
    for i in range(-4, 5):
        for j in range(-2, 3):
            px, py = x + i * 12, cy + j * 13
            if (i * 12 / 54) ** 2 + (j * 13 / 34) ** 2 <= 1:
                b.append(f'<circle cx="{px}" cy="{py}" r="3.6" fill="{cols[(i + 4) * 5 // 9]}" opacity="{0.55 + 0.1 * (j + 2)}"/>')
    b.append(lines(x, y + 206, ["The network reads where", "in the atlas each part lies"]))
    # 3 fit: a plane through the atlas (side view)
    x = xs[2] + w / 2
    b.append(f'<path d="M {x - 70},{cy + 16} C {x - 66},{cy - 36} {x + 6},{cy - 46} {x + 44},{cy - 26} '
             f'C {x + 74},{cy - 12} {x + 76},{cy + 22} {x + 52},{cy + 30} C {x + 10},{cy + 40} {x - 50},{cy + 40} {x - 70},{cy + 16} Z" '
             f'fill="#27313d" stroke="{TISSUE_EDGE}" stroke-width="1.5"/>')
    b.append(f'<line x1="{x - 2}" y1="{cy - 56}" x2="{x + 12}" y2="{cy + 52}" stroke="{OUTLINE}" stroke-width="3"/>')
    b.append(text(x - 62, cy + 58, "front", 10, DIM, "start"))
    b.append(text(x + 70, cy + 58, "back", 10, DIM, "end"))
    b.append(lines(x, y + 206, ["A cutting plane is fitted:", "position, tilts, rotation, size"]))
    # 4 line up: the series on one cutting angle
    x = xs[3] + w / 2
    b.append(f'<path d="M {x - 70},{cy + 16} C {x - 66},{cy - 36} {x + 6},{cy - 46} {x + 44},{cy - 26} '
             f'C {x + 74},{cy - 12} {x + 76},{cy + 22} {x + 52},{cy + 30} C {x + 10},{cy + 40} {x - 50},{cy + 40} {x - 70},{cy + 16} Z" '
             f'fill="#27313d" stroke="{TISSUE_EDGE}" stroke-width="1.5"/>')
    for k in range(7):
        px = x - 48 + k * 17
        b.append(f'<line x1="{px - 3}" y1="{cy - 44}" x2="{px + 4}" y2="{cy + 42}" stroke="{OUTLINE}" stroke-width="2" opacity="0.9"/>')
    b.append(lines(x, y + 206, ["The series shares one angle,", "in order; face-down ones turned"]))
    # 5 snap
    x = xs[4] + w / 2
    b.append(brain(x, cy, 60))
    b.append(brain(x, cy, 66, fill="none", stroke=OUTLINE, inner=False, width=1.4, dash="4,4"))
    b.append(brain(x, cy, 60, fill="none", stroke=OUTLINE, inner=True, width=1.8))
    for ax, ay, dx, dy in [(-70, 0, 8, 0), (70, 0, -8, 0), (0, -52, 0, 8)]:
        b.append(f'<line x1="{x + ax}" y1="{cy + ay}" x2="{x + ax + dx}" y2="{cy + ay + dy}" stroke="{GOOD}" stroke-width="2.5" stroke-linecap="round"/>')
    b.append(lines(x, y + 206, ["The outline is bent onto", "the tissue's edge"]))
    # the damaged-section band
    by = y + h + 20
    b.append(f'<rect x="40" y="{by}" width="1120" height="92" rx="12" fill="{CARD}" stroke="{EDGE}" stroke-dasharray="5,4"/>')
    b.append(text(62, by + 30, "Sections in pieces", 14, INK, "start", "700"))
    b.append(text(62, by + 50, "Each piece is read and placed by itself,", 12, DIM, "start"))
    b.append(text(62, by + 67, "then set back where it lay in the brain.", 12, DIM, "start"))
    b.append(half(430, by + 46, 44, -1, -14))
    b.append(half(452, by + 50, 44, 1, 22))
    b.append(arrow(560, by + 46))
    b.append(brain(650, by + 46, 44))
    b.append(text(780, by + 34, "Torn sections, missing parts, hemispheres and olfactory bulbs", 12, DIM, "start"))
    b.append(text(780, by + 51, "apart, pieces turned or face down: all are placed the same way.", 12, DIM, "start"))
    b.append(text(780, by + 68, "Which pieces belong together is read from the whole slide.", 12, DIM, "start"))
    return 500, "How a section is placed", \
        "What Place all sections does for every section. It runs on the computer's processor; no graphics card is needed.", "\n".join(b)


def inputs() -> tuple:
    b = []
    y, h = 110, 226
    # a slide with several sections
    b.append(card(40, y, 550, h, None, "A slide with several sections"))
    sx, sy = 70, y + 56
    b.append(f'<rect x="{sx}" y="{sy}" width="300" height="130" rx="8" fill="#0b1118" stroke="#4b5f75"/>')
    n = 1
    for r in range(2):
        for c in range(4):
            cx, cy = sx + 44 + c * 71, sy + 36 + r * 60
            if (r, c) == (1, 2):
                b.append(half(cx - 5, cy, 24, -1, -10))
                b.append(half(cx + 9, cy + 3, 24, 1, 16))
                b.append(f'<rect x="{cx - 31}" y="{cy - 22}" width="66" height="47" rx="6" fill="none" stroke="{GOOD}" stroke-dasharray="4,3"/>')
            else:
                b.append(brain(cx, cy, 24, inner=False, width=1))
            b.append(text(cx - 30, cy - 18 if (r, c) != (1, 2) else cy - 27, str(n), 10, LIGHT))
            n += 1
    b.append(text(sx + 150, sy + 152, "one image", 11, DIM))
    tx = 392
    for i, row in enumerate(["The sections are found", "and numbered in reading", "order.", "",
                             "Pieces of one section that", "came apart are put back", "together (green box)."]):
        b.append(text(tx, y + 84 + i * 18, row, 12.5, INK if i in (0, 4) else DIM, "start"))
    # one section per image
    b.append(card(610, y, 550, h, None, "One section per image"))
    for k in range(4):
        fx, fy = 640 + k * 76, y + 64 + (k % 2) * 0
        b.append(f'<rect x="{fx}" y="{fy}" width="66" height="70" rx="6" fill="#0b1118" stroke="#4b5f75"/>')
        b.append(brain(fx + 33, fy + 30, 24 - k * 1.5, inner=False, width=1))
        b.append(text(fx + 33, fy + 62, f"s{k + 1}.tif", 10, LIGHT))
        if k:
            b.append(arrow(fx - 1, fy + 100))
    b.append(text(640, y + 168, "s1", 11, DIM, "start"))
    b.append(f'<line x1="660" y1="{y + 164}" x2="934" y2="{y + 164}" stroke="{ACCENT}" stroke-width="2"/>')
    b.append(text(787, y + 190, "the files' order is the sections' order", 11, DIM))
    tx = 962
    for i, row in enumerate(["All the tissue in an", "image is one section.", "",
                             "Files are sorted the way", "people number them:", "s2 before s10."]):
        b.append(text(tx, y + 84 + i * 18, row, 12.5, INK if i in (0, 3) else DIM, "start"))
    return 366, "Two kinds of image", \
        "Choose which under Each image is when opening. A file holding several images is listed image by image.", "\n".join(b)


def _order_slide(b: list, sx: float, sy: float, by_rows: bool) -> None:
    """A slide of 2 rows x 4 sections, each at its own angle, numbered and joined in the order DEPTH reads them."""
    angles = [0, 90, -25, 180, 20, -90, 160, 40]
    w, h, r = 300, 150, 21
    b.append(f'<rect x="{sx}" y="{sy}" width="{w}" height="{h}" rx="8" fill="#0b1118" stroke="#4b5f75"/>')
    centers = {(row, col): (sx + 45 + col * 70, sy + 42 + row * 68) for row in range(2) for col in range(4)}
    order = ([(row, col) for row in range(2) for col in range(4)] if by_rows
             else [(row, col) for col in range(4) for row in range(2)])
    pts = [centers[k] for k in order]
    path = " ".join(f"{x},{y}" for x, y in pts)
    b.append(f'<polyline points="{path}" fill="none" stroke="{ACCENT}" stroke-width="2"/>')
    for n, k in enumerate(order, 1):
        cx, cy = centers[k]
        i = k[0] * 4 + k[1]
        b.append(f'<g transform="rotate({angles[i]} {cx} {cy})">{brain(cx, cy, r, inner=True, width=1)}</g>')
        b.append(f'<circle cx="{cx - 24}" cy="{cy - 22}" r="9" fill="{ACCENT}"/>')
        b.append(text(cx - 24, cy - 18, str(n), 10.5, "#0b1118", weight="700"))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):                # an arrowhead half way along each step
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
        b.append(f'<polygon points="{mx + 6},{my} {mx - 5},{my - 5} {mx - 5},{my + 5}" fill="{LIGHT}" '
                 f'transform="rotate({ang:.1f} {mx} {my})"/>')


def mounting() -> tuple:
    b = []
    y, h = 110, 290
    b.append(card(40, y, 360, h, None, "By rows (the default)"))
    _order_slide(b, 70, y + 56, True)
    b.append(lines(220, y + 236, ["rows from the top, left to right in each row;",
                                  "the next slide goes on: 9, 10, ..."], 12))
    b.append(card(420, y, 360, h, None, "By columns"))
    _order_slide(b, 450, y + 56, False)
    b.append(lines(600, y + 236, ["columns from the left, top to bottom in each;",
                                  "choose by columns when opening the slides"], 12))
    b.append(card(800, y, 360, h, None, "What matters"))
    tx = 824
    rows = [("The order: mount the sections in the", INK), ("order they were cut.", DIM), ("", DIM),
            ("Not the angle: each section may lie", INK), ("at any angle, even upside down.", DIM), ("", DIM),
            ("Keep each row level (each column", INK), ("straight): a section more than half a", DIM),
            ("section off its row starts a new row.", DIM), ("", DIM),
            ("Read as the slide appears in its", INK), ("image. Torn pieces stay in place.", DIM)]
    for i, (row, fill) in enumerate(rows):
        b.append(text(tx, y + 70 + i * 18, row, 12.5, fill, "start"))
    return 430, "Mounting the sections", \
        "DEPTH reads the cutting order from where the sections lie on the slides.", "\n".join(b)


FIGS = {"workflow": workflow, "placing": placing, "inputs": inputs, "mounting": mounting}


def render(svg: Path) -> bool:
    from PySide6.QtGui import QImage, QPainter                  # noqa: PLC0415
    from PySide6.QtSvg import QSvgRenderer                      # noqa: PLC0415
    renderer = QSvgRenderer(str(svg))
    if not renderer.isValid():
        print(f"  {svg.name} is not valid SVG")
        return False
    size = renderer.defaultSize()
    image = QImage(size.width() * SCALE, size.height() * SCALE, QImage.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    for hint in (QPainter.Antialiasing, QPainter.SmoothPixmapTransform, QPainter.TextAntialiasing):
        painter.setRenderHint(hint, True)
    renderer.render(painter)
    painter.end()
    png = svg.with_suffix(".png")
    ok = image.save(str(png), "PNG")
    print(f"  {'saved' if ok else 'NOT saved'}  {png.relative_to(ROOT)}  {image.width()} x {image.height()}")
    return ok


def main(names: list) -> int:
    from PySide6.QtGui import QGuiApplication                   # noqa: PLC0415
    app = QGuiApplication.instance() or QGuiApplication([])     # noqa: F841
    FIGURES.mkdir(parents=True, exist_ok=True)
    ok = True
    for name in names or list(FIGS):
        height, title, sub, body = FIGS[name]()
        svg = FIGURES / f"{name}.svg"
        svg.write_text(page(height, title, sub, body), encoding="utf-8", newline="\n")
        ok &= render(svg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
