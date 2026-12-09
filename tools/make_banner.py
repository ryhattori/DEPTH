"""Draw the README banner (docs/banner.svg) and render it (docs/banner.png).

    python tools/make_banner.py

The banner is put together here from the application mark (depth_gui/assets/depth.svg), so the two cannot drift
apart: the mark on its badge, the name, and the mark's own section outline repeated as a series going back into
the brain and sized along its length, one section of it lit. Same ground, palette and type as FathomScan's banner.

The README points at the PNG rather than the SVG on purpose: an SVG in a README is drawn by whoever reads it, with
whatever fonts they have, so the name would land differently on every machine. Drawn at 2x for high-DPI screens.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARK = ROOT / "depth_gui" / "assets" / "depth.svg"
SVG = ROOT / "docs" / "banner.svg"
PNG = ROOT / "docs" / "banner.png"
SCALE = 2
FONT = "Segoe UI, Inter, system-ui, Helvetica Neue, Arial, sans-serif"

# The series on the right: sections going back into the brain, sized along a brain's length (small at the olfactory
# end, widest in the middle), one of them lit.
PROFILE = (0.52, 0.72, 0.88, 0.97, 1.00, 0.95, 0.84, 0.66)   # each section's size, front to back
LIT = 3                           # the lit one, counted from the front
FRONT = (987.0, 184.0, 0.78)      # the front section's center (x, y), and the widest section's scale against the mark's
STEP = (18.0, -9.0)               # each section behind it is moved by this (x, y)


def mark_parts() -> tuple:
    """(the mark's drawing without its defs, the section's outline as a path's d, the outline's center)."""
    text = MARK.read_text(encoding="utf-8")
    body = text[text.index("</defs>") + len("</defs>"):text.rindex("</svg>")]
    body = body.replace("url(#ground)", "url(#badge)")
    after = text[text.index("tissue, cortex"):]
    d = re.search(r'<path d="([^"]+)"', after).group(1)
    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", d)]
    xs, ys = nums[0::2], nums[1::2]
    return body, d, ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)


def banner() -> str:
    body, outline, (ox, oy) = mark_parts()
    series = []
    n = len(PROFILE)
    x0, y0 = FRONT[0], FRONT[1]
    x1, y1 = x0 + (n - 1) * STEP[0], y0 + (n - 1) * STEP[1]
    # the axis the sections sit on, from in front of the first to behind the last
    series.append(f'<line x1="{x0 - 2.2 * STEP[0]:.1f}" y1="{y0 - 2.2 * STEP[1]:.1f}" x2="{x1 + 2.2 * STEP[0]:.1f}" '
                  f'y2="{y1 + 2.2 * STEP[1]:.1f}" stroke="#7dc0ff" stroke-opacity="0.28" stroke-width="1.2" '
                  f'stroke-dasharray="2,5" stroke-linecap="round"/>')
    series.append(f'<circle cx="{x0 + LIT * STEP[0]:.1f}" cy="{y0 + LIT * STEP[1]:.1f}" r="150" fill="url(#glow)"/>')
    for k in range(n - 1, -1, -1):                               # the back first
        x, y, s = x0 + k * STEP[0], y0 + k * STEP[1], FRONT[2] * PROFILE[k]
        near = 1.0 - abs(k - LIT) / n                            # 1 at the lit section, falling off either way
        place = f'transform="translate({x:.1f},{y:.1f}) scale({s:.3f}) translate({-ox:.1f},{-oy:.1f})"'
        w = 1.5 / s                                              # the same line width whatever the section's size
        if k == LIT:
            series.append(f'<path d="{outline}" {place} fill="url(#beam)" fill-opacity="0.92" stroke="#d6ebff" '
                          f'stroke-width="{1.4 * w:.2f}" stroke-linejoin="round"/>')
        else:
            series.append(f'<path d="{outline}" {place} fill="#4a9eff" fill-opacity="{0.05 + 0.09 * near ** 2:.3f}" '
                          f'stroke="#7dc0ff" stroke-opacity="{0.22 + 0.55 * near ** 2:.2f}" stroke-width="{w:.2f}" '
                          f'stroke-linejoin="round"/>')
    series = "\n    ".join(series)
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<!-- DEPTH README banner. Written by tools/make_banner.py from the application mark: edit that script (or the
     mark), not this file. -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 300" width="1200" height="300">
  <defs>
    <linearGradient id="ground" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1d2a3a"/>
      <stop offset="1" stop-color="#0b1118"/>
    </linearGradient>
    <linearGradient id="badge" gradientUnits="userSpaceOnUse" x1="8" y1="8" x2="248" y2="248">
      <stop offset="0" stop-color="#1d2a3a"/>
      <stop offset="1" stop-color="#0b1118"/>
    </linearGradient>
    <linearGradient id="beam" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#7dc0ff"/>
      <stop offset="1" stop-color="#3d86ff"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0" stop-color="#4a9eff" stop-opacity="0.34"/>
      <stop offset="0.55" stop-color="#4a9eff" stop-opacity="0.10"/>
      <stop offset="1" stop-color="#4a9eff" stop-opacity="0"/>
    </radialGradient>
  </defs>

  <rect width="1200" height="300" rx="20" fill="url(#ground)"/>

  <!-- a series of sections going back into the brain, one of them lit: its place found -->
  <g>
    {series}
  </g>

  <!-- the application mark, on its own badge as in the icon -->
  <g transform="translate(56,74) scale(0.5977)">{body}  </g>

  <g font-family="{FONT}">
    <text x="247" y="143" font-size="68" font-weight="700" fill="#eef3f8" letter-spacing="3">DEPTH</text>
    <rect x="251" y="162" width="44" height="3" rx="1.5" fill="#4a9eff"/>
    <text x="251" y="197" font-size="20" fill="#9aa5b1"><tspan fill="#7dc0ff" font-weight="700">D</tspan>amage-robust <tspan fill="#7dc0ff" font-weight="700">E</tspan>stimation of <tspan fill="#7dc0ff" font-weight="700">P</tspan>lacement in <tspan fill="#7dc0ff" font-weight="700">T</tspan>hree-dimensional <tspan fill="#7dc0ff" font-weight="700">H</tspan>istology</text>
  </g>

  <rect x="0.5" y="0.5" width="1199" height="299" rx="19.5" fill="none" stroke="#ffffff" stroke-opacity="0.08"/>
</svg>
'''


def main() -> int:
    from PySide6.QtGui import QGuiApplication, QImage, QPainter    # noqa: PLC0415
    from PySide6.QtSvg import QSvgRenderer                         # noqa: PLC0415

    if not MARK.exists():
        print(f"no such file: {MARK}")
        return 1
    SVG.parent.mkdir(parents=True, exist_ok=True)
    SVG.write_text(banner(), encoding="utf-8", newline="\n")
    app = QGuiApplication.instance() or QGuiApplication([])        # noqa: F841
    renderer = QSvgRenderer(str(SVG))
    if not renderer.isValid():
        print(f"{SVG.name} is not valid SVG")
        return 1
    size = renderer.defaultSize()
    image = QImage(size.width() * SCALE, size.height() * SCALE, QImage.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    for hint in (QPainter.Antialiasing, QPainter.SmoothPixmapTransform, QPainter.TextAntialiasing):
        painter.setRenderHint(hint, True)
    renderer.render(painter)
    painter.end()
    if not image.save(str(PNG), "PNG"):
        print(f"could not write {PNG}")
        return 1
    print(f"wrote {PNG.relative_to(ROOT)}  {image.width()} x {image.height()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
