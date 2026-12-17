"""DEPTH's own icon: the .ico is the one made from the mark, holds every size Windows asks for, is in the package's
data, and is what the program gives its windows and the taskbar.

    python tests/test_icon.py
"""
import importlib.util
import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402

FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail if not ok else ''}")
    if not ok:
        FAILED.append(name)


app = QApplication.instance() or QApplication([])
assets = ROOT / "depth_gui" / "assets"
ico = assets / "depth.ico"

print("== the files ==")
check("the mark, its .ico and a PNG", all((assets / n).is_file() for n in ("depth.svg", "depth.ico", "depth-256.png")))
raw = ico.read_bytes()
_reserved, kind, count = struct.unpack("<HHH", raw[:6])
sizes = sorted((raw[6 + 16 * i] or 256) for i in range(count))
check("an icon file with every size Windows asks for", kind == 1 and sizes == [16, 20, 24, 32, 48, 64, 128, 256], str(sizes))
spec = importlib.util.spec_from_file_location("make_icon", ROOT / "tools" / "make_icon.py")
make_icon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_icon)
fresh = make_icon.pack_ico({s: make_icon.render(assets / "depth.svg", s) for s in make_icon.SIZES})


def ico_pngs(data: bytes) -> dict:
    """{size: PNG bytes} of an .ico of PNGs (as make_icon.pack_ico writes them)."""
    n = struct.unpack("<H", data[4:6])[0]
    out = {}
    for i in range(n):
        e = data[6 + 16 * i: 22 + 16 * i]
        length, offset = struct.unpack("<II", e[8:16])
        out[e[0] or 256] = data[offset:offset + length]
    return out


def same_pixels(a: bytes, b: bytes) -> tuple:
    """(largest, mean) difference of two PNGs' RGBA values, or None if their sizes differ."""
    import numpy as np
    from PySide6.QtGui import QImage
    ia, ib = (QImage.fromData(x).convertToFormat(QImage.Format_RGBA8888) for x in (a, b))
    if ia.size() != ib.size():
        return None
    arr = [np.frombuffer(i.constBits(), np.uint8).reshape(i.height(), i.bytesPerLine())[:, :i.width() * 4].astype(int)
           for i in (ia, ib)]
    d = abs(arr[0] - arr[1])
    return int(d.max()), float(d.mean())


# The same bytes where the .ico was made (Windows) and on Linux; macOS draws the mark's edges a shade differently, so
# there the same pixels, within a few levels at an edge, are what is asked (17 Dec 2026, the tests on macOS).
if fresh == raw:
    check("made from the mark as it is now (else: python tools/make_icon.py)", True)
else:
    old_png, new_png = ico_pngs(raw), ico_pngs(fresh)
    diffs = {s: same_pixels(old_png[s], new_png[s]) for s in new_png if s in old_png}
    check("made from the mark as it is now (else: python tools/make_icon.py), to a few levels at the edges",
          sorted(old_png) == sorted(new_png) and all(d is not None and d[0] <= 48 and d[1] <= 1.0 for d in diffs.values()),
          str(diffs))
check("in the package's data", '"assets/*"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
check("the manual's header shows the same mark",
      (ROOT / "docs" / "assets" / "depth.svg").read_bytes().replace(b"\r\n", b"\n")
      == (assets / "depth.svg").read_bytes().replace(b"\r\n", b"\n"))

print("\n== in the program ==")
from depth_gui import app as depth_app  # noqa: E402

icon = depth_app.app_icon()
check("the program's icon is that file, with its small and large sizes",
      not icon.isNull() and {16, 32, 256} <= {s.width() for s in icon.availableSizes()}, str(icon.availableSizes()))
source = (ROOT / "depth_gui" / "app.py").read_text(encoding="utf-8")
main_body = source[source.index("def main("):]
check("main() names the program to Windows before the application exists, and gives it the icon",
      0 < main_body.index("_claim_taskbar_identity()") < main_body.index("QApplication(sys.argv")
      < main_body.index("app.setWindowIcon(app_icon())"))
depth_app._claim_taskbar_identity()                              # noqa: SLF001 - must not raise anywhere
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes
    got = wintypes.LPWSTR()
    ctypes.windll.shell32.GetCurrentProcessExplicitAppUserModelID(ctypes.byref(got))
    check("Windows knows the process as DEPTH, not as Python", got.value == "HattoriLab.DEPTH", str(got.value))

print()
print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
sys.exit(1 if FAILED else 0)
